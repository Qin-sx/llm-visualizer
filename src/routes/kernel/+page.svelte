<script lang="ts">
	import { untrack } from 'svelte';
	import {
		computeFlash,
		FLASH_BLOCK_CHOICES,
		FLASH_DEFAULT,
		transpose,
		type FlashBlock,
		type FlashCfg,
		type FlashTrace
	} from '$lib/kernels/flash';
	import {
		buildFlashProgram,
		createProgramPlayer,
		cursorAt,
		FLASH_SCHEDULES,
		type FlashCursor,
		type FlashPhase,
		type FlashPhaseKind,
		type FlashProgram,
		type ProgramPlayer
	} from '$lib/kernels/program';
	import Formula from '$lib/components/common/Formula.svelte';
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';
	import ValueRow from '$lib/components/common/ValueRow.svelte';
	import TopNav from '$lib/components/common/TopNav.svelte';
	import BlockGrid from '$lib/components/kernel/BlockGrid.svelte';
	import KernelMatrix from '$lib/components/common/KernelMatrix.svelte';
	import MatmulView from '$lib/components/common/views/MatmulView.svelte';
	import RescaleView from '$lib/components/common/views/RescaleView.svelte';
	import RowSumView from '$lib/components/common/views/RowSumView.svelte';
	import TransformView from '$lib/components/common/views/TransformView.svelte';
	import MaskView from '$lib/components/common/views/MaskView.svelte';
	import PlayerBar from '$lib/components/common/Player.svelte';
	import KernelLinearTab from '$lib/components/kernel/KernelLinearTab.svelte';
	import KernelSparseTab from '$lib/components/kernel/KernelSparseTab.svelte';
	import type {
		MatmulView as MatmulViewSpec,
		TransformView as TransformViewSpec,
		MaskView as MaskViewSpec
	} from '$lib/core/types';

	/**
	 * 内核机制 · FlashAttention。
	 *
	 * 与主页面（模型机制）的分工：
	 *   - 主页面：一个代表模型的一层里，attention **算了什么**（张量形状与数据流）；
	 *   - 这里：同一份 softmax **怎么被分块执行**（SRAM / online 统计量 / HBM 访问量）。
	 *
	 * 所以控件不是"模型 / 层 / 插件"，而是"块大小 / 是否因果"——这些参数在主页面
	 * 毫无意义，塞进「Attention 实现」下拉只会把两种认知混在一页。
	 */
	let cfg = $state<FlashCfg>({ ...FLASH_DEFAULT });
	/** 页内 tab：FlashAttention / Linear vs MHA / 稀疏对比 */
	let tab = $state<'fa' | 'linear' | 'sparse'>('fa');
	// SSR 首屏也要有内容：同步算一次 trace 与 FA1 循环程序
	// svelte-ignore state_referenced_locally
	let trace = $state<FlashTrace>(computeFlash(cfg));
	// svelte-ignore state_referenced_locally
	let program = $state<FlashProgram>(buildFlashProgram(trace, 'fa1'));
	// svelte-ignore state_referenced_locally
	let cursor = $state<FlashCursor>(cursorAt(program.phases, 0));

	let playing = $state(false);
	let speed = $state(1);
	let player: ProgramPlayer | null = null;

	function attachProgram(p: FlashProgram): ProgramPlayer {
		const pl = createProgramPlayer(
			p,
			(c) => {
				cursor = c;
			},
			(v) => {
				playing = v;
			}
		);
		player = pl;
		pl.setSpeed(untrack(() => speed));
		cursor = cursorAt(p.phases, 0);
		playing = false;
		return pl;
	}

	// 块大小 / 因果开关变化 → 重算 trace 与循环程序
	$effect(() => {
		const tr = computeFlash({
			N: cfg.N,
			d: cfg.d,
			Br: cfg.Br,
			Bc: cfg.Bc,
			causal: cfg.causal,
			seed: cfg.seed
		});
		const p = buildFlashProgram(tr, 'fa1');
		trace = tr;
		program = p;
		const pl = attachProgram(p);
		return () => pl.destroy();
	});

	const phase = $derived(cursor.phase);
	const phaseProgress = $derived(cursor.progress);
	const Tq = $derived(trace.qBlocks.length);
	const Tkv = $derived(trace.kvBlocks.length);

	const PHASE_LABEL: Record<FlashPhaseKind, string> = {
		intro: '总览',
		'load-kv': '载入 K_j / V_j',
		skip: '整块跳过',
		'load-q': '载入 Q_i / Õ_i',
		score: '算 S_ij',
		mask: '掩码',
		max: '求行最大值',
		exp: '算 P̃ = exp(S−m̃)',
		lsum: '算 ℓ̃ = rowsum(P̃)',
		pv: '算 P̃V',
		update: 'online 更新',
		normalize: '归一化',
		final: '对照'
	};

	const breadcrumb = $derived.by(() => {
		if (phase.kind === 'intro') return '总览：先选循环顺序，再看每块怎么算';
		if (phase.kind === 'normalize') return `全部 KV 块完成 → O = Õ / ℓ（${Tq} 个 Q 块）`;
		if (phase.kind === 'final') return '全部循环完成 → 与朴素 softmax 对照';
		const kv = `KV 块 ${(phase.kv ?? 0) + 1}/${Tkv}`;
		if (phase.q === null) return `${kv} → ${PHASE_LABEL[phase.kind]}`;
		return `${kv} → Q 块 ${phase.q + 1}/${Tq} → ${PHASE_LABEL[phase.kind]}`;
	});

	/** 当前“本阶段”的时间范围：内层 = 当前 Q×KV 块；load-kv = 整个 KV 外层 */
	const nowMs = $derived(phase.startMs + phaseProgress * phase.durationMs);
	const stageRange = $derived.by<[number, number] | null>(() => {
		const q = cursor.q;
		const kv = cursor.kv;
		// load-kv：本阶段 = 该外层第一个内层块（load-kv 只是前置页，不算进进度）
		if (phase.kind === 'load-kv' && kv !== null) {
			const first = program.iterations.find((it) => it.kv === kv);
			if (!first) return null;
			const own = program.phases.filter((p) => p.q === first.q && p.kv === first.kv);
			const last = own[own.length - 1];
			if (!last) return null;
			return [own[0].startMs, last.startMs + last.durationMs];
		}
		// 内层块：本阶段 = 当前 Q×KV 块
		if (q !== null && kv !== null) {
			const own = program.phases.filter((p) => p.q === q && p.kv === kv);
			const last = own[own.length - 1];
			if (!last) return null;
			return [own[0].startMs, last.startMs + last.durationMs];
		}
		return null;
	});
	/** 顶部“阶段”条：跨本阶段（块 / KV 外层）的进度，而不是当前页的阶段内进度 */
	const stageProgress = $derived(
		stageRange
			? Math.min(1, Math.max(0, (nowMs - stageRange[0]) / (stageRange[1] - stageRange[0])))
			: phaseProgress
	);

	const outerProgress = $derived(
		phase.kind === 'normalize' || phase.kind === 'final'
			? 1
			: cursor.kv === null
				? 0
				: Math.min(1, (cursor.kv + stageProgress) / Tkv)
	);
	const innerProgress = $derived(
		cursor.q === null ? 0 : Math.min(1, (cursor.q + stageProgress) / Tq)
	);
	const overallProgress = $derived(Math.min(1, nowMs / program.totalMs));

	const blockMap = $derived.by(() => {
		const m = new Map<string, FlashBlock>();
		for (const b of trace.blocks) m.set(`${b.i}:${b.j}`, b);
		return m;
	});

	const activeBlock = $derived(
		cursor.q !== null && cursor.kv !== null
			? blockMap.get(`${cursor.q}:${cursor.kv}`) ?? null
			: null
	);

	function statusOf(b: FlashBlock): 'pending' | 'active' | 'done' {
		if (phase.kind === 'normalize' || phase.kind === 'final') return 'done';
		if (phase.kv === null) return 'pending';
		if (b.j < phase.kv) return 'done';
		if (b.j > phase.kv) return 'pending';
		if (phase.q === null) return 'pending';
		if (b.i < phase.q) return 'done';
		if (b.i === phase.q) return 'active';
		return 'pending';
	}

	function pickBlock(b: FlashBlock) {
		player?.seekBlock(b.i, b.j);
	}

	/** 跳过块没有 FlashBlock，单独给一个跳转（BlockGrid 里是斜纹） */
	function pickSkipped(q: number, kv: number) {
		player?.seekBlock(q, kv);
	}

	/** “重播本页”：只重播当前阶段卡片，并把卡片滚进视口（不切换阶段） */
	function replayPage() {
		document.querySelector('.stage-card')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
		player?.replayPage();
	}

	function shaped(m: number[][]): (number | null)[][] {
		return m;
	}
	/** S_ij = Q_i · K_jᵀ：交给主线同一套矩阵乘动画（逐行 × 逐列 → 逐项求和） */
	function scoreView(b: FlashBlock): MatmulViewSpec {
		return {
			kind: 'matmul',
			name: `kernel-score-${b.i}-${b.j}`,
			shape: [b.q1 - b.q0, b.k1 - b.k0],
			a: {
				name: `Q_${b.i}`,
				shape: [b.q1 - b.q0, cfg.d],
				data: trace.Q.slice(b.q0, b.q1)
			},
			b: {
				name: `K_${b.j}^T`,
				shape: [cfg.d, b.k1 - b.k0],
				data: transpose(trace.K.slice(b.k0, b.k1))
			},
			out: {
				name: `S_${b.i}${b.j}`,
				shape: [b.q1 - b.q0, b.k1 - b.k0],
				data: b.S
			}
		};
	}

	/** S 的掩码视图（∅ = 被 mask，不参与 rowmax） */
	function maskedS(b: FlashBlock): (number | null)[][] {
		return b.S.map((row, r) => row.map((v, c) => (b.mask[r][c] ? v : null)));
	}

	/** 第 row 行里分数最高的那一格（只在该行有效列里找） */
	function rowMaxCell(b: FlashBlock, row: number): [number, number] {
		let best = -Infinity;
		let col = 0;
		for (let c = 0; c < b.S[row].length; c++) {
			if (b.mask[row][c] && b.S[row][c] > best) {
				best = b.S[row][c];
				col = c;
			}
		}
		return [row, col];
	}

	/** mask 后的 S：被 mask 的位置用 -∞ 表示，界面上显示为 ∅ */
	function maskedSnum(b: FlashBlock): number[][] {
		return b.S.map((row, r) => row.map((v, c) => (b.mask[r][c] ? v : -Infinity)));
	}

	/**
	 * P̃ 的计算链：S（mask 后）──S−m̃──▶ S̃ ──exp──▶ P̃
	 * 因果掩码已经在上一页 mask 阶段做过，这里直接用 mask 后的 S，不再重复掩码。
	 * 用 then 把两段串起来，中间矩阵 S−m̃ 只画一次。
	 */
	function expChainView(b: FlashBlock): TransformViewSpec {
		return {
			kind: 'transform',
			name: `kernel-exp-chain-${b.i}-${b.j}`,
			shape: [b.q1 - b.q0, b.k1 - b.k0],
			input: {
				name: `S_${b.i}${b.j}（mask 后）`,
				shape: [b.q1 - b.q0, b.k1 - b.k0],
				data: maskedSnum(b),
				label: '因果掩码已在上一页完成；∅ 不参与减 m̃'
			},
			sideRef: {
				name: 'm̃',
				shape: [b.q1 - b.q0, 1],
				data: b.mTilde.map((v) => [v]),
				label: '每行最大值，放在 S 右侧；大矩阵时才改放上方'
			},
			output: {
				name: 'S − m̃',
				shape: [b.q1 - b.q0, b.k1 - b.k0],
				data: b.Sshift,
				label: '中间结果，只画一次'
			},
			op: 'S − m̃',
			then: {
				op: 'exp(·)',
				result: {
					name: 'P̃',
					shape: [b.q1 - b.q0, b.k1 - b.k0],
					data: b.P,
					label: 'mask 位置为 0'
				}
			},
			cellSize: 24
		};
	}

	/** P̃V_j = P̃ · V_j：矩阵乘动画 */
	function pvView(b: FlashBlock): MatmulViewSpec {
		return {
			kind: 'matmul',
			name: `kernel-pv-${b.i}-${b.j}`,
			shape: [b.q1 - b.q0, cfg.d],
			a: {
				name: 'P̃',
				shape: [b.q1 - b.q0, b.k1 - b.k0],
				data: b.P
			},
			b: {
				name: `V_${b.j}`,
				shape: [b.k1 - b.k0, cfg.d],
				data: trace.V.slice(b.k0, b.k1)
			},
			out: {
				name: 'P̃Vⱼ',
				shape: [b.q1 - b.q0, cfg.d],
				data: b.PV
			}
		};
	}

	/** 掩码阶段：S 已经算出来了，再逐行把 j>i 的位置置 ∅ */
	function maskView(b: FlashBlock): MaskViewSpec {
		return {
			kind: 'mask',
			name: `kernel-mask-${b.i}-${b.j}`,
			shape: [b.q1 - b.q0, b.k1 - b.k0],
			matrixName: `S_${b.i}${b.j}`,
			scores: b.S,
			mask: b.mask
		};
	}

	const fullS = $derived.by(() =>
		trace.Sfull.map((row, q) => row.map((v, k) => (trace.maskFull[q][k] ? v : null)))
	);

	/** 归一化是**全部循环之后**的一步：把所有 Q 块的 Õ 与 ℓ 拼成整矩阵 */
	const norm = $derived.by(() => {
		const otilde: number[][] = [];
		const ell: number[] = [];
		for (const f of trace.finals) {
			otilde.push(...f.Otilde);
			ell.push(...f.l);
		}
		return { otilde, ell };
	});

	function normalizeView(): TransformViewSpec {
		return {
			kind: 'transform',
			name: 'kernel-norm',
			shape: [cfg.N, cfg.d],
			input: {
				name: 'Õ',
				shape: [cfg.N, cfg.d],
				data: norm.otilde,
				label: '所有 Q 块的未归一化累加器'
			},
			output: {
				name: 'O',
				shape: [cfg.N, cfg.d],
				data: trace.O,
				label: 'O = Õ / ℓ'
			},
			op: '÷ ℓ',
			cellSize: 22
		};
	}

	const io = $derived(program.io);
	const ioMax = $derived(Math.max(io.naive, io.flash, 1));

	type AccView = {
		m: number[];
		/** 只在 max 阶段有：m′ = max(m, m̃) */
		mNew: number[] | null;
		l: number[];
		O: number[][];
		i: number;
		j: number;
		mode: 'old' | 'new' | 'max';
	};

	const shownAcc = $derived.by((): AccView | null => {
		if (activeBlock) {
			const b = activeBlock;
			if (phase.kind === 'max') {
				return { m: b.mOld, mNew: b.mNew, l: b.lOld, O: b.OOld, i: b.i, j: b.j, mode: 'max' };
			}
			if (phase.kind === 'update') {
				return { m: b.mNew, mNew: null, l: b.lNew, O: b.ONew, i: b.i, j: b.j, mode: 'new' };
			}
			// load-q / score / mask：还没更新，显示进入本块前的累加器
			return { m: b.mOld, mNew: null, l: b.lOld, O: b.OOld, i: b.i, j: b.j, mode: 'old' };
		}
		// load-kv：当前外层还没开始算，显示上一外层最后一块的累加器
		if (phase.kind === 'load-kv') {
			const prev = trace.blocks.filter((b) => b.j < (phase.kv ?? 0)).at(-1);
			if (prev) {
				return { m: prev.mNew, mNew: null, l: prev.lNew, O: prev.ONew, i: prev.i, j: prev.j, mode: 'new' };
			}
		}
		if (phase.kind !== 'final') return null;
		const f = trace.finals[trace.finals.length - 1];
		return f
			? { m: f.m, mNew: null, l: f.l, O: f.O, i: f.i, j: trace.kvBlocks.length - 1, mode: 'new' }
			: null;
	});

	const doneCount = $derived(
		trace.blocks.filter((b) => {
			if (phase.kind === 'normalize' || phase.kind === 'final') return true;
			if (phase.kv === null) return false;
			return b.j < phase.kv || (b.j === phase.kv && phase.q !== null && b.i < phase.q);
		}).length
	);

	const CODE_LINES = [
		'for j in KV 块:',
		'  load K_j, V_j',
		'  for i in Q 块:',
		'    if 整块在因果线右侧: skip',
		'    load Q_i, Õ_i',
		'    S_ij = Q_i K_j^T / √d',
		'    if 与因果线相交: mask',
		'    m̃ = rowmax(S_ij)',
		'    m′ = max(m, m̃)',
		'    S̃ = S_ij − m̃',
		'    P̃ = exp(S̃)',
		'    ℓ̃ = rowsum(P̃)',
		'    P̃V_j = P̃ · V_j',
		'    ℓ, Õ_i ← online 更新',
		'O = Õ / ℓ'
	];
	const codeLines = $derived.by<number[]>(() => {
		switch (phase.kind) {
			case 'intro': return [];
			case 'load-kv': return [1];
			case 'skip': return [3];
			case 'load-q': return [4];
			case 'score': return [5];
			case 'mask': return [6];
			case 'max': return [7, 8];
			case 'exp': return [9, 10];
			case 'lsum': return [11];
			case 'pv': return [12];
			case 'update': return [13];
			case 'normalize':
			case 'final': return [14];
		}
	});

	const phaseNarr = $derived.by(() => {
		const p = phase;
		switch (p.kind) {
			case 'intro':
				return 'FA1 的循环是 KV 外层、Q 内层：K/V 每个外层载入一次，Q/Õ 每个内层重读一次。';
			case 'load-kv':
				return `K_${p.kv} 与 V_${p.kv} 一起从 HBM 载入（同一段 token，${cfg.Bc}×${cfg.d}）；本外层只读这一次。`;
			case 'skip':
				return `Q 块 ${p.q} × KV 块 ${p.kv} 整块在因果线右侧：不载入 Q/K/V、不算 S、不更新 Õ。`;
			case 'load-q':
				return `载入 Q_${p.q} 与 Õ_${p.q}（FA1 每个内层迭代都要重读）。`;
			case 'score':
				return `S_${p.q}${p.kv} = Q_${p.q} · K_${p.kv}^T / √d：逐行 × 逐列 → 逐项求和。`;
			case 'mask':
				return 'S 已经算出来了，再逐行把 k>q 的位置置 ∅——只有与因果线相交的块需要。';
			case 'max':
				return '逐行取块内最大值 m̃，再和旧的 m 取 max 得到 m′；被 mask 的位置不参与。';
			case 'exp':
				return '先把 mask 后的 S 逐行减 m̃，再逐格取 exp：P̃ = exp(S − m̃)，mask 位置为 0。';
			case 'lsum':
				return '把 P̃ 一列一列加到行和里：ℓ̃ = Σ_c P̃[:,c]，每行一个数。被 mask 的位置是 0，不影响和；它和 m̃ 一样只是本块的局部量。';
			case 'pv':
				return `用上一页算出的 P̃，与 V_${p.kv} 相乘得到本块贡献 P̃V_j。`;
			case 'update':
				return '把本块贡献并进 Õ：旧累加器 × e^(m−m′)，本块 × e^(m̃−m′)。';
			case 'normalize':
				return '所有 KV 块扫完，最后只做一次 O = Õ / ℓ。';
			case 'final':
				return '与朴素 softmax 的输出逐元素对照。';
		}
	});

	const phaseFormula = $derived.by(() => {
		switch (phase.kind) {
			case 'intro':
			case 'score':
				return 'S_{ij}=Q_iK_j^\\top/\\sqrt{d}';
			case 'mask':
				return 'S_{ij}\\leftarrow -\\infty\\ \\text{for}\\ k>q';
			case 'max':
				return '\\tilde m=\\mathrm{rowmax}(S_{ij}),\\quad m^{new}=\\max(m,\\tilde m)';
			case 'exp':
				return '\\tilde S=S_{ij}-\\tilde m,\\quad \\tilde P=\\exp(\\tilde S)';
			case 'lsum':
				return '\\tilde\\ell=\\mathrm{rowsum}(\\tilde P)=\\sum_{c}\\tilde P[:,c]';
			case 'pv':
				return '\\tilde P V_j=\\tilde P\\,V_j';
			case 'update':
				return '\\tilde O^{new}=e^{m-m^{new}}\\tilde O+e^{\\tilde m-m^{new}}\\tilde P V_j';
			case 'normalize':
				return 'O=\\mathrm{diag}(\\ell)^{-1}\\tilde O';
			default:
				return '';
		}
	});
</script>

<svelte:head>
	<meta
		name="description"
		content="FlashAttention 的分块调度与 online softmax：逐块算 S、更新 m/ℓ/Õ，对比标准注意力的 HBM 访问量。"
	/>
</svelte:head>

<main>
	<header>
		<div class="brand">
			<h1>LLM<span>Visualizer</span></h1>
			<p>
				内核机制 · {tab === 'fa'
					? 'FlashAttention：分块、online softmax 与 HBM 访问量'
					: tab === 'linear'
						? 'Linear vs MHA：同一份 Q/K/V 的三种算法'
						: '稀疏注意力：四个模型在哪一步分叉'}
			</p>
		</div>
		<div class="hdr-right">
			<TopNav active="kernel" />
			<div class="badge">教学缩放版 · 随机权重</div>
		</div>
	</header>

	<div class="ktabs">
		<button class:on={tab === 'fa'} onclick={() => (tab = 'fa')}>FlashAttention</button>
		<button class:on={tab === 'linear'} onclick={() => (tab = 'linear')}>Linear vs MHA</button>
		<button class:on={tab === 'sparse'} onclick={() => (tab = 'sparse')}>稀疏对比</button>
	</div>

	{#if tab === 'fa'}
	<section class="lead">
		<p>
			标准注意力把 <b>S、P 两个 N×N 矩阵</b>写进显存再读回来；FlashAttention 不要这两个矩阵——
			Q 按行切块、KV 按列切块，<b>S<sub>ij</sub> 和 P<sub>ij</sub> 只在 SRAM 里存在</b>，
			每扫完一块就用 online 统计量 <b>(m, ℓ, Õ)</b> 把结果并进累加器。数学结果与朴素 softmax
			<b>逐元素相同</b>，省掉的是 HBM 往返与 O(N²) 显存。
		</p>
	</section>

	<section class="controls">
		<div class="field">
			<span class="ctl">序列长度 N</span>
			<span class="ro">{cfg.N} token</span>
		</div>
		<label>
			<span class="ctl">Q 行块 B<sub>r</sub></span>
			<select bind:value={cfg.Br}>
				{#each FLASH_BLOCK_CHOICES as n (n)}
					<option value={n}>{n}</option>
				{/each}
			</select>
		</label>
		<label>
			<span class="ctl">KV 列块 B<sub>c</sub></span>
			<select bind:value={cfg.Bc}>
				{#each FLASH_BLOCK_CHOICES as n (n)}
					<option value={n}>{n}</option>
				{/each}
			</select>
		</label>
		<label>
			<span class="ctl">因果掩码</span>
			<button class="toggle" class:on={cfg.causal} onclick={() => (cfg.causal = !cfg.causal)}>
				{cfg.causal ? '开（decoder-only）' : '关（全看）'}
			</button>
		</label>
		<div class="field">
			<span class="ctl">头维度 d</span>
			<span class="ro">{cfg.d}</span>
		</div>
		<div class="field">
			<span class="ctl">循环顺序</span>
			<span class="ro">{FLASH_SCHEDULES.fa1.name}</span>
		</div>
		<div class="spacer"></div>
		<button class="ghost" onclick={() => player?.restart()}>↺ 从头开始</button>
	</section>

	<section class="loopbar">
		<div class="loop-crumb">{breadcrumb}</div>
		<div class="loop-bars">
			<div class="lb">
				<span class="lb-label">KV 外层</span>
				<div class="lb-track"><div class="lb-fill outer" style={`width:${outerProgress * 100}%`}></div></div>
				<span class="lb-num">{cursor.kv === null ? '—' : (cursor.kv + 1) + '/' + Tkv}</span>
			</div>
			<div class="lb">
				<span class="lb-label">Q 内层</span>
				<div class="lb-track"><div class="lb-fill inner" style={`width:${innerProgress * 100}%`}></div></div>
				<span class="lb-num">{cursor.q === null ? '—' : (cursor.q + 1) + '/' + Tq}</span>
			</div>
			<div class="lb">
				<span class="lb-label">本阶段</span>
				<div class="lb-track"><div class="lb-fill phase" style={`width:${stageProgress * 100}%`}></div></div>
				<span class="lb-num">{Math.round(stageProgress * 100)}%</span>
			</div>
		</div>
		<div class="loop-btns">
			<button
				class="ghost"
				title="重播当前块阶段：load-q → update（阶段会依次变化）"
				onclick={() => player?.replayStage()}>▶ 重播本阶段</button
			>
			<button class="ghost" onclick={() => player?.prevPhase()}>⏮ 阶段</button>
			<button class="ghost" onclick={() => player?.nextPhase()}>⏭ 阶段</button>
			<button class="ghost" onclick={() => player?.nextQ()}>⏭ 下一个 Q</button>
			<button class="ghost" onclick={() => player?.nextKV()}>⏭ 下一个 KV</button>
		</div>
	</section>

	<section class="top">
		<div class="card sched">
			<div class="card-head">
				<h2>分块调度</h2>
				<span class="sub">
					已并进 Õ {doneCount} / {trace.blocks.length} 块
					{#if cfg.causal}· 因果跳过 {trace.skipped.length} 块{/if}
				</span>
			</div>
			<BlockGrid
				qCount={trace.qBlocks.length}
				kvCount={trace.kvBlocks.length}
				{blockMap}
				{statusOf}
				activeIndex={activeBlock?.index ?? null}
				activeQ={cursor.q}
				activeKV={cursor.kv}
				onpick={pickBlock}
				onskip={pickSkipped}
			/>
			{#if phase.kind !== 'intro'}
			<div class="minimap">
				<div class="mini-head">
					<span>整张 S（{cfg.N} × {cfg.N}，∅ = 因果掩码）</span>
					<span>琥珀框 = 当前块</span>
				</div>
				<MatrixGrid
					data={fullS}
					cellSize={8}
					showValues={false}
					highlightBox={activeBlock
						? [activeBlock.q0, activeBlock.k0, activeBlock.q1 - 1, activeBlock.k1 - 1]
						: undefined}
				/>
			</div>
			{/if}
			<div class="code">
				<div class="code-head">循环结构 · FA1</div>
				{#each CODE_LINES as line, i (i)}
					<div class="code-line" class:on={codeLines.includes(i)}>{line}</div>
				{/each}
			</div>
			<p class="hint">
				行 = Q 块、列 = KV 块。外层 KV 列、内层 Q 行；整块在因果线右侧时先跳过，对角线块才需要 mask。
			</p>
		</div>

		<div class="card stage-card">
			<div class="card-head">
				<h2>{PHASE_LABEL[phase.kind]}</h2>
				<div class="head-right">
					<button
						class="replay"
						title="只重播当前阶段（本页），不切换阶段"
						onclick={replayPage}>▶ 重播本页</button
					>
					<span class="sub">{breadcrumb}</span>
				</div>
			</div>
			<div class="scope-note">
				{#if phase.kind === 'load-kv'}
					本页 = 当前阶段（载入 K/V）；顶部「重播本阶段」= 本外层第一个块（含 load-kv 前置页）
				{:else if phase.q !== null}
					本页 = 当前阶段（{PHASE_LABEL[phase.kind]}），<b>不切换阶段</b>；顶部「重播本阶段」= 本块 <b>load-q → update</b>
				{:else}
					本页 = 当前阶段（{PHASE_LABEL[phase.kind]}）；本阶段也相同
				{/if}
			</div>
			<div class="stepbar"><div class="stepbar-fill" style={`width:${phaseProgress * 100}%`}></div></div>
			<p class="narr">{phaseNarr}</p>
			{#if phaseFormula}
				<div class="formula-box"><Formula tex={phaseFormula} /></div>
			{/if}

			{#if phase.kind === 'intro'}
				<div class="intro-grid">
					<div>
						<h3>为什么必须分块</h3>
						<p>
							softmax 要整行才能算（全局 max 与 sum），但整行 S 是 O(N²) 的。online softmax
							把"整行"换成一串<b>块内局部量</b>：每来一块，先算块内 <b>m̃、P̃、ℓ̃</b>，再用
							<b>e<sup>m−m′</sup></b> 把旧累加器缩一下、把新块加上去——旧块不用重看。
						</p>
					</div>
					<div>
						<h3>FA1 的循环</h3>
						<p>
							<b>KV 块在外层、Q 块在内层</b>：K/V 每个外层只载入一次，Q 和 Õ 每个内层重读/写回。
							左下的代码面板会随当前阶段高亮；FA2 / FA3 的调度接口已预留（Q 外层 / Hopper 流水）。
						</p>
					</div>
				</div>
				<div class="tiling">
					<div class="tile-def">
						<b>Q</b><span>[{cfg.N} × {cfg.d}]</span>
						<i>→ {trace.qBlocks.length} 个 [{cfg.Br} × {cfg.d}] 行块</i>
					</div>
					<div class="tile-def">
						<b>K / V</b><span>[{cfg.N} × {cfg.d}]</span>
						<i>→ {trace.kvBlocks.length} 个 [{cfg.Bc} × {cfg.d}] 列块</i>
					</div>
					<div class="tile-def">
						<b>S / P</b><span>[{cfg.N} × {cfg.N}]</span>
						<i>→ {trace.qBlocks.length} × {trace.kvBlocks.length} 个 [{cfg.Br} × {cfg.Bc}] 块</i>
					</div>
					<div class="tile-def">
						<b>O</b><span>[{cfg.N} × {cfg.d}]</span>
						<i>→ 全部循环结束后统一归一化</i>
					</div>
				</div>
			{:else if phase.kind === 'load-kv'}
				{@const kb = trace.kvBlocks[phase.kv ?? 0]}
				<div class="anim">
					<KernelMatrix
						title={`K_${phase.kv}`}
						data={shaped(trace.K.slice(kb.from, kb.to))}
						shape={[cfg.Bc, cfg.d]}
						cellSize={24}
						note="HBM → SRAM"
					/>
					<KernelMatrix
						title={`V_${phase.kv}`}
						data={shaped(trace.V.slice(kb.from, kb.to))}
						shape={[cfg.Bc, cfg.d]}
						cellSize={24}
						note="与 K 同一段 token"
					/>
				</div>
				<p class="explain">
					K 与 V 是同一段 token 的两个投影，<b>一起载入</b>；本外层只读这一次。
				</p>
			{:else if phase.kind === 'skip'}
				{@const qb = trace.qBlocks[phase.q ?? 0]}
				{@const kb = trace.kvBlocks[phase.kv ?? 0]}
				<div class="skip-card">
					<div class="skip-badge">整块跳过</div>
					<p>
						Q 块 <b>{phase.q}</b>（行 {qb.from}–{qb.to - 1}）× KV 块 <b>{phase.kv}</b>
						（列 {kb.from}–{kb.to - 1}）整块落在因果线右侧。
					</p>
					<ul>
						<li>不载入 Q / K / V</li>
						<li>不算 S，也不做 online 更新</li>
						<li>省掉一次 QKᵀ + 一次 P̃V + 一次 rescale</li>
					</ul>
				</div>
				<div class="anim">
					<MatrixGrid
						data={shaped(trace.maskFull)}
						cellSize={8}
						showValues={false}
						highlightBox={[qb.from, kb.from, qb.to - 1, kb.to - 1]}
					/>
				</div>
				<p class="explain">
					这就是<b>块级“先 mask 后计算”</b>：进入内层之前就判断整块无效，连乘都不做。
					对角线块不能这样跳，因为它里面还有一半有效——那才需要下一步的元素级 mask。
				</p>
			{:else if phase.kind === 'load-q' && activeBlock}
				{@const b = activeBlock}
				<div class="block-info">
					KV 块 <b>{b.j}</b> × Q 块 <b>{b.i}</b> · Q 行 {b.q0}–{b.q1 - 1}
				</div>
				<div class="mathline">
					<KernelMatrix
						title={`Q_${b.i}`}
						data={shaped(trace.Q.slice(b.q0, b.q1))}
						shape={[b.q1 - b.q0, cfg.d]}
						cellSize={24}
						note="HBM → SRAM：每个内层迭代都重读"
					/>
					<KernelMatrix
						title={`Õ_${b.i}（旧）`}
						data={shaped(b.OOld)}
						shape={[b.q1 - b.q0, cfg.d]}
						cellSize={24}
						note="读入累加器；update 后写回"
					/>
				</div>
				<p class="explain">
					FA1 的代价：K/V 每个外层只读一次，但 Q 与 Õ 每个内层都要重读/写回。
					FA2 把 Q 提到外层，正是为了消掉这部分流量。
				</p>
			{:else if phase.kind === 'score' && activeBlock}
				{@const b = activeBlock}
				<div class="block-info">
					KV 块 <b>{b.j}</b> × Q 块 <b>{b.i}</b> · S 行 {b.q0}–{b.q1 - 1} · 列 {b.k0}–{b.k1 - 1}
				</div>
				<div class="anim">
					<MatmulView view={scoreView(b)} progress={phaseProgress} compact cellSize={26} />
				</div>
				<p class="explain">
					这一步只算 S；mask 是下一步。整块在因果线右侧的块在更早的 <b>skip</b> 阶段已经跳过，
					根本不会走到这里——这就是“块级先 mask、元素级后 mask”的分工。
				</p>
			{:else if phase.kind === 'mask' && activeBlock}
				{@const b = activeBlock}
				<div class="block-info">
					KV 块 <b>{b.j}</b> × Q 块 <b>{b.i}</b> · 对角线块：S 已算出，现在逐元素 mask
				</div>
				<div class="anim">
					<MaskView view={maskView(b)} progress={phaseProgress} compact cellSize={26} />
				</div>
				<p class="explain">
					S 已经算出来了，再把 <b>k &gt; q</b> 的位置置 ∅（−∞）。整块右侧的块在 skip 阶段就被排除了，
					所以这里只处理“与因果线相交”的对角线块。
				</p>
			{:else if phase.kind === 'max' && activeBlock}
				{@const b = activeBlock}
				{@const rows = b.q1 - b.q0}
				{@const cur = Math.min(rows - 1, Math.floor(phaseProgress * rows))}
				{@const cell = rowMaxCell(b, cur)}
				<div class="block-info">
					KV 块 <b>{b.j}</b> × Q 块 <b>{b.i}</b> · 逐行求最大值 m̃，再和旧 m 合并
				</div>
				<div class="mathline">
					<KernelMatrix
						title={`S_${b.i}${b.j}（mask 后）`}
						data={maskedS(b)}
						shape={[rows, b.k1 - b.k0]}
						cellSize={26}
						highlightCell={cell}
						highlightRows={[cur, cur]}
					/>
					<div class="max-stats">
						<ValueRow
							title="m̃ = rowmax（随左侧当前行写入）"
							data={b.mTilde}
							reveal={(cur + 1) / rows}
							revealGroup={1}
						/>
						<ValueRow title="m（旧）" data={b.mOld} />
						<ValueRow
							title="m′ = max(m, m̃)"
							data={b.mNew}
							reveal={(cur + 1) / rows}
							revealGroup={1}
						/>
					</div>
				</div>
				<p class="explain">
					对每一行取<b>块内最大值</b> m̃（∅ 不参与），再与旧的 m 取 max 得到 m′。
					下一步的缩放因子 <i>e</i><sup>m−m′</sup> 与 <i>e</i><sup>m̃−m′</sup> 都从这里来。
					{#if b.mOld.every((v) => v === -Infinity)}
						这是该 Q 块的第一块，旧的 m 是 ∅，所以 m′ = m̃。
					{/if}
				</p>
			{:else if phase.kind === 'exp' && activeBlock}
				{@const b = activeBlock}
				<div class="block-info">
					KV 块 <b>{b.j}</b> × Q 块 <b>{b.i}</b> · S（mask 后）→ S − m̃ → exp → P̃
				</div>
				<div class="anim">
					<TransformView view={expChainView(b)} progress={phaseProgress} compact />
				</div>
				<p class="explain">
					mask 后的 S 逐行减该行的 m̃ 得到 <b>S − m̃</b>；再逐格取指数得到
					<b>P̃ = exp(S − m̃)</b>。中间矩阵 <b>S − m̃</b> 只画一次，直接接到 exp 这一步。
				</p>
				<div class="stats-row">
					<ValueRow title="m̃（每行减去的基准）" data={b.mTilde} />
				</div>
			{:else if phase.kind === 'lsum' && activeBlock}
				{@const b = activeBlock}
				<div class="block-info">
					KV 块 <b>{b.j}</b> × Q 块 <b>{b.i}</b> · 把 P̃ 逐列加起来 → ℓ̃ = rowsum(P̃)
				</div>
				<div class="anim">
					<RowSumView b={b} progress={phaseProgress} />
				</div>
				<p class="explain">
					ℓ̃ 是<b>每行一个数</b>：P̃ 的第 c 列整体加到行和里，加完最后一列就是本块的行和。
					被 mask 的位置 P̃ = 0，加进去也不影响；所以 ℓ̃ 和 m̃ 一样是<b>本块局部量</b>，
					下一步 online 更新用 <i>e</i><sup>m̃−m′</sup> 把它并进全局 ℓ。
				</p>
				<div class="stats-row">
					<ValueRow title="ℓ（旧的全局行和，待更新）" data={b.lOld} />
					<ValueRow title="m̃（本块行最大，已算好）" data={b.mTilde} />
				</div>
			{:else if phase.kind === 'pv' && activeBlock}
				{@const b = activeBlock}
				<div class="block-info">
					KV 块 <b>{b.j}</b> × Q 块 <b>{b.i}</b> · P̃Vⱼ = P̃ · V_j
				</div>
				<div class="anim">
					<MatmulView view={pvView(b)} progress={phaseProgress} compact cellSize={24} />
				</div>
				<p class="explain">
					<b>P̃ = exp(S_ij − m̃)</b>（被 mask 的位置为 0），再与 <b>V_{b.j}</b> 相乘得到本块贡献
					<b>P̃Vⱼ</b>。下一步的 online 更新会把它乘 <i>e</i><sup>m̃−m′</sup> 后并进 Õ。
				</p>
				<div class="stats-row">
					<ValueRow title="m̃（P̃ 的行基准）" data={b.mTilde} />
					<ValueRow title="ℓ̃（上一页算好的行和）" data={b.lTilde} />
				</div>
			{:else if phase.kind === 'update' && activeBlock}
				{@const b = activeBlock}
				<div class="block-info">
					KV 块 <b>{b.j}</b> × Q 块 <b>{b.i}</b> · 把本块贡献并进 Õ 与 ℓ
				</div>
				<div class="anim">
					<RescaleView b={b} progress={phaseProgress} />
				</div>
				<p class="explain">
					这一页分三段：① 旧累加器逐行乘 <i>e</i><sup>m−m′</sup>；② 本块贡献
					<b>P̃Vⱼ = P̃ · V_j</b> 逐行乘 <i>e</i><sup>m̃−m′</sup>；③ 两项逐行相加得到 Õ′。
					上排的缩放因子是<b>每行一个数</b>，画成竖列与矩阵的行对齐；ℓ 走<b>同一组因子</b>，
					在下排也分三块、各跟各的段：① <b>ℓ（旧）⊙ e^(m−m′)</b> → ② <b>ℓ̃ ⊙ e^(m̃−m′)</b>
					→ ③ 相加得到 <b>ℓ′</b>（每行一个数，按行展开）。
					Õ 在本阶段从 HBM 读入、更新后写回。
				</p>
				<div class="stats-row">
					<ValueRow title="m̃（块内行最大）" data={b.mTilde} />
					<ValueRow title="m′（更新后）" data={b.mNew} />
				</div>
				<p class="explain">
					<b>m′ = max(m, m̃)</b>。旧结果乘 <i>e</i><sup>m−m′</sup>、新块乘 <i>e</i><sup>m̃−m′</sup>，两个因子都 ≤ 1，
					所以不会溢出；ℓ 与 Õ 用<b>同一个</b>因子缩放，最后再统一除以 ℓ。
				</p>
				{#if b.mOld.every((v) => v === -Infinity)}
					<p class="explain first-block">
						这是该 Q 块的<b>第一块</b>：Õ 还没有内容，e<sup>m−m′</sup> 取 0，
						等价于直接把本块贡献写进 Õ。
					</p>
				{/if}
			{:else if phase.kind === 'normalize'}
				<div class="anim">
					<TransformView view={normalizeView()} progress={phaseProgress} compact />
				</div>
				<p class="explain">
					FA1：<b>所有 KV 块扫完</b>之后，才做一次 <b>O = Õ / ℓ</b>。每个 Q 块的 Õ 和 ℓ 都在，
					这里是整段序列的统一归一化。
				</p>
				<div class="stats-row">
					<ValueRow title="ℓ（每行）" data={norm.ell} />
				</div>
			{:else}
				<div class="anim">
					<KernelMatrix title="O（FlashAttention）" data={shaped(trace.O)} shape={[cfg.N, cfg.d]} cellSize={12} />
					<KernelMatrix title="O（朴素 softmax）" data={shaped(trace.naiveO)} shape={[cfg.N, cfg.d]} cellSize={12} />
				</div>
				<p class="explain">
					两者只差浮点累加顺序：最大绝对误差 <b>{trace.maxAbsErr.toExponential(2)}</b>。
					FlashAttention 是<b>精确</b>注意力，不是近似。
				</p>
				<div class="finals">
					{#each trace.finals as f (f.i)}
						<div class="final-chip">
							<span>Q 块 {f.i}</span>
							<span>ℓ=[{f.l.map((v) => v.toFixed(2)).join(', ')}]</span>
						</div>
					{/each}
				</div>
			{/if}
		</div>
	</section>

	<section class="bottom">
		<div class="card">
			<div class="card-head"><h2>HBM 访问量账本</h2><span class="sub">按“元素个数”计</span></div>
			<div class="bars">
				<div class="bar-row">
					<span class="bar-label">标准 attention</span>
					<div class="bar-track"><div class="bar naive" style={`width:${(io.naive / ioMax) * 100}%`}></div></div>
					<span class="bar-num">{io.naive.toLocaleString()}</span>
				</div>
				<div class="bar-row">
					<span class="bar-label">FlashAttention（FA1）</span>
					<div class="bar-track"><div class="bar flash" style={`width:${(io.flash / ioMax) * 100}%`}></div></div>
					<span class="bar-num">{io.flash.toLocaleString()}</span>
				</div>
			</div>
			<div class="ratio">
				{#if io.ratio >= 1.01}
					当前演示（N={cfg.N}）：少 <b>{io.ratio.toFixed(2)}×</b> 的 HBM 往返
				{:else}
					当前演示（N={cfg.N}）：<b>反而多读 { (1 / io.ratio).toFixed(2) }×</b>——短序列下
					Q / Õ 的内层重读占主导
				{/if}
				<span class="ratio-proj">外推 N=8192：约 <b>{io.projected.ratio.toFixed(2)}×</b></span>
			</div>
			<p class="tiny">
				FA1 的 K/V 每个外层只读一次，但 Q 与 Õ 每个内层都要读写；16 token 的演示抵消不了这部分。
				真实长序列约 1.3×，FA2 换循环顺序后约 2×（接口已预留）。
			</p>
			<table class="io-table">
				<thead><tr><th>项</th><th>标准</th><th>FA1</th></tr></thead>
				<tbody>
					{#each io.parts as p (p.label)}
						<tr><td>{p.label}</td><td>{p.naive.toLocaleString()}</td><td>{p.flash.toLocaleString()}</td></tr>
					{/each}
				</tbody>
			</table>
			<p class="tiny">
				真实实现里还会省掉反向的 P 存储（重计算）；这里的账本只算前向的 Q / K / V / O。
			</p>
		</div>

		<div class="card">
			<div class="card-head">
				<h2>当前 Q 块的累加器</h2>
				<span class="sub">{shownAcc?.mode === 'max' ? '求最大值后' : '未归一化'}</span>
			</div>
			{#if shownAcc}
				<ValueRow
					title={shownAcc.mode === 'max'
						? 'm（旧，进入本块前）'
						: shownAcc.mode === 'new'
							? 'm′（已更新）'
							: 'm（进入本块前）'}
					data={shownAcc.m}
				/>
				{#if shownAcc.mNew}
					<ValueRow title="m′ = max(m, m̃)" data={shownAcc.mNew} />
				{/if}
				<ValueRow
					title={shownAcc.mode === 'new' ? 'ℓ′（已更新）' : 'ℓ（尚未更新）'}
					data={shownAcc.l}
				/>
				<div class="acc-o">
					<KernelMatrix
						title={shownAcc.mode === 'new' ? 'Õ′' : 'Õ（尚未更新）'}
						data={shaped(shownAcc.O)}
						shape={[shownAcc.O.length, cfg.d]}
					/>
				</div>
				<p class="tiny">
					Q 块 {shownAcc.i} × KV 块 {shownAcc.j}：
					{shownAcc.mode === 'max'
						? 'm′ 已求出，ℓ / Õ 还没 rescale。'
						: shownAcc.mode === 'new'
							? '本块已经并进累加器。'
							: '还没做 online 更新。'}
				</p>
			{:else}
				<p class="tiny">还没有处理任何块。</p>
			{/if}
		</div>

		<div class="card">
			<div class="card-head"><h2>数值校验</h2><span class="sub">与朴素实现对照</span></div>
			<div class="check-big">{trace.maxAbsErr.toExponential(2)}</div>
			<p class="tiny">全部 {cfg.N} × {cfg.d} 个输出元素的最大绝对误差。</p>
			<ul class="facts">
				<li>处理 {trace.blocks.length} 块，因果跳过 {trace.skipped.length} 块</li>
				<li>{Tkv} 个 KV 外层 × {Tq} 个 Q 内层；共 {program.phases.length} 个阶段</li>
				<li>K/V 每外层读一次；Q / Õ 每内层读一次（FA1）</li>
				<li>m 单调不减、ℓ &gt; 0、P 的非负性都由构造保证</li>
			</ul>
		</div>
	</section>

	<footer>
		<PlayerBar
			{playing}
			progress={overallProgress}
			stepIndex={0}
			stepCount={1}
			stepLabel={breadcrumb}
			{speed}
			onToggle={() => player?.toggle()}
			onPrev={() => player?.prevPhase()}
			onNext={() => player?.nextPhase()}
			onRestart={() => player?.restart()}
			onSeek={(r) => player?.seekRatio(r)}
			onSpeed={(v) => {
				speed = v;
				player?.setSpeed(v);
			}}
		/>
	</footer>
	{:else if tab === 'linear'}
	<KernelLinearTab />
	{:else}
	<KernelSparseTab />
	{/if}
</main>

<style>
	.ktabs {
		display: inline-flex;
		align-self: flex-start;
		padding: 2px;
		border: 1px solid #e2e8f0;
		border-radius: 999px;
		background: #f8fafc;
	}
	.ktabs button {
		padding: 0.24rem 0.8rem;
		border: 0;
		border-radius: 999px;
		background: transparent;
		font-size: 0.72rem;
		color: #64748b;
		cursor: pointer;
		white-space: nowrap;
	}
	.ktabs button.on {
		background: #fff;
		color: #3730a3;
		font-weight: 600;
		box-shadow: 0 1px 2px rgb(15 23 42 / 0.08);
	}
	main {
		max-width: 1240px;
		margin: 0 auto;
		padding: 1.5rem 1.25rem 6rem;
		display: flex;
		flex-direction: column;
		gap: 1rem;
	}
	header {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: 1rem;
	}
	h1 {
		margin: 0;
		font-size: 1.6rem;
		font-weight: 800;
		letter-spacing: -0.02em;
		color: #1e293b;
	}
	h1 span {
		color: #4f46e5;
		margin-left: 0.25rem;
	}
	.brand p {
		margin: 0.2rem 0 0;
		font-size: 0.8rem;
		color: #64748b;
	}
	.hdr-right {
		display: flex;
		align-items: center;
		gap: 0.6rem;
	}
	.badge {
		font-size: 0.68rem;
		padding: 0.25rem 0.6rem;
		border-radius: 999px;
		background: #eef2ff;
		color: #4338ca;
		border: 1px solid #c7d2fe;
		white-space: nowrap;
	}
	.lead {
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		padding: 0.8rem 1rem;
	}
	.lead p {
		margin: 0;
		font-size: 0.82rem;
		line-height: 1.7;
		color: #475569;
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		gap: 0.9rem;
		align-items: flex-end;
		padding: 0.7rem 0.9rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
	}
	.controls label,
	.controls .field {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}
	.ctl {
		font-size: 0.66rem;
		color: #64748b;
	}
	.ro {
		font-size: 0.8rem;
		color: #1e293b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	select {
		font-size: 0.78rem;
		padding: 0.26rem 0.5rem;
		border-radius: 0.375rem;
		border: 1px solid #e2e8f0;
		background: #f8fafc;
		color: #1e293b;
		min-width: 4.5rem;
	}
	.toggle {
		font-size: 0.74rem;
		padding: 0.28rem 0.55rem;
		border-radius: 0.375rem;
		border: 1px solid #e2e8f0;
		background: #f8fafc;
		color: #64748b;
		cursor: pointer;
	}
	.toggle.on {
		background: #eef2ff;
		border-color: #a5b4fc;
		color: #3730a3;
		font-weight: 600;
	}
	.spacer {
		flex: 1;
	}
	.ghost {
		font-size: 0.74rem;
		padding: 0.3rem 0.65rem;
		border-radius: 0.375rem;
		border: 1px solid #e2e8f0;
		background: #ffffff;
		color: #475569;
		cursor: pointer;
	}
	.ghost:hover {
		background: #f8fafc;
	}
	.loopbar {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.75rem;
		padding: 0.55rem 0.8rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
	}
	.loop-crumb {
		font-size: 0.74rem;
		font-weight: 600;
		color: #3730a3;
		flex: 1 1 16rem;
	}
	.loop-bars {
		display: flex;
		gap: 0.7rem;
		flex: 2 1 24rem;
	}
	.lb {
		display: flex;
		align-items: center;
		gap: 0.35rem;
		flex: 1;
	}
	.lb-label {
		font-size: 0.6rem;
		color: #94a3b8;
		white-space: nowrap;
	}
	.lb-track {
		flex: 1;
		height: 0.28rem;
		border-radius: 999px;
		background: #f1f5f9;
		overflow: hidden;
		min-width: 2.5rem;
	}
	.lb-fill {
		height: 100%;
		border-radius: 999px;
		background: #6366f1;
		transition: width 0.1s linear;
	}
	.lb-fill.inner {
		background: #0ea5e9;
	}
	.lb-fill.phase {
		background: #f59e0b;
	}
	.lb-num {
		font-size: 0.6rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: nowrap;
		min-width: 2rem;
		text-align: right;
	}
	.loop-btns {
		display: flex;
		gap: 0.3rem;
		flex-wrap: wrap;
	}
	.loop-btns .ghost {
		padding: 0.22rem 0.45rem;
		font-size: 0.66rem;
	}
	.code {
		border-top: 1px dashed #e2e8f0;
		padding-top: 0.5rem;
		display: flex;
		flex-direction: column;
		gap: 1px;
	}
	.code-head {
		font-size: 0.6rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		margin-bottom: 0.15rem;
	}
	.code-line {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.58rem;
		color: #94a3b8;
		padding: 0.08rem 0.3rem;
		border-left: 2px solid transparent;
		white-space: pre-wrap;
	}
	.code-line.on {
		color: #3730a3;
		background: #eef2ff;
		border-left-color: #6366f1;
		font-weight: 700;
	}
	.skip-card {
		border: 1px dashed #fca5a5;
		background: #fef2f2;
		border-radius: 0.45rem;
		padding: 0.5rem 0.6rem;
		font-size: 0.72rem;
		color: #7f1d1d;
	}
	.skip-badge {
		display: inline-block;
		background: #dc2626;
		color: #ffffff;
		border-radius: 0.25rem;
		padding: 0.05rem 0.35rem;
		font-size: 0.62rem;
		font-weight: 700;
		margin-bottom: 0.2rem;
	}
	.skip-card ul {
		margin: 0.3rem 0 0;
		padding-left: 1rem;
	}
	.skip-card li {
		margin: 0.1rem 0;
	}
	.top {
		display: grid;
		/* 左侧调度区收窄（约 340px），把宽度让给右侧的矩阵动画 */
		grid-template-columns: 340px minmax(0, 1fr);
		gap: 1rem;
		align-items: start;
	}
	@media (max-width: 900px) {
		.top {
			grid-template-columns: 1fr;
		}
	}
	.card {
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.85rem 0.95rem;
		display: flex;
		flex-direction: column;
		gap: 0.55rem;
		min-width: 0;
	}
	.card-head {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.5rem;
	}
	h2 {
		margin: 0;
		font-size: 0.86rem;
		font-weight: 700;
		color: #1e293b;
	}
	.sub {
		font-size: 0.66rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.head-right {
		display: flex;
		align-items: center;
		justify-content: flex-end;
		flex-wrap: wrap;
		gap: 0.5rem;
	}
	.replay {
		padding: 0.2rem 0.5rem;
		border-radius: 0.3rem;
		border: 1px solid #c7d2fe;
		background: #eef2ff;
		color: #4338ca;
		font-size: 0.66rem;
		cursor: pointer;
		white-space: nowrap;
	}
	.replay:hover {
		background: #e0e7ff;
	}
	.scope-note {
		font-size: 0.62rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.scope-note b {
		color: #4338ca;
	}
	.stepbar {
		height: 3px;
		border-radius: 999px;
		background: #f1f5f9;
		overflow: hidden;
	}
	.stepbar-fill {
		height: 100%;
		background: #6366f1;
		transition: width 0.1s linear;
	}
	.narr {
		margin: 0;
		font-size: 0.8rem;
		line-height: 1.6;
		color: #334155;
	}
	.formula-box {
		background: #f8fafc;
		border: 1px solid #e2e8f0;
		border-radius: 0.4rem;
		padding: 0.4rem 0.6rem;
		overflow-x: auto;
	}
	.intro-grid {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 0.8rem;
	}
	.intro-grid h3 {
		margin: 0 0 0.2rem;
		font-size: 0.76rem;
		color: #4338ca;
	}
	.intro-grid p {
		margin: 0;
		font-size: 0.74rem;
		line-height: 1.65;
		color: #64748b;
	}
	.tiling {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.35rem;
	}
	.tile-def {
		display: flex;
		align-items: baseline;
		gap: 0.35rem;
		flex-wrap: wrap;
		padding: 0.3rem 0.45rem;
		background: #f8fafc;
		border: 1px solid #e2e8f0;
		border-radius: 0.35rem;
		font-size: 0.66rem;
		color: #64748b;
	}
	.tile-def b {
		color: #4338ca;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.tile-def span {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		color: #94a3b8;
	}
	.tile-def i {
		font-style: normal;
		color: #475569;
	}
	.block-info {
		font-size: 0.72rem;
		color: #b45309;
		background: #fffbeb;
		border: 1px solid #fde68a;
		border-radius: 0.35rem;
		padding: 0.25rem 0.5rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.mathline {
		display: flex;
		align-items: center;
		gap: 0.6rem;
		flex-wrap: wrap;
	}
	.stats-row {
		display: flex;
		gap: 1rem;
		flex-wrap: wrap;
	}
	.max-stats {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
		min-width: 16rem;
	}
	.anim {
		max-width: 100%;
		overflow-x: auto;
		padding-bottom: 0.2rem;
		display: flex;
		justify-content: center;
		align-items: flex-start;
		gap: 0.6rem;
	}
	.explain {
		margin: 0;
		font-size: 0.72rem;
		line-height: 1.6;
		color: #64748b;
	}
	.explain b {
		color: #334155;
	}
	.first-block {
		color: #b45309;
	}
	.hint {
		margin: 0;
		font-size: 0.7rem;
		line-height: 1.6;
		color: #94a3b8;
	}
	.minimap {
		border-top: 1px dashed #e2e8f0;
		padding-top: 0.55rem;
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
	}
	.mini-head {
		display: flex;
		justify-content: space-between;
		gap: 0.5rem;
		font-size: 0.64rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.bottom {
		display: grid;
		grid-template-columns: 1.2fr 0.9fr 0.9fr;
		gap: 1rem;
		align-items: start;
	}
	@media (max-width: 900px) {
		.bottom {
			grid-template-columns: 1fr;
		}
	}
	.bars {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
	}
	.bar-row {
		display: grid;
		grid-template-columns: 6.4rem 1fr 5.2rem;
		align-items: center;
		gap: 0.4rem;
	}
	.bar-label {
		font-size: 0.68rem;
		color: #64748b;
	}
	.bar-track {
		height: 0.65rem;
		border-radius: 999px;
		background: #f1f5f9;
		overflow: hidden;
	}
	.bar {
		height: 100%;
		border-radius: 999px;
	}
	.bar.naive {
		background: #cbd5e1;
	}
	.bar.flash {
		background: #6366f1;
	}
	.bar-num {
		font-size: 0.68rem;
		color: #475569;
		text-align: right;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.ratio {
		font-size: 0.72rem;
		color: #475569;
		line-height: 1.5;
	}
	.ratio b {
		color: #4338ca;
	}
	.ratio-proj {
		margin-left: 0.4rem;
		color: #94a3b8;
	}
	.io-table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.66rem;
	}
	.io-table th,
	.io-table td {
		text-align: right;
		padding: 0.18rem 0.25rem;
		border-bottom: 1px solid #f1f5f9;
		color: #64748b;
	}
	.io-table th:first-child,
	.io-table td:first-child {
		text-align: left;
	}
	.tiny {
		margin: 0;
		font-size: 0.66rem;
		line-height: 1.5;
		color: #94a3b8;
	}
	.acc-o {
		display: flex;
		justify-content: flex-start;
	}
	.check-big {
		font-size: 1.35rem;
		font-weight: 800;
		color: #059669;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.facts {
		margin: 0;
		padding-left: 1rem;
		font-size: 0.68rem;
		line-height: 1.7;
		color: #64748b;
	}
	.finals {
		display: flex;
		flex-wrap: wrap;
		gap: 0.35rem;
	}
	.final-chip {
		display: flex;
		gap: 0.4rem;
		font-size: 0.62rem;
		color: #64748b;
		background: #f8fafc;
		border: 1px solid #e2e8f0;
		border-radius: 0.3rem;
		padding: 0.15rem 0.35rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	footer {
		position: sticky;
		bottom: 1rem;
	}
</style>
