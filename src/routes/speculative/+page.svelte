<script lang="ts">
	import { tick, untrack } from 'svelte';
	import {
		buildMtpProgram,
		createMtpPlayer,
		cursorAt,
		type MtpCursor,
		type MtpPhase,
		type MtpPlayer
	} from '$lib/mtp/program';
	import { buildInferProgram } from '$lib/mtp/inferProgram';
	import { T, D, lossRange, MISS, LOSS, LAMBDA, totalLoss, POS, sub } from '$lib/mtp/demo';
	import { TOTAL_FORWARDS, TOTAL_TOKENS, SLOTS as ISLOTS } from '$lib/mtp/inferDemo';
	import { buildTrainDrills, buildInferDrills, WORDS as MTP_WORDS } from '$lib/mtp/flow';
	import { createPlayer, type Player } from '$lib/core/timeline';
	import type { Step } from '$lib/core/types';
	import Formula from '$lib/components/common/Formula.svelte';
	import Emph from '$lib/components/common/Emph.svelte';
	import StepPanel from '$lib/components/common/StepPanel.svelte';
	import TopNav from '$lib/components/common/TopNav.svelte';
	import PlayerBar from '$lib/components/common/Player.svelte';
	import MtpDiagram from '$lib/components/speculative/MtpDiagram.svelte';
	import InferDraft from '$lib/components/speculative/InferDraft.svelte';
	import InferTarget from '$lib/components/speculative/InferTarget.svelte';
	import InferVerify from '$lib/components/speculative/InferVerify.svelte';

	/**
	 * 投机解码 · DeepSeek MTP（arXiv 2412.19437 §2.2 / Figure 3）。
	 *
	 * 一张图有两个用途，所以页内给了两个视图：
	 *  · 训练：Figure 3 的原貌——错位真值输入、三个 CE、损失加权。
	 *  · 推理：把 MTP 当草稿头用——前向一次出草稿，下一轮顺手验，对了就白赚一个 token。
	 * 两张图共用一条播放条，切视图就换一条时间轴。
	 */

	type View = 'train' | 'infer';

	const trainProgram = buildMtpProgram();
	const inferProgram = buildInferProgram();

	let view = $state<View>('train');

	/**
	 * 两个视图都从第 0 阶段的第一帧开始 —— 「第 1 / N 步」，按播放从头走一遍。
	 *
	 * 之前为了避免首屏空白，落点被挪到了「某一阶段结束前一毫秒」（训练是阶段 0 末尾、
	 * 推理是阶段 1 末尾），代价是切到推理时直接显示「第 2 / 5 步」，第 1 步被跳过、
	 * 也没法从 ⏮ 走完整条（它从落点往回退之前的位置）。现在图会给没讲到的部分留淡色底，
	 * 首屏不再空白，落点就回到 0，两个视图的行为也一致了。
	 */
		/** 论文：DeepSeek-V3 Technical Report, arXiv:2412.19437（Figure 3 与 §5.4.3 都出自这里） */
	const PAPER = 'https://arxiv.org/abs/2412.19437';

	const ENTRY_TRAIN = 0;
	const ENTRY_INFER = 0;

	// svelte-ignore state_referenced_locally
	let cursor = $state<MtpCursor>(cursorAt(trainProgram.phases, ENTRY_TRAIN));
	let playing = $state(false);
	let speed = $state(1);
	let player: MtpPlayer | null = null;

	$effect(() => {
		const v = view;
		const prog = v === 'train' ? trainProgram : inferProgram;
		const entry = v === 'train' ? ENTRY_TRAIN : ENTRY_INFER;
		const pl = createMtpPlayer(
			prog,
			(c) => {
				cursor = c;
			},
			(ok) => {
				playing = ok;
			}
		);
		player = pl;
		pl.setSpeed(untrack(() => speed));
		pl.seekRatio(entry / prog.totalMs);
		return () => {
			pl.destroy();
			player = null;
		};
	});

	const activeProgram = $derived(view === 'train' ? trainProgram : inferProgram);
	const phases = $derived(activeProgram.phases);
	const phase = $derived(cursor.phase);
	const progress = $derived(cursor.progress);

	/**
	 * 推理视图是三张**互相独立**的图：起草 / target / verify。
	 * 这里只算「此刻在讲哪一张」，用来给那张加个边框，其余两张淡一点。
	 */
	const inferFig = $derived(
		phase.id === 'target' ? 'target' : phase.id === 'verify' ? 'verify' : 'draft'
	);
	const overall = $derived((phase.startMs + progress * phase.durationMs) / activeProgram.totalMs);

	const stepLabel = $derived(`第 ${cursor.phaseIndex + 1} / ${phases.length} 步 · ${phase.title}`);

	function seekTo(p: MtpPhase) {
		player?.seekRatio(p.startMs / activeProgram.totalMs);
	}

	function setView(v: View) {
		if (v === view) return;
		player?.pause();
		playing = false;
		part = null;
		view = v;
	}

	// ── 下钻：点图上的模块 → 这一段展开自己的矩阵动画 ──────────────
	const trainDrills = buildTrainDrills();
	const inferDrills = buildInferDrills();
	const drills = $derived(view === 'train' ? trainDrills : inferDrills);

	/** 图上的哪一块 → 哪个下钻，以及播放条停在哪一阶段（图跟着走到对应位置） */
	const LINKS: Record<View, Record<string, string>> = {
		train: { trunk: 'main', mtp1: 'mtp1', mtp2: 'mtp2', loss: 'loss' },
		infer: { draft: 'fwd1', target: 'target', verify: 'verify', commit: 'commit' }
	};

	const EMPTY: Step[] = [];
	let part = $state<string | null>(null);
	const drill = $derived(part ? (drills[part] ?? null) : null);
	const steps = $derived(drill ? drill.steps : EMPTY);
	let sIdx = $state(0);
	const step = $derived(steps[Math.min(sIdx, steps.length - 1)] ?? null);

	let sProg = $state(0);
	let sInStep = $state(0);
	let sPlaying = $state(false);
	let sSpeed = $state(1);
	let sPlayer: Player | null = null;

	/** 换一段下钻就换一条时间轴，并直接播起来（点开就是为了看它动） */
	function attachSteps(list: Step[]) {
		sPlayer?.destroy();
		sPlayer = null;
		sIdx = 0;
		sProg = 0;
		sInStep = 0;
		sPlaying = false;
		if (!list.length) return;
		const pl = createPlayer(
			list,
			(p) => {
				sIdx = p.stepIndex;
				sProg = p.time / p.duration;
				sInStep = p.stepProgress;
			},
			(ok) => {
				sPlaying = ok;
			}
		);
		sPlayer = pl;
		pl.setSpeed(untrack(() => sSpeed));
		pl.play();
	}

	$effect(() => {
		attachSteps(steps);
	});

	function open(key: string) {
		if (!drills[key]) return;
		const pid = LINKS[view][key];
		const ph = phases.find((x) => x.id === pid);
		player?.pause();
		playing = false;
		// 让总图自己走到这一段：图停在对应阶段，正好和下面那段动画说的是同一件事
		if (ph) player?.seekRatio((ph.startMs + 1) / activeProgram.totalMs);
		part = key;
		// 瞬时定位，不用 smooth：长距离平滑滚动要 0.5–1s，点一下像卡住了。
		// 留出上方约 28% 的视口，让高亮的那一列还看得见。
		void tick().then(() => {
			const el = document.getElementById('drill');
			if (!el) return;
			const top = window.scrollY + el.getBoundingClientRect().top - Math.max(96, window.innerHeight * 0.28);
			window.scrollTo({ top, behavior: 'auto' });
		});
	}

	function closeDrill() {
		part = null;
	}

	/** 训练视图的账：覆盖槽位 / 权重 / 参数量级 */
	const ledger = $derived(
		[0, 1, 2].map((k) => {
			const [a, b] = lossRange(k);
			return {
				k,
				name: k === 0 ? 'L_main' : `L_MTP${k === 1 ? '¹' : '²'}`,
				span: `${a}–${b}`,
				cells: b - a + 1,
				weight: k === 0 ? '1' : 'λ/D',
				own: k === 0 ? 'TRM₀（主干）' : `TRM${sub(k)} + M${sub(k)}`,
				share: k === 0 ? '—' : 'Emb / OutHead',
				ce: (k === 0 ? LOSS.main : k === 1 ? LOSS.mtp1 : LOSS.mtp2).toFixed(2),
				miss: k === 2
			};
		})
	);

	/** 推理视图的形状条：一个 MTP 块的两个输入、一个输出 */
	const inferShapes = [
		{ tex: 'h^{k-1}', label: '输入 1：上一层给的 h' },
		{ tex: '\\mathrm{Emb}(t_{i+k})', label: '输入 2：上一层刚采出来的词' },
		{ tex: '[\\,\\cdot\\,;\\,\\cdot\\,]', label: '两个拼成 2d' },
		{ tex: 'M_k', label: '2d → d' },
		{ tex: '\\mathrm{TRM}_k', label: 'd → d' },
		{ tex: 'P^k', label: '输出 → 采样草稿' }
	];

	const speedRows = $derived([
		{ k: '主模型前向', v: `${TOTAL_FORWARDS} 次` },
		{ k: '落地 token', v: `${TOTAL_TOKENS} 个` },
		{ k: 'tokens / 前向', v: (TOTAL_TOKENS / TOTAL_FORWARDS).toFixed(2) },
		{ k: '本次演示接受率', v: '3 / 4 = 75%' },
		{ k: '论文实测（V3 §5.4.3）', v: '85%–90% → 1.8×' }
	]);

	const trainShapes = [
		{ tex: 'h^{k-1}_i', label: '输入 1：上一层给的 h' },
		{ tex: '\\mathrm{Emb}(t_{i+k})', label: '输入 2：上一层要预测的那个词的真值' },
		{ tex: '[\\,\\cdot\\,;\\,\\cdot\\,]', label: '拼成 2d' },
		{ tex: 'M_k', label: '2d → d' },
		{ tex: '\\mathrm{TRM}_k', label: 'd → d' },
		{ tex: 'P^k', label: '输出 → 预测槽位' }
	];
</script>

<svelte:head>
	<title>投机解码 · DeepSeek MTP — LLM Visualizer</title>
	<meta
		name="description"
		content="把 DeepSeek-V3 的多 token 预测（MTP）Figure 3 做成动画：因果链、错位输入、损失加权与投机解码加速。"
	/>
</svelte:head>

<main>
	<header>
		<div class="brand">
			<h1>LLM<span>Visualizer</span></h1>
			<p>投机解码 · 把 MTP 的那张图，按因果链走一遍</p>
		</div>
		<div class="hdr-right">
			<TopNav active="speculative" />
			<div class="badge">示意版 · 随机权重</div>
		</div>
	</header>

	<section class="lead">
		<p>
			<a class="paper-inline" href={PAPER} target="_blank" rel="noreferrer">论文 Figure 3</a> 画的是 DeepSeek-V3 的<b>多 token 预测</b>（Multi-Token Prediction, MTP）：主模型之外再串
			{D} 个模块（V3 线上实际只加 1 个，这里画 2 个把链条讲清楚）。每个模块只多三步——把<b>上一层要预测的那个词</b>的嵌入
			拼进上一层传过来的 h、乘一个 2d→d 的投影、过<b>一层 Transformer</b>，仍由<b>共享的 OutHead</b> 出分布。
			它是<b>一条竖着的因果链</b>：第 k 个模块吃第 k−1 个模块的 h，训练时靠 teacher forcing 把真值喂进去，链才不断。
		</p>
		<p class="dim">
			下面这张图是<b>训练</b>：三列 = 三个深度，每列自下而上 <b>token → Emb → 块 → OutHead → 预测</b>，
			后两列各标清楚<b>两个输入、一个输出</b>。固定看位置 i = {POS} 这一格，三个深度分别预测槽位
			{POS + 1} / {POS + 2} / {POS + 3}，三份 CE 加权成总损失。首屏是淡色的整张图，按播放会一列一列变实。
		</p>
		<p class="dim">
			切到<b>「推理」</b>是<b>三张各自独立的图</b>：<b>① 起草</b>（同一副三列骨架，只是输入填自己采出来的
			token 而不是真值，底下多一条 token 带）、<b>② target</b>（主模型自己往下走，<b>N 个 token 就要 N 次前向</b>）、
			<b>③ verify</b>（<b>N 个 batch</b>，第 k 个比第 k−1 个多一个 token，逐个和草稿比）。
		</p>
	</section>

	<section class="controls">
		<div class="views" role="tablist" aria-label="训练 / 推理">
			<button
				class="view"
				class:on={view === 'train'}
				role="tab"
				aria-selected={view === 'train'}
				onclick={() => setView('train')}
			>
				<b>训练</b><span>三列 = 三个深度 · 真值输入 + 三份 CE</span>
			</button>
			<button
				class="view"
				class:on={view === 'infer'}
				role="tab"
				aria-selected={view === 'infer'}
				onclick={() => setView('infer')}
			>
				<b>推理</b><span>当草稿头用 · 验证接受，白赚 token</span>
			</button>
		</div>

		<div class="steps">
			{#each phases as p, i (p.id)}
				<button class="step" class:on={i === cursor.phaseIndex} onclick={() => seekTo(p)}>
					<span class="no">{i}</span>{p.title.replace(/^\d+ · /, '')}
				</button>
			{/each}
		</div>
	</section>

	<section class="stage">
		{#if view === 'train'}
			<MtpDiagram {phase} {progress} onpick={open} lit={part} />
			<div class="shapes">
				{#each trainShapes as sh (sh.label)}
					<span class="shape"><Formula tex={sh.tex} /><b>{sh.label}</b></span>
				{/each}
				<span class="shape-note">k = 0 就是主模型那一列；Emb 与 OutHead 三列共享，M_k 与 TRM_k 每列独有</span>
			</div>
		{:else}
			<div class="figs">
				<section class="fig" class:on={inferFig === 'draft'} class:lit={part === 'draft' || part === 'commit'}>
					<header class="fig-hd">
						<span class="fig-no">①</span>
						<div>
							<h3>起草：一次前向，顺手给出「下一个词」和两个草稿</h3>
							<p>
								MTP 头挂在主干最后一层上：吃上一层的 h 和「要预测那个词」的嵌入，同一个 OutHead
								出词——三个头共用主干，只多几层小模块。
							</p>
						</div>
					</header>
					<InferDraft {phase} {progress} onpick={open} lit={part} />
				</section>

				<section class="fig" class:on={inferFig === 'target'} class:lit={part === 'target'}>
					<header class="fig-hd">
						<span class="fig-no">②</span>
						<div>
							<h3>target：主模型自己往下走，<b class="em">N 个 token 就是 N 次前向</b></h3>
							<p>
								每次前向只多出 1 个词，想再要一个就得把整条序列再喂一遍——这就是自回归，时间随 token
								数线性增长。（这也是为什么它不需要「验」：每一步的答案就是它自己算出来的。）
							</p>
						</div>
					</header>
					<InferTarget {phase} {progress} onpick={open} lit={part} />
				</section>

				<section class="fig" class:on={inferFig === 'verify'} class:lit={part === 'verify'}>
					<header class="fig-hd">
						<span class="fig-no">③</span>
						<div>
							<h3>verify：<b class="em">N 个 batch</b>，第 k 个比第 k−1 个多一个 token</h3>
							<p>
								把「已落地 + 草稿」整条喂一次，每个位置各出一个词；batch k 只比新增的那一格——
								前面几格的结论上一行已经给过了，所以不必重算。
							</p>
						</div>
					</header>
					<InferVerify {phase} {progress} onpick={open} lit={part} />
				</section>
			</div>
			<div class="shapes">
				{#each inferShapes as sh (sh.label)}
					<span class="shape"><Formula tex={sh.tex} /><b>{sh.label}</b></span>
				{/each}
				<span class="shape-note">蓝线是把刚采出来的 token 嵌回下一列（free-running，喂的不是真值）；每列两个输入、一个输出，Emb 与 OutHead 横向共享</span>
			</div>
		{/if}
		<p class="pick-hint">
			▶ 三张图各管一段、各自可点：<b>①</b> 的任一列与 token 带、<b>②</b> 的整条链路、<b>③</b> 的任一
			batch，点开都会在下面展开它自己的矩阵动画。
		</p>
	</section>

	{#if drill}
		<section class="pane" id="drill">
			<header class="pane-hd">
				<div class="pane-ttl">
					<h2>{drill.title}</h2>
					<p>{drill.desc}</p>
				</div>
				<button class="close" onclick={closeDrill} aria-label="收起这段动画">✕</button>
			</header>

			<div class="stepsbar">
				{#each steps as st, i (st.id)}
					<button class="chip" class:on={i === sIdx} onclick={() => sPlayer?.seekStep(i)}>
						<span class="n">{i + 1}</span>
						<span class="t">{drill.shorts[st.id] ?? st.label}</span>
					</button>
				{/each}
			</div>

			<div class="pane-stage">
				{#if step}
					<StepPanel
						{step}
						progress={sInStep}
						onTakeOver={() => sPlayer?.pause()}
						onHandBack={(r) => sPlayer?.seekStepRatio(sIdx, r)}
					/>
				{/if}
			</div>

			<div class="pane-bar">
				<PlayerBar
					playing={sPlaying}
					progress={sProg}
					stepIndex={sIdx}
					stepCount={steps.length}
					stepLabel={`第 ${sIdx + 1} / ${steps.length} 步`}
					speed={sSpeed}
					hint="这一段自己播 · 点步骤条的芯片可以跳"
					onToggle={() => sPlayer?.toggle()}
					onPrev={() => sPlayer?.prev()}
					onNext={() => sPlayer?.next()}
					onRestart={() => sPlayer?.restart()}
					onSeek={(r) => sPlayer?.seekRatio(r)}
					onSpeed={(v) => {
						sSpeed = v;
						sPlayer?.setSpeed(v);
					}}
				/>
			</div>
		</section>
	{/if}

	<section class="grid" class:away={!!drill}>
		<article class="card">
			<header class="card-hd">
				<h2>{phase.title}</h2>
				<span class="hint">{phase.hint}</span>
			</header>

			<div class="formulas">
				{#each phase.formula as f (f)}
					<div class="formula-row"><Formula tex={f} /></div>
				{/each}
			</div>

			<ul class="detail">
				{#each phase.detail as d (d)}
					<li><Emph text={d} /></li>
				{/each}
			</ul>

			{#if phase.id === 'mtp2'}
				<p class="warn">
					第三列标红的「{MISS.word}」是一次故意画出的<b>猜错</b>：深度 {MISS.k} 要预测槽位 {MISS.slot}（真值是「。」），
					它得先吞下前面两格的判断，错一次就一路歪下去 —— 这就是越深 CE 越大、接受率越低的原因。
				</p>
			{/if}
			{#if phase.id === 'infer'}
				<p class="note">
					注意草稿是<b>同一个模型自己</b>给的，不是外挂一个小模型——分布天然接近，接受率才做得这么高。
				</p>
			{/if}
		</article>

		{#if view === 'train'}
		<article class="card">
			<header class="card-hd">
				<h2>损失账本</h2>
				<span class="hint">深度 k 只在自己那一段槽位上算 CE</span>
			</header>

			<table class="ledger">
				<thead>
					<tr>
						<th>深度</th>
						<th>损失</th>
						<th>覆盖槽位</th>
						<th>样本数</th>
						<th>权重</th>
						<th>本页示意 CE</th>
					</tr>
				</thead>
				<tbody>
					{#each ledger as r (r.k)}
						<tr>
							<td>k = {r.k}</td>
							<td class="mono">{r.name}</td>
							<td class="mono">{r.span}</td>
							<td class="num">{r.cells}</td>
							<td class="mono dim">{r.weight}</td>
							<td class="num" class:missce={r.miss}>{r.ce}{r.miss ? ' ✗' : ''}</td>
						</tr>
					{/each}
				</tbody>
			</table>

			<div class="formula-row big">
				<Formula
					tex={`\\mathcal{L}=\\mathcal{L}_{\\mathrm{main}}+\\frac{\\lambda}{D}\\sum_{k=1}^{D}\\mathcal{L}^k_{\\mathrm{MTP}}`}
				/>
			</div>
			<p class="sumline">
				代入本页这几个数：{LOSS.main.toFixed(2)} + ({LAMBDA}/{D})×({LOSS.mtp1.toFixed(2)} + {LOSS.mtp2.toFixed(2)})
				≈ <b>{totalLoss().toFixed(2)}</b>
			</p>

			<ul class="detail tight">
				<li>
					<b>参数账</b>：每个深度独有的是 <b>M_k</b>（d×2d）与 <b>TRM_k</b>（一整层 transformer）；
					<b>Emb</b> 与 <b>OutHead</b> 跟主模型共享——深度越多，涨的只是「一层 + 一个投影」，不是「一整个模型」。
				</li>
				<li>
					这里的数字（槽位 {T + 1}、深度 {D}）都是<b>示意</b>：论文 Figure 3 画 D=2 只是为了把链画出来，
					V3 线上实际只加 <b>1 层</b>，推理时整块丢弃，成本与基线完全相同。
				</li>
			</ul>
		</article>
		{:else}
		<article class="card">
			<header class="card-hd">
				<h2>加速账</h2>
				<span class="hint">每轮落地 = 1 + 接受率 × 草稿数 γ</span>
			</header>

			<table class="ledger">
				<thead>
					<tr>
						<th>指标</th>
						<th>本次演示</th>
					</tr>
				</thead>
				<tbody>
					{#each speedRows as r (r.k)}
						<tr>
							<td>{r.k}</td>
							<td class="mono">{r.v}</td>
						</tr>
					{/each}
				</tbody>
			</table>

			<div class="formula-row big">
				<Formula tex={`\\text{tokens/forward}=1+\\alpha\\gamma`} />
			</div>

			<ul class="detail tight">
				<li>
					<b>为什么能白赚</b>：草稿与验证共用同一次前向的时间预算——草稿来自上一轮的 MTP 头，
					验证只是把这一轮本来就要算的 P⁰ 拿来比对一下。
				</li>
				<li>
					<b>为什么接受率高</b>：草稿不是小模型猜的，是同一个模型的第二格预测。分布本来就接近，
					所以 85%–90% 的接受率才有可能。
				</li>
				<li>
					演示里 2 轮放了 1 次拒绝（第 1 轮的第 2 个草稿），{TOTAL_FORWARDS} 次前向落地 {TOTAL_TOKENS} 个 token，
					合到 <b>{(TOTAL_TOKENS / TOTAL_FORWARDS).toFixed(1)}×</b>；论文线上实测接受率 85%–90% → TPS <b>1.8×</b>
					（γ、batch、真实接受率都不一样，别把 2.5× 当论文数字）。
				</li>
				<li>
					<b>不用也行</b>：推理时把 MTP 模块整块丢掉，主模型独立照跑，
					成本和没有 MTP 的基线完全相同——这也是它能在线上开的原因。
				</li>
			</ul>
		</article>
		{/if}
	</section>

	{#if !drill}
	<footer>
		<PlayerBar
			{playing}
			progress={overall}
			stepIndex={cursor.phaseIndex}
			stepCount={phases.length}
			{stepLabel}
			{speed}
			hint={view === 'train' ? '按阶段跳转，或用 ▶ 连播整条因果链' : '按阶段跳转，或用 ▶ 连播一次投机解码'}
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
	{/if}
</main>

<style>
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
	.lead :global(a.paper-inline) {
		color: #4338ca;
		text-decoration: none;
		border-bottom: 1px solid #c7d2fe;
	}
	.lead :global(a.paper-inline:hover) {
		border-bottom-color: #4338ca;
	}
	.lead p {
		margin: 0;
		font-size: 0.82rem;
		line-height: 1.75;
		color: #475569;
	}
	.lead p + p {
		margin-top: 0.45rem;
	}
	.lead b {
		color: #1e293b;
	}
	.dim {
		color: #94a3b8;
	}
	.controls {
		padding: 0.55rem 0.7rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
	}
	.views {
		display: flex;
		gap: 0.4rem;
	}
	.view {
		flex: 1 1 0;
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
		align-items: flex-start;
		padding: 0.4rem 0.65rem;
		border: 1px solid #e2e8f0;
		border-radius: 0.45rem;
		background: #f8fafc;
		cursor: pointer;
		font-family: inherit;
		text-align: left;
		transition: border-color 140ms ease, background 140ms ease;
	}
	.view b {
		font-size: 0.78rem;
		color: #475569;
	}
	.view span {
		font-size: 0.66rem;
		color: #94a3b8;
	}
	.view:hover {
		border-color: #c7d2fe;
	}
	.view.on {
		background: #eef2ff;
		border-color: #6366f1;
		box-shadow: inset 0 0 0 1px #c7d2fe;
	}
	.view.on b {
		color: #3730a3;
	}
	.view.on span {
		color: #6366f1;
	}
	.steps {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
	}
	.step {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
		padding: 0.22rem 0.5rem;
		border: 1px solid #e2e8f0;
		border-radius: 999px;
		background: #f8fafc;
		font-size: 0.7rem;
		color: #64748b;
		cursor: pointer;
		font-family: inherit;
	}
	.step:hover {
		border-color: #c7d2fe;
		color: #4338ca;
	}
	.step.on {
		background: #eef2ff;
		border-color: #a5b4fc;
		color: #4338ca;
		font-weight: 600;
	}
	.step .no {
		font-size: 0.6rem;
		opacity: 0.6;
	}
	.stage {
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		padding: 0.5rem 0.6rem 0.6rem;
	}
	.shapes {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.4rem 0.9rem;
		padding: 0.5rem 0.4rem 0;
		border-top: 1px dashed #e2e8f0;
		margin-top: 0.2rem;
	}
	/* 推理视图：三张独立的图，各带自己的小标题与小边框 */
	.figs {
		display: flex;
		flex-direction: column;
		gap: 0.7rem;
	}
	.fig {
		border: 1px solid #eef2f7;
		border-radius: 0.7rem;
		padding: 0.5rem 0.6rem 0.4rem;
		background: #ffffff;
		transition: border-color 0.18s ease, box-shadow 0.18s ease;
	}
	.fig.on {
		border-color: #c7d2fe;
		box-shadow: 0 1px 10px rgba(79, 70, 229, 0.06);
	}
	.fig.lit {
		border-color: #4f46e5;
	}
	.fig-hd {
		display: flex;
		gap: 0.5rem;
		align-items: flex-start;
		padding: 0 0.15rem 0.25rem;
	}
	.fig-no {
		flex: none;
		width: 1.35rem;
		height: 1.35rem;
		border-radius: 50%;
		background: #eef2ff;
		color: #4338ca;
		font-size: 0.72rem;
		font-weight: 700;
		display: grid;
		place-items: center;
		margin-top: 0.1rem;
	}
	.fig-hd > div {
		flex: 1 1 auto;
		min-width: 0;
		text-align: left;
	}
	.fig-hd h3 {
		margin: 0;
		font-size: 0.82rem;
		font-weight: 700;
		color: #1e293b;
		line-height: 1.45;
	}
	.fig-hd .em {
		color: #4338ca;
	}
	.fig-hd p {
		margin: 0.15rem 0 0;
		font-size: 0.7rem;
		line-height: 1.6;
		color: #64748b;
	}
	.shape {
		display: inline-flex;
		align-items: baseline;
		gap: 0.28rem;
		font-size: 0.72rem;
	}
	.shape b {
		font-size: 0.62rem;
		font-weight: 600;
		padding: 0.05rem 0.3rem;
		border-radius: 0.25rem;
		background: #f1f5f9;
		color: #475569;
	}
	.shape-note {
		margin-left: auto;
		font-size: 0.66rem;
		color: #94a3b8;
	}
	.grid {
		display: grid;
		grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
		gap: 1rem;
	}
	@media (max-width: 900px) {
		.grid {
			grid-template-columns: minmax(0, 1fr);
		}
	}
	.card {
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		padding: 0.8rem 1rem 0.9rem;
		min-width: 0;
	}
	.card-hd {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 0.5rem;
		padding-bottom: 0.5rem;
		border-bottom: 1px solid #f1f5f9;
		margin-bottom: 0.6rem;
	}
	.card-hd h2 {
		margin: 0;
		font-size: 0.92rem;
		font-weight: 700;
		color: #1e293b;
	}
	.hint {
		font-size: 0.7rem;
		color: #94a3b8;
	}
	.formulas {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
	}
	.formula-row {
		font-size: 0.82rem;
		overflow-x: auto;
		padding: 0.1rem 0;
	}
	.formula-row.big {
		font-size: 0.92rem;
		margin-top: 0.6rem;
		padding: 0.5rem 0.6rem;
		background: #f8fafc;
		border: 1px solid #e2e8f0;
		border-radius: 0.4rem;
	}
	.detail {
		margin: 0.6rem 0 0;
		padding-left: 1.05rem;
		display: flex;
		flex-direction: column;
		gap: 0.34rem;
	}
	.detail li {
		font-size: 0.78rem;
		line-height: 1.68;
		color: #475569;
	}
	.detail.tight li {
		font-size: 0.74rem;
	}
	.detail b {
		color: #1e293b;
	}
	.warn {
		margin: 0.6rem 0 0;
		padding: 0.5rem 0.65rem;
		border-radius: 0.4rem;
		background: #fef2f2;
		border: 1px solid #fecaca;
		font-size: 0.74rem;
		line-height: 1.65;
		color: #b91c1c;
	}
	.note {
		margin: 0.6rem 0 0;
		padding: 0.5rem 0.65rem;
		border-radius: 0.4rem;
		background: #fffbeb;
		border: 1px solid #fde68a;
		font-size: 0.74rem;
		line-height: 1.65;
		color: #92400e;
	}
	.ledger {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.74rem;
	}
	.ledger th {
		text-align: left;
		font-weight: 600;
		color: #94a3b8;
		font-size: 0.66rem;
		padding: 0.2rem 0.35rem 0.35rem 0;
		border-bottom: 1px solid #e2e8f0;
	}
	.ledger td {
		padding: 0.34rem 0.35rem 0.34rem 0;
		color: #334155;
		border-bottom: 1px solid #f8fafc;
	}
	.mono {
		font-variant-numeric: tabular-nums;
	}
	.num {
		font-variant-numeric: tabular-nums;
		color: #64748b;
	}
	.num.missce {
		color: #b91c1c;
		font-weight: 600;
	}
	.sumline {
		margin: 0.45rem 0 0;
		font-size: 0.74rem;
		color: #64748b;
	}
	.sumline b {
		color: #047857;
		font-variant-numeric: tabular-nums;
	}
	footer {
		position: sticky;
		bottom: 0;
		z-index: 20;
		margin: 0 -1.25rem -6rem;
		padding: 0.5rem 1.25rem 0.75rem;
		background: linear-gradient(to top, #f1f5f9 55%, rgb(241 245 249 / 0));
	}

	.pick-hint {
		margin: 0.45rem 0.4rem 0;
		padding-top: 0.45rem;
		border-top: 1px dashed #e2e8f0;
		font-size: 0.7rem;
		line-height: 1.6;
		color: #64748b;
	}
	.pick-hint b {
		color: #4338ca;
	}
	.grid.away {
		display: none;
	}
	.pane {
		display: flex;
		flex-direction: column;
		gap: 0.55rem;
		background: #ffffff;
		border: 1px solid #c7d2fe;
		border-radius: 0.6rem;
		padding: 0.7rem 0.8rem 0.8rem;
		scroll-margin-top: 0.75rem;
	}
	.pane-hd {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: 0.8rem;
	}
	.pane-ttl h2 {
		margin: 0;
		font-size: 0.95rem;
		font-weight: 700;
		color: #1e293b;
	}
	.pane-ttl p {
		margin: 0.15rem 0 0;
		font-size: 0.74rem;
		line-height: 1.65;
		color: #64748b;
	}
	.close {
		flex: none;
		width: 1.6rem;
		height: 1.6rem;
		display: grid;
		place-items: center;
		border: 1px solid #e2e8f0;
		border-radius: 0.4rem;
		background: #f8fafc;
		color: #64748b;
		font-size: 0.75rem;
		cursor: pointer;
	}
	.close:hover {
		background: #f1f5f9;
		color: #334155;
	}
	.stepsbar {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
	}
	.chip {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
		max-width: 15rem;
		padding: 0.2rem 0.5rem 0.2rem 0.25rem;
		border: 1px solid #e2e8f0;
		border-radius: 999px;
		background: #ffffff;
		color: #64748b;
		font-size: 0.68rem;
		cursor: pointer;
	}
	.chip:hover {
		border-color: #c7d2fe;
		color: #4338ca;
	}
	.chip.on {
		background: #eef2ff;
		border-color: #a5b4fc;
		color: #3730a3;
		font-weight: 600;
	}
	.chip .n {
		flex: none;
		width: 1.05rem;
		height: 1.05rem;
		display: grid;
		place-items: center;
		border-radius: 999px;
		background: #f1f5f9;
		font-size: 0.6rem;
		font-variant-numeric: tabular-nums;
	}
	.chip.on .n {
		background: #4f46e5;
		color: #ffffff;
	}
	.chip .t {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.pane-stage {
		padding: 0.7rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.5rem;
	}
	.pane-bar {
		flex: none;
	}
</style>
