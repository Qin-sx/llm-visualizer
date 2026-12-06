<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import type { Rung } from '$lib/mtp/lineage';
	import BaseCols from './BaseCols.svelte';

	/**
	 * DSpark 的专用图。
	 *
	 * 骨架和 DFlash 一样（① 主模型 + ② 起草模块 + 右侧位置），但这一站有三处自己的东西：
	 *   ① 起草器不是「一次前向硬出整块」，而是独立的 3 层小模型，块内所有位置互相看得见；
	 *   ② 出分布之后还有一道 Markov 低秩修正：用前一个槽位定下来的词，把这一格的分布再挪一点；
	 *   ③ 每格自带 confidence；真实的取舍是「按存活概率排序、取够预算的前几个」，
	 *      这里用一条 0.50 的演示线代替那个预算，于是 5 个位置只验前 4 个。
	 *
	 * 动画按「落词 → Markov 修正 → 自评 → 送验」四拍走，与其它站一样是逐步长出来的。
	 */
	let { rung, phase, progress = 0 }: { rung: Rung; phase: MtpPhase; progress?: number } = $props();

	const ORDER = ['in', 'draft', 'verify', 'gain'];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));
	const b = $derived(Math.max(0, Math.min(1, progress)));

	const ramp = (t: number, span = 0.12) => Math.max(0, Math.min(1, (b - t) / span));
	/** 只在起草段按进度长，其余段直接给终值 */
	const at = (t: number, span = 0.1) => (idx < 1 ? 0 : idx > 1 ? 1 : ramp(t, span));
	const rev = (stage: number, dep: number, span = 0.14) =>
		idx > stage ? 1 : idx < stage ? 0.45 : 0.55 + 0.45 * ramp(dep, span);

	const WORDS = ['更快', '生成', '完成', '然后', '就'];
	const CONF = [1, 0.97, 0.93, 0.71, 0.35];
	/**
	 * 演示用的截断阈值。0.5 是这里挑的数（5 个位置的置信度 1.00/0.97/0.93/0.71/0.35，
	 * 取 0.5 正好切在第 4 与第 5 格之间）；真实实现先对置信度做校准，再按负载决定验几个位置，
	 * 不是拿一个固定阈值逐位比。
	 */
	const TAU = 0.5;

	const TX0 = 632;
	const TW = 100;
	const TG = 10;
	const TY = 78;
	const TH = 52;
	const sx = (i: number) => TX0 + i * (TW + TG);

	/** 起草的四拍：落词 → Markov 修正 → 自评 → 送验 */
	const fillAt = (i: number) => 0.1 + i * 0.07;
	const mkAt = (i: number) => 0.44 + i * 0.045;
	const confAt = (i: number) => 0.6 + i * 0.04;
	const sendAt = 0.9;

	/** 低秩修正的演示数据：一个 8 维的嵌入，压到 3 维，再升回 8 维 */
	const LR_E = ['0.6', '−0.4', '0.9', '0.1', '−0.7', '0.3', '0.5', '−0.2'];
	const LR_R = ['1.2', '−0.8', '0.5'];
	const LR_D = ['0.3', '−0.2', '0.4', '0.1', '−0.3', '0.2', '0.2', '−0.1'];
	/** 低秩带的六个盒子依次点亮 */
	const lrAt = (k: number) => at(0.4 + k * 0.05, 0.07);

	// 抢名额演示：两个请求各 4 格草稿，存活概率 = 逐格置信度连乘
	const Q_A = [0.95, 0.9, 0.8, 0.3];
	const Q_B = [0.6, 0.55, 0.5, 0.4];
	const survival = (c: number[]) => c.reduce<number[]>((acc, v, i) => {
		acc.push((i === 0 ? 1 : acc[i - 1]) * v);
		return acc;
	}, []);
	const S_A = survival(Q_A);
	const S_B = survival(Q_B);
	/** 全部候选按存活概率降序（演示里预算 6 个名额） */
	const QUEUE = [
		{ tag: 'A1', v: S_A[0] },
		{ tag: 'A2', v: S_A[1] },
		{ tag: 'A3', v: S_A[2] },
		{ tag: 'B1', v: S_B[0] },
		{ tag: 'B2', v: S_B[1] },
		{ tag: 'A4', v: S_A[3] },
		{ tag: 'B3', v: S_B[2] },
		{ tag: 'B4', v: S_B[3] }
	];
	const QB_BUDGET = 6;
	const Q_ROWS = [
		{ name: '请求 A', conf: Q_A, surv: S_A },
		{ name: '请求 B', conf: Q_B, surv: S_B }
	];

	const qrOpacity = (k: number) => (idx < 2 ? 0 : idx > 2 ? 1 : ramp(0.08 + k * 0.12, 0.1));

	/** 起草器里三层逐层亮 */
	const layOn = (i: number) => at(0.04 + i * 0.055, 0.08);
	const kvOn = () => at(0.36, 0.12);

	const COLS = [
		{
			title: '② DSpark drafter（深度 1）',
			sub: '独立 3 层小模型，块内并行',
			inWord: '更快 + ▨×4',
			hFrom: 'h 回灌（kv_from_hidden）',
			outWord: '5 个位置',
			outLabel: '一次前向 · 块内互看'
		}
	];
</script>

{#snippet mod(cx: number, y0: number, y1: number, w: number, col: number)}
	<g>
		<rect x={cx - w / 2} y={y0} width={w} height={y1 - y0} rx="9" class="own" />
		<text x={cx} y={y0 + 15} class="own-t">独立起草器 · 3 层（另一套权重）</text>
		{#each ['L1 · 块内互看', 'L2 · 块内互看', 'L3 · 出 5 个位置的分布'] as row, i (row)}
			<rect x={cx - w / 2 + 10} y={y0 + 22 + i * 13} width={w - 20} height="10" rx="3" class="mb" />
			<rect
				x={cx - w / 2 + 10}
				y={y0 + 22 + i * 13}
				width={(w - 20) * layOn(i)}
				height="10"
				rx="3"
				class="mb-f"
			/>
			<text x={cx} y={y0 + 30 + i * 13} class="mk-s" style="opacity:{0.4 + 0.6 * layOn(i)}">{row}</text>
		{/each}
		<rect
			x={cx - w / 2 + 10}
			y={y0 + 63}
			width={w - 20}
			height="24"
			rx="5"
			class="mkov"
			style="opacity:{0.3 + 0.7 * kvOn()}"
		/>
		<text x={cx} y={y0 + 74} class="mko" style="opacity:{0.35 + 0.65 * kvOn()}">
			＋ Markov 头：用前一个词修正 ℓ
		</text>
		<text x={cx} y={y0 + 84} class="mko-s" style="opacity:{0.35 + 0.65 * kvOn()}">
			ℓᵢ = ℓᵢᵇ + W₂W₁e(t̃ᵢ₋₁)
		</text>
	</g>
{/snippet}

<svg
	viewBox="0 0 1200 836"
	class="ds"
	role="img"
	aria-label="DSpark：主模型 + 独立三层起草器 + Markov 修正 + confidence 截断"
>
	<defs>
		<marker id="dsAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
		<marker id="dsArA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4" markerHeight="4" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#d97706" />
		</marker>
	</defs>

	<BaseCols
		mainTitle="① 主模型（深度 0）"
		mainSub="前缀一次过主干，把 h 留给起草器"
		mainIn="大模型"
		mainWord="更快"
		mainTrunk={['主干网络', '一次前向', '每个位置一份 h']}
		cols={COLS}
		moduleBody={mod}
	/>

	<!-- ===== 右侧上：5 个位置，逐格落词 + 逐格自评 ===== -->
	<g>
		<path d="M536,97 H624" class="wire" marker-end="url(#dsAr)" />
		<text x={TX0} y="16" class="cap" style="opacity:{at(0.02, 0.06)}">
			一次前向同时出 5 个位置：第 1 个是 bonus（主干给的），后 4 个是草稿
		</text>
		<text x={TX0} y="34" class="cap am" style="opacity:{at(0.4, 0.1)}">
			琥珀弧线 = 前一格定下的词喂进来，把这一格的分布挪一点（Markov 头）
		</text>

		<text x={TX0} y="48" class="cap conf" style="opacity:{at(0.58, 0.1)}">
			每格下面那条 = confidence 头给的置信度：对「这一格采出来的词」有多确定（不是词表上某个词的分数）
		</text>

{#each WORDS as wd, i (wd)}
			{@const f = at(fillAt(i), 0.12)}
			{@const c = at(confAt(i), 0.1)}
			<g>
				<rect x={sx(i)} y={TY} width={TW} height={TH} rx="9" class="slot mask" style="opacity:{1 - f}" />
				<text x={sx(i) + TW / 2} y={TY + 34} class="mk" style="opacity:{1 - f}">▨</text>

				<g style="opacity:{f};transform:translateY({(1 - f) * 5}px)">
					<rect
						x={sx(i)}
						y={TY}
						width={TW}
						height={TH}
						rx="9"
						class="slot"
						class:bonus={i === 0}
						class:over={i === 4}
					/>
					<text x={sx(i) + TW / 2} y={TY + 22} class="sw" class:over={i === 4}>{wd}</text>
				</g>

				<g style="opacity:{c}">
					<rect x={sx(i) + 12} y={TY + 30} width={TW - 24} height="6" rx="3" class="cbar" />
					<rect
						x={sx(i) + 12}
						y={TY + 30}
						width={(TW - 24) * CONF[i] * c}
						height="6"
						rx="3"
						class="cbar-f"
						class:low={CONF[i] < TAU}
					/>
					<text x={sx(i) + TW / 2} y={TY + 48} class="cnum" class:low={CONF[i] < TAU}>
						{CONF[i].toFixed(2)}
					</text>
				</g>

				{#if i > 0}
					{@const mk = at(mkAt(i), 0.18)}
					<path
						d={`M${sx(i - 1) + TW / 2},${TY - 4} C${sx(i - 1) + TW / 2},${TY - 26} ${sx(i) + TW / 2},${TY - 26} ${sx(i) + TW / 2},${TY - 6}`}
						class="mkedge"
						pathLength="100"
						stroke-dasharray="100"
						stroke-dashoffset={100 - mk * 100}
						marker-end={mk > 0.92 ? 'url(#dsArA)' : undefined}
					/>
					<rect
						x={sx(i)}
						y={TY}
						width={TW}
						height={TH}
						rx="9"
						class="mkflash"
						style="opacity:{(() => {
							const d = b - mkAt(i);
							if (d < 0 || d > 0.09) return 0;
							return Math.min(1, d / 0.02) * (1 - Math.max(0, (d - 0.03) / 0.06));
						})()}"
					/>
				{/if}
			</g>
		{/each}

		<path d={`M${sx(4) - TG / 2},${TY - 2} V${TY + TH + 2}`} class="cutline" />
		<text x={sx(4) + TW} y={TY + TH + 20} class="cut-t end" style="opacity:{at(0.72, 0.1)}">
			0.35 · 排最后 → 不送验（演示）
		</text>

		{#each WORDS as wd, i (wd)}
			<path
				d={`M${sx(i) + TW / 2},${TY + TH + 10} V194`}
				class="wire send"
				class:faint={i === 4}
				style="opacity:{at(sendAt + i * 0.015, 0.08)}"
			/>
		{/each}
	</g>

	<!-- ===== 右侧中：一次验完 ===== -->
	<g>
		<rect x="632" y="196" width="538" height="52" rx="10" class="verify" style="opacity:{rev(2, 0.1)}" />
		<text x="901" y="217" class="vt" style="opacity:{rev(2, 0.16)}">target 一次前向，把整块一起验</text>
		<text x="901" y="234" class="vs" style="opacity:{rev(2, 0.22)}">
			每个位置都能看到「主干在这个位置会写什么」· 只验 confidence 够的那几个
		</text>
		{#each WORDS as wd, i (wd)}
			<text
				x={sx(i) + TW / 2}
				y="268"
				class="ok"
				class:bad={i > 3}
				style="opacity:{idx < 2 ? 0 : idx > 2 ? 1 : ramp(0.16 + i * 0.1, 0.1)}">✓</text
			>
		{/each}
		<g style="opacity:{idx < 2 ? 0 : idx > 2 ? 1 : ramp(0.6, 0.14)}">
			<rect x="700" y="278" width="402" height="22" rx="11" class="res-pill" />
			<text x="901" y="293" class="res">接受 3 个草稿 + 1 个 bonus = 一次前向落地 4 个词</text>
		</g>
	</g>

	<!-- ===== 右侧下：和别人的差别 ===== -->
	<g style="opacity:{rev(3, 0.06)}">
		<rect x="632" y="312" width="538" height="92" rx="10" class="cmp old" />
		<text x="654" y="335" class="ch">MTP / EAGLE 系的链式起草</text>
		<text x="654" y="356" class="cb">第 k 个草稿要等第 k−1 个写好，一次前向只推进一步</text>
		<text x="654" y="376" class="cb bad">γ 从 4 加到 8，起草时间跟着翻倍</text>
	</g>
	<g style="opacity:{rev(3, 0.16)}">
		<rect x="632" y="410" width="538" height="120" rx="10" class="cmp new" />
		<text x="654" y="433" class="ch">DSpark</text>
		<text x="654" y="455" class="cb">块内并行铺 5 个位置，再用 Markov 头按邻居修一遍</text>
		<text x="654" y="476" class="cb">confidence 自评把没把握的位置直接砍掉，不浪费验证</text>
		<text x="654" y="503" class="cb ok">接受率 63.15% · 平均一次接受 3.16 个</text>
	</g>

	<!-- ===== 底部：Markov 低秩修正到底怎么算 ===== -->
	<g style="opacity:{idx < 1 ? 0.2 : 1}">
		<text x="30" y="556" class="lr-h">
			Markov 低秩修正（以第 3 格「完成」为例）：把上一格定下的「生成」当成一次查表，给这一格的每个候选词加一点偏置
		</text>
		<text x="1170" y="556" class="lr-form" text-anchor="end">
			ℓᵢ = ℓᵢᵇ + W₂ · W₁[t̃ᵢ₋₁]
		</text>

		<!-- ① 上一格定下的词 -->
		<g style="opacity:{lrAt(0)}">
			<rect x="30" y="566" width="180" height="66" rx="9" class="lr-b" />
			<text x="120" y="581" class="lr-t">① 上一格定下的词</text>
			<rect x="88" y="590" width="64" height="22" rx="6" class="lr-chip" />
			<text x="120" y="605" class="lr-cv">生成</text>
			<text x="120" y="625" class="lr-s">t̃ᵢ₋₁ · 只有 1 个词，1 个号</text>
		</g>

		<path d="M212,599 H228" class="lr-ar" pathLength="100" stroke-dasharray="100" stroke-dashoffset="{100 - lrAt(1) * 100}" />
		<path d="M228,594.6 L234.4,599 L228,603.4 z" class="lr-arh" style="opacity:{Math.max(0, (lrAt(1) - 0.82) / 0.18)}" />

		<!-- ② 查 rank-r 表，取第 t̃ 行 -->
		<g style="opacity:{lrAt(1)}">
			<rect x="236" y="566" width="196" height="66" rx="9" class="lr-b hot" />
			<text x="334" y="581" class="lr-t">② 取 W₁ 的第 t̃ 行（rank-r 表）</text>
			{#each LR_R as v, i (i)}
				<rect x={296 + i * 26} y="588" width="24" height="22" rx="3" class="lr-c hot" />
				<text x={308 + i * 26} y="603" class="lr-v hot">{v}</text>
			{/each}
			<text x="334" y="625" class="lr-s hot">r = 3（真实 256）· 每个位置同一条瓶颈</text>
		</g>

		<path d="M434,599 H450" class="lr-ar" pathLength="100" stroke-dasharray="100" stroke-dashoffset="{100 - lrAt(2) * 100}" />
		<path d="M450,594.6 L456.4,599 L450,603.4 z" class="lr-arh" style="opacity:{Math.max(0, (lrAt(2) - 0.82) / 0.18)}" />

		<!-- ③ W2 摊回词表 -->
		<g style="opacity:{lrAt(2)}">
			<rect x="458" y="566" width="250" height="66" rx="9" class="lr-b" />
			<text x="583" y="581" class="lr-t">③ W₂ 摊回词表 = 每个候选词一个偏置 Δℓ</text>
			{#each LR_D as v, i (i)}
				<rect x={478 + i * 27} y="588" width="25" height="22" rx="3" class="lr-c hot" />
				<text x={490.5 + i * 27} y="603" class="lr-v hot">{v}</text>
			{/each}
			<text x="583" y="625" class="lr-s">词表 8 个示意（真实约 13 万）· 每格采 1 个</text>
		</g>

		<path d="M710,599 H726" class="lr-ar" pathLength="100" stroke-dasharray="100" stroke-dashoffset="{100 - lrAt(3) * 100}" />
		<path d="M726,594.6 L732.4,599 L726,603.4 z" class="lr-arh" style="opacity:{Math.max(0, (lrAt(3) - 0.82) / 0.18)}" />

		<!-- ④ 加到这一格的分数上 -->
		<g style="opacity:{lrAt(3)}">
			<rect x="734" y="566" width="230" height="66" rx="9" class="lr-b" />
			<text x="849" y="581" class="lr-t">④ ℓᵢ = ℓᵢᵇ + Δℓ（「完成」这一格）</text>
			<rect x="752" y="588" width={128 * 0.71} height="9" rx="4" class="lr-bar" />
			<text x="890" y="596" class="lr-lab">ℓᵢᵇ 0.71</text>
			<rect x="752" y="602" width={128 * 0.78} height="9" rx="4" class="lr-bar hot" />
			<text x="890" y="610" class="lr-lab hot">ℓᵢ 0.78</text>
			<text x="849" y="625" class="lr-s">偏置只挪分数，不改排序</text>
		</g>

		<path d="M966,599 H982" class="lr-ar" pathLength="100" stroke-dasharray="100" stroke-dashoffset="{100 - lrAt(4) * 100}" />
		<path d="M982,594.6 L988.4,599 L982,603.4 z" class="lr-arh" style="opacity:{Math.max(0, (lrAt(4) - 0.82) / 0.18)}" />

		<!-- ⑤ 重新采样 -->
		<g style="opacity:{lrAt(4)}">
			<rect x="990" y="566" width="180" height="66" rx="9" class="lr-b" />
			<text x="1080" y="581" class="lr-t">⑤ 按 ℓᵢ 采样这一格</text>
			<rect x="1048" y="590" width="64" height="22" rx="6" class="lr-chip" />
			<text x="1080" y="605" class="lr-cv">完成</text>
			<text x="1080" y="625" class="lr-s">仍是「完成」，只是更笃定</text>
		</g>

		<text x="30" y="652" class="lr-foot">
			「低秩」省掉的是一张 |V|×|V| 的转移表：只存 W₁（|V|×r）与 W₂（r×|V|），参数是 2·|V|·r。十万词、r=256 时约 6700 万个数，而完整转移表是 170 亿 —— 差两个数量级。
		</text>
		<text x="30" y="670" class="lr-foot">
			真正的信息量来自「上一格定下来的那个词」—— 块内并行的代价是五格互不知道，这道修正把邻居的选择补回来，块才像一句话而不是五个词。
		</text>
	</g>


	<!-- ===== 最底：谁送验（全场抢名额） ===== -->
	<g style="opacity:{idx < 2 ? 0.25 : 1}">
		<line x1="30" y1="690" x2="1170" y2="690" class="q-sep" />
		<text x="30" y="708" class="q-h">谁送验：两个请求一起排队，抢这一轮的验证名额</text>
		<text x="1170" y="708" class="q-hl" text-anchor="end">预算 6 个名额 · 每请求至少 1 格（演示）</text>

		{#each Q_ROWS as row, r (row.name)}
			<g style="opacity:{qrOpacity(r * 2)}">
				<text x="30" y={r === 0 ? 744 : 792} class="q-req">{row.name}</text>
				{#each row.surv as sv, i (i)}
					<g style="opacity:{qrOpacity(r * 2 + i * 0.4)}">
						<rect x={96 + i * 124} y={r === 0 ? 720 : 768} width="112" height="42" rx="8" class="q-b" />
						<text x={152 + i * 124} y={r === 0 ? 736 : 784} class="q-t">第 {i + 1} 格 · c {row.conf[i].toFixed(2)}</text>
						<text x={152 + i * 124} y={r === 0 ? 753 : 801} class="q-s">S {sv.toFixed(3)}</text>
					</g>
				{/each}
			</g>
		{/each}

		<text x="628" y="722" class="q-sub" style="opacity:{qrOpacity(2)}">全部候选一起排队（降序）</text>
		{#each QUEUE as q, i (q.tag)}
			<g style="opacity:{qrOpacity(1 + i * 0.2)}">
				<rect x={628 + i * 62} y="732" width="56" height="34" rx="7" class="q-chip" class:off={i >= QB_BUDGET} />
				<text x={656 + i * 62} y="746" class="q-c1" class:off={i >= QB_BUDGET}>{q.tag}</text>
				<text x={656 + i * 62} y="759" class="q-c2" class:off={i >= QB_BUDGET}>{q.v.toFixed(2)}</text>
			</g>
		{/each}

		<path
			d={`M${628 + QB_BUDGET * 62 - 3},726 V772`}
			class="q-cl"
			style="opacity:{qrOpacity(4)}" />
		<text x={628 + QB_BUDGET * 62 - 3} y="788" class="q-clt" text-anchor="middle" style="opacity:{qrOpacity(4)}">预算到此</text>

		<text x="628" y="812" class="q-res" style="opacity:{qrOpacity(5)}">
			A 抢到 4 格 → 送 5 格（至少 1 + 4）· B 抢到 2 格 → 送 3 格（1 + 2）· 名额按概率抢，不按请求平摊
		</text>
	</g>

</svg>

<style>
	.ds {
		width: 100%;
		height: auto;
		display: block;
	}
	text {
		font-family: inherit;
	}
	.own {
		fill: #eef2ff;
		stroke: #6366f1;
		stroke-width: 1.3;
	}
	.own-t {
		font-size: 9px;
		font-weight: 700;
		fill: #4338ca;
		text-anchor: middle;
	}
	.mb {
		fill: #ffffff;
		stroke: #c7d2fe;
		stroke-width: 1;
	}
	.mb-f {
		fill: #c7d2fe;
	}
	.mk-s {
		font-size: 8px;
		fill: #4f46e5;
		text-anchor: middle;
	}
	.mkov {
		fill: #fffbeb;
		stroke: #fcd34d;
		stroke-width: 1;
		stroke-dasharray: 3 2;
	}
	.mko {
		font-size: 8px;
		font-weight: 700;
		fill: #b45309;
		text-anchor: middle;
	}
	.mko-s {
		font-size: 7.5px;
		fill: #d97706;
		text-anchor: middle;
	}
	.wire {
		stroke: #cbd5e1;
		stroke-width: 1.3;
		fill: none;
	}
	.wire.faint {
		opacity: 0.35;
		stroke-dasharray: 3 3;
	}
	.wire.send {
		stroke: #a5b4fc;
	}
	.slot {
		fill: #eef2ff;
		stroke: #6366f1;
		stroke-width: 1.3;
	}
	.slot.mask {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-dasharray: 4 3;
	}
	.slot.bonus {
		fill: #fffbeb;
		stroke: #f59e0b;
	}
	.slot.over {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-dasharray: 4 3;
	}
	.mk {
		font-size: 13px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.sw {
		font-size: 12px;
		font-weight: 700;
		fill: #4338ca;
		text-anchor: middle;
	}
	.sw.over {
		fill: #94a3b8;
	}
	.cap.conf {
		fill: #0f766e;
	}

	.cap {
		font-size: 9px;
		fill: #94a3b8;
	}
	.cap.am {
		fill: #b45309;
		font-weight: 600;
	}
	.cbar {
		fill: #eef2f7;
	}
	.cbar-f {
		fill: #6366f1;
	}
	.cbar-f.low {
		fill: #cbd5e1;
	}
	.cnum {
		font-size: 8px;
		fill: #4f46e5;
		text-anchor: middle;
	}
	.cnum.low {
		fill: #94a3b8;
	}
	.mkedge {
		fill: none;
		stroke: #d97706;
		stroke-width: 1.5;
		stroke-linecap: round;
	}


	.mkflash {
		fill: none;
		stroke: #f59e0b;
		stroke-width: 2.6;
	}
	.cutline {
		stroke: #ef4444;
		stroke-width: 1.2;
		stroke-dasharray: 3 3;
	}
	.cut-t {
		font-size: 8px;
		fill: #dc2626;
		text-anchor: middle;
	}
	.cut-t.end {
		text-anchor: end;
	}
	.verify {
		fill: #f5f3ff;
		stroke: #a78bfa;
		stroke-width: 1.3;
	}
	.vt {
		font-size: 11px;
		font-weight: 700;
		fill: #6d28d9;
		text-anchor: middle;
	}
	.vs {
		font-size: 8.5px;
		fill: #7c3aed;
		text-anchor: middle;
	}
	.ok {
		font-size: 14px;
		font-weight: 700;
		fill: #10b981;
		text-anchor: middle;
	}
	.ok.bad {
		fill: #cbd5e1;
	}
	.res-pill {
		fill: #ecfdf5;
		stroke: #a7f3d0;
		stroke-width: 1;
	}
	.res {
		font-size: 10px;
		font-weight: 700;
		fill: #047857;
		text-anchor: middle;
	}
	.cmp {
		stroke-width: 1.2;
	}
	.cmp.old {
		fill: #f8fafc;
		stroke: #e2e8f0;
	}
	.cmp.new {
		fill: #f0fdf4;
		stroke: #bbf7d0;
	}
	.ch {
		font-size: 10.5px;
		font-weight: 700;
		fill: #334155;
	}
	.cb {
		font-size: 10px;
		fill: #64748b;
	}
	.cb.bad {
		fill: #b91c1c;
	}
	.cb.ok {
		fill: #047857;
	}
	/* 底部的低秩修正解析带 */
	.lr-h {
		font-size: 10px;
		font-weight: 700;
		fill: #1e293b;
	}
	.lr-form {
		font-size: 8.6px;
		fill: #4f46e5;
		font-family: inherit;
	}
	.lr-b {
		fill: #ffffff;
		stroke: #e2e8f0;
		stroke-width: 1;
	}
	.lr-b.hot {
		fill: #fffbeb;
		stroke: #fcd34d;
	}
	.lr-t {
		font-size: 8.2px;
		font-weight: 700;
		fill: #475569;
		text-anchor: middle;
	}
	.lr-s {
		font-size: 7.4px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.lr-s.hot {
		fill: #b45309;
	}
	.lr-c {
		fill: #eef2ff;
		stroke: #c7d2fe;
		stroke-width: 0.8;
	}
	.lr-c.hot {
		fill: #fef3c7;
		stroke: #fcd34d;
	}
	.lr-v {
		font-size: 6.8px;
		fill: #4338ca;
		text-anchor: middle;
		font-variant-numeric: tabular-nums;
	}
	.lr-v.hot {
		fill: #b45309;
	}
	.lr-chip {
		fill: #eef2ff;
		stroke: #6366f1;
		stroke-width: 1.1;
	}
	.lr-cv {
		font-size: 9.6px;
		font-weight: 700;
		fill: #3730a3;
		text-anchor: middle;
	}
	.lr-lab {
		font-size: 7.6px;
		fill: #64748b;
		text-anchor: start;
		font-variant-numeric: tabular-nums;
	}
	.lr-lab.hot {
		fill: #b45309;
		font-weight: 700;
	}
	.lr-bar {
		fill: #cbd5e1;
	}
	.lr-bar.hot {
		fill: #f59e0b;
	}
	.lr-ar {
		stroke: #d97706;
		stroke-width: 1.2;
		fill: none;
	}
	.lr-arh {
		fill: #d97706;
	}
	.q-sep {
		stroke: #e8edf5;
		stroke-width: 1;
		stroke-dasharray: 4 4;
	}
	.q-h {
		font-size: 10px;
		font-weight: 700;
		fill: #334155;
	}
	.q-hl {
		font-size: 8.5px;
		fill: #94a3b8;
	}
	.q-req {
		font-size: 9.5px;
		font-weight: 700;
		fill: #4338ca;
	}
	.q-b {
		fill: #f8faff;
		stroke: #dbe3f4;
		stroke-width: 1;
	}
	.q-t {
		font-size: 7.6px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.q-s {
		font-size: 10px;
		font-weight: 700;
		fill: #4338ca;
		text-anchor: middle;
	}
	.q-sub {
		font-size: 8.5px;
		fill: #64748b;
	}
	.q-chip {
		fill: #eef2ff;
		stroke: #818cf8;
		stroke-width: 1.2;
	}
	.q-chip.off {
		fill: #f8fafc;
		stroke: #e2e8f0;
		stroke-dasharray: 3 2;
	}
	.q-c1 {
		font-size: 8.5px;
		font-weight: 700;
		fill: #3730a3;
		text-anchor: middle;
	}
	.q-c1.off {
		fill: #cbd5e1;
	}
	.q-c2 {
		font-size: 8px;
		fill: #4f46e5;
		text-anchor: middle;
	}
	.q-c2.off {
		fill: #cbd5e1;
	}
	.q-cl {
		stroke: #f59e0b;
		stroke-width: 1.4;
		stroke-dasharray: 4 3;
	}
	.q-clt {
		font-size: 8px;
		fill: #b45309;
	}
	.q-res {
		font-size: 9px;
		fill: #334155;
	}
	.lr-foot {
		font-size: 8.4px;
		fill: #64748b;
	}
</style>
