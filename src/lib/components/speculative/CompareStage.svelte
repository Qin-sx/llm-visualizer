<script lang="ts">
	import { RUNGS, SEGS, type RungId } from '$lib/mtp/lineage';

	/**
	 * 七站同屏对照：把「区别」画成两件可以量的事。
	 *
	 *   A 时间轨 —— 同样出 4 个 token，谁必须等谁（形状决定的段数）
	 *   B 注意力矩阵 —— 同一时刻，第 i 位能看见谁（形状本身）
	 *
	 * 两块共用一条时间轴：先扫时间轨，再逐行扫矩阵，最后落到读法上。
	 * 图上可以直接横向拖 —— 拖到哪一帧，底下的播放条就跟到哪。
	 */
	let {
		progress = 0,
		phaseId = 'timeline',
		active = null,
		onpick,
		onSeekPhase
	}: {
		progress?: number;
		phaseId?: string;
		active?: RungId | null;
		onpick?: (id: RungId) => void;
		onSeekPhase?: (id: string, r: number) => void;
	} = $props();

	const clamp = (x: number) => Math.min(1, Math.max(0, x));
	const t = $derived(clamp(progress));

	/** A 面板的扫掠进度；B 面板的游标进度 */
	const sweepA = $derived(phaseId === 'timeline' ? t : 1);
	const sweepB = $derived(phaseId === 'matrix' ? t : phaseId === 'timeline' ? 0 : 1);

	const P = 4; // 前缀占 4 列（已在 KV 里，只出现在列方向）
	const N = 8; // 列 = 4 前缀 + 4 个草稿槽
	const R = 4; // 行 = 4 个草稿槽（起草）或 4 个批次（验证）
	const CELL = 13;
	const GAP = 2;
	const STEP = CELL + GAP;

	/** 前 68% 扫起草那张，后 32% 亮验证那张 */
	const cursorRow = $derived(
		Math.min(R, Math.floor(Math.min(1, sweepB / 0.68) * (R + 1)))
	);
	const verifyOn = $derived(sweepB > 0.72);

	// ── A · 时间轨 ────────────────────────────────────────
	const A_X = 112;
	const A_W = 560;
	const A_Y0 = 56;
	const A_ROW = 34;

	interface Seg {
		kind: 'draft' | 'verify';
		x: number;
		w: number;
		label: string;
	}

	function segsOf(id: RungId): Seg[] {
		const s = SEGS[id];
		const wD = s.t ? 60 : 74;
		const wV = 96;
		const out: Seg[] = [];
		let x = A_X;
		for (let i = 0; i < s.d; i++) {
			out.push({ kind: 'draft', x, w: wD, label: s.t ? `去噪 ${i + 1}` : `起草 ${i + 1}` });
			x += wD + 4;
		}
		for (let i = 0; i < s.v; i++) {
			out.push({ kind: 'verify', x, w: wV, label: '验证' });
			x += wV + 4;
		}
		return out;
	}

	const litSeg = (seg: Seg) => (seg.x - A_X) / A_W <= sweepA;

	// ── B · 矩阵 ─────────────────────────────────────────
	const BW = 170;
	const MX = (c: number) => 34 + c * BW;
	const GY = 392;
	const VY = GY + R * STEP + 34;

	/** 槽（0..3）的父节点：EAGLE-2 的草稿树 */
	const TREE_PARENT: Record<number, number> = { 0: -1, 1: 0, 2: 0, 3: 1 };

	/**
	 * 起草时第 k 个槽看得见谁。
	 * 行 = 哪一个槽在算，列 = 它能看见的位置：左边 4 列是前缀（已在 KV 里），右边 4 列是草稿槽。
	 * 0 看不见 / 1 看得见 / 2 Markov 那一条边
	 */
	function see(id: RungId, k: number, j: number): 0 | 1 | 2 {
		if (j < P) return 1; // 前缀：谁都看得见
		const s2 = j - P;
		if (id === 'eagle' || id === 'mtp' || id === 'eagle3') return s2 <= k ? 1 : 0;
		if (id === 'eagle2') {
			let p2 = k;
			while (p2 >= 0) {
				if (p2 === s2) return 1;
				p2 = TREE_PARENT[p2] ?? -1;
			}
			return 0;
		}
		if (id === 'llada' || id === 'dflash') return 1;
		return s2 === k - 1 ? 2 : 1;
	}

	/**
	 * 验证时那一次前向的可见范围。
	 * 行 = 第几批（第 k 批验到第 k 个槽），列同上：前缀已在 KV 里，标绿。
	 * 所以「验证 mask」七站长得几乎一样 —— 差别全在起草那张上。
	 */
	function seeVerify(id: RungId, k: number, j: number): -1 | 0 | 1 | 3 {
		if (id === 'llada') return -1; // 没有验证这一步
		if (j < P) return 3; // 前缀：KV 里已有，绿的
		return j - P <= k ? 1 : 0;
	}

	const TAG: Record<RungId, string> = {
		eagle: '共用 1 份 KV',
		eagle2: '一次验多路',
		mtp: '预训练自带的头',
		eagle3: '共用 1 份 KV',
		llada: '重跑 T 次',
		dflash: '1 次出整块',
		dspark: '+1 条低秩边'
	};

	const CAP: Record<RungId, string> = {
		eagle: '因果链：一步只多一格',
		eagle2: '树叉：只看祖先',
		mtp: '链：第 k 个等第 k−1 个',
		eagle3: '形状没变，特征更多层',
		llada: '整块双向',
		dflash: '块内全见',
		dspark: '块内全见 + Markov'
	};

	// ── 手拖 ─────────────────────────────────────────────
	let dragging = $state<'a' | 'b' | null>(null);

	function localX(e: PointerEvent): number {
		const el = (e.currentTarget as SVGGraphicsElement).ownerSVGElement as SVGGraphicsElement;
		const r = el.getBoundingClientRect();
		return ((e.clientX - r.left) / r.width) * 1200;
	}

	function startDrag(panel: 'a' | 'b', e: PointerEvent) {
		dragging = panel;
		(e.currentTarget as Element).setPointerCapture?.(e.pointerId);
		moveDrag(panel, e);
	}

	function moveDrag(panel: 'a' | 'b', e: PointerEvent) {
		if (dragging !== panel) return;
		const x = localX(e);
		const r = panel === 'a' ? clamp((x - A_X) / A_W) : clamp((x - 8) / (BW * 7));
		onSeekPhase?.(panel === 'a' ? 'timeline' : 'matrix', r);
	}

	function endDrag() {
		dragging = null;
	}

	/** 键盘也能挪：← → 一次 5% */
	function nudge(panel: 'a' | 'b', e: KeyboardEvent) {
		if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
		e.preventDefault();
		const cur = panel === 'a' ? sweepA : sweepB;
		onSeekPhase?.(panel === 'a' ? 'timeline' : 'matrix', clamp(cur + (e.key === 'ArrowRight' ? 0.05 : -0.05)));
	}
</script>

<svg viewBox="0 0 1200 690" role="img" aria-label="七种投机解码的时间轨与注意力矩阵对照">
	<!-- ════════ A · 时间轨 ════════ -->
	<text x="0" y="24" class="hd">① 时间轨 · 一次生成 4 个 token，谁必须等谁</text>
	<text x="0" y="41" class="sub">块宽 = 一次前向 · 块接块 = 必须等前一段算完 · 右边的数字是「串行段数」</text>

	{#each RUNGS as r, ri (r.id)}
		{@const segs = segsOf(r.id)}
		{@const y = A_Y0 + ri * A_ROW}
		<g class="st" class:on={active === r.id}>
			<rect x="0" y={y - 13} width="1196" height="28" rx="6" class="rowbg" />
			<text
				x="6"
				y={y + 4}
				class="nm"
				role="button"
				tabindex="0"
				onclick={() => onpick?.(r.id)}
				onkeydown={(e) => e.key === 'Enter' && onpick?.(r.id)}>{r.short}</text
			>
			{#each segs as s, si (si)}
				<rect
					x={s.x}
					y={y - 11}
					width={s.w}
					height="22"
					rx="5"
					class="seg {s.kind}"
					class:lit={litSeg(s)}
				/>
				{#if s.w > 48}
					<text x={s.x + s.w / 2} y={y + 4} class="segl" class:lit={litSeg(s)}>{s.label}</text>
				{/if}
			{/each}
			{#if r.id === 'dspark'}
				{@const cx = segs[segs.length - 1].x + segs[segs.length - 1].w + 10}
				<g class="mkwrap" style="opacity:{litSeg(segs[segs.length - 1]) ? 1 : 0.35}">
					<rect x={cx} y={y - 9} width="170" height="18" rx="9" class="mkchip" />
					<text x={cx + 85} y={y + 3.5} class="mkchip-t" text-anchor="middle">
						＋ 块内 Markov 低秩修正 ×4
					</text>
				</g>
			{/if}
			<text x={A_X + A_W + 22} y={y + 4} class="cnt">
				{SEGS[r.id].t ? 'T 段' : `${SEGS[r.id].d + SEGS[r.id].v} 段`}
			</text>
			<text x={A_X + A_W + 76} y={y + 4} class="nt">{SEGS[r.id].note}</text>
		</g>
	{/each}

	{#if phaseId === 'timeline'}
		<line
			x1={A_X + sweepA * A_W}
			y1={A_Y0 - 18}
			x2={A_X + sweepA * A_W}
			y2={A_Y0 + RUNGS.length * A_ROW - 10}
			class="sweep"
		/>
	{/if}

	<rect
		x={A_X - 6}
		y={A_Y0 - 18}
		width={A_W + 12}
		height={RUNGS.length * A_ROW + 10}
		class="scrub"
		role="slider"
		aria-label="拖动时间轨"
		aria-valuemin="0"
		aria-valuemax="100"
		aria-valuenow={Math.round(sweepA * 100)}
		tabindex="0"
		onkeydown={(e) => nudge('a', e)}
		onpointerdown={(e) => startDrag('a', e)}
		onpointermove={(e) => moveDrag('a', e)}
		onpointerup={endDrag}
		onpointercancel={endDrag}
	/>

	<!-- ════════ B · 注意力矩阵 ════════ -->
	<text x="0" y="336" class="hd">② 注意力矩阵 · 同一时刻，第 i 位能看见谁</text>
	<text x="0" y="353" class="sub">
		行 = 第几个草稿槽（或第几批验证），列 = 它看得见的位置 · 左边 4 列是已落地的前缀，右边的 4 列才是草稿槽
	</text>

	<!-- 拖动层放在矩阵下面：格子不拦事件，拖到哪一格都能扫 -->
	<rect
		x="0"
		y="368"
		width="1200"
		height="216"
		class="scrub"
		role="slider"
		aria-label="拖动注意力矩阵的游标"
		aria-valuemin="0"
		aria-valuemax="100"
		aria-valuenow={Math.round(sweepB * 100)}
		tabindex="0"
		onkeydown={(e) => nudge('b', e)}
		onpointerdown={(e) => startDrag('b', e)}
		onpointermove={(e) => moveDrag('b', e)}
		onpointerup={endDrag}
		onpointercancel={endDrag}
	/>

	{#each RUNGS as r, ri (r.id)}
		{@const gx = MX(ri)}
		<g class="mt" class:on={active === r.id}>
			<text x={gx} y={GY - 24} class="mnm">{r.short}</text>
			<text x={gx} y={GY - 10} class="mtag">{TAG[r.id]}</text>
			{#if ri === 0}
				<text x="0" y={GY + 2 * STEP - 2} class="axis">起草</text>
				<text x="0" y={VY + 2 * STEP - 2} class="axis">验证</text>
			{/if}

			<!-- ── 上：起草 mask（行 = 槽，列 = 前缀 + 槽） ── -->
			{#each Array(R) as _, i (i)}
				{#each Array(N) as _, j (j)}
					{@const v = see(r.id, i, j)}
					<rect
						x={gx + j * STEP}
						y={GY + i * STEP}
						width={CELL}
						height={CELL}
						rx="2.5"
						class="c"
						class:p={v === 1 && j < P}
						class:v={v === 1 && j >= P}
						class:b={v === 2}
						class:done={i < cursorRow}
					/>
				{/each}
			{/each}

			{#if cursorRow > 0 && cursorRow <= N}
				<rect
					x={gx - 3}
					y={GY + (cursorRow - 1) * STEP - 3}
					width={N * STEP + 3}
					height={CELL + 6}
					rx="4"
					class="cursor"
				/>
			{/if}

			<!-- ── 下：验证 mask（只看 4 个槽） ── -->
			<text x={gx + N * STEP + 4} y={GY + 7} class="mrlab">起草</text>
			<text x={gx} y={VY - 7} class="mlab">验证 · target 一次前向</text>
			{#if r.id === 'llada'}
				<rect x={gx} y={VY} width={N * STEP - GAP} height={R * STEP - GAP} rx="4" class="void" />
				<text x={gx + (N * STEP) / 2} y={VY + R * STEP / 2} class="vnone" text-anchor="middle">
					没有验证这一步
				</text>
			{:else}
				<g style="opacity:{verifyOn ? 1 : 0.78}">
				{#each Array(R) as _, k (k)}
					{#each Array(N) as _, j (j)}
						{@const v = seeVerify(r.id, k, j)}
						<rect
							x={gx + j * STEP}
							y={VY + k * STEP}
							width={CELL}
							height={CELL}
							rx="2.5"
							class="c"
							class:skip={v === 0}
							class:cg={v === 3}
							class:cv={v === 1}
						/>
					{/each}
				{/each}
				</g>
				{#if verifyOn}
					<rect
						x={gx - 3}
						y={VY - 3}
						width={N * STEP + 3}
						height={R * STEP + 3}
						rx="4"
						class="vbracket"
					/>
					<text x={gx + N * STEP + 4} y={VY + 30} class="mrlab v">1 次</text>
				{/if}
			{/if}

			<text x={gx} y={VY + R * STEP + 14} class="mcap">{CAP[r.id]}</text>
			<text
				x={gx}
				y={VY + R * STEP + 28}
				class="more"
				role="button"
				tabindex="0"
				onclick={() => onpick?.(r.id)}
				onkeydown={(e) => e.key === 'Enter' && onpick?.(r.id)}>看这一站 →</text
			>
		</g>
	{/each}

	<!-- ════════ C · 读法 ════════ -->
	<g style="opacity:{phaseId === 'verdict' ? 1 : 0.4}">
		<line x1="0" y1="600" x2="1200" y2="600" class="rule" />
		<text x="0" y="622" class="sum">
			<tspan class="b">上面那张各不相同</tspan>：链 / 树 / 整块 —— 差别全在「起草时谁能看见谁」。
		</text>
		<text x="0" y="642" class="sum">
			<tspan class="b">下面那张形状几乎一样</tspan>：验证统一是三角、前缀已在 KV 里 —— 但<tspan class="b">要跑几次</tspan>不一样：链式 N 次，整块 1 次。
		</text>
		<text x="0" y="662" class="sum">
			<tspan class="b">扩散</tspan>（LLaDA2.1）两张都套不上：没有草稿、也没有那一次验证 —— 它不在「小替大」这条路上。
		</text>
	</g>
</svg>

<style>
	svg {
		display: block;
		width: 100%;
		height: auto;
	}
	.hd {
		font-size: 13.5px;
		font-weight: 650;
		fill: #1e293b;
	}
	.sub {
		font-size: 10px;
		fill: #7c8798;
	}
	.rule {
		stroke: #e6ebf2;
		stroke-width: 1;
	}

	/* 时间轨 */
	.rowbg {
		fill: transparent;
	}
	.st.on .rowbg {
		fill: #f4f6ff;
	}
	.nm {
		font-size: 11px;
		font-weight: 650;
		fill: #334155;
		cursor: pointer;
	}
	.seg {
		fill: #f1f4f9;
		stroke: #e2e8f0;
		stroke-width: 1;
		transition: fill 0.25s;
	}
	.seg.draft {
		stroke: #c7d2fe;
	}
	.seg.verify {
		stroke: #a7f3d0;
	}
	.seg.lit.draft {
		fill: #e0e7ff;
	}
	.seg.lit.verify {
		fill: #d1fae5;
	}
	.segl {
		font-size: 8px;
		fill: #b3bdcc;
		text-anchor: middle;
	}
	.segl.lit {
		fill: #4f46e5;
	}
	.cnt {
		font-size: 10.5px;
		font-weight: 650;
		fill: #4f46e5;
	}
	.nt {
		font-size: 9.5px;
		fill: #7c8798;
	}
	.sweep {
		stroke: #6366f1;
		stroke-width: 1.4;
		stroke-dasharray: 3 4;
		opacity: 0.85;
	}
	.scrub {
		fill: transparent;
		cursor: ew-resize;
	}

	/* 矩阵 */
	.mnm {
		font-size: 10.5px;
		font-weight: 650;
		fill: #334155;
	}
	.mtag {
		font-size: 8.5px;
		fill: #6366f1;
	}
	.c {
		fill: #f4f6fa;
		pointer-events: none;
	}
	.c.p {
		fill: #c7d2fe;
	}
	.c.v {
		fill: #4f46e5;
	}
	.c.b {
		fill: #f59e0b;
	}
	.c.skip {
		fill: #fcfdff;
	}
	.void {
		fill: #fafbfd;
		stroke: #eef2f7;
		stroke-dasharray: 3 3;
	}
	.c.cg {
		fill: #10b981;
	}
	.c.cv {
		fill: #4f46e5;
	}
	.mlab {
		font-size: 7.6px;
		fill: #a3adbd;
		letter-spacing: 0.02em;
	}
	/* 行组的名字，只标在第一张矩阵左边 */
	.axis {
		font-size: 9px;
		fill: #8b96a8;
	}
	.vbracket {
		fill: none;
		stroke: #10b981;
		stroke-width: 1.1;
		stroke-dasharray: 3 3;
		pointer-events: none;
	}
	.mrlab {
		font-size: 7.6px;
		fill: #b3bdcc;
	}
	.mrlab.v {
		fill: #10b981;
	}
	.vnone {
		font-size: 8px;
		fill: #b3bdcc;
	}
	.c.skip,
	.c.cg,
	.c.cv {
		pointer-events: none;
	}
	.c:not(.done) {
		opacity: 0.3;
	}
	.c.done:not(.p):not(.v):not(.b):not(.cg):not(.cv) {
		fill: #e9eef6;
		opacity: 1;
	}
	.mkchip {
		fill: #fffbeb;
		stroke: #fcd34d;
		stroke-width: 1;
	}
	.mkchip-t {
		fill: #b45309;
		font-size: 8.5px;
		letter-spacing: 0.02em;
	}
	.cursor {
		fill: none;
		stroke: #f59e0b;
		stroke-width: 1.2;
		stroke-dasharray: 3 3;
		pointer-events: none;
	}
	.mcap {
		font-size: 8.8px;
		fill: #7c8798;
		pointer-events: none;
	}
	.more {
		font-size: 8.8px;
		fill: #6366f1;
		cursor: pointer;
	}
	.mt.on .mnm {
		fill: #4f46e5;
	}
	.mt .mnm,
	.mt .mtag {
		pointer-events: none;
	}

	/* 读法 */
	.sum {
		font-size: 10.5px;
		fill: #475569;
	}
	.sum .b {
		fill: #1e293b;
		font-weight: 650;
	}
</style>
