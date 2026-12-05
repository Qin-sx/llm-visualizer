<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import type { Rung } from '$lib/mtp/lineage';
	import { BOX_H, BOX_TOP, COL_K, COL_W, COL_X, CX, DR, ICX, IK, IW, IX, R, VW, feedPath, hLink } from '$lib/mtp/cols';

	/**
	 * 单站「起草」图 —— 骨架照搬 InferDraft，按站点换「第二列起长什么样」：
	 *  · 串行（EAGLE / EAGLE-3）：画满 γ=3 列，每列都是同一层 TRM、同一份 KV 再跑一次；
	 *  · 树（EAGLE-2）：一列里一次铺 4 条路；
	 *  · 块（DFlash / DSpark）：一列里一次出 4 个槽位；
	 *  · 扩散（LLaDA）：本体自己去噪，一列出整块。
	 *
	 * 每个元素都排了出场时刻（rev），按数据流向自下而上逐件长出来。
	 */
	let {
		rung,
		phase,
		progress = 0
	}: { rung: Rung; phase: MtpPhase; progress?: number } = $props();

	const ORDER = ['in', 'draft', 'verify', 'gain'];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));
	const b = $derived(Math.max(0, Math.min(1, progress)));
	const ramp = (t: number, span = 0.1) => Math.max(0, Math.min(1, (b - t) / span));

	/** 元素在「第 stage 段」的 dep 时刻开始长；讲过的段恒实，没讲到的段留淡影 */
	const rev = (stage: number, dep: number, span = 0.16) =>
		idx > stage ? 1 : idx < stage ? 0.3 : 0.32 + 0.68 * ramp(dep, span);

	const tree = $derived(rung.mode === 'tree');
	const block = $derived(rung.mode === 'block');
	const diffusion = $derived(rung.mode === 'diffusion');
	const serial = $derived(rung.mode === 'serial');

	const NEXT = '更快';
	const WORDS = ['生成', '完成', '然后'];
	const BLOCK_WORDS = ['更快', '生成', '完成', '然后'];
	const DRAFTS = WORDS;

	/** 串行站用四列（和 MTP 站同骨架），其余站用三列 + 右侧说明 */
	const XX = $derived(serial ? IX : COL_X);
	const XC = $derived(serial ? ICX : CX);
	const WW = $derived(serial ? IW : COL_W);
	const KK = $derived(serial ? IK : COL_K);

	const hdr = $derived(
		diffusion
			? '② 本体（没有起草器）'
			: tree
				? '② EAGLE-2 起草头（1 层，一棵树）'
				: rung.id === 'dspark'
					? '② DSpark drafter（3 层）'
					: '② DFlash drafter（3 层）'
	);
	const sub = $derived(
		diffusion
			? '整块由它自己去噪 T 步 · 没有「小替大」'
			: tree
				? '同一次前向把 4 条候选一起算 · 验完只留一条'
				: '同一次前向铺满 γ 个位置 · 块内互不可见'
	);

	const linkH = $derived(hLink(XC[0] + R.hpill.w / 2, R.hpill.y + R.hpill.h / 2, 1));
	const feed1 = $derived(feedPath(XC[0] + R.chip.w / 2, 1));

	const sideLines = $derived<string[]>(
		diffusion
			? ['它没有「小替大」：起草器就是它自己，', '所以也没有草稿可验、没有接受率这笔账。']
			: tree
				? ['树宽是白送的并行度；代价是旁支白算，', '验完整棵树只留命中的那条。']
				: ['块内位置并行，代价是块内互相看不见；', 'DSpark 用 Markov 头补上「前一个词」。']
	);

	// 底部 token 带
	const STRIP_Y = 528;
	const SLOTW = 96;
	const TOK_W = 88;
	const X0 = 96;
	const slotCX = (j: number) => X0 + j * SLOTW + TOK_W / 2;

	const trmLabel = (k: number) => (k === 1 ? 'TRM（1 层）' : 'TRM（同一组参数）');
	const inLabel = (k: number) =>
		k === 1 ? (rung.id === 'eagle3' ? 'h⁽¹⁾⊕h⁽³⁾⊕h⁽⁵⁾' : 'h⁰ · d') : `h${k - 1} · d`;
	const tokLabel = (k: number) => (k === 1 ? NEXT : DRAFTS[k - 2]);

	/**
	 * 「采出来的词喂回下一列」这条线：从草稿 chip 的右下角出发，拐进两列之间的空隙，
	 * 一路下到底部，再横过去扎进下一列的词框。每一列走自己那条空隙，不会叠在一起。
	 */
	const feedPts = (k: number): number[][] => {
		const sx = XC[k] + 70;
		const sy = R.chip.y + R.chip.h;
		const laneY = sy + 14;
		const gx = XX[k + 1] - 22;
		const endY = R.tok.y + R.tok.h / 2;
		const endX = XC[k + 1] - R.tok.w / 2 - 3;
		return [
			[sx, sy],
			[sx, laneY],
			[gx, laneY],
			[gx, endY],
			[endX, endY]
		];
	};
	const feedD = (k: number) =>
		feedPts(k)
			.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0]},${p[1]}`)
			.join(' ');
	/** 沿着折线按弧长取点，用来让一个词沿着线跑过去 */
	const feedAt = (k: number, f: number): number[] => {
		const pts = feedPts(k);
		const segs = pts.slice(1).map((p, i) => {
			const a = pts[i];
			return [Math.hypot(p[0] - a[0], p[1] - a[1]), a, p] as [number, number[], number[]];
		});
		const total = segs.reduce((n, sg) => n + sg[0], 0);
		let d = Math.max(0, Math.min(1, f)) * total;
		for (const [len, a, c] of segs) {
			if (d <= len) {
				const r = len === 0 ? 0 : d / len;
				return [a[0] + (c[0] - a[0]) * r, a[1] + (c[1] - a[1]) * r];
			}
			d -= len;
		}
		const last = pts[pts.length - 1];
		return [last[0], last[1]];
	};
</script>

<svg
	viewBox={`0 0 ${VW} ${DR.ih}`}
	class="sd"
	role="img"
	aria-label={`${rung.name}：起草的输入输出`}
>
	<defs>
		<marker id="sdAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
		<marker id="sdArB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#2563eb" />
		</marker>
		<marker id="sdArO" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#d97706" />
		</marker>
	</defs>

	<!-- ============ 列容器 ============ -->
	<g style="opacity:{rev(0, 0)}">
		<rect
			x={XX[0]}
			y={BOX_TOP}
			width={WW}
			height={BOX_H}
			rx="16"
			fill={KK[0]}
			fill-opacity="0.035"
			stroke={KK[0]}
			stroke-opacity="0.28"
			stroke-width="1.2"
		/>
		<text x={XC[0]} y="30" class="col-h" fill={KK[0]}>① 主模型（深度 0）</text>
		<text x={XC[0]} y="47" class="col-s">读入「大模型」，出 h⁰ 与 P⁰</text>
	</g>

	{#if serial}
		{#each [1, 2, 3] as k (k)}
			<g style="opacity:{rev(1, (k - 1) * 0.3 - 0.02)}">
				<rect
					x={XX[k]}
					y={BOX_TOP}
					width={WW}
					height={BOX_H}
					rx="16"
					fill={KK[k]}
					fill-opacity="0.035"
					stroke={KK[k]}
					stroke-opacity="0.28"
					stroke-width="1.2"
				/>
				<text x={XC[k]} y="30" class="col-h" fill={KK[k]}>
					{['②', '③', '④'][k - 1]} 起草 {k}（再跑一次）
				</text>
				<text x={XC[k]} y="47" class="col-s">同一份 KV · 同一组参数</text>
			</g>
		{/each}
	{:else}
		<g style="opacity:{rev(1, 0)}">
			<rect
				x={XX[1]}
				y={BOX_TOP}
				width={WW}
				height={BOX_H}
				rx="16"
				fill={KK[1]}
				fill-opacity="0.035"
				stroke={KK[1]}
				stroke-opacity="0.28"
				stroke-width="1.2"
			/>
			<text x={XC[1]} y="30" class="col-h" fill={KK[1]}>{hdr}</text>
			<text x={XC[1]} y="47" class="col-s">{sub}</text>
		</g>
	{/if}

	<!-- ============ ① 主模型 ============ -->
	<g style="opacity:{rev(0, 0.02)}">
		<rect x={XC[0] - R.tok.w / 2} y={R.tok.y} width={R.tok.w} height={R.tok.h} rx="8" class="chip-in" />
		<text x={XC[0]} y={R.tok.y + 21} class="tok-t">大模型</text>
	</g>
	<g style="opacity:{rev(0, 0.1)}">
		<path d={`M${XC[0]},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#sdAr)" />
	</g>
	<g style="opacity:{rev(0, 0.14)}">
		<rect x={XC[0] - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
		<text x={XC[0]} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
		<text x={XC[0]} y={R.emb.y + 30} class="bx-s">token → d</text>
	</g>
	<g style="opacity:{rev(0, 0.24)}">
		<path d={`M${XC[0]},${R.emb.y} V${R.trunk.y + R.trunk.h}`} class="link" marker-end="url(#sdAr)" />
	</g>
	<g style="opacity:{rev(0, 0.28)}">
		<rect x={XC[0] - R.trunk.w / 2} y={R.trunk.y} width={R.trunk.w} height={R.trunk.h} rx="10" class="box-trunk" />
		<text x={XC[0]} y={R.trunk.y + 42} class="bx-t">主干网络</text>
		<text x={XC[0]} y={R.trunk.y + 64} class="bx-s">一次前向 · 每个位置一份 h</text>
		<text x={XC[0]} y={R.trunk.y + 84} class="bx-s dim">整条序列并行算</text>
	</g>
	<g style="opacity:{rev(0, 0.4)}">
		<path d={`M${XC[0]},${R.trunk.y} V${R.hpill.y + R.hpill.h}`} class="link" marker-end="url(#sdAr)" />
	</g>
	<g style="opacity:{rev(0, 0.44)}">
		<rect x={XC[0] - R.hpill.w / 2} y={R.hpill.y} width={R.hpill.w} height={R.hpill.h} rx="8" class="box-h" />
		<text x={XC[0]} y={R.hpill.y + 20} class="bx-t sm">h⁰ · d</text>
	</g>
	<g style="opacity:{rev(0, 0.52)}">
		<path d={`M${XC[0]},${R.hpill.y} V${R.head.y + R.head.h}`} class="link" marker-end="url(#sdAr)" />
	</g>
	<g style="opacity:{rev(0, 0.56)}">
		<rect x={XC[0] - R.head.w / 2} y={R.head.y} width={R.head.w} height={R.head.h} rx="9" class="box-shared" />
		<text x={XC[0]} y={R.head.y + 16} class="bx-t sm">OutHead（共享）</text>
		<text x={XC[0]} y={R.head.y + 30} class="bx-s">d → |V|</text>
	</g>
	<g style="opacity:{rev(0, 0.64)}">
		<path d={`M${XC[0]},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#sdAr)" />
	</g>
	<g style="opacity:{rev(0, 0.68)}">
		<rect x={XC[0] - R.chip.w / 2} y={R.chip.y} width={R.chip.w} height={R.chip.h} rx="9" class="chip-out i" />
		<text x={XC[0]} y={R.chip.y + 15} class="mini">P⁰ → 采样</text>
		<text x={XC[0]} y={R.chip.y + 30} class="chip-strong i">{NEXT}</text>
		<text x={XC[0] + R.chip.w / 2 + 12} y={R.chip.y + 24} class="tag">{serial ? '主干给的' : '下一个词'}</text>
	</g>

	<!-- ============ ② 起草列 ============ -->
	{#if serial}
		{#each [1, 2, 3] as k (k)}
			{@const t0 = (k - 1) * 0.3}
			<g style="opacity:{rev(1, t0)}">
				<rect x={XC[k] - R.tok.w / 2} y={R.tok.y} width={R.tok.w} height={R.tok.h} rx="8" class="chip-in draft" />
				<text x={XC[k]} y={R.tok.y + 21} class="tok-t">{tokLabel(k)}</text>
			</g>
			<g style="opacity:{rev(1, 0.02 + t0)}">
				<path d={`M${XC[k]},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#sdAr)" />
				<!-- 只有右边那路来自 Emb；左边那路的输入是上一列的 h，从盒子左边进来 -->
				<path d={`M${XC[k] + (R.rms.w + R.rms.gap) / 2},${R.emb.y} V${R.rms.y + R.rms.h}`} class="link" marker-end="url(#sdAr)" />
			</g>
			<g style="opacity:{rev(1, 0.03 + t0)}">
				<rect x={XC[k] - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
				<text x={XC[k]} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
				<text x={XC[k]} y={R.emb.y + 30} class="bx-s">token → d</text>
			</g>
			<g style="opacity:{rev(1, 0.06 + t0)}">
				<rect
					x={XC[k] - (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2}
					y={R.rms.y}
					width={R.rms.w}
					height={R.rms.h}
					rx="8"
					class="box-rms"
				/>
				<rect
					x={XC[k] + (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2}
					y={R.rms.y}
					width={R.rms.w}
					height={R.rms.h}
					rx="8"
					class="box-rms"
				/>
				<text x={XC[k] - (R.rms.w + R.rms.gap) / 2} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
				<text x={XC[k] + (R.rms.w + R.rms.gap) / 2} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
				<text x={XC[k] - (R.rms.w + R.rms.gap) / 2} y={R.rms.y + R.rms.h + 14} class="mini">
					{inLabel(k)}
				</text>
				<text x={XC[k] + (R.rms.w + R.rms.gap) / 2} y={R.rms.y + R.rms.h + 14} class="mini">
					Emb({k === 1 ? NEXT : DRAFTS[k - 2]})
				</text>
			</g>
			<g style="opacity:{rev(1, 0.08 + t0)}">
				<path d={`M${XC[k] - (R.rms.w + R.rms.gap) / 2},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#sdAr)" />
				<path d={`M${XC[k] + (R.rms.w + R.rms.gap) / 2},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#sdAr)" />
			</g>
			<g style="opacity:{rev(1, 0.09 + t0)}">
				<rect x={XC[k] - R.cat.w / 2} y={R.cat.y} width={R.cat.w} height={R.cat.h} rx="9" class="cat" />
				<text x={XC[k]} y={R.cat.y + 13} class="cat-t">两路归一化后拼接 → 2d</text>
			</g>
			<g style="opacity:{rev(1, 0.1 + t0)}">
				<path d={`M${XC[k]},${R.cat.y} V${R.trm.y + R.trm.h}`} class="link" marker-end="url(#sdAr)" />
			</g>
			<g style="opacity:{rev(1, 0.11 + t0)}">
				<rect x={XC[k] - R.trm.w / 2} y={R.trm.y} width={R.trm.w} height={R.trm.h} rx="9" class="box-own" />
				<text x={XC[k]} y={R.trm.y + 17} class="bx-t am">{trmLabel(k)}</text>
				<text x={XC[k]} y={R.trm.y + 33} class="bx-s">
					{k === 1 ? 'd → d · 只属于起草头' : '和上一列是同一组权重'}
				</text>
			</g>
			<g style="opacity:{rev(1, 0.13 + t0)}">
				<path d={`M${XC[k]},${R.trm.y} V${R.head.y + R.head.h}`} class="link" marker-end="url(#sdAr)" />
			</g>
			<g style="opacity:{rev(1, 0.15 + t0)}">
				<rect x={XC[k] - R.head.w / 2} y={R.head.y} width={R.head.w} height={R.head.h} rx="9" class="box-shared" />
				<text x={XC[k]} y={R.head.y + 16} class="bx-t sm">OutHead（共享 · 冻结）</text>
				<text x={XC[k]} y={R.head.y + 30} class="bx-s">d → |V|</text>
			</g>
			<g style="opacity:{rev(1, 0.17 + t0)}">
				<path d={`M${XC[k]},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#sdAr)" />
			</g>
			<g style="opacity:{rev(1, 0.01 + t0)}">
				<rect x={XC[k] - R.chip.w / 2} y={R.chip.y} width={R.chip.w} height={R.chip.h} rx="9" class="chip-out a" />
				<text x={XC[k]} y={R.chip.y + 15} class="mini">P{['¹', '²', '³'][k - 1]} → 采样</text>
				<text x={XC[k]} y={R.chip.y + 30} class="chip-strong a">{DRAFTS[k - 1]}</text>
				<text x={XC[k] + R.chip.w / 2 + 8} y={R.chip.y + 24} class="tag">草稿 {k}</text>
			</g>
			<g style="opacity:{rev(1, 0.18 + t0)}">
				{#if k === 1}
					<path
						d={`M${XC[0] + R.hpill.w / 2},${R.hpill.y + R.hpill.h / 2} H${XX[1] - 26} V${R.rms.y + 15} H${XC[1] - (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2 - 2}`}
						class="hlink"
						marker-end="url(#sdArB)"
					/>
				{:else}
					<path
						d={`M${XC[k - 1] + R.trm.w / 2},${R.trm.y} H${XX[k] - 26} V${R.rms.y + 15} H${XC[k] - (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2 - 2}`}
						class="hlink"
						marker-end="url(#sdArB)"
					/>
				{/if}
			</g>
			{#if k === 1}
				{@const f0 = idx < 1 ? 0 : idx > 1 ? 1 : Math.max(0, Math.min(1, (b - 0.02) / 0.08))}
				{@const p0 = feedAt(0, f0)}
				<g style="opacity:{idx >= 1 ? 1 : 0.45}">
					<path d={feedD(0)} class="feed-ghost" />
					<path
						d={feedD(0)}
						class="feed"
						pathLength="100"
						stroke-dasharray="100"
						stroke-dashoffset={100 - f0 * 100}
						marker-end={f0 > 0.97 ? 'url(#sdArO)' : undefined}
					/>
					{#if f0 > 0.01 && f0 < 0.99}
						<circle cx={p0[0]} cy={p0[1]} r="7" class="feed-halo" />
						<circle cx={p0[0]} cy={p0[1]} r="3.4" class="feed-dot" />
						<text x={p0[0] + 9} y={p0[1] - 7} class="feed-t">{NEXT}</text>
					{/if}
					<text x={XX[1] - 22} y={R.chip.y - 6} class="feed-hd">词喂回去</text>
				</g>
			{/if}
			{#if k < 3}
				{@const f = idx < 1 ? 0 : idx > 1 ? 1 : Math.max(0, Math.min(1, (b - (t0 + 0.2)) / 0.09))}
				{@const pt = feedAt(k, f)}
				<g style="opacity:{idx >= 1 ? 1 : 0.45}">
					<path d={feedD(k)} class="feed-ghost" />
					<path
						d={feedD(k)}
						class="feed"
						pathLength="100"
						stroke-dasharray="100"
						stroke-dashoffset={100 - f * 100}
						marker-end={f > 0.97 ? 'url(#sdArO)' : undefined}
					/>
					{#if f > 0.01 && f < 0.99}
						<circle cx={pt[0]} cy={pt[1]} r="7" class="feed-halo" />
						<circle cx={pt[0]} cy={pt[1]} r="3.4" class="feed-dot" />
						<text x={pt[0] + 9} y={pt[1] - 7} class="feed-t">{DRAFTS[k - 1]}</text>
					{/if}
					<text x={XX[k + 1] - 22} y={R.chip.y - 6} class="feed-hd">词喂回去</text>
				</g>
			{/if}
		{/each}
	{:else if diffusion}
		<g style="opacity:{rev(1, 0.02)}">
			<rect x={XC[1] - R.tok.w / 2} y={R.tok.y} width={R.tok.w} height={R.tok.h} rx="8" class="chip-in draft" />
			<text x={XC[1]} y={R.tok.y + 21} class="tok-t">▨▨▨▨</text>
		</g>
		<g style="opacity:{rev(1, 0.1)}">
			<path d={`M${XC[1]},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#sdAr)" />
		</g>
		<g style="opacity:{rev(1, 0.14)}">
			<rect x={XC[1] - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-own" />
			<text x={XC[1]} y={R.emb.y + 18} class="bx-t am">掩码 + 部分已知词</text>
			<text x={XC[1]} y={R.emb.y + 30} class="bx-s">▨▨ · 前面的词是给定的</text>
		</g>
		<g style="opacity:{rev(1, 0.24)}">
			<path d={`M${XC[1]},${R.emb.y} V${R.trunk.y + R.trunk.h}`} class="link" marker-end="url(#sdAr)" />
		</g>
		<g style="opacity:{rev(1, 0.28)}">
			<rect x={XC[1] - R.trunk.w / 2} y={R.trunk.y} width={R.trunk.w} height={R.trunk.h} rx="10" class="box-trunk" />
			<text x={XC[1]} y={R.trunk.y + 42} class="bx-t">本体（同一个模型）</text>
			<text x={XC[1]} y={R.trunk.y + 64} class="bx-s">整块双向注意力</text>
			<text x={XC[1]} y={R.trunk.y + 84} class="bx-s dim">块内位置互相看得见</text>
		</g>
		<g style="opacity:{rev(1, 0.46)}">
			<path d={`M${XC[1]},${R.trunk.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#sdAr)" />
		</g>
		<g style="opacity:{rev(1, 0.6)}">
			<rect x={XC[1] - 150} y={R.chip.y} width={300} height={R.chip.h} rx="9" class="chip-out a" />
			<text x={XC[1]} y={R.chip.y + 15} class="mini">T 步去噪 → 整块</text>
			<text x={XC[1]} y={R.chip.y + 30} class="chip-strong a">更快 · 生成 · 完成 · 然后</text>
		</g>
		<g style="opacity:{rev(1, 0.52)}">
			<path
				d={`M${XC[0] + R.hpill.w / 2},${R.hpill.y + R.hpill.h / 2} H${XC[1] - R.trunk.w / 2 - 26} V${R.trunk.y + R.trunk.h / 2} H${XC[1] - R.trunk.w / 2 - 2}`}
				class="hlink"
				marker-end="url(#sdArB)"
			/>
			<text x={(XC[0] + XC[1]) / 2 + 8} y={R.hpill.y + 4} class="hlab">h⁰</text>
		</g>

	{:else}
		<g style="opacity:{rev(1, 0.02)}">
			<rect x={XC[1] - R.tok.w / 2} y={R.tok.y} width={R.tok.w} height={R.tok.h} rx="8" class="chip-in draft" />
			<text x={XC[1]} y={R.tok.y + 21} class="tok-t">{NEXT}</text>
		</g>
		<g style="opacity:{rev(1, 0.1)}">
			<path d={`M${XC[1]},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#sdAr)" />
		</g>
		<g style="opacity:{rev(1, 0.14)}">
			<rect x={XC[1] - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
			<text x={XC[1]} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
			<text x={XC[1]} y={R.emb.y + 30} class="bx-s">token → d</text>
		</g>

		{#if block}
			<g style="opacity:{rev(1, 0.24)}">
				<path
					d={`M${XC[1]},${R.trm.y - 10 + R.trm.h + (rung.id === 'dspark' ? 38 : 22)} V${R.emb.y + R.emb.h}`}
					class="link"
					marker-end="url(#sdAr)"
				/>
			</g>
			<g style="opacity:{rev(1, 0.28)}">
				<rect
					x={XC[1] - R.trm.w / 2}
					y={R.trm.y - 10}
					width={R.trm.w}
					height={R.trm.h + (rung.id === 'dspark' ? 38 : 22)}
					rx="9"
					class="box-own"
				/>
				<text x={XC[1]} y={R.trm.y + 10} class="bx-t am">
					{rung.id === 'dspark' ? 'drafter · 3 层' : 'drafter · 3 层（轻量）'}
				</text>
				<text x={XC[1]} y={R.trm.y + 28} class="bx-s">块内双向注意力 · 一次出整块</text>
				{#if rung.id === 'dspark'}
					<text x={XC[1]} y={R.trm.y + 46} class="mk-note">＋ Markov 头：只用前一个词修正 ℓ</text>
				{/if}
			</g>
		{:else}
			<g style="opacity:{rev(1, 0.2)}">
				<rect
					x={XC[1] - (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2}
					y={R.rms.y}
					width={R.rms.w}
					height={R.rms.h}
					rx="8"
					class="box-rms"
				/>
				<text x={XC[1] - (R.rms.w + R.rms.gap) / 2} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
				<rect
					x={XC[1] + (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2}
					y={R.rms.y}
					width={R.rms.w}
					height={R.rms.h}
					rx="8"
					class="box-rms"
				/>
				<text x={XC[1] + (R.rms.w + R.rms.gap) / 2} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
				<text x={XC[1] - (R.rms.w + R.rms.gap) / 2} y={R.rms.y + R.rms.h + 14} class="mini">h⁰ · d</text>
				<text x={XC[1] + (R.rms.w + R.rms.gap) / 2} y={R.rms.y + R.rms.h + 14} class="mini">Emb({NEXT})</text>
			</g>
			<g style="opacity:{rev(1, 0.24)}">
				<path d={`M${XC[1] - (R.rms.w + R.rms.gap) / 2},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#sdAr)" />
				<path d={`M${XC[1] + (R.rms.w + R.rms.gap) / 2},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#sdAr)" />
			</g>
			<g style="opacity:{rev(1, 0.26)}">
				<rect x={XC[1] - R.cat.w / 2} y={R.cat.y} width={R.cat.w} height={R.cat.h} rx="9" class="cat" />
				<text x={XC[1]} y={R.cat.y + 13} class="cat-t">两路归一化后拼接 → 2d</text>
			</g>
			<g style="opacity:{rev(1, 0.3)}">
				<path d={`M${XC[1]},${R.cat.y} V${R.trm.y + R.trm.h}`} class="link" marker-end="url(#sdAr)" />
			</g>
			<g style="opacity:{rev(1, 0.34)}">
				<rect x={XC[1] - R.trm.w / 2} y={R.trm.y} width={R.trm.w} height={R.trm.h} rx="9" class="box-own" />
				<text x={XC[1]} y={R.trm.y + 18} class="bx-t am">TRM（1 层）</text>
				<text x={XC[1]} y={R.trm.y + 34} class="bx-s">d → d · 这一层只属于起草头</text>
			</g>
		{/if}

		<g style="opacity:{rev(1, 0.42)}">
			<path
				d={block ? `M${XC[1]},${R.head.y} V${R.trm.y - 10}` : `M${XC[1]},${R.trm.y} V${R.head.y + R.head.h}`}
				class="link"
				marker-end="url(#sdAr)"
			/>
		</g>
		<g style="opacity:{rev(1, 0.46)}">
			<rect x={XC[1] - R.head.w / 2} y={R.head.y} width={R.head.w} height={R.head.h} rx="9" class="box-shared" />
			<text x={XC[1]} y={R.head.y + 16} class="bx-t sm">OutHead（共享 · 冻结）</text>
			<text x={XC[1]} y={R.head.y + 30} class="bx-s">d → |V|</text>
		</g>
		<g style="opacity:{rev(1, 0.54)}">
			<path d={`M${XC[1]},${R.chip.y + R.chip.h} V${R.head.y + R.head.h}`} class="link" marker-end="url(#sdAr)" />
		</g>
		<g style="opacity:{rev(1, 0.62)}">
			{#if tree}
				{#each [0, 1, 2, 3] as i (i)}
					{@const tx = XC[1] + (i % 2 === 0 ? -100 : 8)}
					{@const ty = 58 + Math.floor(i / 2) * 28}
					<g style="opacity:{rev(1, 0.62 + i * 0.07)}">
						<rect x={tx} y={ty} width={92} height={22} rx="6" class="chip-out a" class:cut={i === 3} />
						<text x={tx + 46} y={ty + 15} class="chip-strong a">{i === 0 ? NEXT : WORDS[i - 1]}</text>
					</g>
				{/each}
				<text x={XC[1] + 116} y={104} class="mini2" style="opacity:{rev(1, 0.9)}">4 条路 · 第 4 条剪掉</text>
			{:else}
				{#each [0, 1, 2, 3] as i (i)}
					{@const tx = XC[1] - 148 + i * 76}
					<g style="opacity:{rev(1, 0.62 + i * 0.07)}">
						<rect x={tx} y={R.chip.y} width={68} height={R.chip.h} rx="8" class="chip-out a" />
						<text x={tx + 34} y={R.chip.y + 15} class="mini">P → 采样</text>
						<text x={tx + 34} y={R.chip.y + 30} class="chip-strong a">{BLOCK_WORDS[i]}</text>
					</g>
				{/each}
			{/if}
		</g>

		<g style="opacity:{rev(1, 0.52)}">
			{#if block}
				<path
					d={`M${XC[0] + R.hpill.w / 2},${R.hpill.y + R.hpill.h / 2} H${XC[1] - R.trm.w / 2 - 26} V${R.trm.y + R.trm.h / 2} H${XC[1] - R.trm.w / 2 - 2}`}
					class="hlink"
					marker-end="url(#sdArB)"
				/>
			{:else}
				<path d={linkH.d} class="hlink" marker-end="url(#sdArB)" />
			{/if}
			<text x={(XC[0] + XC[1]) / 2 + 8} y={R.hpill.y + 4} class="hlab">h⁰</text>
		</g>


		{#if tree}
			<g style="opacity:{rev(1, 0.8)}">
				<path d={feed1.d} class="feed" marker-end="url(#sdArB)" />
				<text x={XC[0] + 26} y={feed1.lane - 6} class="hlab">Emb({NEXT}) 喂回去</text>
			</g>
		{/if}
	{/if}

	<!-- ============ 右侧：这一站的账（串行站没有空位） ============ -->
	{#if !serial}
		<g style="opacity:{rev(3, 0.05)}">
			<text x={COL_X[2]} y={R.chip.y + 4} class="side-h">这一站的一次前向</text>
			<text x={COL_X[2]} y={R.chip.y + 46} class="side-big">{diffusion ? 'T 步' : '1 次'}</text>
			<text x={COL_X[2]} y={R.chip.y + 72} class="side-mid">
				{diffusion ? '去噪，出 1 块' : tree ? '出 4 个候选' : '出 4 个槽位'}
			</text>
		</g>
		<g style="opacity:{rev(3, 0.3)}">
			<line x1={COL_X[2]} y1={R.chip.y + 92} x2={COL_X[2] + 300} y2={R.chip.y + 92} class="side-rule" />
			{#each sideLines as line, i (i)}
				<text x={COL_X[2]} y={R.chip.y + 116 + i * 17} class="side-p">{line}</text>
			{/each}
		</g>
	{/if}

	<!-- ============ 底部 token 带 ============ -->
	<g style="opacity:{rev(2, 0.05)}">
		<text x={X0} y={STRIP_Y - 12} class="strip-h">落地：已接受的词留在这里，被拒的作废</text>
		<rect x={X0 - 8} y={STRIP_Y} width={SLOTW * 5 + 16} height="46" rx="12" class="strip" />
		<rect x={slotCX(0) - TOK_W / 2} y={STRIP_Y + 6} width={TOK_W} height="34" rx="8" class="slot pre" />
		<text x={slotCX(0)} y={STRIP_Y + 28} class="slot-t">大模型</text>
	</g>
	{#each [NEXT, ...WORDS] as w, i (i)}
		<g style="opacity:{rev(2, 0.14 + i * 0.1)}">
			<rect
				x={slotCX(i + 1) - TOK_W / 2}
				y={STRIP_Y + 6}
				width={TOK_W}
				height="34"
				rx="8"
				class="slot"
				class:rej={i === 3 && !block && !diffusion}
			/>
			<text x={slotCX(i + 1)} y={STRIP_Y + 28} class="slot-t" class:rej={i === 3 && !block && !diffusion}>{w}</text>
			{#if i === 3 && !block && !diffusion}
				<text x={slotCX(i + 1)} y={STRIP_Y + 60} class="rej-t">✗ 被拒</text>
			{/if}
		</g>
	{/each}

</svg>

<style>
	.sd {
		width: 100%;
		height: auto;
		display: block;
	}
	text {
		font-family: inherit;
	}
	.col-h {
		font-size: 12.5px;
		font-weight: 700;
		text-anchor: middle;
	}
	.col-s {
		font-size: 10.5px;
		fill: #64748b;
		text-anchor: middle;
	}
	.bx-t {
		font-size: 12px;
		font-weight: 700;
		fill: #334155;
		text-anchor: middle;
	}
	.bx-t.sm {
		font-size: 11.5px;
	}
	.bx-t.am {
		fill: #b45309;
	}
	.bx-s {
		font-size: 10px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.bx-s.dim {
		fill: #cbd5e1;
	}
	.mini {
		font-size: 9.5px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.mini2 {
		font-size: 9.5px;
		fill: #64748b;
	}
	.mk-note {
		font-size: 9px;
		fill: #7c3aed;
		text-anchor: middle;
	}
	.tok-t {
		font-size: 13px;
		font-weight: 600;
		fill: #1e293b;
		text-anchor: middle;
	}
	.chip-strong {
		font-size: 13px;
		font-weight: 700;
		text-anchor: middle;
	}
	.chip-strong.i {
		fill: #4f46e5;
	}
	.chip-strong.a {
		fill: #b45309;
	}
	.tag {
		font-size: 10px;
		fill: #6b7280;
	}
	.box-trunk {
		fill: #f1f5f9;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.box-shared {
		fill: #ecfdf5;
		stroke: #10b981;
		stroke-width: 1.3;
	}
	.box-own {
		fill: #fff7ed;
		stroke: #f59e0b;
		stroke-width: 1.3;
	}
	.box-h {
		fill: #eef2ff;
		stroke: #6366f1;
		stroke-width: 1.3;
	}
	.box-rms {
		fill: #ffffff;
		stroke: #cbd5e1;
		stroke-width: 1.1;
	}
	.cat {
		fill: #f8fafc;
		stroke: #94a3b8;
		stroke-width: 1;
		stroke-dasharray: 3 3;
	}
	.cat-t {
		font-size: 9.5px;
		fill: #64748b;
		text-anchor: middle;
	}
	.chip-in {
		fill: #ffffff;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.chip-in.draft {
		fill: #fffbeb;
		stroke: #f59e0b;
		stroke-dasharray: 4 3;
	}
	.chip-out {
		stroke-width: 1.2;
	}
	.chip-out.i {
		fill: #eef2ff;
		stroke: #a5b4fc;
	}
	.chip-out.a {
		fill: #fffbeb;
		stroke: #fcd34d;
	}
	.chip-out.cut {
		stroke-dasharray: 4 3;
		opacity: 0.55;
	}
	.link {
		stroke: #cbd5e1;
		stroke-width: 1.3;
		fill: none;
	}
	.hlink {
		stroke: #2563eb;
		stroke-width: 1.6;
		fill: none;
	}
	.feed {
		stroke: #d97706;
		stroke-width: 1.7;
		fill: none;
	}
	.feed-ghost {
		stroke: #fde7c3;
		stroke-width: 1.2;
		fill: none;
		stroke-dasharray: 4 4;
	}
	.feed-halo {
		fill: #d97706;
		opacity: 0.16;
	}
	.feed-dot {
		fill: #d97706;
	}
	.feed-t {
		font-size: 9.5px;
		font-weight: 700;
		fill: #b45309;
	}
	.feed-hd {
		font-size: 8.5px;
		fill: #93a4bf;
		text-anchor: middle;
	}
	.hlab {
		font-size: 9.5px;
		fill: #2563eb;
	}
	.side-h {
		font-size: 11px;
		font-weight: 700;
		fill: #64748b;
		letter-spacing: 0.04em;
	}
	.side-big {
		font-size: 30px;
		font-weight: 700;
		fill: #312e81;
		letter-spacing: -0.02em;
	}
	.side-mid {
		font-size: 12px;
		fill: #475569;
	}
	.side-rule {
		stroke: #e2e8f0;
		stroke-width: 1;
	}
	.side-p {
		font-size: 10.5px;
		fill: #64748b;
	}
	.strip-h {
		font-size: 10.5px;
		fill: #64748b;
	}
	.strip {
		fill: #f8fafc;
		stroke: #e2e8f0;
	}
	.slot {
		fill: #ffffff;
		stroke: #dbe3ee;
	}
	.slot.pre {
		fill: #f1f5f9;
	}
	.slot.rej {
		fill: #fef2f2;
		stroke: #fecaca;
	}
	.slot-t {
		font-size: 12px;
		font-weight: 600;
		fill: #1e293b;
		text-anchor: middle;
	}
	.slot-t.rej {
		fill: #b91c1c;
	}
	.rej-t {
		font-size: 9.5px;
		fill: #dc2626;
		text-anchor: middle;
	}
</style>
