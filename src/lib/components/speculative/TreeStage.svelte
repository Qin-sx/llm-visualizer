<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import type { Rung } from '$lib/mtp/lineage';
	import { BOX_TOP, IW, IX, ICX, IK, R, VW } from '$lib/mtp/cols';

	/**
	 * EAGLE-2 的单站主图。
	 *
	 * 左半边与其它站一致，把「起草头」拆成模块画清楚（Emb / 两路 RMSNorm / 拼接 / TRM / OutHead / 采样），
	 * 右半边是这一站独有的部分：**动态草稿树**。
	 *
	 *   ① 主模型：读「大模型」，出 h⁰ 与「更快」
	 *   ② 起草头（1 层，同一组参数）：用 h⁰ + Emb(更快) 算 P¹，top-k 采样出候选
	 *   ③ 草稿树：每个节点再跑一次 ②（图上给一次次调用箭头 + 计数）→ 主干给每个候选打分（分数条）
	 *      → 低于阈值 0.5 的剪掉 → 整棵树一次前向验完，取最长接受路径
	 */
	let {
		rung,
		phase,
		progress = 0,
		variant = 'eagle2'
	}: { rung: Rung; phase: MtpPhase; progress?: number; variant?: 'eagle2' | 'eagle3' } = $props();

	/** EAGLE-3 用同一套骨架（主模型 / 起草头 / 草稿树），只换「头里算什么」：多层特征融合 + 直接出 token */
	const isE3 = $derived(variant === 'eagle3');

	const ORDER = ['in', 'draft', 'verify', 'gain'];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));
	const b = $derived(Math.max(0, Math.min(1, progress)));
	const ramp = (t: number, span = 0.1) => Math.max(0, Math.min(1, (b - t) / span));
	const rev = (stage: number, dep: number, span = 0.16) =>
		idx > stage ? 1 : idx < stage ? 0.3 : 0.32 + 0.68 * ramp(dep, span);

	const NEXT = '更快';
	const D1 = '生成';
	const C1 = ICX[0];
	const C2 = ICX[1];
	const TAPS = [258, 288, 318];
	const TAP_LBL = ['8', '16', '32'];
	const RX_L = C2 - (R.rms.w + R.rms.gap) / 2;
	const RX_R = C2 + (R.rms.w + R.rms.gap) / 2;

	/* ---------------- 草稿树 ---------------- */
	type Node = { w: string; x: number; y: number; p: number; keep: boolean; from: number | null; note?: string };
	const NODES: Node[] = [
		{ w: NEXT, x: 664, y: 190, p: 1, keep: true, from: null, note: '主干给的' },
		{ w: D1, x: 788, y: 140, p: 0.91, keep: true, from: 0 },
		{ w: '就', x: 788, y: 246, p: 0.21, keep: false, from: 0 },
		{ w: '完成', x: 912, y: 140, p: 0.74, keep: true, from: 1 },
		{ w: '好', x: 912, y: 246, p: 0.32, keep: false, from: 1 },
		{ w: '然后', x: 1036, y: 140, p: 0.58, keep: true, from: 3 },
		{ w: '结束', x: 1036, y: 246, p: 0.18, keep: false, from: 3 }
	];
	const NW = 78;
	const NH = 30;
	/** 第几拍长出来：根 0.05，之后每次扩展的两个孩子同时出现 */
	const BORN = [0.05, 0.21, 0.21, 0.41, 0.41, 0.61, 0.61];
	const born = (i: number) => BORN[i];

	/** 折线路径（都是水平/垂直段），用于「边一点点画出来 + 小圆点沿线跑」 */
	const segs = (i: number) => {
		const c = NODES[i];
		const p = NODES[c.from ?? 0];
		const x1 = p.x + NW / 2;
		const x2 = c.x - NW / 2;
		if (Math.abs(c.y - p.y) < 2) return [[x1, p.y, x2, p.y]];
		const mid = (x1 + x2) / 2;
		return [
			[x1, p.y, mid, p.y],
			[mid, p.y, mid, c.y],
			[mid, c.y, x2, c.y]
		];
	};
	const edge = (i: number) =>
		segs(i)
			.map(([x1, y1, x2, y2], k) => (k === 0 ? `M${x1},${y1}` : '') + ` L${x2},${y2}`)
			.join('');

	const edgePos = (i: number, f: number) => {
		const ss = segs(i);
		const lens = ss.map(([x1, y1, x2, y2]) => Math.abs(x2 - x1) + Math.abs(y2 - y1));
		let d = lens.reduce((a, c) => a + c, 0) * f;
		for (let k = 0; k < ss.length; k++) {
			if (d <= lens[k] || k === ss.length - 1) {
				const [x1, y1, x2, y2] = ss[k];
				const t = lens[k] === 0 ? 0 : Math.min(1, d / lens[k]);
				return { x: x1 + (x2 - x1) * t, y: y1 + (y2 - y1) * t };
			}
			d -= lens[k];
		}
		return { x: ss[0][0], y: ss[0][1] };
	};

	/** 三次扩展：把当时还活着的那个节点再喂回 ② 算一次，出 2 个候选、留 1 个 */
	const CALLS = [
		{ at: 0.16, node: 0 },
		{ at: 0.36, node: 1 },
		{ at: 0.56, node: 3 }
	];
	const calls = $derived(idx < 1 ? 0 : idx > 1 ? CALLS.length : CALLS.filter((c) => b >= c.at).length);

	/** 每次调用 ② 的输入/输出词：喂进去的是那个节点的词，吐出来的是它的子节点 */
	const CALL_IO = [
		{ in: NEXT, out: D1 },
		{ in: D1, out: '完成' },
		{ in: '完成', out: '然后' }
	];
	const curCall = $derived(Math.max(0, calls - 1));
	const io = $derived(CALL_IO[Math.min(CALL_IO.length - 1, curCall)]);
	const feedNode = $derived(CALLS[Math.min(CALLS.length - 1, curCall)].node);
	const feedPts = (k: number): number[][] => {
		const sx = IX[k] + 70;
		const sy = R.chip.y + R.chip.h;
		const laneY = sy + 14;
		const gx = IX[k + 1] - 10;
		const endY = R.tok.y + R.tok.h / 2;
		const endX = IX[k + 1] + IW / 2 - R.tok.w / 2 - 3;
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
			.map((pt, i) => `${i === 0 ? 'M' : 'L'}${pt[0]},${pt[1]}`)
			.join(' ');
	const feedAt = (k: number, f: number): number[] => {
		const pts = feedPts(k);
		const segs = pts.slice(1).map((pt, i) => {
			const a = pts[i];
			return [Math.hypot(pt[0] - a[0], pt[1] - a[1]), a, pt] as [number, number[], number[]];
		});
		const total = segs.reduce((n, sg) => n + sg[0], 0);
		let d = Math.max(0, Math.min(1, f)) * total;
		for (const [len, a, b] of segs) {
			if (d <= len) {
				const t = len === 0 ? 0 : d / len;
				return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
			}
			d -= len;
		}
		return pts[pts.length - 1];
	};
	const feedF = $derived(idx < 1 ? 0 : idx > 1 ? 1 : Math.max(0, Math.min(1, (b - 0.03) / 0.09)));
	const feedPt = $derived(feedAt(0, feedF));
	/** 每次调用里，先框输入、再框输出：两段错开，让「喂进去 → 算出来」读得出来 */
	const curAt = $derived(CALLS[Math.min(CALLS.length - 1, curCall)].at);
	const fIn = $derived(idx < 1 ? 0 : idx > 1 ? 1 : ramp(curAt, 0.04));
	const fOut = $derived(idx < 1 ? 0 : idx > 1 ? 1 : ramp(curAt + 0.085, 0.05));
	const pulse = (at: number) => (idx === 1 && b >= at && b < at + 0.18 ? 1 - (b - at) / 0.18 : 0);

	// 底部 token 带
	const STRIP_Y = 630;
	const SLOTW = 96;
	const TOK_W = 88;
	const X0 = 96;
	const slotCX = (j: number) => X0 + j * SLOTW + TOK_W / 2;
	const LANDED = [NEXT, D1, '完成', '然后'];
</script>

<svg
	viewBox={`0 0 ${VW} 676`}
	class="ts"
	role="img"
	aria-label={`${rung.name}：起草头的模块构成、动态草稿树的扩展与打分剪枝`}
>
	<defs>
		<marker id="tsAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
		<marker id="tsArO" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#d97706" />
		</marker>
		<marker id="tsArB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#2563eb" />
		</marker>
		<marker id="tsArO" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#d97706" />
		</marker>
	</defs>

	<!-- ==================== ① 主模型 ==================== -->
	<g style="opacity:{rev(0, 0)}">
		<rect
			x={IX[0]}
			y={BOX_TOP}
			width={IW}
			height="418"
			rx="16"
			fill={IK[0]}
			fill-opacity="0.035"
			stroke={IK[0]}
			stroke-opacity="0.28"
			stroke-width="1.2"
		/>
		<text x={C1} y="30" class="col-h" fill={IK[0]}>① 主模型（深度 0）</text>
		<text x={C1} y="47" class="col-s">读入「大模型」，出 h⁰ 与「更快」</text>
	</g>
	<g style="opacity:{rev(0, 0.02)}">
		<rect x={C1 - R.tok.w / 2} y={R.tok.y} width={R.tok.w} height={R.tok.h} rx="8" class="chip-in" />
		<text x={C1} y={R.tok.y + 21} class="tok-t">大模型</text>
	</g>
	<g style="opacity:{rev(0, 0.08)}">
		<path d={`M${C1},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.1)}">
		<rect x={C1 - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
		<text x={C1} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
		<text x={C1} y={R.emb.y + 30} class="bx-s">token → d</text>
	</g>
	<g style="opacity:{rev(0, 0.14)}">
		<path d={`M${C1},${R.emb.y} V${R.trunk.y + R.trunk.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.2)}">
		<rect x={C1 - R.trunk.w / 2} y={R.trunk.y} width={R.trunk.w} height={R.trunk.h} rx="10" class="box-trunk" />
		<text x={C1} y={R.trunk.y + 42} class="bx-t">主干网络</text>
		<text x={C1} y={R.trunk.y + 64} class="bx-s">一次前向 · 每个位置一份 h</text>
	</g>
	<g style="opacity:{rev(0, 0.26)}">
		<path d={`M${C1},${R.trunk.y} V${R.hpill.y + R.hpill.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.32)}">
		<rect x={C1 - R.hpill.w / 2} y={R.hpill.y} width={R.hpill.w} height={R.hpill.h} rx="8" class="box-h" />
		<text x={C1} y={R.hpill.y + 20} class="bx-t sm">h⁰ · d</text>
	</g>
	<g style="opacity:{rev(0, 0.36)}">
		<path d={`M${C1},${R.hpill.y} V${R.head.y + R.head.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.44)}">
		<rect x={C1 - R.head.w / 2} y={R.head.y} width={R.head.w} height={R.head.h} rx="9" class="box-shared" />
		<text x={C1} y={R.head.y + 16} class="bx-t sm">OutHead（共享）</text>
		<text x={C1} y={R.head.y + 30} class="bx-s">d → |V|</text>
	</g>
	<g style="opacity:{rev(0, 0.5)}">
		<path d={`M${C1},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.56)}">
		<rect x={C1 - R.chip.w / 2} y={R.chip.y} width={R.chip.w} height={R.chip.h} rx="9" class="chip-out i" />
		<text x={C1} y={R.chip.y + 15} class="mini">P⁰ → 采样</text>
		<text x={C1} y={R.chip.y + 30} class="chip-strong i">{NEXT}</text>
		<text x={C1 + R.chip.w / 2 + 8} y={R.chip.y + 24} class="tag">主干给的</text>
	</g>

	<!-- ==================== ② 起草头（1 层） ==================== -->
	<g style="opacity:{rev(0, 0.1)}">
		<rect
			x={IX[1]}
			y={BOX_TOP}
			width={IW}
			height="418"
			rx="16"
			fill={IK[2]}
			fill-opacity="0.035"
			stroke={IK[2]}
			stroke-opacity="0.28"
			stroke-width="1.2"
		/>
		<text x={C2} y="30" class="col-h" fill={IK[2]}>
			{isE3 ? '② EAGLE-3 起草头（1 层）' : '② 起草头（1 层）'}
		</text>
		<text x={C2} y="47" class="col-s">
			{isE3 ? '多层特征融合 · 每个节点都过它一次' : '同一个头 · 每个节点都过它一次'}
		</text>
	</g>

	<g style="opacity:{rev(0, 0.16)}">
		<rect
			x={C2 - R.tok.w / 2 - 7}
			y={R.tok.y - 7}
			width={R.tok.w + 14}
			height={R.tok.h + 14}
			rx="13"
			class="ioframe in"
			style="opacity:{fIn}"
		/>
		<rect x={C2 - R.tok.w / 2} y={R.tok.y} width={R.tok.w} height={R.tok.h} rx="8" class="chip-in draft" />
		<text x={C2} y={R.tok.y + 21} class="tok-t">{io.in}</text>
		<text x={C2 - R.tok.w / 2 - 14} y={R.tok.y + 24} class="tag" style="text-anchor:end; opacity:{fIn}">
			① 输入：把「{io.in}」喂进去
		</text>
	</g>
	<g style="opacity:{rev(0, 0.2)}">
		<path d={`M${C2},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.22)}">
		<rect x={C2 - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
		<text x={C2} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
		<text x={C2} y={R.emb.y + 30} class="bx-s">token → d</text>
	</g>

	<g style="opacity:{rev(0, 0.26)}">
		<path d={`M${RX_R + 26},${R.emb.y} V${R.rms.y + R.rms.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.28)}">
		<rect x={RX_L - R.rms.w / 2} y={R.rms.y} width={R.rms.w} height={R.rms.h} rx="8" class="box-rms" />
		<rect x={RX_R - R.rms.w / 2} y={R.rms.y} width={R.rms.w} height={R.rms.h} rx="8" class="box-rms" />
		<text x={RX_L} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
		<text x={RX_R} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
		<text x={RX_L} y={R.rms.y + R.rms.h + 14} class="mini">{isE3 ? '融合特征 · d' : 'h⁰ · d'}</text>
		<text x={RX_R - 18} y={R.rms.y + R.rms.h + 14} class="mini">Emb({io.in})</text>
	</g>
	<g style="opacity:{rev(0, 0.3)}">
		<path d={`M${RX_L},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#tsAr)" />
		<path d={`M${RX_R},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.32)}">
		<rect x={C2 - R.cat.w / 2} y={R.cat.y} width={R.cat.w} height={R.cat.h} rx="9" class="cat" />
		<text x={C2} y={R.cat.y + 13} class="cat-t">两路归一化后拼接 → 2d</text>
	</g>
	<g style="opacity:{rev(0, 0.34)}">
		<path d={`M${C2},${R.cat.y} V${R.trm.y + R.trm.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.36)}">
		<rect x={C2 - R.trm.w / 2} y={R.trm.y} width={R.trm.w} height={R.trm.h} rx="9" class="box-own" />
		<text x={C2} y={R.trm.y + 18} class="bx-t am">TRM（1 层）</text>
		<text x={C2} y={R.trm.y + 34} class="bx-s">
			{isE3 ? '同一组参数 · KV 沿用主干 · 直接出 token' : '同一组参数 · KV 沿用主干'}
		</text>
	</g>
	<g style="opacity:{rev(0, 0.4)}">
		<path d={`M${C2},${R.trm.y} V${R.head.y + R.head.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.42)}">
		<rect x={C2 - R.head.w / 2} y={R.head.y} width={R.head.w} height={R.head.h} rx="9" class="box-shared" />
		<text x={C2} y={R.head.y + 16} class="bx-t sm">OutHead（共享）</text>
		<text x={C2} y={R.head.y + 30} class="bx-s">d → |V|</text>
	</g>
	<g style="opacity:{rev(0, 0.46)}">
		<path d={`M${C2},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#tsAr)" />
	</g>
	<g style="opacity:{rev(0, 0.5)}">
		<rect
			x={C2 - R.chip.w / 2 - 7}
			y={R.chip.y - 7}
			width={R.chip.w + 14}
			height={R.chip.h + 14}
			rx="13"
			class="ioframe out"
			style="opacity:{fOut}"
		/>
		<rect x={C2 - R.chip.w / 2} y={R.chip.y} width={R.chip.w} height={R.chip.h} rx="9" class="chip-out a" />
		<text x={C2} y={R.chip.y + 15} class="mini">P → 采样（第 {curCall + 1} 次调用）</text>
		<text x={C2 + R.chip.w / 2 + 10} y={R.chip.y + 24} class="tag" style="opacity:{fOut}">② 输出</text>
		<text x={C2} y={R.chip.y + 30} class="chip-strong a">{io.out}</text>
	</g>

	<!-- 主干 → 起草头：EAGLE-2 取最后一层 h⁰；EAGLE-3 抽浅/中/深三层再接回来 -->
	{#if isE3}
		<g style="opacity:{idx < 1 ? 0.42 : idx > 1 ? 1 : 0.5 + 0.5 * ramp(0.06, 0.26)}">
			{#each TAPS as ty, i (ty)}
				<path d={`M${C1 + R.trunk.w / 2},${ty} H306`} class="hlink" />
				<text x={C1 + R.trunk.w / 2 + 8} y={ty - 4} class="tap-l">{TAP_LBL[i]}</text>
			{/each}
			<path d={`M306,${TAPS[0]} V${R.rms.y + R.rms.h / 2}`} class="hlink" />
			<path d={`M306,${R.rms.y + R.rms.h / 2} H${RX_L - R.rms.w / 2 - 2}`} class="hlink" marker-end="url(#tsArB)" />
			<text x="312" y="250" class="tap-h">三层特征 → 低秩投影 → ⊕ → d</text>
			<text x="312" y="262" class="tap-h sub">（融合成一个 d 维向量，再和 Emb(更快) 拼接）</text>
		</g>
	{:else}
		<g style="opacity:{rev(0, 0.3)}">
			<path
				d={`M${C1 + R.hpill.w / 2},${R.hpill.y + R.hpill.h / 2} H${IX[1] - 26} V${R.rms.y + R.rms.h / 2} H${RX_L - R.rms.w / 2 - 2}`}
				class="hlink"
				marker-end="url(#tsArB)"
			/>
		</g>
	{/if}

	<g style="opacity:{idx >= 1 ? 1 : 0.45}">
		<path d={feedD(0)} class="feed-ghost" />
		<path
			d={feedD(0)}
			class="feed"
			pathLength="100"
			stroke-dasharray="100"
			stroke-dashoffset={100 - feedF * 100}
			marker-end={feedF > 0.97 ? 'url(#tsArO)' : undefined}
		/>
		{#if feedF > 0.01 && feedF < 0.99}
			<circle cx={feedPt[0]} cy={feedPt[1]} r="7" class="feed-halo" />
			<circle cx={feedPt[0]} cy={feedPt[1]} r="3.4" class="feed-dot" />
			<text x={feedPt[0] + 9} y={feedPt[1] - 7} class="feed-t">{NEXT}</text>
		{/if}
		<text x={IX[1] - 22} y={R.chip.y - 6} class="feed-hd">词喂回去</text>
	</g>

	<!-- ==================== ③ 草稿树 ==================== -->
	<g style="opacity:{idx < 1 ? 0.72 : rev(1, 0)}">
		<rect
			x="600"
			y={BOX_TOP}
			width="576"
			height="418"
			rx="16"
			fill={IK[1]}
			fill-opacity="0.035"
			stroke={IK[1]}
			stroke-opacity="0.28"
			stroke-width="1.2"
		/>
		<text x="620" y="30" class="col-h" fill={IK[1]}>③ 动态草稿树</text>
		<text x="620" y="47" class="col-s" style="text-anchor:start">
			{isE3
				? '同一棵动态树（EAGLE-2 的树，EAGLE-3 深度 6 → 8）· 每个节点都回到 ② 再跑一次'
				: '一次押多路 · 每个节点都回到 ② 再跑一次 · 剪枝后整棵树一次验完'}
		</text>
		<text x="1156" y="47" class="cnt" style="text-anchor:end">② 起草头已调用 {calls} 次</text>
	</g>

	<g style="opacity:{idx < 1 ? 0.5 : 1}">
	<!-- 边：一段段画出来 + 小圆点顺着跑 -->
	{#each NODES as n, i (i)}
		{#if n.from !== null}
			{@const f = idx < 1 ? 0 : idx > 1 ? 1 : ramp(born(i), 0.14)}
			{@const pt = edgePos(i, f)}
			<g style="opacity:{rev(1, born(i) - 0.02)}">
				<path
					d={edge(i)}
					class="edge"
					class:cut={!n.keep}
					pathLength="100"
					stroke-dasharray="100"
					stroke-dashoffset={idx > 1 ? 0 : 100 - f * 100}
				/>
				{#if f > 0.02 && f < 0.99}
					<circle cx={pt.x} cy={pt.y} r="4" class="flow" />
				{/if}
			</g>
		{/if}
	{/each}

	{#each NODES as n, i (i)}
		<g style="opacity:{rev(1, born(i))}">
			<rect
				x={n.x - NW / 2}
				y={n.y - NH / 2}
				width={NW}
				height={NH}
				rx="8"
				class="node"
				class:root={i === 0}
				class:cut={!n.keep}
			/>
			{#if idx >= 1 && i === feedNode}
				<rect
					x={n.x - NW / 2 - 5}
					y={n.y - NH / 2 - 5}
					width={NW + 10}
					height={NH + 10}
					rx="11"
					class="feeding"
				/>
			{/if}
			<text x={n.x} y={n.y + 4} class="node-t" class:cut={!n.keep}>{n.w}</text>
			{#if n.note}
				<text x={n.x} y={n.y + NH / 2 + 13} class="mini">{n.note}</text>
			{/if}
		</g>
	{/each}

	<!-- 分数条：主干给每个候选的把握（条压在节点下面，竖刻度是 0.5） -->
	{#each NODES as n, i (i)}
		{#if n.from !== null}
			{@const w = (NW - 6) * n.p * (idx < 1 ? 0 : idx > 1 ? 1 : ramp(born(i) + 0.03, 0.1))}
			<g style="opacity:{rev(1, born(i) + 0.04)}">
				<rect x={n.x - NW / 2 + 3} y={n.y + NH / 2 + 4} width={NW - 6} height="5" rx="2.5" class="bar" />
				<rect x={n.x - NW / 2 + 3} y={n.y + NH / 2 + 4} width={w} height="5" rx="2.5" class="bar-f" class:cut={!n.keep} />
				<path d={`M${n.x - NW / 2 + 3 + (NW - 6) * 0.5},${n.y + NH / 2 + 2} V${n.y + NH / 2 + 11}`} class="tick" />
				<text x={n.x + NW / 2 + 5} y={n.y + NH / 2 + 9} class="conf" class:low={!n.keep}>{n.p.toFixed(2)}</text>
			</g>
		{/if}
	{/each}

	<!-- 每次扩展：从这个节点「跑一次 ②」的一次性箭头（短横线汇到干线，再指回 ② 面板） -->
	{#each CALLS as c, k (k)}
		{@const n = NODES[c.node]}
		<g style="opacity:{pulse(c.at)}">
			<path d={`M${n.x - NW / 2 - 6},${n.y} H616 V90 H581`} class="call" marker-end="url(#tsArO)" />
		</g>
	{/each}

	<!-- 保留的 3 个节点 = 1 个 batch -->
	<g style="opacity:{rev(2, 0.04)}">
		<rect x="744" y="104" width="336" height="78" rx="12" class="batch" />
		<text x="912" y="96" class="batch-t">活下来的 3 个节点 = 1 个 batch · 1 次前向（tree attention）</text>
	</g>

	<!-- 剪枝 -->
	{#each NODES as n, i (i)}
		{#if !n.keep}
			<g style="opacity:{idx < 1 ? 0.24 : idx > 1 ? 1 : 0.24 + 0.76 * ramp(born(i) + 0.12, 0.1)}">
				<path d={`M${n.x + NW / 2 - 7},${n.y - NH / 2 + 2} L${n.x + NW / 2 - 3},${n.y - NH / 2 + 6}`} class="cross" />
				<path d={`M${n.x + NW / 2 - 3},${n.y - NH / 2 + 2} L${n.x + NW / 2 - 7},${n.y - NH / 2 + 6}`} class="cross" />
				<text x={n.x + NW / 2 + 8} y={n.y + 4} class="cut-t">剪掉</text>
			</g>
		{/if}
	{/each}

	<!-- 结论 -->
	<g style="opacity:{rev(2, 0.3)}">
		<text x="620" y="296" class="out-h">验完：取最长的一条全部对上的路径</text>
		<text x="620" y="318" class="out-b">更快 → 生成 → 完成 → 然后</text>
		<text x="620" y="338" class="out-s">3 步各出 2 个候选、各留 1 个：赢家恰好一路同向，于是走到「然后」；另外 3 个被剪的也真跑过一遍</text>
	</g>

	<!-- 怎么打分 -->
	<g style="opacity:{rev(2, 0.4)}">
		<rect x="616" y="352" width="544" height="104" rx="12" class="scorebox" />
		<text x="634" y="372" class="sb-h">打分怎么来的</text>
		<text x="634" y="392" class="sb-f">p = P_target( 候选词 | 前缀 + 已接受路径 )</text>
		<text x="634" y="414" class="sb-t">分数来自主干而不是草稿头自信：上一轮验证时主干就算过这些位置的概率，顺手拿来用。</text>
		<text x="634" y="434" class="sb-t">阈值 0.5：0.91 / 0.74 / 0.58 留下，0.21 / 0.32 / 0.18 出局 → 树宽动态。</text>
	</g>

	</g>

	<!-- 读法 -->
	<g style="opacity:{rev(2, 0.5)}">
		<text x="40" y="502" class="read">
			<tspan class="k">扩展</tspan><tspan>：把当下还活着的那个节点再喂回 ② 跑一次（同一组参数、同一份 KV），top-k 出 2 个候选 —— 图上 3 条箭头就是 3 次调用</tspan>
		</text>
		<text x="40" y="524" class="read">
			<tspan class="k">剪枝</tspan><tspan>：主干给每个子候选打分（节点下面那条就是分数条，竖虚线是阈值 0.5），只留最高的一个，另一个当场剪掉 —— 树宽是动态的</tspan>
		</text>
		<text x="40" y="546" class="read">
			<tspan class="k">验证</tspan><tspan>：每个节点只看自己的祖先 → 活下来的 3 个节点排成一个 batch，一次前向全验完，取最长的一条</tspan>
		</text>
	</g>

	<!-- 口径备注 -->
	<g style="opacity:{rev(2, 0.56)}">
		<text x="40" y="598" class="foot">
			口径：演示里每一步只展开 1 个节点、出 2 个候选（够看清机制）；真实实现按预算每步可展开多个节点、每个节点 top-k 个候选，剪枝按全局分数保留前 m 个。
		</text>
	</g>

	<!-- ==================== 底部 token 带 ==================== -->
	<g style="opacity:{rev(2, 0.6)}">
		<text x={X0} y={STRIP_Y - 12} class="strip-h">落地：最长接受路径上的词全部留下</text>
		<rect x={X0 - 8} y={STRIP_Y} width={SLOTW * 5 + 16} height="46" rx="12" class="strip" />
		<rect x={slotCX(0) - TOK_W / 2} y={STRIP_Y + 6} width={TOK_W} height="34" rx="8" class="slot pre" />
		<text x={slotCX(0)} y={STRIP_Y + 28} class="slot-t">大模型</text>
	</g>
	{#each LANDED as w, i (i)}
		<g style="opacity:{rev(2, 0.66 + i * 0.06)}">
			<rect x={slotCX(i + 1) - TOK_W / 2} y={STRIP_Y + 6} width={TOK_W} height="34" rx="8" class="slot" />
			<text x={slotCX(i + 1)} y={STRIP_Y + 28} class="slot-t">{w}</text>
		</g>
	{/each}

</svg>

<style>
	.ts {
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
	.cnt {
		font-size: 10px;
		fill: #b45309;
		font-weight: 600;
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
	.mini {
		font-size: 9.5px;
		fill: #94a3b8;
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
	.link {
		stroke: #cbd5e1;
		stroke-width: 1.3;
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
	.hlink {
		stroke: #2563eb;
		stroke-width: 1.6;
		fill: none;
	}
	.tap-l {
		font-size: 8px;
		fill: #2563eb;
		font-weight: 700;
		text-anchor: middle;
	}
	.tap-h {
		font-size: 8.5px;
		fill: #2563eb;
		font-weight: 600;
	}
	.tap-h.sub {
		font-size: 8px;
		fill: #64748b;
		font-weight: 500;
	}
	.call {
		stroke: #d97706;
		stroke-width: 1.4;
		fill: none;
		stroke-dasharray: 5 4;
	}
	.node {
		fill: #fffbeb;
		stroke: #f59e0b;
		stroke-width: 1.4;
	}
	.node.root {
		fill: #eef2ff;
		stroke: #6366f1;
	}
	.node.cut {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-dasharray: 4 3;
	}
	.node-t {
		font-size: 12.5px;
		font-weight: 700;
		fill: #b45309;
		text-anchor: middle;
	}
	.node-t.cut {
		fill: #94a3b8;
	}
	.conf {
		font-size: 9px;
		fill: #b45309;
	}
	.conf.low {
		fill: #94a3b8;
	}
	.bar {
		fill: #eef2f7;
	}
	.bar-f {
		fill: #f59e0b;
	}
	.bar-f.cut {
		fill: #cbd5e1;
	}
	.tick {
		stroke: #94a3b8;
		stroke-width: 1;
		stroke-dasharray: 2 2;
	}
	.edge {
		stroke: #d97706;
		stroke-width: 1.5;
		fill: none;
	}
	.edge.cut {
		stroke: #cbd5e1;
		stroke-dasharray: 4 3;
	}
	.flow {
		fill: #d97706;
	}
	.ioframe {
		fill: none;
		stroke: #d97706;
		stroke-width: 2;
	}
	.ioframe.in {
		stroke-dasharray: 6 4;
	}
	.ioframe.out {
		stroke-width: 2.2;
	}
	.feeding {
		fill: none;
		stroke: #d97706;
		stroke-width: 1.6;
		stroke-dasharray: 5 4;
	}
	.cross {
		stroke: #ef4444;
		stroke-width: 1.4;
	}
	.cut-t {
		font-size: 8.5px;
		fill: #ef4444;
		text-anchor: start;
	}
	.batch {
		fill: none;
		stroke: #6366f1;
		stroke-width: 1.2;
		stroke-dasharray: 6 4;
	}
	.batch-t {
		font-size: 10px;
		fill: #4f46e5;
		text-anchor: middle;
	}
	.out-h {
		font-size: 10px;
		fill: #64748b;
	}
	.out-b {
		font-size: 13px;
		font-weight: 700;
		fill: #b45309;
	}
	.out-s {
		font-size: 10px;
		fill: #94a3b8;
	}
	.scorebox {
		fill: #fbfcfe;
		stroke: #dbe3ee;
		stroke-width: 1;
	}
	.sb-h {
		font-size: 10.5px;
		font-weight: 700;
		fill: #475569;
	}
	.sb-f {
		font-size: 10px;
		fill: #4f46e5;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.sb-t {
		font-size: 10px;
		fill: #64748b;
	}
	.read {
		font-size: 10.5px;
		fill: #64748b;
	}
	.foot {
		font-size: 10px;
		fill: #94a3b8;
	}
	.read .k {
		font-weight: 700;
		fill: #334155;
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
	.slot-t {
		font-size: 12px;
		font-weight: 600;
		fill: #1e293b;
		text-anchor: middle;
	}
</style>
