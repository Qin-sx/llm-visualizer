/**
 * poster 的几何计算——渲染层（`Poster.svelte`）与校验层（`scripts/verify.ts`）
 * **共用这一份**。
 *
 * 为什么必须共用：连线的折点、文字宽度这些"看起来只影响美观"的量，
 * 一旦两边各算一份，就会出现"图上没重叠、断言说有重叠"的自相矛盾，
 * 断言很快就没人信了。参见 `components/realShape.ts` 的同一思路。
 */
import type { PosterEdge, PosterNode, PosterSpec, Side } from './types';

export type Point = [number, number];

export interface Rect {
	x: number;
	y: number;
	w: number;
	h: number;
}

/**
 * 主干节点 + 面板里的卡片，**同处一张表**——连线两端可以任意跨"主干 ↔ 面板"，
 * 不必为面板卡片另起一套 id 空间。
 */
export function allNodes(spec: PosterSpec): PosterNode[] {
	return [...spec.nodes, ...spec.panels.flatMap((p) => p.cards)];
}

export function nodeIndex(spec: PosterSpec): Map<string, PosterNode> {
	return new Map(allNodes(spec).map((n) => [n.id, n]));
}

export function rectOf(n: { x: number; y: number; w: number; h: number }): Rect {
	return { x: n.x, y: n.y, w: n.w, h: n.h };
}

/** 取框某条边的连接点；`offset` 是沿该边从中心平移的像素数 */
export function anchor(n: Rect, side: Side, offset = 0): Point {
	switch (side) {
		case 't':
			return [n.x + n.w / 2 + offset, n.y];
		case 'b':
			return [n.x + n.w / 2 + offset, n.y + n.h];
		case 'l':
			return [n.x, n.y + n.h / 2 + offset];
		case 'r':
			return [n.x + n.w, n.y + n.h / 2 + offset];
	}
}

/** 竖直的边（上下）还是水平的边（左右） */
function vertical(side: Side): boolean {
	return side === 't' || side === 'b';
}

/**
 * 一段连线的点列。
 *
 * 自动走线只做**一次正交折返**：从 A 的边走到中间层，再横向挪到 B 的边上。
 * 需要绕大圈的（循环回边、`c` 的立管）由调用方用 `points` 显式给点——自动布局
 * 猜不出"从左边绕过去"这种意图，猜错了反而更难读。
 */
export function edgePoints(edge: PosterEdge, byId: Map<string, PosterNode>): Point[] {
	if (edge.points?.length) return edge.points.map((p) => [p[0], p[1]] as Point);

	const a = edge.from ? byId.get(edge.from) : undefined;
	const b = edge.to ? byId.get(edge.to) : undefined;
	if (!a || !b) return [];

	const fs: Side = edge.fromSide ?? 'b';
	const ts: Side = edge.toSide ?? 't';
	const p = anchor(rectOf(a), fs, edge.fromOffset ?? 0);
	const q = anchor(rectOf(b), ts, edge.toOffset ?? 0);

	if (vertical(fs) && vertical(ts)) {
		if (Math.abs(p[0] - q[0]) < 0.5) return [p, q];
		const midY = (p[1] + q[1]) / 2;
		return [p, [p[0], midY], [q[0], midY], q];
	}
	if (!vertical(fs) && !vertical(ts)) {
		if (Math.abs(p[1] - q[1]) < 0.5) return [p, q];
		const midX = (p[0] + q[0]) / 2;
		return [p, [midX, p[1]], [midX, q[1]], q];
	}
	// 一横一竖：L 形，从第一个点直接拐
	return vertical(fs) ? [p, [p[0], q[1]], q] : [p, [q[0], p[1]], q];
}

/** 折线的总长度（用来找"最长的那一段"，标注挂在它上面） */
function segmentLengths(pts: Point[]): number[] {
	const out: number[] = [];
	for (let i = 1; i < pts.length; i++) {
		out.push(Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
	}
	return out;
}

/** 折线最长一段的中点 + 该段方向——形状标注挂在线上时用它定位 */
export function dimAnchor(pts: Point[]): { p: Point; horizontal: boolean } {
	const lens = segmentLengths(pts);
	let best = 0;
	for (let i = 1; i < lens.length; i++) if (lens[i] > lens[best]) best = i;
	const a = pts[best];
	const b = pts[best + 1] ?? pts[best];
	return {
		p: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
		horizontal: Math.abs(a[0] - b[0]) >= Math.abs(a[1] - b[1])
	};
}

/**
 * 文字宽度的估算（px）。
 *
 * 只用来做「标题放不放得下」的断言：CJK 按 1em、西文按 0.55em 估，
 * 宁可**估宽**一点——估窄了断言形同虚设，估宽了大不了把标题改短。
 * 不做真测量，是因为 verify 跑在 node 里，没有字体度量。
 */
export function textWidth(s: string, fontSize: number): number {
	let w = 0;
	for (const ch of s) {
		const c = ch.codePointAt(0) ?? 0;
		if (c >= 0x2e80) w += 1.0; // CJK / 全角
		else if (c >= 0x41 && c <= 0x5a) w += 0.64; // 大写
		else if (ch === ' ') w += 0.3;
		else w += 0.55;
	}
	return w * fontSize;
}

/** 框内可用宽度（左右各 12px 内边距） */
export function innerWidth(w: number): number {
	return w - 24;
}

/** 两个矩形是否相交（含 2px 容差，避免"贴边"被判成重叠） */
export function overlaps(a: Rect, b: Rect, pad = 2): boolean {
	return (
		a.x + a.w - pad > b.x &&
		b.x + b.w - pad > a.x &&
		a.y + a.h - pad > b.y &&
		b.y + b.h - pad > a.y
	);
}

/** 矩形是否包住另一个（组框要包住组内节点） */
export function contains(outer: Rect, inner: Rect): boolean {
	return (
		inner.x >= outer.x - 1 &&
		inner.y >= outer.y - 1 &&
		inner.x + inner.w <= outer.x + outer.w + 1 &&
		inner.y + inner.h <= outer.y + outer.h + 1
	);
}
