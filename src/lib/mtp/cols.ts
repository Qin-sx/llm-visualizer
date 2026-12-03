/**
 * 训练 / 推理两个视图共用的「三列」几何。
 *
 * 一张图三列 = 三个深度（0 主模型、1 MTP-1、2 MTP-2），每列自下而上：
 *   token → Emb（共享）→〔主模型：主干网络〕／〔MTP：RMSNorm(h) + RMSNorm(Emb) → concat → M_k → TRM_k〕
 *   → OutHead（共享）→ P^k → 采样/预测的 chip
 *
 * 几何只在这里算一次：卡片（diagram）与校验脚本（verify.ts）都读同一份，
 * 改一个数字两边一起动，不会再出现「断言里量的是另一套坐标」。
 */

export const VW = 1200;
export const VH = 660;

export const COL_X = [56, 436, 816];
export const COL_W = 320;
export const CX = COL_X.map((x) => x + COL_W / 2);
export const COL_K = ['#4f46e5', '#0284c7', '#7c3aed'];

/** 列容器（虚线框）的上下边 */
export const BOX_TOP = 52;
export const BOX_H = 428;

/**
 * 行（自上而下）。注意 MTP 列与主模型列的 `trunk` / `trm` 同高，
 * 这样两层 MTP 的 h 折线才能走同一条水平空档。
 */
export const R = {
	chip: { y: 58, h: 38, w: 168 },
	head: { y: 120, h: 34, w: 200 },
	hpill: { y: 180, h: 30, w: 150 },
	trunk: { y: 236, h: 104, w: 232 },
	trm: { y: 172, h: 44, w: 232 },
	mk: { y: 232, h: 34, w: 196 },
	cat: { y: 282, h: 18, w: 236 },
	rms: { y: 316, h: 30, w: 112, gap: 12 },
	emb: { y: 372, h: 34, w: 186 },
	tok: { y: 430, h: 32, w: 118 }
};

/** 训练视图专用：chip 底边与 head 顶边之间那条 18px 的缝，放「真值 + CE」 */
export const CE_Y = 106;
/** 训练视图专用：tok 下方的「位置 → 槽位」脚注基线 */
export const FOOT_Y = 500;
/** 训练视图底部的通栏（放 teacher forcing 的说明与总损失） */
export const BAR = { x: 168, y: 592, w: 864, h: 38 };

/** 起草图（InferDraft）的画布高：四列 + token 带 */
export const DR = { ih: 600 };

/**
 * 起草与验证各是一张独立的图，每张有自己的画布、自己的动画：
 *
 *   ① InferDraft —— 起草：一次前向出 1 个真 token + γ 个草稿（四列并排 + token 带）
 *   ② InferVerify —— verify：**N 个 batch，第 k 个比第 k-1 个多一个 token**，逐个比草稿
 *
 * 两件事性质不同（叠加 / 校验），所以不共用一块画布。
 */
export const TF = {
	w: 1200,
	ih: 330,
	/** 主链路：token 方块与模型方块 */
	rowY: 92,
	tokW: 96,
	tokH: 40,
	boxW: 132,
	boxH: 50,
	arrow: 34,
	x0: 74,
	/** 底部两句说明 */
	noteY: 232,
	noteY2: 268,
	/** 右侧的计数 */
	cntX: 880
};

export const VF = {
	w: 1200,
	ih: 560,
	/** 每条 batch 一行：浅底容器 + 标题，容器里一格一枚 token */
	labelX: 56,
	cellX0: 130,
	cellW: 168,
	cellGap: 8,
	laneY0: 58,
	laneGap: 140,
	chipH: 26,
	tokH: 38,
	tokY: 34,
	roleY: 88,
	stripW: 748,
	stripH: 112,
	/** 右侧结论 */
	verdictX: 872,
	/** 底部说明 */
	noteY: 496,
	noteY2: 522
};

/** 列间空档：h 折线的竖向段走在里面 */
export const GAP_X = (col: number) => COL_X[col] - 30;

/** 左 RMSNorm 的左边中点（h 折线的落点） */
export const LEFT_RMS_X = (col: number) =>
	CX[col] - (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2;

/**
 * h^{k-1} 从左边一列绕进本列的左 RMSNorm：
 * 先横到列间空档 → 竖到 RMSNorm 中线 → 横到它的左边缘。
 */
export function hLink(fromX: number, fromY: number, col: number): { d: string } {
	return {
		d: `M${fromX},${fromY} H${GAP_X(col)} V${R.rms.y + R.rms.h / 2} H${LEFT_RMS_X(col)}`
	};
}

/**
 * 起草图：采出来的 token 绕到下一列底部当输入。
 * 走廊 y=492 夹在 token 底边（462）与 token 带顶边（520）之间，不回穿任何盒子。
 */
export function feedPath(fromX: number, toCol: number, lane = 492): { d: string; lane: number } {
	const y0 = R.chip.y + R.chip.h - 2;
	const guard = COL_X[toCol] - 20;
	const target = CX[toCol];
	const tip = R.tok.y + R.tok.h;
	return {
		lane,
		d:
			`M${fromX},${y0} H${guard - 14} Q${guard},${y0} ${guard},${y0 + 14} ` +
			`V${lane - 14} Q${guard},${lane} ${guard + 14},${lane} ` +
			`H${target - 14} Q${target},${lane} ${target},${lane - 14} ` +
			`V${tip}`
	};
}

/* ------------------------------------------------------------------ *
 * 起草图的**四列**（主模型 + 起草 1/2/3）
 * 与三列的 COL_X 互不影响。252 × 4 + 44 × 3 = 1140，左右各留 30。
 * ------------------------------------------------------------------ */
export const IX = [30, 326, 622, 918];
export const IW = 252;
export const ICX = IX.map((x) => x + IW / 2);
export const IK = ['#4f46e5', '#0284c7', '#7c3aed', '#0d9488'];

/** 列间空档中点：h 折线的竖向段走在里面 */
export const IGAP_X = (col: number) => IX[col] - 22;

/** 左 RMSNorm 的左边中点（h 折线的落点） */
export const ILEFT_RMS_X = (col: number) =>
	ICX[col] - (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2;

/** 四列版的 h 折线：先横到列间空档 → 竖到 RMSNorm 中线 → 横到它的左边缘。 */
export function hLinkI(fromX: number, fromY: number, col: number): { d: string } {
	return {
		d: `M${fromX},${fromY} H${IGAP_X(col)} V${R.rms.y + R.rms.h / 2} H${ILEFT_RMS_X(col)}`
	};
}

/** 四列版的 token 回灌：走廊 y=492 夹在 token 底边与 token 带顶边之间。 */
export function feedPathI(fromX: number, toCol: number, lane = 492): { d: string; lane: number } {
	const y0 = R.chip.y + R.chip.h - 2;
	const guard = IX[toCol] - 20;
	const target = ICX[toCol];
	const tip = R.tok.y + R.tok.h;
	return {
		lane,
		d:
			`M${fromX},${y0} H${guard - 14} Q${guard},${y0} ${guard},${y0 + 14} ` +
			`V${lane - 14} Q${guard},${lane} ${guard + 14},${lane} ` +
			`H${target - 14} Q${target},${lane} ${target},${lane - 14} ` +
			`V${tip}`
	};
}

/** 两矩形是否相交（面积 > 0 才算） */
export function overlap(
	a: { x: number; y: number; w: number; h: number },
	b: { x: number; y: number; w: number; h: number }
): boolean {
	return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

/** 以列中心对齐的一个盒子 */
export function box(col: number, row: { y: number; h: number; w: number }, w?: number) {
	const width = w ?? row.w;
	return { x: CX[col] - width / 2, y: row.y, w: width, h: row.h };
}
