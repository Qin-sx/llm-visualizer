/**
 * SD1.5 下钻动画的**共同口径**：缩放尺寸、真实尺寸、权重。
 *
 * 与主页面（LLM）同一套表示策略：结构保真、维度缩小到「每格都能写数字」。
 * 缩放后的形状选定逻辑：
 *
 *   - 图像侧只用 **4 个 patch token × 8 维**：注意力页要画 `q·kᵀ` 的完整矩阵，
 *     16 个 token 会让一格只剩十几像素（`matmulCellSize` 的 20px 硬下限），
 *     4 个刚好能在 24 列宽里保持 34px。
 *   - 文本侧只用 **6 个 token × 8 维**（真实 77 × 768）。
 *   - 采样步数 **T = 3**（真实 20~50）：第 1 步完整拆，后两步快进。
 *
 * 这些数字一改，`scripts/verify.ts` 里对格子宽度的断言就会接管。
 */
import { matmul, mulberry32, randMat, silu, softmaxRows, transpose, type Mat } from '$lib/core/mat';
import type { MatRef } from '$lib/core/types';

/** 教学缩放后的尺寸 */
export const SD = {
	/** 图像 token 数（真实 4096 = 64×64 展平） */
	nImg: 4,
	/** 通道数（真实 320） */
	d: 8,
	/** 文本 token 数（真实 77） */
	nTxt: 6,
	/** 文本维度（真实 768） */
	dTxt: 8,
	/** 采样步数（真实 20~50） */
	T: 3,
	/** CFG 引导强度 */
	w: 7.5
} as const;

/** 真实模型的尺寸，用来给每个矩阵标「真实 [h × w] · 缩小 N×」 */
export const REAL = {
	/**
	 * 真·潜变量：4 通道 × 64×64 = 4096 个位置。VAE 那一层的坐标系。
	 * 别和 UNet 内部的 320 宽混为一谈——那是 conv_in 之后的宽度。
	 */
	latent: [4096, 4] as [number, number],
	/** UNet 内部宽度：`conv_in` 把 4 通道升到 320 之后，块内所有张量都是这个宽度 */
	hidden: [4096, 320] as [number, number],
	text: [77, 768] as [number, number],
	/** 交叉注意力的分数矩阵：image token × text token */
	scores: [4096, 77] as [number, number],
	/** 自注意力的分数矩阵：4096 × 4096 */
	selfScores: [4096, 4096] as [number, number],
	/** 权重矩阵：320 × 320（conv 3×3 被摊平成矩阵乘） */
	weight: [320, 320] as [number, number],
	/** 文本投影：768 → 320 */
	proj: [768, 320] as [number, number],
	/** 交叉注意力的 k / v：`c·W_k` 把 768 维压到 320 维，token 数不变 */
	kv: [77, 320] as [number, number],
	/** CLIP 文本编码器内部的自注意力权重：768 × 768 */
	w768: [768, 768] as [number, number]
};

/**
 * 造一个 `MatRef`：形状由数据推出来，真实尺寸显式给。
 *
 * 手写 `shape` 和数据分开写，是"标错形状"这类 bug 的主要来源；
 * 这里从数据推，`assertRefShapes` 就永远不会因为抄错而红。
 */
export function ref(name: string, data: Mat, realShape: number[], extra: Partial<MatRef> = {}): MatRef {
	return {
		name,
		shape: [data.length, data[0]?.length ?? 0],
		data,
		realShape,
		...extra
	};
}

// ── 权重（固定种子，刷新不变）────────────────────────────────
const rnd = mulberry32(20241103);

/** 一份「看起来像模型」的随机权重集合 */
export const W = {
	/** 真·潜变量的教学尺寸：4 个 token × **4 个通道**（UNet 内部是 320 宽） */
	xLat: randMat(SD.nImg, 4, rnd, 0.9),
	/** conv_in：4 通道 → 320（教学尺寸 4 → 8）。UNet 只在最开始做这一次 */
	convIn: randMat(4, SD.d, rnd),
	x0: randMat(SD.nImg, SD.d, rnd, 0.9),
	c: randMat(SD.nTxt, SD.dTxt, rnd, 0.9),
	conv1: randMat(SD.d, SD.d, rnd),
	/** 采样页那个"假 UNet 前向"的 4×4 权重：输入输出都是 4 通道（潜变量本身就是 4 通道） */
	predC: randMat(4, 4, rnd),
	predU: randMat(4, 4, rnd),
	conv2: randMat(SD.d, SD.d, rnd),
	q: randMat(SD.d, SD.d, rnd),
	k: randMat(SD.dTxt, SD.d, rnd),
	v: randMat(SD.dTxt, SD.d, rnd),
	tembMlp: randMat(SD.d, SD.d, rnd, 0.4)
};

/** 时间步 t（演示取 0.6，即"噪声还很重"的位置） */
export const T_NOW = 0.6;

/** 正弦位置编码：`sin(t·1000^{i/d})` —— 与论文里的频率表同构，只是维度缩小 */
export const SIN_EMB: Mat = [
	Array.from({ length: SD.d }, (_, i) => Math.sin(T_NOW * Math.pow(1000, i / SD.d)))
];

/** temb = SiLU(sin(t) · W) —— 一行 8 维的时间嵌入 */
export const TEMB: Mat = matmul(SIN_EMB, W.tembMlp).map((r) => r.map(silu));

/** 把 temb 广播到每个图像 token（真实实现里是逐元素相加） */
export const TEMB_BROADCAST: Mat = Array.from({ length: SD.nImg }, () => TEMB[0].slice());

/** ᾱ 调度表（演示只取 4 个位置：T → 0） */
export const ALPHA_BAR = [0.0335, 0.29, 0.72, 1].map((v, i) => (i === 0 ? 0.0335 : v));

export { matmul, softmaxRows, transpose };
