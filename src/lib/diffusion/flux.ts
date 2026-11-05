/**
 * FLUX.1 的下钻动画：双流 block、单流 block、整流流采样。
 *
 * 与 SD1.5（`./unet.ts`）最大的结构差别，也是这三段要讲清楚的三件事：
 *
 *   ① **两条流**：文本 token 与图像 patch 各自保持自己的权重、各自的归一化，
 *      只在注意力的那一瞬间拼起来做一次联合 softmax；
 *   ② **单流**：38 个块直接把两条流并成一条序列（文本 token 一路跟着图像走），
 *      从此只有一套权重、一次注意力；
 *   ③ **整流流**：模型不再预测噪声 ε，而是预测「从 x₀ 指向 ε 的速度 v」，
 *      采样就是沿着 v 走一小步（Euler），不需要 DDIM 那套 ᾱ 表。
 *
 * 缩放口径与 SD 一致（见 `./sd.ts` 头注）：图像 4 个 patch token、文本 6 个 token、
 * 隐藏维 8。拼起来的联合序列是 10 个 token，正好让 `q·kᵀ` 的 10×10 矩阵
 * 每格 32px —— 再大就跌破 `MIN_TEXT_CELL = 20` 那条红线。
 */
import { matAdd, matmul, mulberry32, randMat, silu, softmaxRows, transpose } from '$lib/core/mat';
import type { Mat } from '$lib/core/mat';
import type { Step } from '$lib/core/types';
import { ref } from './sd';

/** 教学缩放后的尺寸 */
export const FX = {
	/** 图像 token 数（真实 4096 = 64×64 个 patch） */
	nI: 4,
	/** 文本 token 数（真实 512，T5 上限） */
	nT: 6,
	/** 隐藏维（真实 3072） */
	d: 8,
	/** 采样步数（真实 dev 50 / schnell 4） */
	T: 3,
	/** 时间步偏移（真实 dev = 3.0；schnell 用同一套调度） */
	shift: 3.0
} as const;

/** 联合序列长度：文本在前、图像在后 */
export const N_JOINT = FX.nT + FX.nI;

/** 真实尺寸：每个矩阵都标「真实 [h × w] · 缩小 N×」 */
export const REAL_FX = {
	/** 文本 token 矩阵：512 × 3072 */
	txt: [512, 3072] as [number, number],
	/** 图像 token 矩阵（已经在 transformer 里，patchify + img_in 之后）：4096 × 3072 */
	img: [4096, 3072] as [number, number],
	/**
	 * 真·潜变量：16 通道 × 128×128 = 16384 个位置。采样与解码都在这套坐标系里，
	 * 不是 transformer 内部的 3072 宽（那是 patchify + img_in 之后）。
	 */
	latent: [16384, 16] as [number, number],
	/** 拼起来的联合序列：4608 × 3072 */
	joint: [4608, 3072] as [number, number],
	/** 联合注意力的分数矩阵：4608 × 4608 */
	scores: [4608, 4608] as [number, number],
	/** 权重矩阵：3072 × 3072 */
	weight: [3072, 3072] as [number, number],
	/** 调制向量：一行 3072 */
	vec: [1, 3072] as [number, number]
};

// ── 权重（固定种子，刷新不变）────────────────────────────────
const rnd = mulberry32(20241104);

const WX = {
	/** 文本流与图像流的输入（已过 adaLN 之前的样子） */
	xTxt: randMat(FX.nT, FX.d, rnd, 0.9),
	xImg: randMat(FX.nI, FX.d, rnd, 0.9),
	/** temb → 调制向量（shift / scale / gate 的来源） */
	mod: randMat(1, FX.d, rnd, 0.5),
	modMlp: randMat(FX.d, FX.d, rnd, 0.4),
	/** 两条流各自的 q / k / v 权重（双流的关键：不共享） */
	wqT: randMat(FX.d, FX.d, rnd),
	wqI: randMat(FX.d, FX.d, rnd),
	wkT: randMat(FX.d, FX.d, rnd),
	wkI: randMat(FX.d, FX.d, rnd),
	wvT: randMat(FX.d, FX.d, rnd),
	wvI: randMat(FX.d, FX.d, rnd),
	/** 两条流各自的 MLP */
	mlpT: randMat(FX.d, FX.d, rnd),
	mlpI: randMat(FX.d, FX.d, rnd),
	/** 单流 block 只用一套权重 */
	wq: randMat(FX.d, FX.d, rnd),
	wk: randMat(FX.d, FX.d, rnd),
	wv: randMat(FX.d, FX.d, rnd),
	mlp: randMat(FX.d, FX.d, rnd),
	/** 采样的 x_t 与时间（t 取 0.6：噪声还占六成） */
	xt: randMat(FX.nI, FX.d, rnd, 0.9)
};

/** 当前演示的时间步 */
export const FX_T = 0.6;

/** 正弦时间编码（真实维度 3072，这里 8 维） */
export const FX_SIN: Mat = [
	Array.from({ length: FX.d }, (_, i) => Math.sin(FX_T * Math.pow(1000, i / FX.d)))
];

/** temb = SiLU(sin(t)·W) */
export const FX_TEMB: Mat = matmul(FX_SIN, WX.modMlp).map((r) => r.map(silu));

/**
 * adaLN：`y = x·(1 + scale) + shift`。
 *
 * 真实实现里 shift / scale / gate 是三个 3072 维向量（由 temb 线性投影得到，
 * 双流 block 每条流 6 组、单流 1 组）；这里把它们压成一个 8 维调制向量，
 * 只用它的两段分别充当 shift 与 scale —— 结构保真、维度缩小。
 */
function adaLN(x: Mat, mod: Mat): Mat {
	const m = mod[0];
	return x.map((row) => row.map((v, j) => v * (1 + 0.3 * m[j]) + 0.2 * m[(j + 2) % FX.d]));
}

/** 缩放点积注意力的分数 */
function scaled(s: Mat): Mat {
	const k = Math.sqrt(FX.d);
	return s.map((r) => r.map((v) => v / k));
}

// ── 双流 block ───────────────────────────────────────────────
/** 双流 block 计算出来的中间量（导出给 poster 的断言核对形状用） */
export function doubleBlock(): {
	xTxt: Mat;
	xImg: Mat;
	nTxt: Mat;
	nImg: Mat;
	qTxt: Mat;
	qImg: Mat;
	qJoint: Mat;
	scores: Mat;
	probs: Mat;
	out: Mat;
	outTxt: Mat;
	outImg: Mat;
	hTxt: Mat;
	hImg: Mat;
	resTxt: Mat;
	resImg: Mat;
} {
	const mod = FX_TEMB;
	const nTxt = adaLN(WX.xTxt, mod);
	const nImg = adaLN(WX.xImg, mod);

	const qTxt = matmul(nTxt, WX.wqT);
	const qImg = matmul(nImg, WX.wqI);
	const kJoint = [...matmul(nTxt, WX.wkT), ...matmul(nImg, WX.wkI)];
	const vJoint = [...matmul(nTxt, WX.wvT), ...matmul(nImg, WX.wvI)];
	const qJoint = [...qTxt, ...qImg];

	const scores = scaled(matmul(qJoint, transpose(kJoint)));
	const probs = softmaxRows(scores);
	const out = matmul(probs, vJoint);

	const outTxt = out.slice(0, FX.nT);
	const outImg = out.slice(FX.nT);
	const hTxt = matmul(outTxt, WX.mlpT);
	const hImg = matmul(outImg, WX.mlpI);

	return {
		xTxt: WX.xTxt,
		xImg: WX.xImg,
		nTxt,
		nImg,
		qTxt,
		qImg,
		qJoint,
		scores,
		probs,
		out,
		outTxt,
		outImg,
		hTxt,
		hImg,
		resTxt: matAdd(hTxt, WX.xTxt),
		resImg: matAdd(hImg, WX.xImg)
	};
}

export function buildDoubleSteps(): Step[] {
	const d = doubleBlock();

	return [
		{
			id: 'dbl-time',
			kind: 'PROJECT',
			label: `时间步 t = ${FX_T} 先变成正弦编码，再经一层线性 + SiLU 得到 temb。双流 block 里 temb 不是"加"到特征上，而是**用来生成一组 (shift, scale, gate)**——调制的是归一化的输出，不是残差流本身。`,
			formula: '\\mathrm{temb} = \\mathrm{SiLU}(W\\sin(t))',
			tensors: [
				{
					name: 'dbl-sin',
					kind: 'row',
					shape: [FX.d],
					data: FX_SIN[0],
					label: '正弦编码：不同频率的 sin，位置越靠后频率越低'
				},
				{
					name: 'dbl-temb-tf',
					kind: 'transform',
					shape: [1, FX.d],
					op: 'MLP',
					opFormula: '\\mathrm{temb} = \\mathrm{SiLU}(W_t\\sin(t))',
					input: ref('dbl-sin-mat', FX_SIN, REAL_FX.vec, { label: '正弦编码' }),
					output: ref('dbl-temb', FX_TEMB, REAL_FX.vec, { label: 'temb：每个 block 都会再投影一次成 6 组调制' })
				}
			]
		},
		{
			id: 'dbl-mod',
			kind: 'PROJECT',
			label: '调制向量 temb 在这里被投影成 (shift, scale, gate)。双流 block 的两条流各有一套——所以"文本侧的时间信息"和"图像侧的时间信息"是两个不同的向量，只是同源。一个 block 实际要 6 组（注意力与 MLP 各一套 shift / scale / gate），这里画的是其中一组、3072 维。',
			formula: '\\gamma, \\beta = W_\\gamma\\,\\mathrm{temb},\\; W_\\beta\\,\\mathrm{temb}',
			tensors: [
				{
					name: 'dbl-mod-tf',
					kind: 'transform',
					shape: [1, FX.d],
					op: 'shift / scale',
					opFormula: 'x \\leftarrow x\\,(1+\\gamma) + \\beta',
					input: ref('dbl-temb-in', FX_TEMB, REAL_FX.vec, { label: 'temb' }),
					output: ref('dbl-mod', WX.mod, REAL_FX.vec, { label: '调制向量（放大/平移的系数）' })
				}
			]
		},
		{
			id: 'dbl-norm',
			kind: 'ACT',
			label: '两条流各自做一次 adaLN：先归一化，再用各自的 shift/scale 拉回来。同一个 block 里，文本 512 行与图像 4096 行是**分别**归一化的——这正是"双流"的含义。',
			formula: '\\hat{x} = \\mathrm{Norm}(x)\\,(1+\\gamma) + \\beta',
			tensors: [
				{
					name: 'dbl-norm-txt',
					kind: 'transform',
					row: 1,
					parallel: true,
					group: 'txt',
					shape: [FX.nT, FX.d],
					op: 'adaLN',
					input: ref('dbl-x-txt', WX.xTxt, REAL_FX.txt, { label: '文本流输入' }),
					output: ref('dbl-n-txt', d.nTxt, REAL_FX.txt)
				},
				{
					name: 'dbl-norm-img',
					kind: 'transform',
					row: 1,
					parallel: true,
					group: 'img',
					shape: [FX.nI, FX.d],
					op: 'adaLN',
					input: ref('dbl-x-img', WX.xImg, REAL_FX.img, { label: '图像流输入' }),
					output: ref('dbl-n-img', d.nImg, REAL_FX.img)
				}
			]
		},
		{
			id: 'dbl-proj',
			kind: 'MATMUL',
			label: '两条流用自己的权重投影出 q（k、v 同理，各有一套权重，互不共享）。这一步之后两条流仍然分开——真正的"联合"发生在下一步把 token 拼起来的时候。',
			formula: 'q = x\\,W_q',
			tensors: [
				{
					name: 'dbl-proj-txt',
					kind: 'matmul',
					row: 1,
					parallel: true,
					group: 'txt',
					shape: [FX.nT, FX.d],
					a: ref('dbl-n-txt', d.nTxt, REAL_FX.txt),
					b: ref('dbl-wq-txt', WX.wqT, REAL_FX.weight, { label: '文本流的 W_q' }),
					out: ref('dbl-q-txt', d.qTxt, REAL_FX.txt)
				},
				{
					name: 'dbl-proj-img',
					kind: 'matmul',
					row: 1,
					parallel: true,
					group: 'img',
					shape: [FX.nI, FX.d],
					a: ref('dbl-n-img', d.nImg, REAL_FX.img),
					b: ref('dbl-wq-img', WX.wqI, REAL_FX.weight, { label: '图像流的 W_q' }),
					out: ref('dbl-q-img', d.qImg, REAL_FX.img)
				}
			]
		},
		{
			id: 'dbl-cat',
			kind: 'CONCAT',
			label: 'q 按 token 拼成一条 10 行的序列（文本 6 行在前、图像 4 行在后）。k、v 也按同样方式拼——注意这不是"两条流各自 softmax 再取平均"，而是 10 个 token 一起竞争同一份概率。',
			formula: 'q = [\\,q_{txt};\\; q_{img}\\,]',
			tensors: [
				{
					name: 'dbl-cat-cc',
					kind: 'concat',
					shape: [N_JOINT, FX.d],
					parts: [ref('dbl-q-txt', d.qTxt, REAL_FX.txt), ref('dbl-q-img', d.qImg, REAL_FX.img)],
					result: ref('dbl-q-joint', d.qJoint, REAL_FX.joint, { label: '联合查询：10 个 token' })
				}
			]
		},
		{
			id: 'dbl-qk',
			kind: 'MATMUL',
			label: '联合注意力的分数矩阵是 10 × 10：行是"谁在看"，列是"看谁"。左上 6×6 是文本看文本，右下 4×4 是图像看图像，两块交叉区域才是**文本与图像互相看见**的地方——双流 block 的全部意义就在这两块。',
			formula: 'S = \\frac{q k^{\\top}}{\\sqrt{d}}',
			tensors: [
				{
					name: 'dbl-qk-mm',
					kind: 'matmul',
					shape: [N_JOINT, N_JOINT],
					a: ref('dbl-q-joint', d.qJoint, REAL_FX.joint),
					b: ref('dbl-k-joint-t', transpose([...matmul(d.nTxt, WX.wkT), ...matmul(d.nImg, WX.wkI)]), [3072, 4608], {
						label: 'kᵀ（同样拼成 10 行再转置）'
					}),
					out: ref('dbl-scores', d.scores, REAL_FX.scores)
				}
			]
		},
		{
			id: 'dbl-sm',
			kind: 'SOFTMAX',
			label: 'softmax 是**按行**做的：每个 query 把自己对 10 个 token 的分数归一化成概率。所以图像 token 的注意力里天然含有一部分分给文本——它不需要"查询文本表"，联合注意力已经替它查过了。',
			formula: 'P_{ij} = \\frac{e^{S_{ij}}}{\\sum_j e^{S_{ij}}}',
			tensors: [
				{
					name: 'dbl-sm-tf',
					kind: 'transform',
					shape: [N_JOINT, N_JOINT],
					op: 'softmax',
					opFormula: 'P = \\mathrm{softmax}_{j}(S)',
					input: ref('dbl-scores', d.scores, REAL_FX.scores),
					output: ref('dbl-probs', d.probs, REAL_FX.scores, { label: '每行和为 1 的注意力权重' })
				}
			]
		},
		{
			id: 'dbl-av',
			kind: 'MATMUL',
			label: '用概率去加权求和 v：每个 token 的输出都是 10 个 value 向量的凸组合，其中来自另一条流的分量也算了进去。形状回到 10 × 8，但内容已经混过了。',
			formula: 'O = P\\,v',
			tensors: [
				{
					name: 'dbl-av-mm',
					kind: 'matmul',
					shape: [N_JOINT, FX.d],
					a: ref('dbl-probs', d.probs, REAL_FX.scores),
					b: ref('dbl-v-joint', [...matmul(d.nTxt, WX.wvT), ...matmul(d.nImg, WX.wvI)], REAL_FX.joint, {
						label: 'v（两条流拼起来）'
					}),
					out: ref('dbl-attn-out', d.out, REAL_FX.joint)
				}
			]
		},
		{
			id: 'dbl-split',
			kind: 'SELECT',
			label: '注意力算完就把序列**拆回两条流**：前 6 行还给文本、后 4 行还给图像。之后的 MLP、残差、以及下一个 block 的归一化，两条流又各自独立——联合只发生在注意力这一处。',
			formula: 'O_{txt} = O[0{:}512],\\quad O_{img} = O[512{:}]',
			tensors: [
				{
					name: 'dbl-split-mx',
					kind: 'matrix',
					shape: [N_JOINT, FX.d],
					data: d.out,
					title: 'O（前 6 行文本 / 后 4 行图像）',
					overview: 'O',
					highlightRows: [0, FX.nT - 1],
					animated: true
				}
			]
		},
		{
			id: 'dbl-mlp',
			kind: 'PROJECT',
			label: '两条流各自过自己的 MLP（FFN）。在双流 block 里文本侧与图像侧的 FFN 是两套参数——这也是一道成本：19 个双流 block 等于各养 19 个文本 FFN 与 19 个图像 FFN。',
			formula: 'h = \\mathrm{MLP}(O)',
			tensors: [
				{
					name: 'dbl-mlp-txt',
					kind: 'transform',
					row: 1,
					parallel: true,
					group: 'txt',
					shape: [FX.nT, FX.d],
					op: 'MLP',
					input: ref('dbl-o-txt', d.outTxt, REAL_FX.txt, { label: '拆回来的文本侧输出' }),
					output: ref('dbl-h-txt', d.hTxt, REAL_FX.txt)
				},
				{
					name: 'dbl-mlp-img',
					kind: 'transform',
					row: 1,
					parallel: true,
					group: 'img',
					shape: [FX.nI, FX.d],
					op: 'MLP',
					input: ref('dbl-o-img', d.outImg, REAL_FX.img, { label: '拆回来的图像侧输出' }),
					output: ref('dbl-h-img', d.hImg, REAL_FX.img)
				}
			]
		},
		{
			id: 'dbl-out',
			kind: 'ADD',
			label: '两条流各加一条残差（输入的 x 原封不动加回来），block 结束。19 个这样的 block 叠完后，序列进入"单流"阶段——那时两条流才真正被永久地缝在一起。',
			formula: 'x \\leftarrow x + \\mathrm{MLP}(O)',
			tensors: [
				{
					name: 'dbl-out-txt',
					kind: 'ewise',
					row: 1,
					parallel: true,
					group: 'txt',
					shape: [FX.nT, FX.d],
					a: ref('dbl-x-txt', WX.xTxt, REAL_FX.txt, { label: '文本流输入' }),
					b: ref('dbl-h-txt', d.hTxt, REAL_FX.txt),
					out: ref('dbl-res-txt', d.resTxt, REAL_FX.txt),
					op: '+'
				},
				{
					name: 'dbl-out-img',
					kind: 'ewise',
					row: 1,
					parallel: true,
					group: 'img',
					shape: [FX.nI, FX.d],
					a: ref('dbl-x-img', WX.xImg, REAL_FX.img, { label: '图像流输入' }),
					b: ref('dbl-h-img', d.hImg, REAL_FX.img),
					out: ref('dbl-res-img', d.resImg, REAL_FX.img),
					op: '+'
				}
			]
		}
	];
}

// ── 单流 block ───────────────────────────────────────────────
export function singleBlock(): {
	xJoint: Mat;
	nJoint: Mat;
	q: Mat;
	scores: Mat;
	probs: Mat;
	attn: Mat;
	mlp: Mat;
	res: Mat;
} {
	const xJoint = [...WX.xTxt, ...WX.xImg];
	const nJoint = adaLN(xJoint, FX_TEMB);
	const q = matmul(nJoint, WX.wq);
	const kJoint = matmul(nJoint, WX.wk);
	const vJoint = matmul(nJoint, WX.wv);
	const scores = scaled(matmul(q, transpose(kJoint)));
	const probs = softmaxRows(scores);
	const attn = matmul(probs, vJoint);
	const hMlp = matmul(attn, WX.mlp);
	return { xJoint, nJoint, q, scores, probs, attn, mlp: hMlp, res: matAdd(hMlp, xJoint) };
}

export function buildSingleSteps(): Step[] {
	const s = singleBlock();

	return [
		{
			id: 'sgl-cat',
			kind: 'CONCAT',
			label: '单流 block 一上来就把文本 token 与图像 token 拼成**一条**序列（真实是 4608 行），此后不再拆开。这正是它与 SD3 的区别：SD3 的双流贯穿全程，FLUX 在 19 个双流 block 之后就永久并成一条；此后文本不再"作为条件被查询"，而是和图像平起平坐地一起被算。',
			formula: 'x = [\\,x_{txt};\\; x_{img}\\,]',
			tensors: [
				{
					name: 'sgl-cat-cc',
					kind: 'concat',
					shape: [N_JOINT, FX.d],
					parts: [ref('sgl-x-txt', WX.xTxt, REAL_FX.txt, { label: '文本 token' }), ref('sgl-x-img', WX.xImg, REAL_FX.img, { label: '图像 token' })],
					result: ref('sgl-x-joint', s.xJoint, REAL_FX.joint, { label: '一条序列：10 个 token' })
				}
			]
		},
		{
			id: 'sgl-norm',
			kind: 'ACT',
			label: '只有一套归一化：整条序列（文本 + 图像）一起做 adaLN。双流那套"两条流各归一化"到这里结束了——参数从 2 份变成 1 份——这是同样的 12B 还能再叠 38 层的前提。',
			formula: '\\hat{x} = \\mathrm{Norm}(x)\\,(1+\\gamma)+\\beta',
			tensors: [
				{
					name: 'sgl-norm-tf',
					kind: 'transform',
					shape: [N_JOINT, FX.d],
					op: 'adaLN',
					input: ref('sgl-x-joint', s.xJoint, REAL_FX.joint),
					output: ref('sgl-n-joint', s.nJoint, REAL_FX.joint)
				}
			]
		},
		{
			id: 'sgl-proj',
			kind: 'MATMUL',
			label: '一次投影出 q（k、v 同构）。单流 block 里没有"文本权重 / 图像权重"之分，10 行过的是同一个矩阵。',
			formula: 'q = \\hat{x}\\,W_q',
			tensors: [
				{
					name: 'sgl-proj-mm',
					kind: 'matmul',
					shape: [N_JOINT, FX.d],
					a: ref('sgl-n-joint', s.nJoint, REAL_FX.joint),
					b: ref('sgl-wq', WX.wq, REAL_FX.weight),
					out: ref('sgl-q', s.q, REAL_FX.joint)
				}
			]
		},
		{
			id: 'sgl-qk',
			kind: 'MATMUL',
			label: '联合注意力的形状与双流完全一样（10 × 10），差别只在权重来源：这里是同一套 W，双流那边是两套拼起来的。',
			formula: 'S = \\frac{q k^{\\top}}{\\sqrt{d}}',
			tensors: [
				{
					name: 'sgl-qk-mm',
					kind: 'matmul',
					shape: [N_JOINT, N_JOINT],
					a: ref('sgl-q', s.q, REAL_FX.joint),
					b: ref('sgl-k-t', transpose(matmul(s.nJoint, WX.wk)), [3072, 4608]),
					out: ref('sgl-scores', s.scores, REAL_FX.scores)
				}
			]
		},
		{
			id: 'sgl-sm',
			kind: 'SOFTMAX',
			label: '同样的按行 softmax。因为文本 token 就在序列里，图像 token 的每一行概率都会分一部分给文本——文本条件从"外部输入"变成了"序列里的邻居"。',
			formula: 'P_{ij} = \\frac{e^{S_{ij}}}{\\sum_j e^{S_{ij}}}',
			tensors: [
				{
					name: 'sgl-sm-tf',
					kind: 'transform',
					shape: [N_JOINT, N_JOINT],
					op: 'softmax',
					input: ref('sgl-scores', s.scores, REAL_FX.scores),
					output: ref('sgl-probs', s.probs, REAL_FX.scores)
				}
			]
		},
		{
			id: 'sgl-av',
			kind: 'MATMUL',
			label: '加权求和 v，得到 10 行的注意力输出——文本行与图像行都在里面，谁也没被"用完就丢"。',
			formula: 'O = P\\,v',
			tensors: [
				{
					name: 'sgl-av-mm',
					kind: 'matmul',
					shape: [N_JOINT, FX.d],
					a: ref('sgl-probs', s.probs, REAL_FX.scores),
					b: ref('sgl-v-joint', matmul(s.nJoint, WX.wv), REAL_FX.joint),
					out: ref('sgl-attn-out', s.attn, REAL_FX.joint)
				}
			]
		},
		{
			id: 'sgl-mlp',
			kind: 'PROJECT',
			label: '一个 MLP 覆盖全部 10 行。单流 block 只有一次注意力 + 一次 FFN，比双流少一半的参数动作，所以同样的 12B 能叠 38 层。',
			formula: 'h = \\mathrm{MLP}(O)',
			tensors: [
				{
					name: 'sgl-mlp-tf',
					kind: 'transform',
					shape: [N_JOINT, FX.d],
					op: 'MLP',
					input: ref('sgl-attn-out', s.attn, REAL_FX.joint),
					output: ref('sgl-h', s.mlp, REAL_FX.joint)
				}
			]
		},
		{
			id: 'sgl-out',
			kind: 'ADD',
			label: '残差加回整条序列（10 行一起加），block 结束。38 个单流 block 之后，序列被拆开：图像行交给最后那层线性投影成速度 v，文本行丢弃。',
			formula: 'x \\leftarrow x + \\mathrm{MLP}(O)',
			tensors: [
				{
					name: 'sgl-out-sum',
					kind: 'sum',
					shape: [N_JOINT, FX.d],
					terms: [ref('sgl-x-joint', s.xJoint, REAL_FX.joint, { label: 'block 输入' }), ref('sgl-h', s.mlp, REAL_FX.joint, { label: 'MLP 输出' })],
					result: ref('sgl-res', s.res, REAL_FX.joint)
				}
			]
		}
	];
}

// ── 整流流采样 ───────────────────────────────────────────────
/** 沿速度场走一步（Euler）：`x ← x + Δt·v` */
export function flowSample(): { v: Mat; prev: Mat; x0: Mat; tSteps: number[]; tShifted: number[] } {
	const v = matmul(WX.xt, WX.wq);
	const dt = -1 / FX.T;
	const prev = WX.xt.map((row, i) => row.map((val, j) => val + dt * v[i][j]));
	const x0 = WX.xt.map((row, i) => row.map((val, j) => val - FX_T * v[i][j]));

	// 时间网格：t 从 1 走到 0；shift 把"几步花在低噪区"重新分配
	const tSteps = [1, 0.67, 0.33];
	const tShifted = tSteps.map((t) => (FX.shift * t) / (1 + (FX.shift - 1) * t));
	return { v, prev, x0, tSteps, tShifted };
}

export function buildFlowSteps(): Step[] {
	const f = flowSample();

	return [
		{
			id: 'flow-shift',
			kind: 'RESCALE',
			label: `采样前先决定"时间怎么走"。shift = ${FX.shift} 把均匀的 t 网格重新分布：同一个 Δt 在 t 接近 0 的那头被拉大、接近 1 的那头被压小，于是步数更多地落在噪声大的阶段。FLUX 的 dev 用 50 步、schnell 用 4 步，但共用这套调度。`,
			formula: "t' = \\frac{s\\,t}{1+(s-1)\\,t}",
			tensors: [
				{
					name: 'flow-t',
					kind: 'row',
					shape: [f.tSteps.length],
					data: f.tSteps,
					label: '均匀时间网格（t = 1 → 0）'
				},
				{
					name: 'flow-t-shift',
					kind: 'transform',
					shape: [1, f.tSteps.length],
					op: 'shift',
					opFormula: "t' = \\frac{s t}{1+(s-1) t}",
					input: ref('flow-t-in', [f.tSteps], [50], { label: '均匀网格' }),
					output: ref('flow-t-out', [f.tShifted], [50], { label: 'shift 之后的网格：同样的步数，分配更靠低噪区' })
				}
			]
		},
		{
			id: 'flow-v',
			kind: 'PROJECT',
			label: '整个 12B 模型每步只做一件事：吃 (xₜ, t, 文本) 吐出一个**速度** v。它不是噪声 ε，而是"从这个点往干净图走的方向与长度"——整流流的全部简化都在这里。',
			formula: 'v = \\mathrm{MMDiT}(x_t, t, c)',
			tensors: [
				{
					name: 'flow-v-tf',
					kind: 'transform',
					shape: [FX.nI, FX.d],
					op: 'MMDiT(·, t, c)',
					input: ref('flow-xt-in', WX.xt, REAL_FX.latent, { label: '本步的 xₜ' }),
					output: ref('flow-v-out', f.v, REAL_FX.latent, { label: '预测速度 v' })
				}
			]
		},
		{
			id: 'flow-euler',
			kind: 'RESCALE',
			label: `Euler 步：沿着 v 走 Δt。因为预测的是速度而不是噪声，这一步不需要 DDIM 那套 ᾱ 反推——直接把 x 平移一小段。Δt 是负数（t 在减小），所以是"往回走"。`,
			formula: 'x_{t-\\Delta t} = x_t + \\Delta t\\, v',
			tensors: [
				{
					name: 'flow-euler-tf',
					kind: 'transform',
					shape: [FX.nI, FX.d],
					op: 'x + Δt·v',
					opFormula: 'x_{t-\\Delta t} = x_t + \\Delta t\\,v',
					input: ref('flow-xt-in', WX.xt, REAL_FX.latent),
					output: ref('flow-xt-prev', f.prev, REAL_FX.latent, { label: '下一轮的 x（更干净一点）' })
				}
			]
		},
		{
			id: 'flow-x0',
			kind: 'RESCALE',
			label: '最后一步不需要"走"，直接沿速度反推干净图：整流流里 x₀ = xₜ − t·v 是一步到位的估计。图上真正被解码的就是它。',
			formula: 'x_0 = x_t - t\\,v',
			tensors: [
				{
					name: 'flow-x0-tf',
					kind: 'transform',
					shape: [FX.nI, FX.d],
					op: 'x − t·v',
					opFormula: 'x_0 = x_t - t\\,v',
					input: ref('flow-xt-in', WX.xt, REAL_FX.latent),
					output: ref('flow-x0-out', f.x0, REAL_FX.latent, { label: 'x₀：交给 VAE 解码的那张图' })
				}
			]
		}
	];
}

// ── VAE 解码（面板 ①）──────────────────────────────────────────
/**
 * 解码器的教学宽度：真实 16 通道进来、第一层升到 512，再逐级减半到 3。
 * 这里把 16 → 512 → 256 → 128 → 3 压成 8 → 8 → 6 → 3，token 数只演示一次 ×2（4 → 16），
 * 因为真实的 128×128 → 1024×1024 是三次 ×2，全部铺开格子会爆（45 列红线）。
 */
const VA_D = 8;
const vRnd = mulberry32(20241105);
const vLat = randMat(FX.nI, VA_D, vRnd, 0.8);
const vW1 = randMat(VA_D, VA_D, vRnd);
const vW2 = randMat(VA_D, 6, vRnd);
const vW3 = randMat(6, 3, vRnd);

/**
 * 最近邻 2× 上采样：每个 token 原样铺成 2×2 的方块，通道数不变。
 *
 * 潜变量的 4 个 token 是 2×2 的空间网格（a b / c d），×2 之后是
 *     a a b b
 *     a a b b
 *     c c d d
 *     c c d d
 * 所以逐行看是"每 2 行一组重复"，而不是连续 4 行一样。
 */
function up2(x: Mat, cols = 2): Mat {
	const out: Mat = [];
	const rows = Math.max(1, Math.floor(x.length / cols));
	for (let r = 0; r < rows; r++) {
		const line: Mat = [];
		for (let c = 0; c < cols; c++) {
			const cell = x[r * cols + c];
			for (let k = 0; k < 2; k++) line.push(cell.slice());
		}
		for (let k = 0; k < 2; k++) for (const cell of line) out.push(cell.slice());
	}
	return out;
}

/** 演示空间的宽度：16 个 token = 4×4 的像素网格 */
const CONV_W = 4;
/** 3×3 卷积核（非对称，这样 2×2 方块里的 4 个复制品才会取到不同的值） */
const CONV_K = [
	[0.02, 0.05, 0.01],
	[0.1, 0.55, 0.15],
	[0.03, 0.06, 0.03]
];

/**
 * 3×3 卷积：每个像素 = 它周围 8 个邻居按核加权 + 自己。
 *
 * 邻域必须是二维的（左右 + 上下）：2×2 方块里 4 个复制品的差别只在"位置"，
 * 位置只能靠二维邻域体现。
 */
function conv3(x: Mat, w = CONV_W): Mat {
	const h = Math.max(1, Math.round(x.length / w));
	const at = (r: number, c: number) =>
		x[Math.min(h - 1, Math.max(0, r)) * w + Math.min(w - 1, Math.max(0, c))];
	return x.map((row, i) => {
		const r = Math.floor(i / w);
		const c = i % w;
		return row.map((_, j) => {
			let sum = 0;
			for (let dr = -1; dr <= 1; dr++)
				for (let dc = -1; dc <= 1; dc++) sum += CONV_K[dr + 1][dc + 1] * at(r + dr, c + dc)[j];
			return sum;
		});
	});
}

export function vaeDecode(): { lat: Mat; c1: Mat; up: Mat; mix: Mat; c2: Mat; rgb: Mat } {
	const c1 = matmul(vLat, vW1);
	const up = up2(c1);
	const mix = conv3(up);
	const c2 = matmul(mix, vW2);
	const rgb = matmul(c2, vW3);
	return { lat: vLat, c1, up, mix, c2, rgb };
}

export function buildVaeSteps(): Step[] {
	const v = vaeDecode();

	return [
		{
			id: 'vae-in',
			kind: 'MATMUL',
			label:
				'解码器第一层不是上采样，而是一次 3×3 卷积：把 16 通道升上去（真实 16 → 512）。扩散模型把这条通道轴当"细节仓库"，升通道就是先把仓库打开。',
			formula: 'h = \\mathrm{conv}_{3\\times3}(z)',
			tensors: [
				{
					name: 'vae-conv1',
					kind: 'matmul',
					shape: [FX.nI, VA_D],
					a: ref('vae-z', v.lat, [16384, 16], { label: '潜变量 z：16 通道、128×128' }),
					b: ref('vae-w1', vW1, [16, 512], { label: '卷积核（这里只画当前 token 那一列）' }),
					out: ref('vae-h1', v.c1, [16384, 512], { label: '升维后：512 通道' })
				}
			]
		},
		{
			id: 'vae-up1',
			kind: 'RESCALE',
			label:
				'上采样不"插值"：每个 token 原样铺成 2×2 的方块，空间就 ×2 了——所以逐行看是"每 2 行一组重复"，不是连续 4 行一样。紧随其后的 3×3 卷积才让这 4 个复制品互相看、各自长出不同的值——复制是为了变清晰。',
			formula: '\\mathrm{up}_{2}(h)\\ \\Rightarrow\\ h \\in \\mathbb{R}^{4n \\times d}',
			tensors: [
				{
					name: 'vae-up1-tf',
					kind: 'transform',
					shape: [FX.nI * 4, VA_D],
					op: '最近邻 ×2（每个 token → 2×2 方块）',
					opFormula: 'h_{2r+p,\\,2c+q} = h_{r,c}',
					input: ref('vae-up1-in', v.c1, [16384, 512]),
					output: ref('vae-up1-out', v.up, [65536, 512], { label: '空间 ×2：16384 → 65536 个位置' })
				}
			]
		},
		{
			id: 'vae-conv',
			kind: 'RESCALE',
			label:
				'最近邻复制不产生新信息——上采样刚做完时，2×2 方块里的 4 个像素是**一模一样的颜色**（一张马赛克）。真正让它们不同的是紧跟的 3×3 卷积：每个像素把邻居混进来，权重取决于它站在方块里的位置。这一页看的就是复制品开始分道扬镳。',
			formula: 'h_i \\leftarrow 0.6\\,h_i + 0.3\\,h_{i-1} + 0.1\\,h_{i+1}',
			tensors: [
				{
					name: 'vae-conv-mix',
					kind: 'transform',
					shape: [FX.nI * 4, VA_D],
					op: '3×3 卷积（每个像素看周围 8 个邻居）',
					opFormula: 'h_i \\leftarrow 0.6\\,h_i + 0.3\\,h_{i-1} + 0.1\\,h_{i+1}',
					input: ref('vae-conv-in', v.up, [65536, 512], { label: '上采样刚做完：方块内仍然一模一样' }),
					output: ref('vae-mix', v.mix, [65536, 512], { label: '混过邻域：方块里出现了差异' })
				}
			]
		},
		{
			id: 'vae-up2',
			kind: 'MATMUL',
			label:
				'每一级上采样都跟着一次卷积，通道同时减半（真实 512 → 256 → 128）。所以解码器是"空间变大、通道变小"的一条斜坡，和编码器严格对称。上一步已经混过邻域，这一步只负责把通道减半——所以方块里的差异被保留下来，并沿着通道继续被重塑。',
			formula: 'h \\leftarrow \\mathrm{SiLU}(\\mathrm{GN}(\\mathrm{conv}_{3\\times3}(h)))',
			tensors: [
				{
					name: 'vae-conv2',
					kind: 'matmul',
					shape: [FX.nI * 4, 6],
					a: ref('vae-h2', v.mix, [65536, 512], { label: '混完邻域、准备降通道' }),
					b: ref('vae-w2', vW2, [512, 256], { label: '通道减半的那层卷积' }),
					out: ref('vae-h3', v.c2, [65536, 256], { label: '通道 512 → 256' })
				}
			]
		},
		{
			id: 'vae-rgb',
			kind: 'MATMUL',
			label:
				'最后一级卷积把通道压到 3 —— 这一步之后才第一次出现"像素"，16 通道里存的东西被完整地撑开了。本页只展开一次 ×2（真实要三次），所以矩阵停在 256×256；真实解码器的终点是 1024×1024。',
			formula: '\\mathrm{RGB} = \\mathrm{conv}_{3\\times3}(h)',
			tensors: [
				{
					name: 'vae-out',
					kind: 'matmul',
					shape: [FX.nI * 4, 3],
					a: ref('vae-h4', v.c2, [65536, 256]),
					b: ref('vae-w3', vW3, [256, 3], { label: '最后一层：3 个输出通道' }),
					out: ref('vae-rgb', v.rgb, [65536, 3], { label: 'RGB：可以显示的图像了' })
				}
			]
		}
	];
}

// ── 两个文本编码器（面板 ⑤）────────────────────────────────────
/** 词表 / token（复用 SD 那套 12 词小词表的口径） */
const tRnd = mulberry32(20241106);
const W_VOCAB = randMat(12, FX.d, tRnd, 0.9);
const PROMPT_IDS = [3, 7, 1, 9, 4, 0];
const wT5 = randMat(FX.d, FX.d, tRnd);
const wTxtIn = randMat(FX.d, FX.d, tRnd, 0.7);
const wClip = randMat(FX.d, FX.d, tRnd);
const CLIP_POOL_W = randMat(FX.d, FX.d, tRnd, 0.6);

export function textEncode(): {
	tok: Mat;
	t5: Mat;
	txt: Mat;
	clip: Mat;
	pool: Mat;
	mod: Mat;
} {
	const tok = PROMPT_IDS.map((i) => W_VOCAB[i].slice());
	const t5 = matmul(tok, wT5).map((r) => r.map(silu));
	const txt = matmul(t5, wTxtIn);
	const clip = matmul(tok, wClip).map((r) => r.map(silu));
	// CLIP 只留一个全局向量（真实实现取 EOS 那一位 / 整句池化）
	const pool = [matmul([clip[0]], CLIP_POOL_W)[0]];
	const mod = [[...FX_TEMB[0], ...pool[0]]];
	return { tok, t5, txt, clip, pool, mod };
}

export function buildTextSteps(): Step[] {
	const t = textEncode();

	return [
		{
			id: 'txt-tok',
			kind: 'LOAD',
			label: 'prompt 先被切成 token，再去词表里查成向量。两个编码器吃的是同一串 id —— 分歧从这里之后才开始。',
			formula: 'x_i = W_{\\mathrm{vocab}}[\\mathrm{id}_i]',
			tensors: [
				{
					name: 'txt-tok-lookup',
					kind: 'lookup',
					shape: [FX.nT, FX.d],
					keyName: 'token id',
					table: ref('txt-vocab', W_VOCAB, [32128, 4096], { label: '词表（真实 32128 词）' }),
					keys: PROMPT_IDS,
					rows: t.tok.slice(),
					result: ref('txt-tok', t.tok, [512, 3072])
				}
			]
		},
		{
			id: 'txt-t5',
			kind: 'ACT',
			label:
				'T5 走序列：24 层里每个 token 都能看见其余 511 个 token（自注意力 + FFN），所以它理解整句的语法结构。这一路的产物是**512 × 4096 的 token 矩阵**，会一路跟着图像走。',
			formula: 'h = \\mathrm{T5}_{24}(x)',
			tensors: [
				{
					name: 'txt-t5-tf',
					kind: 'transform',
					shape: [FX.nT, FX.d],
					op: '24 层：self-attn + FFN',
					opFormula: 'h \\leftarrow h + \\mathrm{Attn}(h),\\ h \\leftarrow h + \\mathrm{FFN}(h)',
					input: ref('txt-t5-in', t.tok, [512, 4096]),
					output: ref('txt-t5-out', t.t5, [512, 4096], { label: '每个 token 一个 4096 维表示' })
				}
			]
		},
		{
			id: 'txt-proj',
			kind: 'PROJECT',
			label:
				'txt_in 把 4096 维投影到 Transformer 的 3072 维。投影之后文本就以"序列里的若干行"的身份进入主干 —— 它不再是外部条件，而是序列的一部分。',
			formula: 'c = h\\,W_{\\mathrm{txt\\_in}}',
			tensors: [
				{
					name: 'txt-in-proj',
					kind: 'matmul',
					shape: [FX.nT, FX.d],
					a: ref('txt-in-h', t.t5, [512, 4096]),
					b: ref('txt-in-w', wTxtIn, [4096, 3072], { label: 'txt_in：4096 → 3072' }),
					out: ref('txt-in-out', t.txt, [512, 3072], { label: '进主干的文本 token' })
				}
			]
		},
		{
			id: 'txt-clip',
			kind: 'ACT',
			label:
				'CLIP 走另一条：12 层、77 个 token，但它**只交出一个向量**。这一路算的是"整句话大概在说什么"，不参与 token 级的交叉注意力。',
			formula: 'g = \\mathrm{CLIP}_{12}(x)',
			tensors: [
				{
					name: 'txt-clip-tf',
					kind: 'transform',
					shape: [FX.nT, FX.d],
					op: '12 层 CLIP（77 token）',
					opFormula: 'g = \\mathrm{CLIP}(x)',
					input: ref('txt-clip-in', t.tok, [77, 768]),
					output: ref('txt-clip-out', t.clip, [77, 768], { label: 'CLIP 的逐 token 表示' })
				}
			]
		},
		{
			id: 'txt-pool',
			kind: 'SELECT',
			label:
				'池化：把 77 行压成 1 行。这一步是 FLUX 与 SD1.5 最本质的差别 —— SD1.5 的 CLIP 77 个 token 全都进交叉注意力，FLUX 的 CLIP 只剩这一行去调调制。',
			formula: 'p = g[\\mathrm{EOS}]',
			tensors: [
				{
					name: 'txt-pool-tf',
					kind: 'transform',
					shape: [1, FX.d],
					op: '取 EOS 位（整句池化）',
					opFormula: 'p = g_{\\mathrm{EOS}}',
					input: ref('txt-pool-in', t.clip, [77, 768]),
					output: ref('txt-pool-out', t.pool, [1, 768], { label: '一个 768 维的全局向量' })
				}
			]
		},
		{
			id: 'txt-mod',
			kind: 'CONCAT',
			label:
				'最后把它和 temb 拼在一起，得到调制向量 —— 也就是面板 ② 里那组 (shift, scale, gate) 的来源。文本于是同时以两种方式生效：**token 进序列，池化向量进调制**。',
			formula: 'm = [\\mathrm{temb};\\ p]',
			tensors: [
				{
					name: 'txt-mod-concat',
					kind: 'concat',
					shape: [1, FX.d * 2],
					parts: [
						ref('txt-mod-temb', FX_TEMB, [1, 3072], { label: 'temb：来自时间步 t' }),
						ref('txt-mod-pool', t.pool, [1, 768], { label: 'CLIP 池化向量' })
					],
					result: ref('txt-mod-out', t.mod, [1, 3840], { label: '调制向量（真实 3840 维）' })
				}
			]
		}
	];
}
