/**
 * FLUX.1 的总体架构图。
 *
 * 与 SD1.5（`./sd15.ts`）同一套语法、同一个渲染器，但讲的是另一件事：
 * SD 的主线是「UNet + CFG + DDIM」，FLUX 的主线是「双文本编码器 → 双流→单流
 * 的 Transformer → 整流流 Euler」。三处结构性差别都画成了独立面板：
 *
 *   ① VAE 是 16 通道（SD1.5 是 4 通道）
 *   ② Transformer 没有卷积与 U 形，只有 19 个双流 + 38 个单流 block
 *   ③ 采样不用 CFG、不用 ᾱ 表：模型预测速度 v，Euler 沿 v 走
 *
 * 坐标仍是手调的设计稿坐标（逻辑 1700×1560）。图例由 `Poster.svelte` 画在
 * `(width−610, height−270)`，所以右下角那块要留空。
 */
import type { PosterEdge, PosterNode, PosterPanel, PosterSpec, Tone } from '../types';

const W = 1700;
const H = 1560;
/** 主干列：左边缘 / 宽度 */
const SX = 150;
const SW = 320;

function main(
	id: string,
	y: number,
	title: string,
	sub: string,
	tone: Tone,
	extra: Partial<PosterNode> = {},
	h = 56
): PosterNode {
	return { id, title, sub, tone, x: SX, y, w: SW, h, ...extra };
}

interface ChainItem {
	text: string;
	sub?: string;
	tone?: Tone;
	/** 这一格代表哪几步动画（`Step.id`）：点了跳过去，播到它时自己亮 */
	picks?: string[];
	w?: number;
}

/** 面板里横向串起来的一排小框（左 → 右），相邻两框画一根短箭头 */
function chain(
	prefix: string,
	x: number,
	y: number,
	items: ChainItem[],
	opt: { w: number; h: number; gap: number; fs?: number }
): { cards: PosterNode[]; edges: PosterEdge[] } {
	const cards: PosterNode[] = items.map((it, i) => ({
		id: `${prefix}-${i}`,
		title: it.text,
		sub: it.sub,
		tone: it.tone ?? 'white',
		x: x + i * (opt.w + opt.gap),
		y,
		w: opt.w,
		h: opt.h,
		fontSize: opt.fs ?? 10,
		center: true,
		picks: it.picks
	}));
	const edges: PosterEdge[] = cards.slice(1).map((c, i) => ({
		from: cards[i].id,
		to: c.id,
		fromSide: 'r' as const,
		toSide: 'l' as const,
		arrow: true
	}));
	return { cards, edges };
}

/** 面板中心线：`row()` 用它把长短不齐的一行居中 */
const CX_DOUBLE = 1330; // ② 双流面板 x 1080 + w 500 / 2
const CX_SINGLE = 1330; // ③ 单流面板

function row(
	prefix: string,
	y: number,
	items: ChainItem[],
	opt: { h: number; gap: number; fs?: number; w?: number },
	cx = CX_DOUBLE
): { cards: PosterNode[]; edges: PosterEdge[] } {
	const widths = items.map((it) => it.w ?? opt.w ?? 90);
	const total = widths.reduce((a, b) => a + b, 0) + opt.gap * (items.length - 1);
	let x = Math.round(cx - total / 2);
	const cards: PosterNode[] = items.map((it, i) => {
		const card: PosterNode = {
			id: `${prefix}-${i}`,
			title: it.text,
			sub: it.sub,
			tone: it.tone ?? 'white',
			x,
			y,
			w: widths[i],
			h: opt.h,
			fontSize: opt.fs ?? 10,
			center: true,
			picks: it.picks
		};
		x += widths[i] + opt.gap;
		return card;
	});
	const edges: PosterEdge[] = cards.slice(1).map((c, i) => ({
		from: cards[i].id,
		to: c.id,
		fromSide: 'r' as const,
		toSide: 'l' as const,
		arrow: true
	}));
	return { cards, edges };
}

// ── 主干 ─────────────────────────────────────────────────────────
const nodes: PosterNode[] = [
	main('img', 110, '输出图像', '1024 × 1024 × 3', 'io'),
	main('vae', 196, 'VAE 解码器', '16ch → 3ch · 3 次 ×2 上采样', 'ffn', { drill: 'vae' }),
	main('x0', 282, 'x₀ 潜变量', '16 × 128 × 128', 'io'),

	// 循环体内部：一条链走到黑（x_t → 入口投影 → 19 双流 → 38 单流 → 出口投影 → 一步 Euler）
	main('euler', 412, 'Euler 步', 'xₜ₋dt = xₜ + Δt·v（每步一次前向）', 'ffn', { drill: 'flow' }, 62),
	main('final', 512, 'final_layer + unpatchify', 'adaLN 调制 3072 → 64，拼回 2×2 像素块', 'attn'),
	main('mmdit-s', 594, '38 × 单流 block', '文本与图像已合成一条 4608 行序列', 'attn', { drill: 'flux-single' }, 62),
	main('mmdit-d', 682, '19 × 双流 block', '两条流各自投影，只在 softmax 处合并', 'attn', { drill: 'flux-double' }, 62),
	main('inputs', 770, 'img_in / txt_in', 'patchify 2×2 → 3072；T5 4096 → 3072', 'io'),
	main('xt', 852, 'xₜ 潜变量', '16 × 128 × 128', 'io'),

	main('noisify', 962, '前向加噪（只在 t = 1 做一次）', 'xₜ = (1−t)·x₀ + t·ε', 'ffn'),
	main('eps', 1048, 'ε ~ N(0,1)（噪声输入）', '16 × 128 × 128', 'io'),

	main('prompt', 1390, 'prompt', '一句提示词', 'io'),
	main('tokenizer', 1304, 'Tokenizer', 'T5 SentencePiece + CLIP BPE', 'io'),
	main('enc', 1218, '双文本编码器', 'T5-XXL 4.7B + CLIP-L 123M', 'attn', { drill: 'text' }),
	main('txt', 1132, '文本 token + 池化', '512 × 4096 → 3072 · 池化 768', 'io')
];

// ── 面板 ①：VAE 解码器 ───────────────────────────────────────────
const vaeChain = chain(
	'fvae',
	1100,
	168,
	[
		{ text: '16×128×128', sub: '512ch' },
		{ text: '32×256×256', sub: '256ch' },
		{ text: '64×512×512', sub: '128ch' },
		{ text: '1024²×3', sub: 'RGB' }
	],
	{ w: 108, h: 46, gap: 8, fs: 10.5 }
);

/** ① 的每格对应解码器的一个阶段：升维卷积 → 上采样 → 再降通道 → 出 RGB */
vaeChain.cards[0].picks = ['vae-in'];
vaeChain.cards[1].picks = ['vae-up1', 'vae-conv'];
vaeChain.cards[2].picks = ['vae-up2'];
vaeChain.cards[3].picks = ['vae-rgb'];

const P_VAE: PosterPanel = {
	id: 'p-vae',
	title: '① VAE 解码器（16 通道 · 3 次 ×2 上采样）',
	x: 1080,
	y: 110,
	w: 500,
	h: 240,
	tone: 'ffn',
	drill: 'vae',
	cards: vaeChain.cards,
	notes: [
		'16 通道是 FLUX 与 SD1.5（4 通道）最容易被忽略的差别：通道越多，潜空间能存的细节越多，解码时的失真越小。',
		'解码与编码严格对称：每层最近邻 2× + 3×3 Conv + GroupNorm + SiLU，最后一层压回 3 通道。'
	]
};

// ── 面板 ②：双流 block ───────────────────────────────────────────
/**
 * 这一块要回答的问题是"双流到底双在哪"：
 * 归一化分开、q/k/v 权重分开、MLP 分开，**只有 softmax 那一处是合并的**。
 * 所以四段标签按"分开 → 合并 → 再分开"的节奏写。
 */
const rMod = row(
	'dbl-mod',
	452,
	[
		{ text: 't → temb', picks: ['dbl-time'] },
		{ text: 'shift/scale/gate ×2', picks: ['dbl-mod'] }
	],
	{ w: 210, h: 30, gap: 6, fs: 9.5 }
);
const rTxt = row(
	'dbl-txt',
	504,
	[
		{ text: 'x_txt 512×3072', picks: [] },
		{ text: 'adaLN', picks: ['dbl-norm'] },
		{ text: 'q k v = x·W_txt', picks: ['dbl-proj'] }
	],
	{ w: 140, h: 32, gap: 6, fs: 9.5 }
);
const rImg = row(
	'dbl-img',
	546,
	[
		{ text: 'x_img 4096×3072' },
		{ text: 'adaLN', picks: ['dbl-norm'] },
		{ text: 'q k v = x·W_img', picks: ['dbl-proj'] }
	],
	{ w: 140, h: 32, gap: 6, fs: 9.5 }
);
const rJoint = row(
	'dbl-joint',
	604,
	[
		{ text: '[q_txt; q_img]', picks: ['dbl-cat'] },
		{ text: 'softmax qkᵀ', picks: ['dbl-qk', 'dbl-sm'] },
		{ text: 'P · v', picks: ['dbl-av'] },
		{ text: '拆回两条流', picks: ['dbl-split'] }
	],
	{ w: 104, h: 34, gap: 6, fs: 9.5 }
);
const rOut = row(
	'dbl-out',
	676,
	[
		{ text: 'MLP_txt', picks: ['dbl-mlp'] },
		{ text: 'MLP_img', picks: ['dbl-mlp'] },
		{ text: '⊕ 残差 ×2', picks: ['dbl-out'] }
	],
	{ w: 140, h: 32, gap: 6, fs: 9.5 }
);
/**
 * 残差旁路：从这一行的**入口**抄近道 —— 贴着面板左缘下行，从 ⊕ 的底部并回去。
 * 双流 block 的两条流各有一条（权重不共享，残差也不共享），所以在面板左缘分两条竖线走。
 */
const skipLeft = (
	from: PosterNode,
	to: PosterNode,
	busX: number,
	laneY: number,
	entryDx = 0
): PosterEdge => {
	const fy = from.y + from.h / 2;
	const tx = to.x + to.w / 2 + entryDx;
	return {
		points: [
			[from.x, fy],
			[busX, fy],
			[busX, laneY],
			[tx, laneY],
			[tx, to.y + to.h]
		],
		arrow: true
	};
};

const P_DOUBLE: PosterPanel = {
	id: 'p-double',
	title: '② 一个双流 block（×19 个）',
	x: 1080,
	y: 390,
	w: 500,
	h: 420,
	tone: 'attn',
	drill: 'flux-double',
	labels: [
		{ text: '① 调制：t 只用来生成 (shift, scale, gate)', x: 1112, y: 438 },
		{ text: '② 两条流各自归一化、各自投影（权重不共享）', x: 1112, y: 492 },
		{ text: '③ 拼成一条序列，做一次联合注意力 —— 只有这里合并', x: 1112, y: 588 },
		{ text: '④ 拆回两条流，各自的 MLP + 残差', x: 1112, y: 660 }
	],
	cards: [...rMod.cards, ...rTxt.cards, ...rImg.cards, ...rJoint.cards, ...rOut.cards],
	notes: [
		'文本 512 token 与图像 4096 token 各自归一化；拼起来的 4608 × 4608 分数矩阵里，交叉那两块才是"文本进图像"。',
		'19 个双流 block 结束后转单流：文本不再被查询，而是和图像一起往后走。'
	]
};

// ── 面板 ③：单流 block ───────────────────────────────────────────
const sCat = row('sgl-cat', 912, [{ text: '[x_txt; x_img]' }, { text: 'adaLN', picks: ['sgl-norm'] }, { text: 'q k v = x·W', picks: ['sgl-proj'] }], {
	w: 140,
	h: 32,
	gap: 6,
	fs: 9.5
}, CX_SINGLE);
const sAttn = row(
	'sgl-attn',
	968,
	[
		{ text: 'softmax qkᵀ', picks: ['sgl-qk', 'sgl-sm'] },
		{ text: 'P · v', picks: ['sgl-av'] },
		{ text: 'MLP', picks: ['sgl-mlp'] },
		{ text: '⊕ 残差', picks: ['sgl-out'] }
	],
	{ w: 104, h: 32, gap: 6, fs: 9.5 },
	CX_SINGLE
);
sCat.cards[0].picks = ['sgl-cat'];

const P_SINGLE: PosterPanel = {
	id: 'p-single',
	title: '③ 一个单流 block（×38 个）',
	x: 1080,
	y: 850,
	w: 500,
	h: 260,
	tone: 'attn',
	drill: 'flux-single',
	labels: [
		{ text: '① 文本与图像并成一条序列（4608 行），此后不再分开', x: 1112, y: 896 },
		{ text: '② 一套权重：一次联合注意力 + 一次 MLP', x: 1112, y: 954 }
	],
	cards: [...sCat.cards, ...sAttn.cards],
	notes: ['参数从"两套"降到"一套"，所以同样的 12B 能叠 38 层；代价是文本 token 一路陪着图像算到最后。']
};

// ── 面板 ④：整流流采样 ───────────────────────────────────────────
const flowCards: PosterNode[] = [
	{ id: 'fl-v', title: 'v = MMDiT(xₜ, t, c)', tone: 'white', x: 620, y: 452, w: 400, h: 40, fontSize: 10.5, center: true, picks: ['flow-v'] },
	{ id: 'fl-shift', title: "t′ = s·t / (1 + (s−1)·t)，s = 3.0", tone: 'ffn', x: 620, y: 514, w: 400, h: 40, fontSize: 10.5, center: true, picks: ['flow-shift'] },
	{ id: 'fl-euler', title: 'xₜ₋dt = xₜ + Δt·v', tone: 'white', x: 620, y: 576, w: 400, h: 40, fontSize: 10.5, center: true, picks: ['flow-euler'] },
	{ id: 'fl-x0', title: 'x₀ = xₜ − t·v（一步反推干净图）', tone: 'white', x: 620, y: 638, w: 400, h: 40, fontSize: 10.5, center: true, picks: ['flow-x0'] }
];

const P_FLOW: PosterPanel = {
	id: 'p-flow',
	title: '④ 采样：整流流 + Euler（每步 1 次前向）',
	x: 600,
	y: 390,
	w: 450,
	h: 400,
	tone: 'attn',
	drill: 'flow',
	labels: [
		{ text: '① 模型预测的是"速度"，不是噪声', x: 616, y: 438 },
		{ text: '② shift 重新分配步数：低噪区停更久', x: 616, y: 500 },
		{ text: '③ 沿 v 走一小步就是一次采样', x: 616, y: 562 },
		{ text: '④ 最后一步不需要走，直接反推', x: 616, y: 624 }
	],
	cards: flowCards,
	notes: ['没有 CFG：dev 用蒸馏进网络的 guidance 3.5，schnell 完全不用 —— 所以每步只有一次前向（SD1.5 是两次）。']
};

// ── 面板 ⑤：双文本编码器 ─────────────────────────────────────────
const t5Row = chain(
	'enc-t5',
	616,
	870,
	[
		{ text: 'prompt', sub: '一句话' },
		{ text: 'T5-XXL', sub: '4.7B · 24 层' },
		{ text: '512 × 4096', sub: 'token 级' },
		{ text: 'txt_in', sub: '→ 3072' }
	],
	{ w: 98, h: 40, gap: 6, fs: 9.5 }
);
const clipRow = chain(
	'enc-clip',
	616,
	934,
	[
		{ text: 'CLIP-L', sub: '123M · 12 层' },
		{ text: '池化 768', sub: '只留一个向量' },
		{ text: '拼进调制向量', sub: '与 temb 并列' }
	],
	{ w: 130, h: 40, gap: 8, fs: 9.5 }
);

/** ⑤ 的每格对应一条编码器路径上的一个阶段 */
t5Row.cards[0].picks = ['txt-tok'];
t5Row.cards[1].picks = ['txt-t5'];
t5Row.cards[2].picks = ['txt-proj'];
t5Row.cards[3].picks = ['txt-proj'];
clipRow.cards[0].picks = ['txt-clip'];
clipRow.cards[1].picks = ['txt-pool'];
clipRow.cards[2].picks = ['txt-mod'];

const P_TEXT: PosterPanel = {
	id: 'p-text',
	title: '⑤ 两个文本编码器，两条不同的路',
	x: 600,
	y: 810,
	w: 450,
	h: 300,
	tone: 'attn',
	drill: 'text',
	cards: [...t5Row.cards, ...clipRow.cards],
	labels: [
		{ text: '① T5 走序列：512 个 token 进注意力', x: 616, y: 856 },
		{ text: '② CLIP 只贡献一个池化向量：进调制', x: 616, y: 920 }
	],
	notes: [
		'这是 FLUX 与 SD1.5 最大的结构差别：SD1.5 只有一个 CLIP，77 个 token 全进交叉注意力；',
		'FLUX 的 T5 给 512 个 token 走注意力，CLIP 只给一个池化向量去调调制 —— 两路各管一件事。'
	]
};

const panels: PosterPanel[] = [P_VAE, P_DOUBLE, P_SINGLE, P_FLOW, P_TEXT];

// ── 连线 ─────────────────────────────────────────────────────────
const up = (from: string, to: string, dim?: string): PosterEdge => ({
	from,
	to,
	fromSide: 't',
	toSide: 'b',
	arrow: true,
	dim
});

const edges: PosterEdge[] = [
	// 主干（自下而上：输入在底、输出在顶）
	up('vae', 'img', '[1024²×3]'),
	up('x0', 'vae', '[16×128×128]'),
	up('euler', 'x0'),
	up('xt', 'inputs', '[16×128×128]'),
	up('inputs', 'mmdit-d', '[4608×3072]'),
	up('mmdit-d', 'mmdit-s'),
	up('mmdit-s', 'final'),
	up('final', 'euler', 'v'),
	up('noisify', 'xt', '[16×128×128]'),
	up('eps', 'noisify', '[16×128×128]'),
	up('prompt', 'tokenizer'),
	up('tokenizer', 'enc', '512 / 77 token'),
	up('enc', 'txt', '[512×4096]'),

	// 循环回边：Euler 算出的 xₜ₋dt 就是下一轮 Transformer 的输入
	{
		from: 'euler',
		to: 'xt',
		points: [
			[SX, 443],
			[118, 443],
			[118, 880],
			[SX, 880]
		],
		arrow: true,
		tone: 'loop',
		dim: 't−1 → t',
		dimSide: 'l'
	},

	// 文本条件的立管：从最底部一路送到 Transformer（沿画布最左侧走）
	{
		from: 'txt',
		to: 'inputs',
		points: [
			[SX, 1160],
			[86, 1160],
			[86, 798],
			[SX, 798]
		],
		arrow: true,
		dim: '[4608×3072]',
		dimSide: 'l'
	},

	// 放大引出线（虚线、无箭头）
	{ points: [[470, 224], [1080, 224]], dashed: true, arrow: false, tone: 'leader' },
	{
		points: [
			[470, 713],
			[540, 713],
			[540, 372],
			[1230, 372],
			[1230, 390]
		],
		dashed: true,
		arrow: false,
		tone: 'leader'
	},
	{
		points: [
			[470, 625],
			[560, 625],
			[560, 828],
			[1230, 828],
			[1230, 850]
		],
		dashed: true,
		arrow: false,
		tone: 'leader'
	},
	{ points: [[470, 451], [600, 451]], dashed: true, arrow: false, tone: 'leader' },
	{
		points: [
			[470, 1246],
			[530, 1246],
			[530, 880],
			[600, 880]
		],
		dashed: true,
		arrow: false,
		tone: 'leader'
	},

	// 面板内部的串行箭头
	...vaeChain.edges,
	...rMod.edges,
	...rTxt.edges,
	...rImg.edges,
	...rJoint.edges,
	...rOut.edges,
	...sCat.edges,
	...sAttn.edges,

	// 残差旁路（面板 ② 两条流各一条、面板 ③ 一条）：入口 → 左缘 → 行下方 → ⊕ 底部
	skipLeft(rTxt.cards[0], rOut.cards[2], 1096, 712, -13),
	skipLeft(rImg.cards[0], rOut.cards[2], 1086, 724, 13),
	skipLeft(sCat.cards[0], sAttn.cards[3], 1086, 1012),
	...t5Row.edges,
	...clipRow.edges,

	// 面板 ④ 的竖直流程
	{ points: [[820, 492], [820, 514]], arrow: true },
	{ points: [[820, 554], [820, 576]], arrow: true },
	{ points: [[820, 616], [820, 638]], arrow: true }
];

export const FLUX_POSTER: PosterSpec = {
	id: 'flux',
	title: 'FLUX.1（12B MMDiT · T5-XXL + CLIP-L）',
	subtitle: '整流流 · 16ch latent 128×128 · 速度预测 · 演示 T = 3（dev 50 步 / schnell 4 步）',
	width: W,
	height: H,
	nodes,
	groups: [{ id: 'loop', label: '× N 步（循环体，演示 T = 3）', x: 130, y: 384, w: 360, h: 536 }],
	panels,
	edges,
	legend: [
		{ label: '张量 / IO', tone: 'io' },
		{ label: '注意力 / Transformer', tone: 'attn' },
		{ label: '卷积 / 采样', tone: 'ffn' },
		{ label: '循环状态', tone: 'state' }
	]
};
