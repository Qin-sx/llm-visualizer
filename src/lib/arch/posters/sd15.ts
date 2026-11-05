/**
 * Stable Diffusion 1.5 的总体架构图。
 *
 * 画法沿用本项目统一的架构总览图式样，九个语法元素：
 * 左列纵向主干 + ⊕ 残差汇合 + 虚线重复组 + 右侧彩色虚线放大面板 +
 * **每根箭头上标形状** + 语义色。
 *
 * 坐标是手调的设计稿坐标（逻辑 1700×1580），不是在算自动布局：
 * 这张图要长期维护、还要被 LLM 页面复用同一套渲染器，稳定的手工坐标
 * 比"看起来聪明的自动排版"可靠得多。改动时跑 `npm run verify`——
 * 它会检查框重叠、文字溢出、连线接不到框上、下钻指向不存在的动画。
 *
 * 为什么画 SD1.5 而不是 SDXL / SD3：它是唯一「UNet + 4ch 潜空间 + ε-pred」
 * 三件事都最典型的一代，讲清楚它，另外两代只是换块。
 */
import type { PosterEdge, PosterNode, PosterPanel, PosterSpec, Tone } from '../types';

const W = 1700;
const H = 1580;
/** 主干列：左边缘 / 宽度（节点都在这条线上叠起来） */
const SX = 150;
const SW = 320;

/** 主干节点的公共几何 */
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
	/**
	 * 这个小框对应动画里的哪一步（`Step.id`）：点了跳过去，播放到它时自己亮。
	 * 不写 = 纯图示，不可点（例如"上采样 ×2"这种还没有动画的汇总框）。
	 */
	picks?: string[];
	/** 这一格自己的宽度（不给就用行默认值）：attention 那几行格子内容长短差得远，等宽会浪费 */
	w?: number;
}

/**
 * 面板里的一串小框：从左到右排开，相邻两框之间画一根短箭头。
 *
 * 面板里的行几乎都是这个形状（`GN → SiLU → Conv3×3 → …`），
 * 因此把"排开 + 串箭头"抽出来，免得手写几十个坐标和连线。
 */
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

// ── 主干 ─────────────────────────────────────────────────────────
const nodes: PosterNode[] = [
	main('img', 110, '输出图像', '512 × 512 × 3', 'io'),
	main('vae', 196, 'VAE 解码器', '3 次 ×2 上采样 · 83M', 'ffn', { drill: 'vae' }),
	main('x0', 282, 'x₀ 潜变量', '4 × 64 × 64', 'io'),

	main('ddim', 420, 'DDIM 调度器', 'x̂₀ → xₜ₋₁（ᾱ 表 · 20~50 步）', 'ffn', { drill: 'sampler' }, 62),
	main('cfg', 512, 'CFG 无分类器引导', 'ε = ε_u + w(ε_c − ε_u) · w = 7.5', 'attn', { drill: 'sampler' }, 62),
	main('unet', 604, 'UNet(xₜ, t, c)', '860M · 12 个 block', 'attn', { drill: 'unet', picks: ['unet-in'] }, 62),
	main('xt', 696, 'xₜ 潜变量', '4 × 64 × 64', 'io'),

	main('noisify', 910, '前向加噪（只在 t=T 做一次）', 'x_T = √ᾱ_T·x₀ + √(1−ᾱ_T)·ε', 'ffn'),
	main('eps', 996, 'ε ~ N(0,1)（噪声输入）', '4 × 64 × 64', 'io'),

	main('prompt', 1378, 'prompt', '一句提示词', 'io'),
	main('tokenizer', 1292, 'Tokenizer', 'BPE · 49408 词表', 'io'),
	main('clip', 1206, 'CLIP ViT-L/14 文本编码器', '12 层 · 123M', 'attn', { drill: 'text' }),
	main('c', 1120, 'c 条件嵌入', '77 × 768', 'io')
];

// ── 面板 ①：VAE 解码器 ───────────────────────────────────────────
const vaeChain = chain(
	'vae',
	1100,
	168,
	[
		{ text: '4×64×64', sub: '512ch' },
		{ text: '8×128×128', sub: '256ch' },
		{ text: '16×256×256', sub: '128ch' },
		{ text: '512²×3', sub: 'RGB' }
	],
	{ w: 108, h: 46, gap: 8, fs: 10.5 }
);

/** ① 的四格对应解码器的四个阶段：升维卷积 → 上采样 → 再降通道 → 出 RGB */
vaeChain.cards[0].picks = ['vae-in'];
vaeChain.cards[1].picks = ['vae-up1', 'vae-conv'];
vaeChain.cards[2].picks = ['vae-up2'];
vaeChain.cards[3].picks = ['vae-rgb'];

const P_VAE: PosterPanel = {
	id: 'p-vae',
	title: '① VAE 解码器（3 次 ×2 上采样）',
	x: 1080,
	y: 110,
	w: 500,
	h: 250,
	tone: 'ffn',
	drill: 'vae',
	cards: vaeChain.cards,
	notes: [
		'每次上采样 = 最近邻 2× + 3×3 Conv + GroupNorm + SiLU；最后一层 Conv 把 128 通道压回 3 通道。',
		'潜空间只保存「人眼不敏感」的成分，所以 4×64×64 就够；像素级细节在这一步才被补出来。'
	]
};

// ── 面板 ②：UNet block ───────────────────────────────────────────
/**
 * 按 **block 的真实执行顺序** 分成五段，每段一行标签 + 一行框：
 *   ① ResBlock（卷积 + temb）→ ② 自注意力 attn1 → ③ 交叉注意力 attn2
 *   → ④ ResBlock 再来一次 → ⑤ 采样 ×2
 *
 * 顺序与动画的 15 步一一对应（`picks` 就是那张对照表），所以图上的编号
 * 同时也是动画的播放顺序——图和动画讲的是同一件事，版本号才对得上。
 */
const PANEL_CX = 1330; // 面板 ② 的水平中心（x 1080 + w 500 / 2）

/** 一行小框：每格自带宽度，整行在面板内居中 → 长短不齐的 attention 行也不会顶到边 */
function row(
	prefix: string,
	y: number,
	items: ChainItem[],
	opt: { h: number; gap: number; fs?: number; w?: number }
): { cards: PosterNode[]; edges: PosterEdge[] } {
	const gap = opt.gap;
	const widths = items.map((it) => it.w ?? opt.w ?? 90);
	const total = widths.reduce((a, b) => a + b, 0) + gap * (items.length - 1);
	let x = Math.round(PANEL_CX - total / 2);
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
		x += widths[i] + gap;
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

/** ① ResBlock：两次卷积 + 中间注入时间 */
const rRes = row(
	'unet-res',
	484,
	[
		{ text: 'GN', picks: ['unet-norm'] },
		{ text: 'SiLU', picks: ['unet-norm'] },
		{ text: 'Conv3×3', picks: ['unet-conv1'] },
		{ text: '+temb', picks: ['unet-temb-add', 'unet-time'] },
		{ text: 'GN', picks: ['unet-norm'] },
		{ text: 'SiLU', picks: ['unet-norm'] },
		{ text: 'Conv3×3', picks: ['unet-conv2'] },
		{ text: '⊕ h₀', picks: ['unet-res1'] }
	],
	{ w: 56, h: 36, gap: 2, fs: 9.5 }
);


/** 残差旁路：从这一行的**入口**抄近道，走到行末的 ⊕（⊕ 的输入因此有两条来路） */
const skip = (cards: PosterNode[], laneY: number): PosterEdge => {
	const a = cards[0];
	const b = cards[cards.length - 1];
	const ax = a.x + a.w / 2;
	const bx = b.x + b.w / 2;
	return {
		points: [
			[ax, a.y + a.h],
			[ax, laneY],
			[bx, laneY],
			[bx, b.y + b.h]
		],
		arrow: true
	};
};

/** ② attn1 自注意力：q/k/v 都是图像自己 */
const rSelf = row(
	'unet-self',
	558,
	[
		{ text: 'GN', w: 58, picks: ['unet-norm'] },
		{ text: 'q, k, v = x₁·W', w: 118, picks: ['unet-self-qk'] },
		{ text: 'softmax', sub: 'qkᵀ/√d', w: 86, picks: ['unet-self-qk', 'unet-self-sm'] },
		{ text: 'P · v', w: 66, picks: ['unet-self-sm'] },
		{ text: '⊕ + x₁', w: 66, picks: ['unet-res2'] }
	],
	{ h: 42, gap: 8, fs: 10 }
);

/** ③ attn2 交叉注意力：q 来自图像，k/v 来自文本 c */
const rCross = row(
	'unet-cross',
	638,
	[
		{ text: 'GN', w: 52, picks: ['unet-norm'] },
		{ text: 'q = x₂·W_q', w: 92, picks: ['unet-cross-q'] },
		{ text: 'k, v = c·W', sub: '文本侧', w: 92, picks: ['unet-cross-kv'] },
		{ text: 'softmax', sub: 'qkᵀ/√d', w: 76, picks: ['unet-cross-qk', 'unet-cross-sm'] },
		{ text: 'P · v', w: 60, picks: ['unet-cross-av'] },
		{ text: '⊕ + x₂', w: 60, picks: ['unet-out'] }
	],
	{ h: 42, gap: 5, fs: 10 }
);

const P_UNET: PosterPanel = {
	id: 'p-unet',
	title: '② 一个 UNet block（ResBlock 共 22 个，整体成 U 形）',
	x: 1080,
	y: 430,
	w: 500,
	h: 520,
	tone: 'attn',
	drill: 'unet',
	labels: [
		{ text: '① ResBlock —— 两次卷积，时间 t 在中间注入', x: 1096, y: 468 },
		{ text: '② 自注意力 attn1 —— 图像 token 互相看（q、k、v 都来自图像）', x: 1096, y: 544 },
		{ text: '③ 交叉注意力 attn2 —— q 来自图像，k、v 来自文本 c', x: 1096, y: 624 },
		{ text: '④ ResBlock 再来一次（同 ①，逐字重复）', x: 1096, y: 704 },
		{ text: '⑤ 采样 —— 编码器每段后下采样，解码器每段前上采样', x: 1096, y: 772 }
	],
	cards: [
		...rRes.cards,
		...rSelf.cards,
		...rCross.cards,
		{
			id: 'unet-block-res2',
			title: 'ResBlock（同 ①）',
			sub: 'GN → SiLU → Conv → +temb → GN → SiLU → Conv → ⊕',
			tone: 'white',
			x: 1100,
			y: 718,
			w: 460,
			h: 40,
			fontSize: 10.5,
			center: true
		},
		{
			id: 'unet-up',
			title: '采样 ×2：下采样 64² → 8²，再上采样回 64²',
			sub: '3 段下 + 3 段上；skip 把浅层特征接到同层解码',
			tone: 'ffn',
			x: 1100,
			y: 786,
			w: 460,
			h: 40,
			fontSize: 10.5,
			center: true
		}
	],
	notes: [
		'd_model = 320 · 40 个头 × 8 维 · 图像 4096 token（64×64 展平）· 文本 77 token',
		'attention 成对出现：attn1 只吃图像，attn2 吃文本 c；各自带一条残差 ⊕ 回主干',
		'每条行下方那条旁路 = 残差：⊕ 的第二个输入不是上一格，而是这一行的入口',
		'越往下分辨率越低、通道越多（64² 320ch → 8² 1280ch），到 U 底再逐级上采样回 64²；本面板画的是其中一层'
	]
};

// ── 面板 ③：采样（CFG + DDIM）────────────────────────────────────
const P_SAMPLE: PosterPanel = {
	id: 'p-sampler',
	title: '③ 采样：CFG + DDIM（每步 2 次 UNet）',
	x: 600,
	y: 430,
	w: 450,
	h: 420,
	tone: 'attn',
	drill: 'sampler',
	cards: [
		{ id: 'smp-u', title: 'ε_u = UNet(xₜ, t, ∅)', tone: 'white', x: 620, y: 480, w: 190, h: 52, fontSize: 10.5, center: true, picks: ['samp-unet'] },
		{ id: 'smp-c', title: 'ε_c = UNet(xₜ, t, c)', tone: 'white', x: 620, y: 546, w: 190, h: 52, fontSize: 10.5, center: true, picks: ['samp-unet'] },
		{ id: 'smp-e', title: 'ε = ε_u + w(ε_c − ε_u)', tone: 'attn', x: 830, y: 512, w: 190, h: 52, fontSize: 10.5, center: true, picks: ['samp-cfg'] },
		{ id: 'smp-x0', title: 'x̂₀ = (xₜ − √(1−ᾱₜ)·ε) / √ᾱₜ', tone: 'white', x: 620, y: 620, w: 400, h: 46, fontSize: 10.5, center: true, picks: ['samp-x0'] },
		{ id: 'smp-prev', title: 'xₜ₋₁ = √ᾱₜ₋₁·x̂₀ + √(1−ᾱₜ₋₁)·ε', tone: 'white', x: 620, y: 690, w: 400, h: 46, fontSize: 10.5, center: true, picks: ['samp-prev'] }
	],
	notes: [
		'w = 7.5 时 CFG 把「有提示词」的方向放大；w = 0 退化成无条件采样，w 过大则过饱和。',
		'DDIM 非马尔可夫：先估 x̂₀ 再决定回跳，所以 20~50 步就够（DDPM 要 1000 步）。'
	]
};

// ── 面板 ④：CLIP 文本编码器 ──────────────────────────────────────
const clipChain = chain(
	'clip',
	620,
	1026,
	[
		{ text: 'prompt', sub: '一句话' },
		{ text: 'BPE', sub: '49408 词表' },
		{ text: 'Token Embed', sub: '+ 位置编码' },
		{ text: '12 × [Attn + MLP]', sub: 'd = 768' },
		{ text: 'c 77×768', sub: 'cross-attn 的 kv' }
	],
	{ w: 160, h: 56, gap: 18, fs: 11.5 }
);

/** ④ 的五格对应编码器的一串阶段：切词 → 词嵌入+位置 → 12 层注意力/FFN → c */
clipChain.cards[0].picks = ['txt-tok'];
clipChain.cards[1].picks = ['txt-tok'];
clipChain.cards[2].picks = ['txt-pos'];
clipChain.cards[3].picks = ['txt-q', 'txt-kv', 'txt-qk', 'txt-sm', 'txt-av', 'txt-ffn'];
clipChain.cards[4].picks = ['txt-out'];

const P_CLIP: PosterPanel = {
	id: 'p-clip',
	title: '④ CLIP 文本编码器（ViT-L/14 · 12 层）',
	x: 600,
	y: 966,
	w: 980,
	h: 290,
	tone: 'attn',
	drill: 'text',
	cards: [
		...clipChain.cards,
		{
			id: 'clip-pool',
			title: '池化向量 768（SD1.5 丢弃，SDXL 才拼进条件）',
			tone: 'ffn',
			x: 620,
			y: 1116,
			w: 420,
			h: 50,
			fontSize: 11,
			center: true
		}
	],
	notes: [
		'SD1.5 只把最后一层隐状态交给 UNet（不做 SDXL 那种 pooled 拼接，也没有 SD3 的 T5）。',
		'77 = 起始 SOT + 75 个内容 token + 末尾 EOS 补齐；超过 77 会被截断。'
	]
};

const panels: PosterPanel[] = [P_VAE, P_UNET, P_SAMPLE, P_CLIP];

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
	// 主干（自下而上，与参考图的流向一致：输入在底、输出在顶）
	up('vae', 'img', '[512×512×3]'),
	up('x0', 'vae', '[4×64×64]'),
	up('ddim', 'x0'),
	up('xt', 'unet', '[4×64×64]'),
	up('unet', 'cfg'),
	up('cfg', 'ddim'),
	up('noisify', 'xt', '[4×64×64]'),
	up('eps', 'noisify', '[4×64×64]'),
	up('prompt', 'tokenizer'),
	up('tokenizer', 'clip', '77 token'),
	up('clip', 'c', '[77×768]'),

	// 循环回边：调度器算出的 xₜ₋₁ 就是下一轮 UNet 的输入（画在主干左侧，绕开框）
	// `from` / `to` 只用于语义（连通性检查、读图），几何走显式 `points`
	{
		from: 'ddim',
		to: 'xt',
		points: [
			[SX, 451],
			[118, 451],
			[118, 724],
			[SX, 724]
		],
		arrow: true,
		tone: 'loop',
		dim: 't−1 → t',
		dimSide: 'l'
	},

	// c 的立管：文本条件从最底部一路送到 UNet（沿画布最左侧走，不压任何框）
	{
		from: 'c',
		to: 'unet',
		points: [
			[SX, 1148],
			[86, 1148],
			[86, 635],
			[SX, 635]
		],
		arrow: true,
		dim: '[77×768]',
		dimSide: 'l'
	},

	// 放大引出线（不是数据流：虚线、无箭头）
	{ points: [[470, 224], [1080, 224]], dashed: true, arrow: false, tone: 'leader' },
	{
		points: [
			[470, 635],
			[540, 635],
			[540, 408],
			[1230, 408],
			[1230, 430]
		],
		dashed: true,
		arrow: false,
		tone: 'leader'
	},
	{ points: [[470, 543], [600, 543]], dashed: true, arrow: false, tone: 'leader' },
	{
		points: [
			[470, 1234],
			[536, 1234],
			[536, 1111],
			[600, 1111]
		],
		dashed: true,
		arrow: false,
		tone: 'leader'
	},

	// 面板内部的串行箭头
	...vaeChain.edges,
	...rRes.edges,
	...rSelf.edges,
	...rCross.edges,
	// 残差旁路（三条）：每行入口 → 行末 ⊕，走在行下方的窄通道里
	skip(rRes.cards, 530),
	skip(rSelf.cards, 610),
	skip(rCross.cards, 690),
	...clipChain.edges,

	// 面板 ③ 的分叉与汇合（两路 UNet → CFG → x̂₀ → xₜ₋₁）
	{ points: [[810, 506], [830, 528]], arrow: true },
	{ points: [[810, 572], [830, 548]], arrow: true },
	{ points: [[925, 564], [925, 620]], arrow: true },
	{ points: [[820, 666], [820, 690]], arrow: true },

	// 面板 ④ 的池化分支
	{ points: [[878, 1082], [878, 1116]], arrow: true }
];

export const SD15_POSTER: PosterSpec = {
	id: 'sd15',
	title: 'Stable Diffusion 1.5（860M UNet · CLIP ViT-L/14）',
	subtitle: '潜空间扩散 · 4ch latent 64×64 · ε-prediction · 演示 T = 3（真实 20~50 步）',
	width: W,
	height: H,
	nodes,
	groups: [{ id: 'loop', label: '× T 步（循环体，演示 T = 3）', x: 130, y: 380, w: 360, h: 470 }],
	panels,
	edges,
	legend: [
		{ label: '张量 / IO', tone: 'io' },
		{ label: '注意力数学', tone: 'attn' },
		{ label: '卷积 / 调度', tone: 'ffn' },
		{ label: '循环状态', tone: 'state' }
	]
};
