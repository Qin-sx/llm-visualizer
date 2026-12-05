/**
 * 「引擎对比」页的总图：三张引擎卡并排 + 一张包含关系带。
 *
 * 为什么不是一张"大流程图"：三条流程**没有共同的时间轴单位**（A 的单位是 token step、
 * B 是去噪 step、C 是 stage），硬画成一张会把三套语义搅在一起。所以总图只负责
 * 「并排摆出三个引擎各自的一句话 + 一条迷你时间线」，让人一眼分清谁是谁；
 * 每条流程的完整画法放在页面下方（A / B / C 各一张 + 三条时间线对齐图）。
 *
 * 坐标是手调的设计稿坐标（逻辑 1180 × 700）：三张卡等宽 360、间距 26，
 * 底带跨满宽度。改坐标后请目视一遍——这里没有自动布局。
 */
import type { PosterEdge, PosterNode, PosterPanel, PosterSpec, Tone } from '../types';

const W = 1180;
const H = 640;

/** 三张卡的横向位置（等宽 360、间距 26、左右各 24） */
const CX = [24, 410, 796];
const CW = 360;
const CY = 92;
const CH = 252;

/** 卡内小框：chain 一行 3 格 */
function chainOf(
	px: number,
	py: number,
	items: { title: string; sub?: string; tone: Tone }[]
): { cards: PosterNode[]; edges: PosterEdge[] } {
	const w = 100;
	const gap = 10;
	const cards: PosterNode[] = items.map((it, i) => ({
		id: `${px}-chain-${i}`,
		title: it.title,
		sub: it.sub,
		tone: it.tone,
		x: px + 20 + i * (w + gap),
		y: py + 50,
		w,
		h: 48,
		fontSize: 11,
		center: true
	}));
	const edges: PosterEdge[] = cards.slice(1).map((c, i) => ({
		from: cards[i].id,
		to: c.id,
		fromSide: 'r',
		toSide: 'l',
		arrow: true
	}));
	return { cards, edges };
}

export const ENGINES_POSTER: PosterSpec = {
	id: 'engines',
	title: '三种推理引擎',
	subtitle: '同一个请求，三种时间单位：token 步 / 去噪步 / stage',
	width: W,
	height: H,
	groups: [],
	legend: undefined,
	nodes: [],
	panels: [
		{
			id: 'p-core',
			title: 'A · 一个模型 · 逐 token',
			x: CX[0],
			y: CY,
			w: CW,
			h: CH,
			tone: 'io',
			cards: [],
			labels: [],
			notes: [
				'调度单位 = 1 个 token step；请求内状态逐 token 增长（KV）。',
				'延迟 = 首 token 时间 + N × 每 token 时间；扩的是模型内部。'
			]
		},
		{
			id: 'p-diff',
			title: 'B · 一个模型 · 逐去噪步',
			x: CX[1],
			y: CY,
			w: CW,
			h: CH,
			tone: 'attn',
			cards: [],
			labels: [],
			notes: [
				'调度单位 = 1 个去噪 step；没有 token、没有词表、没有 KV。',
				'整张 latent 每步全量过一遍网络，T 步走完才出图。'
			]
		},
		{
			id: 'p-omni',
			title: 'C · 多模型 · 多进程',
			x: CX[2],
			y: CY,
			w: CW,
			h: CH,
			tone: 'op',
			cards: [],
			labels: [],
			notes: [
				'调度单位 = 1 个 stage；一个请求会穿过几个模型、几个进程。',
				'结果是流：文本 token 与音频片段交错吐出，谁先就绪谁先走。'
			]
		},
		{
			id: 'p-where',
			title: '包含关系：不是三个并列框架',
			x: 24,
			y: 356,
			w: 1132,
			h: 264,
			tone: 'white',
			cards: [],
			labels: [],
			notes: [
				'A 与 B 是同一层的两种「单模型引擎」：一个进程跑一个模型，一步算一小块。',
				'C 是它们上面的那一层：一个 stage 背后可以是 A 的调度器，也可以是 B 的去噪运行器，C 只负责把 stage 串起来、在进程之间搬张量。'
			]
		}
	],
	edges: []
};

// ── 卡内的小框按"面板 → 卡片 → 连线"装配 ───────────────────────
// 拆成函数写，是为了让三张卡的结构保持完全一致（同一套 3 格 chain + 一条示意时间线），
// 读者扫一眼就能横向对比，而不是在三张各不相同的图里找对应关系。

/** 一条示意时间线上的一格 */
function tick(
	key: string,
	x: number,
	y: number,
	w: number,
	h: number,
	tone: Tone,
	title: string
): PosterNode {
	return { id: key, title, tone, x, y, w, h, fontSize: 8.5, center: true };
}

const coreChain = chainOf(CX[0], CY, [
	{ title: '请求 + 切词', sub: 'token id', tone: 'io' },
	{ title: 'prefill', sub: '整段一次过', tone: 'io' },
	{ title: 'decode × N', sub: '每步 1 个 token', tone: 'state' }
]);

const diffChain = chainOf(CX[1], CY, [
	{ title: 'prompt → 编码器', sub: '只跑一次', tone: 'ffn' },
	{ title: 'DiT × T', sub: '每步整张图', tone: 'attn' },
	{ title: 'VAE 出图', sub: '一次解码', tone: 'out' }
]);

const omniChain = chainOf(CX[2], CY, [
	{ title: 'encoder', sub: '音频 / 图像', tone: 'ffn' },
	{ title: 'AR 引擎', sub: '逐 token', tone: 'io' },
	{ title: 'vocoder', sub: '逐片段', tone: 'op' }
]);

// A 的示意时间线：一条比较长的 prefill，后面跟着一串等长的小步
const coreLane: PosterNode[] = [
	tick('core-l0', CX[0] + 20, 210, 70, 20, 'io', 'prefill'),
	...Array.from({ length: 5 }, (_, i) =>
		tick(`core-l${i + 1}`, CX[0] + 96 + i * 40, 210, 34, 20, 'state', `t${i + 1}`)
	)
];

// B 的示意时间线：先有一次编码，再有 T 步严格串行，最后解码一次。
// 颜色跟着"这一步是谁在算"走 —— 编码 = 浅绿（同「prompt → 编码器」），
// 每一去噪步 = 橙（同「DiT × T」），解码 = 绿（同「VAE 出图」）。
// 噪声从多到少是数值变化，画在页面下方的 B 图里，这里不靠颜色深浅去表达。
const diffLane: PosterNode[] = [
	tick('diff-l-enc', CX[1] + 20, 210, 44, 20, 'ffn', '编码'),
	...Array.from({ length: 4 }, (_, i) =>
		tick(`diff-l${i}`, CX[1] + 70 + i * 40, 210, 34, 20, 'attn', `s${i + 1}`)
	),
	tick('diff-l-vae', CX[1] + 230, 210, 44, 20, 'out', 'VAE')
];

// C 的示意时间线：三条轨各自出东西，叠着看才是"流"
const omniLane: PosterNode[] = [
	tick('omni-l-enc', CX[2] + 20, 208, 56, 16, 'ffn', 'enc'),
	...Array.from({ length: 6 }, (_, i) =>
		tick(`omni-l-t${i}`, CX[2] + 80 + i * 30, 226, 26, 16, 'io', `t${i + 1}`)
	),
	...Array.from({ length: 3 }, (_, i) =>
		tick(`omni-l-c${i}`, CX[2] + 20 + i * 54, 244, 50, 16, 'op', `chunk${i + 1}`)
	)
];

// 底带：两个引擎 + 一个把它们包起来的编排层
const whereCards: PosterNode[] = [
	{
		id: 'w-core',
		title: 'A · 单模型引擎',
		sub: '一步算一小块',
		tone: 'io',
		x: 60,
		y: 406,
		w: 190,
		h: 52,
		fontSize: 11.5,
		center: false
	},
	{
		id: 'w-diff',
		title: 'B · 单模型引擎',
		sub: '一步算整张图',
		tone: 'attn',
		x: 60,
		y: 472,
		w: 190,
		h: 52,
		fontSize: 11.5,
		center: false
	},
	{
		id: 'w-omni',
		title: 'C · 编排层（把 A / B 当 stage 用）',
		sub: 'stage 图 + 进程间搬张量',
		tone: 'op',
		x: 470,
		y: 406,
		w: 380,
		h: 76,
		fontSize: 12,
		center: true
	},
	{
		id: 'w-sched',
		title: '每个 stage 背后仍是 A 或 B 的调度器',
		sub: 'C 不重写调度，只换"谁来编排"',
		tone: 'white',
		x: 470,
		y: 492,
		w: 380,
		h: 52,
		fontSize: 11,
		center: true
	}
];

const whereEdges: PosterEdge[] = [
	{ from: 'w-core', to: 'w-omni', fromSide: 'r', toSide: 'l', dashed: true, arrow: false, tone: 'leader' },
	{ from: 'w-diff', to: 'w-omni', fromSide: 'r', toSide: 'l', dashed: true, arrow: false, tone: 'leader' }
];

// 把卡片挂回各自的面板
const byPanel: Record<string, PosterNode[]> = {
	'p-core': [...coreChain.cards, ...coreLane],
	'p-diff': [...diffChain.cards, ...diffLane],
	'p-omni': [...omniChain.cards, ...omniLane],
	'p-where': whereCards
};
for (const p of ENGINES_POSTER.panels) p.cards = byPanel[p.id] ?? [];

ENGINES_POSTER.panels[0].labels = [{ text: '示意：一条时间轴', x: CX[0] + 20, y: 194, fs: 9 }];
ENGINES_POSTER.panels[1].labels = [{ text: '示意：一条时间轴', x: CX[1] + 20, y: 194, fs: 9 }];
ENGINES_POSTER.panels[2].labels = [{ text: '示意：三条轨交错', x: CX[2] + 20, y: 192, fs: 9 }];

ENGINES_POSTER.edges = [...coreChain.edges, ...diffChain.edges, ...omniChain.edges, ...whereEdges];
