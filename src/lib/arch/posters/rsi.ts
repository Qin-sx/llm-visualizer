/**
 * 「InferRSI」页的总图：一条七阶段主干 + 三块放大镜 + 一条知识带。
 *
 * 这张图只回答一个问题：一次优化从「想问什么」到「交付什么」，中间由谁接手。
 * 主干是七段（访谈 / 冻结 / 基线 / 诊断 / 搜索 / 复测 / 交付），搜索段外面套一个
 * 虚线框「× 轮」——每一轮都是一次尝试，轮内的六步和三种判定不在主干上，
 * 放到下面的两块放大镜里，点标题可以跳到对应的分立图。
 *
 * 原「围着主干的三件事」横切带已删除：预算、留痕都已在上面三块放大镜里，
 * 参照会漂（drift）仍可从下面分步骤入口进入，避免与知识带错位重复。
 *
 * 坐标是手调的设计稿坐标（逻辑 1180 × 730），改完请跑 verify 并目视一遍。
 */
import type { PosterEdge, PosterNode, PosterPanel, PosterSpec, Tone } from '../types';

const W = 1180;
const H = 730;

/** 主干七段：等宽 148、间距 12，从 36 排到 1144 */
const CW = 148;
const GAP = 12;
const CY = 120;
const CH = 104;
const cx = (i: number) => 36 + i * (CW + GAP);

const STAGES: { title: string; sub: string; tone: Tone; drill: string }[] = [
	{ title: '① 访谈', sub: '目标 · 约束 · 预算', tone: 'io', drill: 'pipeline' },
	{ title: '② 冻结', sub: '方案 / 输入 / 基线', tone: 'white', drill: 'pipeline' },
	{ title: '③ 基线', sub: '先测一次基线', tone: 'in', drill: 'pipeline' },
	{ title: '④ 诊断', sub: '瓶颈 + 证据', tone: 'attn', drill: 'round' },
	{ title: '⑤ 搜索', sub: '每轮一个候选', tone: 'op', drill: 'round' },
	{ title: '⑥ 复测', sub: '独立再测最佳', tone: 'ffn', drill: 'ledger' },
	{ title: '⑦ 交付', sub: '报告 + 结果', tone: 'out', drill: 'ledger' }
];

const nodes: PosterNode[] = STAGES.map((s, i) => ({
	id: `s${i}`,
	title: s.title,
	sub: s.sub,
	tone: s.tone,
	drill: s.drill,
	x: cx(i),
	y: CY,
	w: CW,
	h: CH,
	fontSize: 13,
	center: true
}));

const edges: PosterEdge[] = STAGES.slice(1).map((_, i) => ({
	from: `s${i}`,
	to: `s${i + 1}`,
	fromSide: 'r',
	toSide: 'l',
	arrow: true
}));

/* 轮：从「搜索」回到「诊断」——一轮跑完不是往下走，是带着新证据回到诊断 */
edges.push({
	points: [
		[cx(4) + CW / 2, CY + CH],
		[cx(4) + CW / 2, CY + CH + 38],
		[cx(3) + CW / 2, CY + CH + 38],
		[cx(3) + CW / 2, CY + CH]
	],
	tone: 'loop',
	dashed: true,
	dim: '带着证据回诊断'
});

/** 放大镜 ①：一轮内部的六个动作（2 × 3） */
const ROUND_CARDS: { title: string; sub: string; tone: Tone; drill: string }[] = [
	{ title: '存下候选版本', sub: '基于当前最佳', tone: 'white', drill: 'round' },
	{ title: '检查基准还在', sub: '上一版和基准都在', tone: 'white', drill: 'round' },
	{ title: '先做静态检查', sub: '不跑代码，先扫一遍', tone: 'white', drill: 'round' },
	{ title: '只跑候选这一边', sub: '质量 → 预热 → 重复', tone: 'attn', drill: 'round' },
	{ title: '再核对结果', sub: '再读一遍读数', tone: 'io', drill: 'round' },
	{ title: '判定并记录', sub: '写成一份记录', tone: 'ffn', drill: 'round' }
];

const roundCards: PosterNode[] = ROUND_CARDS.map((c, i) => ({
	id: `r${i}`,
	title: c.title,
	sub: c.sub,
	tone: c.tone,
	drill: c.drill,
	x: 36 + (i % 3) * 176,
	y: i < 3 ? 372 : 436,
	w: 164,
	h: 52,
	fontSize: 10.5,
	center: true
}));

/** 放大镜 ②：判定只有三种出口（外加一种「不算候选的错」） */
const judgeCards: PosterNode[] = [
	{ id: 'j0', title: 'PASS（通过）', sub: '质量过 + 提升达标', tone: 'ffn', drill: 'judge', x: 612, y: 370, w: 228, h: 38, fontSize: 10.5, center: true },
	{ id: 'j1', title: 'FAIL（不通过）', sub: '质量不过 / 没超过上一版', tone: 'state', drill: 'judge', x: 612, y: 412, w: 228, h: 38, fontSize: 10.5, center: true },
	{ id: 'j2', title: 'INCONCLUSIVE（没结论）', sub: '超时 / 程序报错 / 缺结果', tone: 'in', drill: 'judge', x: 612, y: 454, w: 228, h: 38, fontSize: 10.5, center: true }
];

/** 放大镜 ③：结论从哪来、落到哪 */
const ledgerCards: PosterNode[] = [
	{ id: 'l0', title: '当前最佳', sub: '只在通过且更好时更新', tone: 'out', drill: 'ledger', x: 892, y: 370, w: 236, h: 38, fontSize: 10.5, center: true },
	{ id: 'l1', title: '最后复测', sub: '把当前最佳再独立测一次', tone: 'io', drill: 'ledger', x: 892, y: 412, w: 236, h: 38, fontSize: 10.5, center: true },
	{ id: 'l2', title: '报告 + 结果', sub: '人看的与机器读的各一份', tone: 'white', drill: 'ledger', x: 892, y: 454, w: 236, h: 38, fontSize: 10.5, center: true }
];

/** 最下面一带：知识从哪来、候选从哪选（五张卡串成一条检索链） */
const knowledgeCards: PosterNode[] = [
	{ id: 'k0', title: '来源', sub: '固定版本 + 文件路径', tone: 'io', drill: 'knowledge', x: 42, y: 606, w: 203, h: 56, fontSize: 10.5, center: true },
	{ id: 'k1', title: '条目', sub: '93 个技能 + 48 条记录', tone: 'white', drill: 'knowledge', x: 261, y: 606, w: 203, h: 56, fontSize: 10.5, center: true },
	{ id: 'k2', title: '只读语料库', sub: '打包后不再改', tone: 'in', drill: 'knowledge', x: 480, y: 606, w: 203, h: 56, fontSize: 10.5, center: true },
	{ id: 'k3', title: '检索排序', sub: '固定规则打分 → 前几条', tone: 'attn', drill: 'knowledge', x: 699, y: 606, w: 203, h: 56, fontSize: 10.5, center: true },
	{ id: 'k4', title: '候选自己写', sub: 'Agent 改代码，不是选卡', tone: 'out', drill: 'knowledge', x: 918, y: 606, w: 203, h: 56, fontSize: 10.5, center: true }
];

const panels: PosterPanel[] = [
	{
		id: 'p-round',
		title: '一轮内部 · 六步（④ 诊断 ↺ ⑤ 搜索）',
		x: 20,
		y: 326,
		w: 560,
		h: 214,
		tone: 'op',
		drill: 'round',
		cards: roundCards,
		notes: ['先确认测的是同一个东西，再确认改得对。']
	},
	{
		id: 'p-judge',
		title: '判定 · 三种结果（⑤ 搜索 · 每轮）',
		x: 596,
		y: 326,
		w: 260,
		h: 214,
		tone: 'ffn',
		drill: 'judge',
		cards: judgeCards,
		notes: ['程序自身出错 → blocked，不算候选的错。']
	},
	{
		id: 'p-ledger',
		title: '结论从哪来（⑥ 复测 → ⑦ 交付）',
		x: 876,
		y: 326,
		w: 268,
		h: 214,
		tone: 'out',
		drill: 'ledger',
		cards: ledgerCards,
		notes: ['当前最佳只认复测与记录。']
	},
	{
		id: 'p-knowledge',
		title: '知识从哪来 · 语料与候选（横切 ④ 诊断 ↺ ⑤ 搜索）',
		x: 20,
		y: 556,
		w: 1124,
		h: 160,
		tone: 'io',
		drill: 'knowledge',
		cards: knowledgeCards,
		notes: ['来源有固定版本 ≠ 已验证；知识候选是 find 搜到的，优化候选由 Agent 自己改代码。']
	}
];

export const RSI_POSTER: PosterSpec = {
	id: 'rsi',
	title: '一次优化，七个阶段',
	subtitle: '访谈 → 冻结 → 基线 → 诊断 → 搜索 × N 轮 → 复测 → 交付',
	width: W,
	height: H,
	groups: [
		{
			id: 'g-round',
			label: '× N 轮：每轮一次尝试',
			x: 502,
			y: 104,
			w: 330,
			h: 178
		}
	],
	nodes,
	panels,
	edges
};
