/**
 * 「KDA」页的总图：NVlabs/kda 把 kernel 任务交给 agent 的流程。
 *
 * 口径来自仓库 `docs/agent-flow.md` 的最小循环 9 步——主干 s0..s8。
 *     ① 定任务 → ② 读仓库 → ③ 写草稿（docs/draft.md）→ ④ 转计划（docs/plan.md）
 *     → ⑤ 写候选 → ⑥ 校验 → ⑦ 测指标 → ⑧ 记证据·决定（keep / revise / reject）
 *     → ⑨ 再循环直到晋升标准满足或剩余阻塞写明。
 *
 * wishlist 只是社区提交需求、看哪些 kernel 需要优化的入口，不是 KDA 优化流程；
 * 只在副标题里提一句「KDA 从中选任务」，不单独占一排卡片或一张分步图。
 *
 * 三块放大镜：任务契约（docs 7 项 vs prompt 模板 8 行）、证据与三种决定、
 * 可选的 Hugging Face kernel 导出；最下面的横切带是知识从哪来（四类来源）。
 * revise 回边带证据回到实现（必要时回 ③ 改草稿）。
 *
 * 坐标是手调的设计稿坐标（逻辑 1180 × 626），改完请跑 verify 并目视一遍。
 */
import type { PosterEdge, PosterNode, PosterPanel, PosterSpec, Tone } from '../types';

const W = 1180;
const H = 626;

/** 主干九步：等宽 116、间距 10，从 28 排到 1152 */
const CW = 116;
const GAP = 10;
const CY = 86;
const CH = 96;
const cx = (i: number) => 28 + i * (CW + GAP);

const STAGES: { title: string; sub: string; tone: Tone; drill: string }[] = [
	{ title: '① 定任务', sub: '七个字段', tone: 'io', drill: 'kda-contract' },
	{ title: '② 读仓库', sub: '基线、测试、文档', tone: 'white', drill: 'kda-flow' },
	{ title: '③ 写草稿', sub: 'docs/draft.md', tone: 'in', drill: 'kda-flow' },
	{ title: '④ 转计划', sub: 'docs/plan.md', tone: 'attn', drill: 'kda-flow' },
	{ title: '⑤ 写候选', sub: '一次只改一个', tone: 'op', drill: 'kda-flow' },
	{ title: '⑥ 校验', sub: '跑校验命令', tone: 'ffn', drill: 'kda-flow' },
	{ title: '⑦ 测指标', sub: '跑评测命令', tone: 'out', drill: 'kda-flow' },
	{ title: '⑧ 记证据', sub: '三种决定', tone: 'state', drill: 'kda-proof' },
	{ title: '⑨ 再循环', sub: '到达标或写清阻塞', tone: 'white', drill: 'kda-flow' }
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

/* revise：带着新证据回到「实现候选」（必要时回 ③ 改草稿） */
edges.push({
	points: [
		[cx(8) + CW / 2, CY + CH],
		[cx(8) + CW / 2, CY + CH + 34],
		[cx(4) + CW / 2, CY + CH + 34],
		[cx(4) + CW / 2, CY + CH]
	],
	tone: 'loop',
	dashed: true,
	dim: '再改（revise）时带着证据回「写候选」；必要时回 ③ 改草稿'
});

/** 放大镜 ①：任务契约七个字段（docs 列 7 项；prompt 模板是 8 行，并不一一对应） */
const contractCards: PosterNode[] = [
	{ id: 'c0', title: '① 目标', tone: 'io', drill: 'kda-contract', x: 36, y: 296, w: 160, h: 30, fontSize: 10.5, center: true },
	{ id: 'c1', title: '② 输入输出', tone: 'white', drill: 'kda-contract', x: 204, y: 296, w: 160, h: 30, fontSize: 10.5, center: true },
	{ id: 'c2', title: '③ 正确性要求', tone: 'in', drill: 'kda-contract', x: 36, y: 330, w: 160, h: 30, fontSize: 10.5, center: true },
	{ id: 'c3', title: '④ 约束', tone: 'attn', drill: 'kda-contract', x: 204, y: 330, w: 160, h: 30, fontSize: 10.5, center: true },
	{ id: 'c4', title: '⑤ 校验命令', tone: 'ffn', drill: 'kda-contract', x: 36, y: 364, w: 160, h: 30, fontSize: 10.5, center: true },
	{ id: 'c5', title: '⑥ 评测命令', tone: 'out', drill: 'kda-contract', x: 204, y: 364, w: 160, h: 30, fontSize: 10.5, center: true },
	{ id: 'c6', title: '⑦ 晋升标准', tone: 'op', drill: 'kda-contract', x: 36, y: 398, w: 160, h: 30, fontSize: 10.5, center: true },
	{ id: 'c7', title: '仓库 7 项 · 提示词 8 行', tone: 'white', drill: 'kda-contract', x: 204, y: 398, w: 160, h: 30, fontSize: 9.2, center: true }
];

/** 放大镜 ②：每测完一个候选，只做三种决定 */
const proofCards: PosterNode[] = [
	{ id: 'k0', title: '保留（keep）', sub: '满足任务契约 + 有证据改善或保持指标', tone: 'ffn', drill: 'kda-proof', x: 420, y: 296, w: 360, h: 34, fontSize: 10.5, center: true },
	{ id: 'k1', title: '再改一版（revise）', sub: '不晋升也没被拒绝：回循环再改一版（文档未细写）', tone: 'in', drill: 'kda-proof', x: 420, y: 336, w: 360, h: 34, fontSize: 10.5, center: true },
	{ id: 'k2', title: '拒绝（reject）', sub: '写明原因，不要悄悄丢弃', tone: 'state', drill: 'kda-proof', x: 420, y: 376, w: 360, h: 34, fontSize: 10.5, center: true }
];

/** 放大镜 ③：可选的出口——导出 Hugging Face kernel */
const exportCards: PosterNode[] = [
	{ id: 'e0', title: '前提：通过校验的 CuTe 候选', tone: 'white', drill: 'kda-export', x: 828, y: 296, w: 316, h: 30, fontSize: 10.5, center: true },
	{ id: 'e1', title: '导出：export_huggingface.py', tone: 'in', drill: 'kda-export', x: 828, y: 330, w: 316, h: 30, fontSize: 10.5, center: true },
	{ id: 'e2', title: '产物：source/ 与 hub/', tone: 'out', drill: 'kda-export', x: 828, y: 364, w: 316, h: 30, fontSize: 10.5, center: true },
	{ id: 'e3', title: '验证后发布：kernel-builder upload', tone: 'ffn', drill: 'kda-export', x: 828, y: 398, w: 316, h: 30, fontSize: 10.5, center: true }
];

/** 横切带：知识从哪来——四类来源 */
const knowledgeCards: PosterNode[] = [
	{ id: 'kn0', title: 'KDA 文档与提示词', sub: '任务契约 / 九步循环 / 证据与晋升 / 导出规则', tone: 'io', drill: 'kda-knowledge', x: 40, y: 534, w: 266, h: 56, fontSize: 10.5, center: true },
	{ id: 'kn1', title: 'KernelWiki', sub: '领域知识：pin 76d27b5 · 2,179 PR', tone: 'attn', drill: 'kda-knowledge', x: 318, y: 534, w: 266, h: 56, fontSize: 10.5, center: true },
	{ id: 'kn2', title: 'ncu-report-skill', sub: '性能分析：B200 / SM100 诊断', tone: 'ffn', drill: 'kda-knowledge', x: 596, y: 534, w: 266, h: 56, fontSize: 10.5, center: true },
	{ id: 'kn3', title: '任务本地材料', sub: 'wishlist 输入 + 本地代码与测试', tone: 'white', drill: 'kda-knowledge', x: 874, y: 534, w: 266, h: 56, fontSize: 10.5, center: true }
];

const panels: PosterPanel[] = [
	{
		id: 'p-contract',
		title: '任务契约 · 七个字段（① 定任务）',
		x: 20,
		y: 252,
		w: 372,
		h: 220,
		tone: 'io',
		drill: 'kda-contract',
		cards: contractCards,
		notes: ['仓库列 7 项；提示词模板 8 行（不是一一对应）。']
	},
	{
		id: 'p-proof',
		title: '证据与晋升 · 三种决定（⑧ 记证据）',
		x: 404,
		y: 252,
		w: 392,
		h: 220,
		tone: 'ffn',
		drill: 'kda-proof',
		cards: proofCards,
		notes: ['拒绝也要写明原因：不要悄悄丢掉。']
	},
	{
		id: 'p-export',
		title: '可选出口 · 导出内核（⑧ 之后）',
		x: 812,
		y: 252,
		w: 348,
		h: 220,
		tone: 'out',
		drill: 'kda-export',
		cards: exportCards,
		notes: ['只导出通过校验的 CuTe-DSL 候选；导出不等于发布。']
	},
	{
		id: 'p-knowledge',
		title: '知识从哪来 · 四类来源（② 读仓库，横切全程 ① ～ ⑨）',
		x: 20,
		y: 486,
		w: 1140,
		h: 126,
		tone: 'attn',
		drill: 'kda-knowledge',
		cards: knowledgeCards
	}
];

export const KDA_POSTER: PosterSpec = {
	id: 'kda',
	title: 'KDA 的流程',
	subtitle: '社区在 wishlist 上提交 kernel 需求、看哪些 kernel 需要优化；KDA 从中选任务，进入九步最小循环（Minimal Loop，docs/agent-flow.md）',
	width: W,
	height: H,
	groups: [],
	nodes,
	panels,
	edges
};
