/**
 * LLM（decoder-only）的总体架构图——模型机制页顶部的"总图"。
 *
 * 与 `sd15.ts` 同一套语法：纵向主干（自下而上）+ ⊕ 残差汇合 + 虚线重复组 +
 * 右侧虚线放大面板 + 每根箭头上标形状 + 语义色。
 *
 * 与前两版（`Pipeline` 阶段条 + `Overview` 迷你矩阵墙）的分工差别：
 *   - 阶段条只说明"有哪几段"，迷你矩阵墙只说明"这一步在算哪个张量"，
 *     两者都不回答"这个模型长什么样"；
 *   - 这里画的是**这一层真实长什么样**：Q 怎么低秩、KV 怎么压缩、
 *     indexer 怎么挑 top-k、MoE 怎么路由。注意力换族（MHA / MLA / SWA /
 *     CSA / CSA2 / GDN）时，注意力那块面板整块换掉，主干只改副标题。
 *
 * **图跟着流程状态变**，不是一张静态图：
 *   - 关掉的阶段（`on` 里没有）根本不画——与步骤一起消失，不会出现"图上有、动画没有"；
 *   - 每个小框的 `picks` 是动画里的**步骤 id**：播放到它时自己亮，点它跳过去；
 *   - 框的 `picks` 用 `pk()` 按"这一步是否真的在流程里"过滤，
 *     所以同一个族在 V4（有 APE）与 V4.1（无 APE）下都对得上。
 *
 * 坐标是手调的设计稿坐标（逻辑 1180 宽），改动后跑 `scripts/verify.ts`
 * 检查框重叠 / 文字溢出 / 连线接不上。
 */
import type { PosterEdge, PosterGroup, PosterLabel, PosterNode, PosterPanel, PosterSpec, Tone } from '../types';
import { textWidth } from '../layout';

// ── 画布与两列 ────────────────────────────────────────────────────
/** 画布宽度：模型机制页正文 1180，这个宽度按 1:1 渲染不会被裁 */
const W = 1180;
/** 主干列 */
const TX = 84;
const TW = 250;
/** 右侧面板列 */
const PX = 394;
/** 面板宽度：右缘对齐画布右边（`PX + PW = W - 24`），左右两边都有锚 */
const PW = 762;

// ── 主干节点的纵向堆叠 ────────────────────────────────────────────
/** 相邻两个主干框之间留的净空：放形状标注 + 箭头 */
const GAP = 22;

interface TrunkSpec {
	id: string;
	title: string;
	sub?: string;
	tone: Tone;
	h: number;
	picks?: string[];
	/** 比主干窄的方框（⊕）用：给定宽度、在本列内居中 */
	w?: number;
}

export interface LlmPosterInput {
	/** 模型名（进标题） */
	modelName: string;
	layer: number;
	layerCount: number;
	/** 层选择器上的标签，如 `C2-R` */
	layerLabel: string;
	/** 这一层落在哪个分段里（V4.1 的编码器 / 解码器），没有就不写 */
	layerSegment?: string;
	/** 注意力插件显示名（可能带实现后缀），如 `多头潜在注意力 (MLA) · 矩阵吸收合并` */
	attnName: string;
	/** 注意力语义 id（决定注意力面板画哪一族） */
	attnId: string;
	/** FFN 插件显示名 */
	ffnName: string;
	/** FFN 插件 id（`deepseek-moe` / `dense` / …） */
	ffnId: string;
	residual: 'none' | 'plain' | 'mhc';
	cfg: {
		seq_len: number;
		d_model: number;
		vocab_size: number;
		num_heads: number;
		head_dim: number;
		q_lora_rank?: number;
		top_k?: number;
		num_routed_experts?: number;
		swa_window?: number;
		compress_ratios?: number[];
		/** 演示配置里的 mHC 流数（真实值见 `real.hc_mult`） */
		hc_mult?: number;
		/** V4.1 的 Single-Pass mHC：第二个门控提前到上一次写回之前算（数值等价） */
		hc_pre_from_prev_sublayer?: boolean;
	};
	/**
	 * **真实模型尺寸**（图上标注用）。
	 *
	 * `cfg` 是演示配置（隐藏维 8、词表 12、4 个专家），画矩阵用；
	 * 这张图不画矩阵，所以尺寸一律标真实值——和下方动画里「真实 [8 × 20480]」
	 * 那套标注对齐。只有**序列长度**仍用演示值（真实 seq 是训练参数，不是结构）。
	 */
	real: {
		d_model: number;
		num_heads: number;
		head_dim: number;
		vocab_size: number;
		/** 纯 dense 模型（Qwen3.8）没有这两个字段 */
		num_routed_experts?: number;
		top_k?: number;
		num_layers: number;
		q_lora_rank?: number;
		swa_window?: number;
		index_topk?: number;
		hc_mult?: number;
		/*
		 * Engram（只有 V4.1 有）。这四个字段直接来自 `REAL_V4_1`，别的地方不要另抄一份常量：
		 * 表行数写死之后，配置一改海报就会开始说谎。
		 */
		engram_num_embeddings?: readonly number[];
		engram_head_dim?: number;
		engram_max_ngram_size?: number;
		engram_n_heads?: number;
		engram_compressed_vocab_size?: number;
	};
	/** 流程里真实存在的步骤 id（过滤 `picks`） */
	steps: string[];
	/** 开着的阶段 id（`attention` / `ffn-moe` / `residual` / `embedding-lookup` / `lm-head`） */
	on: Set<string>;
}

// ── 面板里的小框 ──────────────────────────────────────────────────

/** 一行（lane）：左边一列短标签说明"这一行在干嘛"，右边一串小框 */
interface Lane {
	label: string;
	cards: Card[];
}

interface Card {
	t: string;
	/** 副行（更小的字） */
	s?: string;
	/** 对应动画里的步骤 id（多个 = 共用一步，如软掩码 + softmax + 乘 V） */
	p?: string[];
	tone?: Tone;
	/** 手写宽度（不写按文字量估） */
	w?: number;
}

/** 一个面板的内容：若干行 + 行间连线（`['0-2','1-0']` = 第 0 行第 2 格 → 第 1 行第 0 格） */
interface PanelBody {
	lanes: Lane[];
	links?: [string, string][];
	notes?: string[];
}

const LANE_LABEL_W = 148;
const CARD_X = PX + 164;
const AVAIL = W - CARD_X - 26;
const CARD_H = 40;
/** 行距：42 的框 + 22 的空隙（空隙里走跨行连线） */
const LANE_H = 60;
const PANEL_TOP = 44;

/**
 * 排一行小框：从左往右紧挨着放，超宽就降字号、再不行压间距。
 *
 * 不做自动换行是故意的——每一行都是手写的一组语义，折行会把"同一步"的小框拆到两行，
 * 读者就接不上箭头了。宁可把字号降到 9.5。
 */
function layoutLane(
	prefix: string,
	lane: Lane,
	laneIndex: number,
	y: number,
	keep?: (id: string) => boolean
): { cards: PosterNode[]; edges: PosterEdge[] } {
	let fs = 12;
	let gap = 8;
	const measure = () =>
		lane.cards.map((c) => {
			// 副行是固定 9.5px 的小字，不跟 fs 缩：宽度得按它自己的字号量，否则会折行溢出卡片
			const bySub = c.s ? textWidth(c.s, 9.5) + 18 : 0;
			return Math.max(58, Math.min(236, Math.round(Math.max(textWidth(c.t, fs) + (c.w ?? 22), bySub))));
		});
	let widths = measure();
	const total = () => widths.reduce((a, b) => a + b, 0) + gap * Math.max(0, widths.length - 1);
	if (total() > AVAIL) {
		fs = 11;
		widths = measure();
	}
	if (total() > AVAIL) gap = 4;
	if (total() > AVAIL) {
		// 兜底：按比例压到可用宽度（宁可字挤一点，也不能出画布）
		const k = AVAIL / total();
		widths = widths.map((w) => Math.max(40, Math.floor(w * k)));
	}

	let x = CARD_X;
	const cards: PosterNode[] = lane.cards.map((c, i) => {
		const node: PosterNode = {
			id: `${prefix}-${laneIndex}-${i}`,
			title: c.t,
			sub: c.s,
			tone: c.tone ?? 'white',
			x,
			y,
			w: widths[i],
			h: CARD_H,
			fontSize: fs,
			center: true,
			picks: c.p?.filter((id) => keep?.(id) ?? true)
		};
		x += widths[i] + gap;
		return node;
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

/** 造一个面板：先算行，再算面板高度（高度要包住行标签 + 最后一行 + 说明） */
function buildPanel(
	prefix: string,
	id: string,
	title: string,
	tone: Tone,
	y: number,
	body: PanelBody,
	keep?: (id: string) => boolean
): { panel: PosterPanel; edges: PosterEdge[] } {
	const cards: PosterNode[] = [];
	const edges: PosterEdge[] = [];
	const labels: PosterLabel[] = [];
	const byKey = new Map<string, PosterNode>();

	body.lanes.forEach((lane, li) => {
		const laneY = y + PANEL_TOP + li * LANE_H;
		const made = layoutLane(prefix, lane, li, laneY, keep);
		cards.push(...made.cards);
		edges.push(...made.edges);
		made.cards.forEach((c, ci) => byKey.set(`${li}-${ci}`, c));
		labels.push({ text: lane.label, x: PX + 20, y: laneY + 14, fs: 11 });
	});

	/*
	 * 行间汇合线（Q 的出口 + KV 的出口 → 打分行的入口）。
	 *
	 * 不能直接 `fromSide:'b' → toSide:'t'` 了事：跨行的线会从中间那行的卡片身上
	 * 穿过去。这里改成走「通道」——每行下方有 20px 空档（`LANE_H - CARD_H`），
	 * 竖线统一走所有中间行最右侧那张卡右边的空隙（`busX`），再横切到目标列。
	 */
	/*
	 * 面板宽度跟着内容走（560–762）。
	 *
	 * 一律 762 时，像 Dense FFN 这种一行只有三张卡的面板，右边会空掉三分之一；
	 * 一律按内容缩到最小，又会让最宽的那块（CSA 有六张卡的行）被压得放不下。
	 * 取中间值：内容窄的块收窄，画布宽度最后再按最右的框裁一次（见 buildLlmPoster）。
	 */
	const contentRight = cards.length ? Math.max(...cards.map((c) => c.x + c.w)) : PX + 380;
	const pw = Math.min(PW, Math.max(560, contentRight + 26 - PX));

	const linkPoints = (from: PosterNode, to: PosterNode, ai: number, bi: number) => {
		const channel = (row: number) => y + PANEL_TOP + row * LANE_H + CARD_H + 10;
		const x0 = from.x + from.w / 2;
		const x1 = to.x + to.w / 2;
		if (bi === ai + 1) {
			return [
				[x0, from.y + CARD_H],
				[x0, channel(ai)],
				[x1, channel(ai)],
				[x1, to.y]
			] as [number, number][];
		}
		let busX = x1;
		for (let row = ai + 1; row < bi; row++) {
			const rowCards = cards.filter((c) => Math.abs(c.y - (y + PANEL_TOP + row * LANE_H)) < 1);
			const right = rowCards.length ? Math.max(...rowCards.map((c) => c.x + c.w)) + 12 : x1;
			busX = Math.max(busX, right);
		}
		busX = Math.min(busX, PX + pw - 24);
		return [
			[x0, from.y + CARD_H],
			[x0, channel(ai)],
			[busX, channel(ai)],
			[busX, channel(bi - 1)],
			[x1, channel(bi - 1)],
			[x1, to.y]
		] as [number, number][];
	};

	for (const [a, b] of body.links ?? []) {
		const from = byKey.get(a);
		const to = byKey.get(b);
		if (!from || !to) continue;
		const [ai, bi] = [Number(a.split('-')[0]), Number(b.split('-')[0])];
		edges.push({ points: linkPoints(from, to, ai, bi), arrow: true });
	}

	const lastBottom = y + PANEL_TOP + (body.lanes.length - 1) * LANE_H + CARD_H;
	// 说明文字会按面板宽度折行（渲染器里 width = w - 32、11px、行高 1.55），
	// 高度得按折完的行数算，否则文字会从面板底边漏出去
	const noteRows = (body.notes ?? []).reduce(
		(sum, t) => sum + Math.max(1, Math.ceil(textWidth(t, 11) / Math.max(120, pw - 40))),
		0
	);
	const notesH = noteRows ? 26 + noteRows * 17 + 8 : 14;
	return {
		panel: {
			id,
			title,
			x: PX,
			y,
			w: pw,
			h: lastBottom + notesH - y,
			tone,
			cards,
			labels,
			notes: body.notes
		},
		edges
	};
}

// ── ① 注意力：每一族一行一行的内容 ────────────────────────────────
/**
 * 一族注意力 = 若干行 + 行间连线。
 *
 * 行不是"时间顺序"而是**数据通路**（Q 一路、KV 一路、打分一路），所以行间箭头是
 * 竖直的汇合线（Q 的出口 + KV 的出口 → 打分行的入口），不是"上一行末尾接下一行开头"。
 * 这样 Q / KV 两条分支能并排展开，一眼看出"KV 只有一份"这种结构差异。
 */
type Family = (s: Shapes) => PanelBody;

interface Shapes {
	/** 序列长度：**唯一还用演示值**的维度（真实 seq 取决于训练，不是结构） */
	seq: number;
	/** 隐藏维（真实） */
	d: number;
	/** 头数（真实） */
	H: number;
	/** 每头维度（真实） */
	hd: number;
	/** Q 低秩维（真实） */
	ql: number;
	/** 滑窗长度（真实） */
	win: number;
	/** CSA 索引器选几条压缩 KV（真实 top-k） */
	topk: number;
	/** 路由专家总数（真实） */
	experts: number;
	/** 每个 token 激活几个专家（真实 top_k） */
	expertsTopk: number;
}

/**
 * 插件 id → 面板族。
 *
 * 只有 CSA2 需要这层映射：三个角色共用同一份 `csa2.ts` 实现，面板骨架相同。
 * 其余插件 id 与族同名，没有条目就按 id 直接查。
 */
const ALIAS: Record<string, string> = {
	'csa2-full': 'c2f',
	'csa2-reindex': 'c2i',
	'csa2-reuse': 'c2u'
};

/** CSA2 Full 面板。解码器段的 Full 层不自己写压缩 KV，改用「编码器末态投影出的全局 KV」，
 *  所以这两种层的第 3 条 lane 不一样——按实际产出的步骤切换，不能让卡片指向不存在的步骤。 */
function csa2FullBody(s: Shapes, globalKv = false): PanelBody {
	const lanes: PanelBody['lanes'] = [
		{
			label: 'Q：低秩 → 升维 → RoPE',
			cards: [
				{ t: 'x·W_q', p: ['c2f-q'] },
				{ t: '·W_q↑', s: `${s.H} 头`, p: ['c2f-q-up'] },
				{ t: 'RoPE', s: '无每头 Norm', p: ['c2f-q-rope'] }
			]
		},
		{
			label: 'KV：单头精确值',
			cards: [
				{ t: 'x·W_kv', s: 'K = V', p: ['c2f-kv'] },
				{ t: 'Norm + RoPE', p: ['c2f-kv-norm-rope'] }
			]
		},
		globalKv
			? {
					label: '全局 KV：从编码器末态来',
					cards: [
						{ t: '读全局 KV', s: '编码器段共享', tone: 'state', p: ['c2f-global-kv'] },
						{ t: 'Norm + RoPE', p: ['c2f-global-kv-norm-rope'] }
					]
				}
			: {
					label: '压缩 KV：无重叠 / 无 APE',
					cards: [
						{ t: 'W_gate 出值/打分', p: ['c2f-compress-gate'] },
						{ t: '组内池化 + Norm + RoPE', s: '2 → 1 条', p: ['c2f-compress-pool'] }
					]
				},
		{
			label: 'indexer：k^I 从 main KV 来',
			cards: [
				{ t: 'k^I = W_k·KV', s: '每头 2 维', p: ['c2f-indexer-k'] },
				{ t: 'q^I = W_q·c_Q', p: ['c2f-indexer-q'] }
			]
		},
		{
			label: 'indexer 打分 → top-k',
			cards: [
				{ t: 'q^I·k^Iᵀ + ReLU', p: ['c2f-indexer-score'] },
				{ t: '⊙ w_h', p: ['c2f-indexer-w'] },
				{ t: 'Σ + top-k', p: ['c2f-indexer-logits'] }
			]
		},
		globalKv
			? {
					label: '候选池：只在池里挑',
					cards: [{ t: '候选池 top-k', s: '池是编码器写的', p: ['c2f-candidate'] }]
				}
			: {
					label: '全局 KV：本层不读',
					cards: [{ t: '全局 KV 由解码器段读', s: '本层自己在写压缩 KV' }]
				},
		{
			label: '一次 softmax',
			cards: [
				{ t: 'Q·Kᵀ/√d', s: '精确 + 压缩 + sink', p: ['c2f-score'] },
				{ t: '掩码 + softmax + ×V', s: '三段掩码依次播', p: ['c2f-attn'] }
			]
		},
		{
			label: '输出 + 缓存',
			cards: [
				{ t: '每组降秩', p: ['c2f-out-a'] },
				{ t: '拼组 ·W_O^B', p: ['c2f-out-b'] },
				{ t: 'KV 缓存', tone: 'state', p: ['c2f-cache'] }
			]
		}
	];
	return {
		lanes,
		links: [
			['0-2', '6-0'],
			['1-1', '6-0'],
			['2-1', '6-0'],
			['4-2', '6-0'],
			['5-0', '6-0'],
			['6-1', '7-0']
		],
		notes: globalKv
			? [
					'CSA2 Full（解码器段）：本层不新写压缩 KV——沿用编码器末态投影出的全局 KV，indexer 只在候选池里挑。',
					'候选池是编码器段 Full 层写下的共享池，所以这里只有「挑」，没有「写」。'
				]
			: [
					'CSA2 Full：本层是「源」——它写压缩 KV、跑 indexer，结果放进共享池（ratio 2，相邻组不重叠）。',
					'V4.1 相对 V4 的删减：去掉压缩条目的绝对位置编码（ape）、去掉每头 RMSNorm。'
				]
	};
}

const FAMILY: Record<string, Family> = {
	mha: (s) => ({
		lanes: [
			{
				label: 'Q / K / V 三个投影',
				cards: [
					{ t: 'x·W_q', s: `${s.H} 头 × ${s.hd}`, p: ['attn-q'] },
					{ t: 'x·W_k', s: `${s.H} 头 × ${s.hd}`, p: ['attn-k'] },
					{ t: 'x·W_v', s: `${s.H} 头 × ${s.hd}`, p: ['attn-v'] }
				]
			},
			{
				label: '逐头打分 → 掩码 softmax',
				cards: [
					{ t: 'Q·Kᵀ/√d', s: `[${s.seq}×${s.seq}]`, p: ['attn-score'] },
					{ t: '因果掩码 + softmax', p: ['attn-mask-softmax-av'] },
					{ t: 'P·V', p: ['attn-mask-softmax-av'] }
				]
			},
			{
				label: '拼头 → 输出投影',
				cards: [
					{ t: `拼接 ${s.H} 个头`, p: ['attn-out'] },
					{ t: '·W_o', s: `→ ${s.d} 维`, p: ['attn-out'] }
				]
			}
		],
		links: [
			['0-2', '1-0'],
			['1-2', '2-0']
		],
		notes: [
			'每一步的中间量都是「每个 token 一个向量」，形状从头到尾不变——所以注意力是「无状态」的。',
			'R1 同一层还能切到 MLA（低秩版）：Q/KV 先压到 2 维再升回来，见「Attention 插件」。'
		]
	}),

	mla: (s) => ({
		lanes: [
			{
				label: 'Q：低秩下投影',
				cards: [
					{ t: 'x·W_dq', s: `[${s.d}→${s.ql}]`, p: ['mla-q-compress'] },
					{ t: '·W_uq', s: `→ ${s.H} 头 × ${s.hd}`, p: ['mla-q-up'] }
				]
			},
			{
				label: 'KV：一份共享潜向量',
				cards: [
					{ t: 'x·W_dkv', s: `[${s.d}→${s.ql}]`, p: ['mla-kv-compress'] },
					{ t: '·W_ukv', s: 'K、V 同一份', p: ['mla-kv-up'] },
					{ t: '写 kv cache', tone: 'state', p: ['mla-kv-cache'] }
				]
			},
			{
				label: 'RoPE → 分数 → ×V',
				cards: [
					{ t: 'RoPE', s: '只转 rope 维', p: ['mla-rope'] },
					{ t: 'Q·Kᵀ/√d', p: ['mla-score'] },
					{ t: '掩码 + softmax', p: ['mla-mask-softmax-av'] },
					{ t: 'P·V', p: ['mla-mask-softmax-av'] }
				]
			},
			{
				label: '拼头 → 输出投影',
				cards: [
					{ t: `拼接 ${s.H} 个头`, p: ['mla-out'] },
					{ t: '·W_o', p: ['mla-out'] }
				]
			}
		],
		links: [
			['0-1', '2-0'],
			['1-1', '2-1'],
			['2-3', '3-0']
		],
		notes: [
			'MLA 的关键：K 和 V 共用同一份潜向量 c_KV，所以缓存只存一份（DeepSeek 的「KV cache 省 93%」就是这个）。',
			'「矩阵吸收合并」实现把 W_ukv 叠进 W_q / W_o，运行时不必真的把每个头升回来——面板画的是朴素实现。'
		]
	}),

	swa: (s) => ({
		lanes: [
			{
				label: 'Q：低秩 → 升维 → RoPE',
				cards: [
					{ t: 'x·W_q', s: `[${s.d}→${s.ql}]`, p: ['swa-q'] },
					{ t: '·W_q↑', s: `${s.H} 头`, p: ['swa-q-up'] },
					{ t: 'Norm + RoPE', p: ['swa-q-norm-rope', 'swa-q-rope'] }
				]
			},
			{
				label: 'KV：单头 MQA',
				cards: [
					/* K = V 单头直投：真实 [d_model → head_dim]，不是 q_lora（那一路只有 Q 走） */
					{ t: 'x·W_kv', s: `[${s.d}→${s.hd}]`, p: ['swa-kv'] },
					{ t: 'Norm + RoPE', s: 'K = V 共用', p: ['swa-kv-norm-rope'] }
				]
			},
			{
				label: '滑窗打分 → softmax → ×V',
				cards: [
					{ t: 'Q·Kᵀ/√d', s: `只看最近 ${s.win} 个`, p: ['swa-score'] },
					{ t: '掩码 + softmax', p: ['swa-attn'] },
					{ t: '×V', p: ['swa-attn'] },
					{ t: '逆 RoPE', p: ['swa-attn'] }
				]
			},
			{
				label: '输出 → 缓存',
				cards: [
					{ t: '每组降秩', p: ['swa-out-a'] },
					{ t: '拼组 ·W_O^B', p: ['swa-out-b'] },
					/* 缓存上限就是窗口本身（真实 128）；写死 4 是演示里那几列，属于说得不实的数字 */
					{ t: `滑窗 KV ≤ ${s.win}`, s: '超出就丢最旧的', tone: 'state', p: ['swa-cache'] }
				]
			}
		],
		links: [
			['0-2', '2-0'],
			['1-1', '2-0'],
			['2-3', '3-0']
		],
		notes: [
			`滑窗注意力：每个 token 只看最近 ${s.win} 个（真实窗口），序列再长，每步的算力与缓存都不涨。`,
			'代价是窗口之外的信息彻底丢了——所以后面的层要靠 CSA / CSA2 的压缩 KV 把远处历史「摘要」回来。'
		]
	}),

	csa: (s) => ({
		lanes: [
			{
				label: 'Q：低秩 → 升维 → RoPE',
				cards: [
					{ t: 'x·W_q', p: ['csa-q'] },
					{ t: '·W_q↑', p: ['csa-q-up'] },
					{ t: 'Norm + RoPE', p: ['csa-q-norm-rope'] }
				]
			},
			{
				label: 'KV：滑窗内精确值',
				cards: [
					{ t: 'x·W_kv', s: 'K = V', p: ['csa-kv'] },
					{ t: 'Norm + RoPE', p: ['csa-kv-norm-rope'] }
				]
			},
			{
				label: '压缩 KV：值 + 打分',
				cards: [
					{ t: 'W_gate 出值/打分', p: ['csa-compress-gate'] },
					{ t: '+ APE', s: '绝对位置', p: ['csa-sape'] },
					{ t: '组内加权池化', s: '4 → 1 条', p: ['csa-compress-pool'] }
				]
			},
			{
				label: 'indexer：k^I 的压缩',
				cards: [
					{ t: 'W_gate 出值/打分', p: ['csa-idx-compress-gate'] },
					{ t: '+ APE', p: ['csa-idx-sape'] },
					{ t: '池化', p: ['csa-idx-compress-pool'] }
				]
			},
			{
				label: 'indexer：q^I 打分 → top-k',
				cards: [
					{ t: 'q^I', p: ['csa-indexer-q'] },
					{ t: 'q^I·k^Iᵀ', p: ['csa-indexer-score'] },
					{ t: '⊙ w_h', p: ['csa-indexer-w'] },
					{ t: 'Σ + top-k', s: `留 ${s.topk} 条`, p: ['csa-indexer-logits'] }
				]
			},
			{
				label: '一次 softmax 吃掉两类 KV',
				cards: [
					{ t: 'Q·Kᵀ/√d', s: '精确列 + 压缩列', p: ['csa-score'] },
					{ t: '掩码 + softmax + ×V', p: ['csa-attn'] }
				]
			},
			{
				label: '输出 + 缓存',
				cards: [
					{ t: '每组降秩', p: ['csa-out-a'] },
					{ t: '拼组 ·W_O^B', p: ['csa-out-b'] },
					{ t: 'KV 缓存', tone: 'state', p: ['csa-cache'] }
				]
			}
		],
		links: [
			['0-2', '5-0'],
			['1-1', '5-0'],
			['2-2', '5-0'],
			['4-3', '5-0'],
			['5-1', '6-0']
		],
		notes: [
			'CSA（C4）= 滑窗内保留精确 KV + 窗外只保留「每 4 个 token 压成 1 条」的摘要，压缩比 4。',
			'indexer 是另一个更窄的注意力（自带一套压缩 K），只负责「哪几条压缩 KV 值得看」，选出 top-k 喂给真正的注意力。'
		]
	}),

	hca: (s) => ({
		lanes: [
			{
				label: 'Q：低秩 → 升维 → RoPE',
				cards: [
					{ t: 'x·W_q', p: ['hca-q'] },
					{ t: '·W_q↑', p: ['hca-q-up'] },
					{ t: 'Norm + RoPE', p: ['hca-q-norm-rope'] }
				]
			},
			{
				label: 'KV：滑窗内精确值',
				cards: [
					{ t: 'x·W_kv', s: 'K = V', p: ['hca-kv'] },
					{ t: 'Norm + RoPE', p: ['hca-kv-norm-rope'] }
				]
			},
			{
				label: '压缩：128 个 → 1 条',
				cards: [
					{ t: 'W_gate 出值/打分', p: ['hca-compress-gate'] },
					{ t: '128 个一组取平均', s: '整段历史只剩几列', p: ['hca-compress-pool'] }
				]
			},
			{
				label: '一次 softmax',
				cards: [
					{ t: 'Q·Kᵀ/√d', s: '精确列 + 压缩列 + sink', p: ['hca-score'] },
					{ t: '掩码 + softmax + ×V', p: ['hca-attn'] }
				]
			},
			{
				label: '输出 + 缓存',
				cards: [
					{ t: '每组降秩', p: ['hca-out-a'] },
					{ t: '拼组 ·W_O^B', p: ['hca-out-b'] },
					{ t: 'KV 缓存', tone: 'state', p: ['hca-cache'] }
				]
			}
		],
		links: [
			['0-2', '3-0'],
			['1-1', '3-0'],
			['2-1', '3-0'],
			['3-1', '4-0']
		],
		notes: [
			'C128：压缩比 128，整段历史被压成极短的摘要，配一个固定的 sink 列兜住「必须看」的位置。',
			'不再有 indexer——压缩得太狠，干脆全看，省掉挑 top-k 的那一跳。'
		]
	}),

	c2f: (s) => csa2FullBody(s),

	c2u: () => ({
		lanes: [
			{
				label: 'Q：低秩 → 升维 → RoPE',
				cards: [
					{ t: 'x·W_q', p: ['c2u-q'] },
					{ t: '·W_q↑', p: ['c2u-q-up'] },
					{ t: 'RoPE', p: ['c2u-q-rope'] }
				]
			},
			{
				label: 'KV：单头精确值',
				cards: [
					{ t: 'x·W_kv', s: 'K = V', p: ['c2u-kv'] },
					{ t: 'Norm + RoPE', p: ['c2u-kv-norm-rope'] }
				]
			},
			{
				label: '不做压缩：搭便车',
				cards: [
					{ t: '读共享压缩 KV', s: '本层不写', tone: 'state' },
					{ t: '读全局 KV 候选池', s: '本层不索引', tone: 'state' }
				]
			},
			{
				label: '一次 softmax（同 Full）',
				cards: [
					{ t: 'Q·Kᵀ/√d', p: ['c2u-score'] },
					{ t: '掩码 + softmax + ×V', p: ['c2u-attn'] }
				]
			},
			{
				label: '输出 + 缓存',
				cards: [
					{ t: '每组降秩', p: ['c2u-out-a'] },
					{ t: '拼组 ·W_O^B', p: ['c2u-out-b'] },
					{ t: 'KV 缓存', tone: 'state', p: ['c2u-cache'] }
				]
			}
		],
		links: [
			['0-2', '3-0'],
			['1-1', '3-0'],
			['2-1', '3-0'],
			['3-1', '4-0']
		],
		notes: [
			'Reuse 层（层 3 / 4 / 7）：压缩 KV、indexer、全局 KV 全部复用上游 Full 层算好的，',
			'本层只花「Q 投影 + 注意力 + 输出投影」——这正是 40 层里只有 4 层写压缩 KV 的原因。'
		]
	}),

	c2i: () => ({
		lanes: [
			{
				label: 'Q：低秩 → 升维 → RoPE',
				cards: [
					{ t: 'x·W_q', p: ['c2i-q'] },
					{ t: '·W_q↑', p: ['c2i-q-up'] },
					{ t: 'RoPE', p: ['c2i-q-rope'] }
				]
			},
			{
				label: 'KV：单头精确值',
				cards: [
					{ t: 'x·W_kv', s: 'K = V', p: ['c2i-kv'] },
					{ t: 'Norm + RoPE', p: ['c2i-kv-norm-rope'] }
				]
			},
			{
				label: '池内重打分：只跑 indexer',
				cards: [
					{ t: 'q^I', p: ['c2i-indexer-q'] },
					{ t: 'q^I·k^Iᵀ + ReLU', p: ['c2i-indexer-score'] },
					{ t: '⊙ w_h', p: ['c2i-indexer-w'] },
					{ t: 'Σ + top-k', p: ['c2i-indexer-logits'] }
				]
			},
			{
				label: '一次 softmax',
				cards: [
					{ t: 'Q·Kᵀ/√d', p: ['c2i-score'] },
					{ t: '掩码 + softmax + ×V', p: ['c2i-attn'] }
				]
			},
			{
				label: '输出 + 缓存',
				cards: [
					{ t: '每组降秩', p: ['c2i-out-a'] },
					{ t: '拼组 ·W_O^B', p: ['c2i-out-b'] },
					{ t: 'KV 缓存', tone: 'state', p: ['c2i-cache'] }
				]
			}
		],
		links: [
			['0-2', '3-0'],
			['1-1', '3-0'],
			['2-3', '3-0'],
			['3-1', '4-0']
		],
		notes: [
			'Reindex 层（层 6）：压缩 KV 不再新写，但 indexer 重跑一遍——',
			'因为这一层的 Q 变了，「哪些压缩条目值得看」的答案也跟着变。'
		]
	}),

	gdn: (s) => ({
		lanes: [
			{
				label: '投影',
				cards: [
					{ t: 'q, k, v = x·W', s: `${s.H} 头`, p: ['gdn-qkv'] },
					{ t: '短卷积 kernel 4', s: '无 RoPE', p: ['gdn-conv'] }
				]
			},
			{
				label: '门控：β 写门 / α 衰减',
				cards: [{ t: 'β, α = 投影 + σ', s: '每一步都算', p: ['gdn-gates'] }]
			},
			{
				label: 'delta 规则：预测 → 误差',
				cards: [
					{ t: 'Ŝᵀk', s: '状态先预测', p: ['gdn-pred'] },
					{ t: '误差 v − Ŝᵀk', p: ['gdn-err'] }
				]
			},
			{
				label: '更新状态 → 读出',
				cards: [
					{ t: 'S ← (1−α)S + βkδᵀ', s: '状态是个矩阵', tone: 'state', p: ['gdn-update'] },
					{ t: 'o = Sᵀq', p: ['gdn-read'] }
				]
			}
		],
		links: [
			['0-1', '2-0'],
			['1-0', '2-0'],
			['2-1', '3-0'],
			['3-0', '3-1']
		],
		notes: [
			'Gated DeltaNet 是线性注意力：没有 [S×S] 的分数矩阵，只有一个小状态矩阵 S，逐步更新。',
			'所以解码时每步的计算量与序列长度无关；代价是"记住什么"由门控决定，不像 softmax 那样精确回看。'
		]
	}),

	gattn: (s) => ({
		lanes: [
			{
				label: 'Q / KV 投影',
				cards: [
					{ t: 'q = x·W_q', p: ['gattn-q'] },
					{ t: 'k, v = x·W_kv', s: 'GQA 1 组', p: ['gattn-kv'] }
				]
			},
			{
				label: '打分 → 掩码 → 乘 V',
				cards: [
					{ t: 'Q·Kᵀ/√d', p: ['gattn-score'] },
					{ t: '因果掩码 + softmax', p: ['gattn-mask-av'] },
					{ t: 'P·V', p: ['gattn-mask-av'] }
				]
			},
			{
				label: '输出投影',
				cards: [
					{ t: `拼接 ${s.H} 个头`, p: ['gattn-out'] },
					{ t: '·W_o', p: ['gattn-out'] }
				]
			}
		],
		links: [
			['0-1', '1-0'],
			['1-2', '2-0']
		],
		notes: ['Qwen3.8 的 GDN 层之后插一层标准注意力，把局部状态里丢掉的长程信息补回来。']
	}),

	kda: () => ({
		lanes: [
			{
				label: '投影 + 短卷积',
				cards: [
					{ t: 'q, k, v = x·W', s: '无 RoPE · 头数同', p: ['kda-qkv'] },
					{ t: '短卷积 kernel 4', s: '唯一的位置来源', p: ['kda-conv'] }
				]
			},
			{
				label: '门控：α 逐通道（有 −5 下限）/ β',
				cards: [{ t: 'α = exp(max(g, −5))', s: '每行一个系数', p: ['kda-gates'] }]
			},
			{
				label: 'delta 规则：预测 → 误差',
				cards: [
					{ t: 'S̃ = diag(α)·S', s: '逐行衰减', p: ['kda-pred'] },
					{ t: '误差 v − S̃ᵀk', p: ['kda-err'] }
				]
			},
			{
				label: '更新状态 → 读出',
				cards: [
					{ t: 'S ← diag(α)S + βkéᵀ', s: '状态是矩阵，无 KV 缓存', tone: 'state', p: ['kda-update'] },
					{ t: 'o = Sᵀq', p: ['kda-read'] }
				]
			}
		],
		links: [
			['0-2', '2-0'],
			['1-0', '2-0'],
			['2-1', '3-0'],
			['3-0', '3-1']
		],
		notes: [
			'KDA 与 GDN 同属 delta rule 家族，但**遗忘门是逐通道的**（每个 key 通道一个系数），而且被 gate_lower_bound = −5 夹住：每步至少保留 e⁻⁵ ≈ 0.67%。',
			'GLM-5.3-Flash 的 34 层线性层全部不做 RoPE——位置信息只由短卷积（kernel 4）和递推顺序携带，这是 1M 上下文下省位置编码开销的关键取舍。'
		]
	}),

	'glm-dsa': () => ({
		lanes: [
			{
				label: 'Q：低秩 → 升维（NoPE）',
				cards: [
					{ t: 'x·W_q', s: '低秩', p: ['dsa-q'] },
					{ t: 'RMSNorm + ·W_q↑', p: ['dsa-q'] }
				]
			},
			{
				label: 'KV：共享潜向量',
				cards: [
					{ t: 'x·W_a', s: '所有头共享', p: ['dsa-kv'] },
					{ t: 'RMSNorm → [k_nope | v]', p: ['dsa-kv'] }
				]
			},
			{
				label: '索引器：窄 Q',
				cards: [{ t: 'q^I = x·W_iq', s: '只为打分', p: ['dsa-index-q'] }]
			},
			{
				label: '打分 → top-k',
				cards: [
					{ t: 'q^I·k^Iᵀ + ReLU', s: '逐头加权求和', p: ['dsa-index-score'] },
					{ t: 'top-k + 近邻永远保留', p: ['dsa-index-score'] }
				]
			},
			{
				label: '稀疏 softmax',
				cards: [
					{ t: 'Q·Kᵀ/√d', p: ['dsa-attn'] },
					{ t: '掩码（因果 ∧ top-k）+ softmax + ×V', p: ['dsa-attn'] }
				]
			},
			{
				label: '输出 + 缓存',
				cards: [
					{ t: '拼接头 ·W_O', p: ['dsa-out'] },
					{ t: 'KV 缓存（仅 c_KV）', tone: 'state', p: ['dsa-cache'] }
				]
			}
		],
		links: [
			['2-0', '3-0'],
			['3-1', '4-0'],
			['0-1', '4-0'],
			['1-1', '4-0'],
			['4-1', '5-0']
		],
		notes: [
			'DSA 不改注意力公式，只改"算哪些格子"：索引器先给历史 token 打分、每行只留 top-2048，主注意力的分数矩阵因此稀疏。',
			'GLM 这一层是 NoPE MLA（qk_rope_head_dim = 0）——缓存里连 64 维的 k_pe 都省了，所以每 token 只存 kv_lora_rank 个数字。'
		]
	})
};

// ── ② FFN / MoE ──────────────────────────────────────────────────

/**
 * FFN 面板。
 *
 * `hashed` 必须由调用方按**这一层实际产出的步骤**给，不能从插件 id 猜：`deepseek-moe`
 * 一个 id 同时覆盖「学出来的 router」和「hash 路由」两种层（V4 前 3 层是后者），
 * 猜错就画出流程里不存在的步骤，卡片被过滤成不可点。
 */
function ffnBody(ffnId: string, s: Shapes, hashed: boolean): PanelBody {
	if (ffnId === 'deepseek-moe' || ffnId === 'moe' || ffnId.includes('moe')) {
		return {
			lanes: [
				hashed
					? {
							label: '路由：按 token id 查表',
							cards: [
								{
									t: 'hash(token_id) 查表',
									s: `固定 ${s.expertsTopk} 个专家`,
									p: ['moe-hash-lookup']
								}
							]
						}
					: {
							label: `路由：每 token 打 ${s.experts} 个分`,
							cards: [
								{ t: '·W_r 打分', s: `[${s.d}→${s.experts}]`, p: ['moe-route'] },
								{ t: 'softmax + top-k', s: `每行留 ${s.expertsTopk} 个`, p: ['moe-probs-select'] }
							]
						},
				{
					label: '专家内部 = 一个小 FFN',
					cards: [
						{ t: '批量矩阵乘', s: '只算被分到的 token', p: ['moe-experts'] },
						{ t: 'SiLU', p: ['moe-expert-act'] },
						{ t: '·W_down', p: ['moe-expert-down'] }
					]
				},
				{
					label: '合并：加权和 + 共享',
					cards: [
						{ t: 'Σ g_i·E_i(x)', p: ['moe-shared-add'] },
						{ t: '+ 共享专家', s: '永远激活', p: ['moe-shared-add'] }
					]
				}
			],
			links: [
				[hashed ? '0-0' : '0-1', '1-0'],
				['1-2', '2-0'],
				['2-0', '2-1']
			],
			notes: [
				...(hashed
					? [
							'这几层的 MoE 不学路由：token id 直接查表决定去向，门控权重均分——改输入内容也不会改变选择。'
						]
					: []),
				`共 ${s.experts} 个路由专家，每个 token 只用其中 ${s.expertsTopk} 个——「参数大、计算小」的来源。`,
				'共享专家每层都算，负责那些「所有 token 都需要」的通用变换。'
			]
		};
	}
	return {
		lanes: [
			{
				label: '两层线性 + 激活',
				cards: [
					{ t: 'x·W_up', s: `[${s.d}→${4 * s.d}]`, p: ['ffn-up'] },
					{ t: 'SiLU', p: ['ffn-act'] },
					{ t: '·W_down', s: `→ ${s.d} 维`, p: ['ffn-down'] }
				]
			}
		],
		links: [],
		notes: ['稠密 FFN：每个 token 都走同一套权重，没有路由、没有专家。']
	};
}

// ── 残差：普通残差 / mHC 两块分开 ───────────────────────────────────

/**
 * mHC（Single-Pass Multi-stream Hyper-Connections）单独成一块。
 *
 * 之前它和"普通残差"共用一块面板（标题随模型切换），结果 V4 / V4.1 上那块面板
 * 既在讲残差的加法、又在讲 S 条流的门控，读者分不清哪句是哪件事。mHC 是**结构**
 * 上的替换（1 条流 → S 条流），不是"加法怎么写"的变体，所以剥出来单画：
 *
 *   门控（每个子层三段）→ 读：pre 混合 → 子层 → 写：post 分发 + 跨流 comb → hc_head
 *
 * 主干上那两个 ⊕「mHC 写回」就是这里的"写"那一步落地的位置。
 */
/**
 * mHC 面板：按"时间"排，不按"种类"排。
 *
 * 早先按 gates / read / write 三行分类摆，行是横向串起来的，读起来就像
 * 「子层 1 的 gates → 子层 2 的 gates」——顺序是错的。这里改成两条时间线
 * （每个子层一条：门控 → 读 → 子层 → 写），箭头从上一行末尾折到下一行开头，
 * 和主干上"注意力在下、FFN 在上"的走法一致。
 */
function mhcBody(
	hc: number,
	attnSteps: string[],
	ffnSteps: string[],
	ffnsMoE: boolean,
	singlePass = false
): PanelBody {
	const streams = `${hc} 条流`;
	return {
		lanes: [
			{
				label: '注意力子层',
				cards: [
					{ t: '门控 W_hc^attn', s: '（前）pre·post·comb', p: ['mhc-gates-attn'] },
					{ t: 'pre 混合 + Norm', s: `（前）${streams} → 1`, p: ['mhc-pre-attn'] },
					{ t: '注意力', s: '点这里 ▶ 进动画', p: attnSteps, tone: 'attn' },
					{ t: 'post 写回 + comb', s: `（后）1 → ${streams}`, p: ['mhc-post-attn'] }
				]
			},
			{
				label: 'FFN 子层',
				cards: [
					{ t: '门控 W_hc^ffn', s: '（前）pre·post·comb', p: ['mhc-gates-ffn'] },
					{ t: 'pre 混合 + Norm', s: `（前）${streams} → 1`, p: ['mhc-pre-ffn'] },
					{
						t: ffnsMoE ? 'FFN / MoE' : 'FFN',
						s: '点这里 ▶ 进动画',
						p: ffnSteps,
						tone: 'ffn'
					},
					{ t: 'post 写回 + comb', s: `（后）1 → ${streams}`, p: ['mhc-post-ffn'] }
				]
			},
			{
				label: '收尾',
				cards: [
					{ t: `hc_head：${streams} → 1`, s: '门控加权平均，不写回', p: ['mhc-head'] }
				]
			}
		],
		links: [
			['0-3', '1-0'],
			['1-3', '2-0']
		],
		notes: [
			`残差不是 1 条流而是 ${hc} 条：${hc} 份隐藏状态一起往前走，主干上那条线其实是 ${hc} 条叠在一起。`,
			'每个子层外面固定三步：算门控（pre / post / comb 一次出）→ 读（Σ pre_k·r_k 混成 1 条再过 RMSNorm）→ 子层 → 写（post_k·y 分发回每条流，再按 comb 跨流重分配）。主干上的两个 ⊕ 就是「写」。',
			'带「（前）/（后）」的是**残差自己**的三步；中间的「注意力」/「FFN / MoE」才是子层本体，点它跳动画。',
			...(singlePass
				? [
						'Single-Pass（V4.1）把 FFN 子层的门控提前到上一次写回之前算，数值与这里的顺序执行完全相同——图上仍按顺序画，好读。'
					]
				: []),
			// 残差阶段关着时，这块面板仍然画着（主干上两个「⊕ mHC 写回」一直在），
			// 但流程里没有它的步骤——不说明一句，读者会以为开关没生效。
			]
	};
}

function residualBody(): PanelBody {
	return {
		lanes: [
			{
				label: '两次加回主干',
				cards: [
					{ t: 'x + O_attn', p: ['residual-attn'] },
					{ t: 'x₁ + O_ffn', p: ['residual-ffn'] }
				]
			}
		],
		links: [],
		notes: ['普通残差：子层的输出直接加回输入，形状不变——图上是主干旁那条绕行的箭头。']
	};
}

// ── 组装 ─────────────────────────────────────────────────────────

export function buildLlmPoster(input: LlmPosterInput): PosterSpec {
	const has = new Set(input.steps);
	const s: Shapes = {
		seq: input.cfg.seq_len,
		d: input.real.d_model,
		H: input.real.num_heads,
		hd: input.real.head_dim,
		ql: input.real.q_lora_rank ?? input.real.d_model,
		win: input.real.swa_window ?? input.cfg.swa_window ?? 4,
		topk: input.real.index_topk ?? 512,
		experts: input.real.num_routed_experts ?? 0,
		expertsTopk: input.real.top_k ?? 0
	};
	/**
	 * 真实残差流数。演示配置只画 2 条（4 条并排太挤），但图上凡是说"几条流"的地方
	 * 都得说真实的 4 —— 否则主干、面板、左边的旁路线三处互相打架。
	 */
	const hcStreams = input.real.hc_mult ?? input.cfg.hc_mult ?? 4;
	/**
	 * 面板卡片与主干框共用的过滤：`picks` 里只留真的在流程里的步骤。
	 *
	 * 残差族（`mhc-*` / `residual-*`）不做例外：关掉「残差」阶段时 mHC / 普通残差
	 * 的面板和主干上的 ⊕ 一起收起，和其他模块完全一样。
	 */
	const keep = (id: string) => has.has(id);

	/** 只保留真的在流程里的步骤 id：阶段关掉时框自动变成"纯图示" */
	const pk = (...ids: (string | undefined)[]) => {
		const list = ids.filter((x): x is string => !!x && keep(x));
		return list.length ? list : undefined;
	};

	/*
	 * 主干上那两个大方框（Attention / FFN）代表**整段**，不是某一步：
	 * 播放时它们该一直亮着，告诉读者"现在走到哪一段了"；具体算子由面板里的卡片亮。
	 * 步骤 id 的族前缀是稳定的（`attn-q` / `mla-…` / `c2f-…` / `moe-…`），按前缀归段最省事。
	 */
	const ATTN_STEPS = /^(attn|mla|swa|csa|hca|c2f|c2u|c2i|gdn|gattn|kda|dsa)-/;
	const FFN_STEPS = /^(ffn|moe)-/;
	const attnSteps = input.steps.filter((id) => ATTN_STEPS.test(id));
	const ffnSteps = input.steps.filter((id) => FFN_STEPS.test(id));
	/*
	 * RMSNorm 在流程里没有独立步骤（归一化和下一步的投影是一起算的），
	 * 所以它绑"下一个吃它输出的那一步"：点了就跳到那一步开始播。
	 * 对应阶段关掉时退回全流程最后一步，至少点得动、不装死。
	 */
	const lastStep = input.steps.at(-1);
	/*
	 * mHC 模型（V4 / V4.1 / GLM）的归一化**画在** `mhc-pre-*` 那页里（pre 混合 → RMSNorm → X），
	 * 所以点 RMSNorm 要落到那一页，而不是它的下一页（`attnSteps[0]`）。
	 * 普通残差模型（R1 / Qwen）没有这一步——归一化并进下一步的投影里算了，只能落到下一步。
	 */
	const preNormAttn = has.has('mhc-pre-attn') ? 'mhc-pre-attn' : null;
	const preNormFfn = has.has('mhc-pre-ffn') ? 'mhc-pre-ffn' : null;

	const onAttn = input.on.has('attention');
	const onFfn = input.on.has('ffn-moe');
	const onRes = input.on.has('residual');
	const onEmb = input.on.has('embedding-lookup');
	const onHead = input.on.has('lm-head');
	const onEngram = input.on.has('engram');

	// ── 右侧面板：先按顺序堆出来，最后再纵向对位到主干上 ──
	const blocks: { panel: PosterPanel; edges: PosterEdge[] }[] = [];
	let py = 104;

	if (onAttn) {
		// 插件 id 与"族"不是一一对应：CSA2 的三个角色（full / reindex / reuse）是同一套
		// 算法在"谁算谁共享"上的差别，面板结构共用一份，只是行不同
		const famId = ALIAS[input.attnId] ?? input.attnId;
		const fam = FAMILY[famId] ?? FAMILY.mha;
		/*
		 * 同是 `csa2-full`，编码器段与解码器段的第 3 条 lane 不同：解码器 Full 层
		 * 不产 `c2f-compress-*`，改用 `c2f-global-kv` / `c2f-candidate`。
		 * 按插件 id 画「压缩 KV」那两卡会被 keep() 过滤成空 picks（框还在、点不动）。
		 */
		const body =
			famId === 'c2f' ? csa2FullBody(s, input.steps.includes('c2f-global-kv')) : fam(s);
		const built = buildPanel('a', 'p-attn', `注意力：${input.attnName}`, 'attn', py, body, keep);
		blocks.push(built);
		py += built.panel.h + 22;
	}

	if (onFfn) {
		/*
		 * 「这一层的 MoE 走哪种路由」看**实际产出的步骤**，不看插件 id。
		 * V4 的 hash 层（`n_hash_layers`）只有 `moe-hash-lookup` 一步，没有
		 * `moe-route` / `moe-probs-select`；按 id 猜的话面板会画出那两张卡，
		 * 再被 `keep()` 过滤成空 `picks` —— 框还在、但点不动（灰的）。
		 */
		const hashed = input.steps.includes('moe-hash-lookup');
		const built = buildPanel(
			'f',
			'p-ffn',
			`FFN / MoE：${input.ffnName}`,
			'ffn',
			py,
			ffnBody(input.ffnId, s, hashed),
			keep
		);
		blocks.push(built);
		py += built.panel.h + 22;
	}

	if (onRes && input.residual === 'mhc' && (onAttn || onFfn)) {
		// mHC 就是 residual 阶段的实现：关掉阶段，连面板带主干上的 ⊕ 一起收起来，
		// 和注意力 / FFN 的处理一致（不留"点不动的图示"）
		// Single-Pass 是 V4.1 才有的变体，V4 不能也挂上这个后缀
		const singlePass = !!input.cfg.hc_pre_from_prev_sublayer;
		const built = buildPanel(
			'h',
			'p-mhc',
			singlePass
				? `mHC：多流残差（${hcStreams} 条流 · Single-Pass）`
				: `mHC：多流残差（${hcStreams} 条流）`,
			'state',
			py,
			mhcBody(hcStreams, attnSteps, ffnSteps, input.ffnId.includes('moe'), singlePass),
			keep
		);
		blocks.push(built);
		py += built.panel.h + 22;
	}

	if (onRes && input.residual === 'plain') {
		// 和 mHC 同一套规则：阶段关掉时整块面板收起
		const built = buildPanel('r', 'p-res', '残差：普通残差', 'state', py, residualBody(), keep);
		blocks.push(built);
		py += built.panel.h + 22;
	}

	if (onEngram) {
		/*
		 * Engram 是 V4.1 的「查表记忆」：层输入先被哈希成 n-gram 去查一张大表，
		 * 再投影成 key / value，用门控加回残差流。它挂在层的最前面（主干最底下），
		 * 所以排序之后总是最后一块。
		 *
		 * 卡片尺寸一律是**真实值**（`REAL_V4_1` 的 `engram_*` 字段，由页面经
		 * `input.real` 传进来）：
		 *   表 2 张 × 384,006,168 行 × 256 维 fp8 ≈ 98 GB/张（合计 ≈ 196B 参数）
		 *   e = (n−1)·H 个哈希列 × 256 维 = 3×8×256 = 6144
		 *   W_wkv 把 6144 投到 d_model·(hc+1) = 5120×5 = 25600（每条流一个 key + 一份共享 value）
		 */
		const eRows = input.real.engram_num_embeddings?.[0] ?? 0;
		const eDim = input.real.engram_head_dim ?? 0;
		const nGram = input.real.engram_max_ngram_size ?? 4;
		const eHeads = input.real.engram_n_heads ?? 8;
		const eComp = input.real.engram_compressed_vocab_size ?? 0;
		const cols = (nGram - 1) * eHeads;
		const built = buildPanel(
			'e',
			'p-engram',
			'Engram：层输入查表记忆',
			'state',
			py,
			{
				lanes: [
					{
						label: 'n-gram 哈希 → 查表',
						cards: [
							{ t: '归一化 x', s: `压缩词表 ${eComp.toLocaleString()}`, p: ['engram-normalize'] },
							{
								t: `${nGram - 1} 种前缀哈希`,
								s: `${cols} 列 = ${nGram - 1}×${eHeads} 头`,
								p: ['engram-hash']
							},
							{
								t: '查表拼出 e',
								s: `${eRows.toLocaleString()} 行 × ${eDim} 维`,
								p: ['engram-lookup']
							}
						]
					},
					{
						label: '投影成 key / value',
						cards: [
							{
								t: 'e·W → k | v',
								s: `[${cols * eDim}→${s.d * (hcStreams + 1)}]`,
								p: ['engram-wkv']
							},
							{ t: '每流 1 个 key', s: '+ 1 份共享 value', p: ['engram-wkv'] }
						]
					},
					{
						label: `门控注入 ${hcStreams} 条流`,
						cards: [
							{ t: 'σ(√|dot|)', s: '∈ (0,1)', p: ['engram-gate'] },
							{ t: 'g ⊙ v 加回', s: `${hcStreams} 条流各加回`, p: ['engram-gate-mul'] }
						]
					}
				],
				links: [
					['0-2', '1-0'],
					['1-1', '2-0']
				],
				notes: [
					`表是 fp8：${eRows.toLocaleString()} 行 × ${eDim} 维 ≈ 98 GB/张，两张合计 ≈ 196B 参数——查表不乘矩阵，所以参数几乎零激活。`,
					'只有 engram_layer_ids 声明过的层才有这张表（真实第 2、15 层），其余层直接跳过，链路不变。'
				]
			},
			keep
		);
		blocks.push(built);
		py += built.panel.h + 22;
	}

	// ── 主干：自上而下堆 ──
	const trunk: TrunkSpec[] = [];
	trunk.push({
		id: 'out',
		title: '下一个 token',
		sub: `在 ${input.real.vocab_size} 个候选里取最大`,
		tone: 'io',
		h: 46,
		// 顶上的"下一个 token"就是 LM Head 那一步的产物，跟着点得动
		picks: pk('lm-head-project')
	});
	if (onHead) {
		trunk.push({
			id: 'head',
			title: 'LM Head',
			sub: `·W_V · [${input.real.d_model}×${input.real.vocab_size}]`,
			tone: 'io',
			h: 52,
			picks: pk('lm-head-project')
		});
	}
	trunk.push({
		id: 'normf',
		title: 'RMSNorm',
		sub: '最后归一化',
		tone: 'white',
		h: 40,
		picks: pk(onHead ? 'final-norm' : lastStep)
	});
	if (onFfn) {
		// 残差阶段关掉时，⊕ 和旁路线一起收起来（这块就不画了）
		if (onRes) {
			trunk.push({
				id: 'add2',
				title: input.residual === 'mhc' ? '⊕ mHC 写回' : '⊕ 残差相加',
				sub: input.residual === 'mhc' ? `${hcStreams} 条流 · post + comb` : 'x + 子层输出',
				tone: 'state',
				h: 46,
				w: 190,
				picks: pk('mhc-post-ffn', 'residual-ffn')
			});
		}
		trunk.push({
			id: 'ffn',
			title: input.ffnId.includes('moe') ? 'FFN / MoE' : 'FFN',
			sub: input.ffnName,
			tone: 'ffn',
			h: 62,
			picks: ffnSteps.length ? ffnSteps : undefined
		});
	}
	trunk.push({
		id: 'norm2',
		title: 'RMSNorm',
		sub: preNormFfn ? 'FFN 前归一化' : 'FFN 前归一化 · 与投影同页',
		tone: 'white',
		h: 40,
		picks: pk(onFfn ? (preNormFfn ?? ffnSteps[0]) : lastStep)
	});
	if (onAttn) {
		if (onRes) {
			trunk.push({
				id: 'add1',
				title: input.residual === 'mhc' ? '⊕ mHC 写回' : '⊕ 残差相加',
				sub: input.residual === 'mhc' ? `${hcStreams} 条流 · post + comb` : 'x + 子层输出',
				tone: 'state',
				h: 46,
				w: 190,
				picks: pk('mhc-post-attn', 'residual-attn')
			});
		}
		trunk.push({
			id: 'attn',
			title: 'Attention',
			sub: `${input.attnName} · ${input.real.num_heads} 头`,
			tone: 'attn',
			h: 62,
			picks: attnSteps.length ? attnSteps : undefined
		});
	}
	trunk.push({
		id: 'norm1',
		title: 'RMSNorm',
		sub: preNormAttn ? '注意力前归一化' : '注意力前归一化 · 与投影同页',
		tone: 'white',
		h: 40,
		picks: pk(onAttn ? (preNormAttn ?? attnSteps[0]) : lastStep)
	});
	if (onEngram) {
		// 层输入先过 Engram（真实顺序：层输入 → 记忆注入 → pre-mix → 注意力）
		trunk.push({
			id: 'engram',
			title: 'Engram',
			sub: `n-gram 查表 · 注入 ${hcStreams} 条流`,
			tone: 'state',
			h: 52,
			picks: pk(
				'engram-normalize',
				'engram-hash',
				'engram-lookup',
				'engram-wkv',
				'engram-gate',
				'engram-gate-mul'
			)
		});
	}
	trunk.push({
		id: 'emb',
		title: 'Embedding',
		sub: `查表 W_E · [${input.real.vocab_size}×${input.real.d_model}]`,
		tone: 'io',
		h: 52,
		picks: pk('embed-lookup')
	});
	trunk.push({
		id: 'tok',
		title: '文本 → token id',
		sub: `演示序列 ${input.cfg.seq_len} 个 token`,
		tone: 'io',
		h: 46,
		/*
		 * 分词本身没有单独的动画步骤（流程第一步就是 `embed-lookup`：拿 id 去查表），
		 * 所以这张卡指到那一步——否则它永远没有 picks、永远是灰的。
		 */
		picks: pk('embed-lookup')
	});

	const nodes: PosterNode[] = [];
	let ty = 86;
	trunk.forEach((it, i) => {
		const w = it.w ?? TW;
		nodes.push({
			id: it.id,
			title: it.title,
			sub: it.sub,
			tone: it.tone,
			x: it.w ? TX + (TW - w) / 2 : TX,
			y: ty,
			w,
			h: it.h,
			picks: it.picks,
			fontSize: it.w ? 11.5 : undefined
		});
		ty += it.h + (i === trunk.length - 1 ? 0 : GAP);
	});
	const trunkBottom = ty;

	// 高度先按主干算，面板对位之后（下面那段）再按实际占位补一次
	let H = Math.max(trunkBottom + 40, 480);

	// ── 主干连线：自下而上，箭头朝上，标注形状 ──
	const up = (from: string, to: string, dim?: string): PosterEdge => ({
		from,
		to,
		fromSide: 't',
		toSide: 'b',
		arrow: true,
		dim
	});
	// 主干箭头上的形状：序列长度用演示值（与动画一致），特征维用真实值
	const shape = `[${input.cfg.seq_len}×${input.real.d_model}]`;
	const edges: PosterEdge[] = [];

	const order = trunk.map((t) => t.id).reverse(); // 底 → 顶
	for (let i = 0; i < order.length - 1; i++) {
		const a = order[i];
		const b = order[i + 1];
		const dim =
			a === 'tok' ? `token id × ${input.cfg.seq_len}` : b === 'head' ? shape : a === 'head' ? `[${input.cfg.seq_len}×${input.real.vocab_size}]` : shape;
		edges.push(up(a, b, dim));
	}
	// 顶点：最后一个 → 画布外不再画（"下一个 token" 就是终点）

	/** 残差旁路：从子层入口抄近道到 ⊕ 的左侧（走在主干左边的窄道里） */
	const byId = new Map(nodes.map((n) => [n.id, n]));
	const bypass = (tapId: string, addId: string, dx = 0, dy = 0): PosterEdge => {
		const tap = byId.get(tapId)!;
		const add = byId.get(addId)!;
		const tx = TX - 34 + dx;
		const yTap = tap.y + tap.h / 2 + dy;
		const yAdd = add.y + add.h / 2 + dy;
		return {
			points: [
				[tap.x, yTap],
				[tx, yTap],
				[tx, yAdd],
				[add.x, yAdd]
			],
			arrow: true
		};
	};
	/*
	 * 残差旁路：普通残差一根线；mHC 上它扛的是**多条流**，就画成一组平行细线——
	 * 一条流一根（真实 `hcStreams` 条，V4 / V4.1 = 4），和面板里那句
	 * 「主干上那条线其实是 4 条叠在一起」对得上。早先只画 2 根、还在注释里说
	 * 「2 条平线 = 2 条流」，跟真实流数打架。
	 *
	 * 左边从虚线组框（`TX - 40`）到主干（`TX`）只有 40px：4 根线间距 7px 刚好塞下；
	 * 起点 / 终点再各错开 3px，免得四根线在 ⊕ 的左边缘糊成一个点。
	 */
	const rails = (tapId: string, addId: string) => {
		const n = input.residual === 'mhc' ? Math.max(1, Math.min(4, hcStreams)) : 1;
		for (let i = 0; i < n; i++) edges.push(bypass(tapId, addId, i * 7, (i - (n - 1) / 2) * 3.2));
	};
	if (onRes && onAttn) rails('norm1', 'add1');
	if (onRes && onFfn) rails('norm2', 'add2');

	/*
	 * 纵向排布：面板一律从主干顶端开始往下堆，块间 24 的空隙。
	 *
	 * 早先是"把每块面板对准它在主干上的锚"（① 对准 Attention、② 对准 FFN……），可
	 * 面板一旦比主干高（V4.1 全开时四块面板 1100+），对位就会把它们越推越低，标题
	 * 下面白白空掉一大片。改成从顶部起排之后，空的那一截跑到图的最下面，那里本来就
	 * 是收尾的地方；左右对应关系交给虚线引出线去说，不再依赖纵向对齐。
	 */
	/*
	 * 面板顺序 = 它在主干上的锚从上往下的次序。
	 *
	 * 主干是自下而上的，所以"后发生"的层反而画在上面：FFN 在 Attention 上方、
	 * 残差挂在 FFN 那个 ⊕ 上、Engram 在最底下。面板要是固定按 注意力 → FFN 排，
	 * 就会出现「FFN 面板贴着 Attention 框」这种错位，引出线还得交叉。排序之后
	 * 左右一一对齐，序号也随位置统一（换模型不会变成另一套顺序）。
	 */
	const nodeAt = new Map(nodes.map((n) => [n.id, n]));
	const anchorOf: Record<string, string> = {
		'p-attn': 'attn',
		'p-ffn': 'ffn',
		'p-res': onFfn ? 'add2' : 'add1',
		'p-mhc': onFfn ? 'add2' : 'add1',
		'p-engram': 'engram'
	};
	const anchorY = (p: PosterPanel) => nodeAt.get(anchorOf[p.id] ?? '')?.y ?? 0;
	blocks.sort((a, b) => anchorY(a.panel) - anchorY(b.panel));
	const ORD = ['①', '②', '③', '④', '⑤', '⑥'];
	blocks.forEach((b, i) => {
		b.panel.title = `${ORD[i] ?? ''} ${b.panel.title}`;
	});

	const TOP = 86; // 与主干最上面那个框（下一个 token）齐平
	let y = TOP;
	for (const { panel, edges: own } of blocks) {
		const dy = y - panel.y;
		panel.y += dy;
		for (const c of panel.cards) c.y += dy;
		for (const l of panel.labels ?? []) l.y += dy;
		for (const e of own) for (const pt of e.points ?? []) pt[1] += dy;
		y += panel.h + 24;
	}

	const panelBottom = blocks.length ? Math.max(...blocks.map((b) => b.panel.y + b.panel.h)) : 0;
	H = Math.max(H, panelBottom + 46);

	const panels = blocks.map((b) => b.panel);
	// 画布宽度按最右的框裁：留着 300 多像素空白，图会显得没画满
	const canvasW = Math.max(PX, ...panels.map((p) => p.x + p.w), TX + TW) + 24;
	const panelEdges = blocks.flatMap((b) => b.edges);

	// 各面板统一成最宽的那块：右边缘齐平，右边也不再空掉半张画布
	if (panels.length) {
		const pw = Math.max(...panels.map((p) => p.w));
		for (const p of panels) p.w = pw;
	}

	// ── 虚线重复组：把「一层」框起来 ──
	// 主干是自下而上堆的，所以组框取"这一层所有框"的包围盒，不能假设第一个就是最下面的
	const groups: PosterGroup[] = [];
	const outside = new Set(['out', 'head', 'tok', 'emb', 'normf']);
	const inLayer = nodes.filter((n) => !outside.has(n.id));
	if (inLayer.length) {
		const top = Math.min(...inLayer.map((n) => n.y)) - 13;
		const bottom = Math.max(...inLayer.map((n) => n.y + n.h)) + 13;
		const seg = input.layerSegment ? ` · ${input.layerSegment}` : '';
		groups.push({
			id: 'layer',
			label: `× ${input.layerCount} 层${seg}`,
			// 右边留出 16px：引出线从这一道空隙里走到面板，不压虚线框
			x: TX - 40,
			y: top,
			w: TW + 56,
			h: bottom - top
		});
	}

	// ── 引出线：主干 → 面板 ──
	// 三条引出线挤在主干与面板之间那一道 32px 的缝里，各占一条竖道，
	// 否则三根线会重叠成一根、看不出谁连谁
	const leader = (fromId: string, panel: PosterPanel | undefined, lane: number): PosterEdge[] => {
		const n = byId.get(fromId);
		if (!n || !panel) return [];
		const y = n.y + n.h / 2;
		const lx = TX + TW + 22 + lane * 8;
		const ey = panel.y + panel.h / 2 - 10;
		return [
			{
				points: [
					[n.x + n.w, y],
					[lx, y],
					[lx, ey],
					[panel.x, ey]
				],
				dashed: true,
				arrow: false,
				tone: 'leader'
			}
		];
	};
	edges.push(...leader('attn', panels.find((p) => p.id === 'p-attn'), 0));
	edges.push(...leader('ffn', panels.find((p) => p.id === 'p-ffn'), 1));
	const resPanel = panels.find((p) => p.id === 'p-mhc' || p.id === 'p-res');
	edges.push(...leader(onFfn ? 'add2' : 'add1', resPanel, 2));
	edges.push(...leader('engram', panels.find((p) => p.id === 'p-engram'), 3));

	edges.push(...panelEdges);

	return {
		id: 'llm',
		title: `${input.modelName} · 一层里到底发生了什么`,
		subtitle: `第 ${input.layer + 1} / ${input.layerCount} 层（${input.layerLabel}）· ${input.attnName} + ${input.ffnName} · 尺寸为真实值（序列长度用演示值）`,
		width: canvasW,
		height: H,
		nodes,
		groups,
		panels,
		edges,
		legend: [
			{ label: '张量 / IO', tone: 'io' },
			{ label: '注意力数学', tone: 'attn' },
			{ label: 'FFN / 专家', tone: 'ffn' },
			{ label: '状态 / 缓存 / 残差', tone: 'state' }
		],
		// 图例压到左下角：面板比主干高时，那一截本来就是空的，正好拿它配平
		legendAt: { x: TX + 8, y: H - 34 }
	};
}
