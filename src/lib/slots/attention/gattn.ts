/**
 * Gated Attention（GAttn）：Qwen3.8 的**全局注意力层**——GDN 1+ 里每 4 层的那个"1"。
 *
 * 结构与 MHA 同构（Q·Kᵀ → 掩码 → softmax → P·V → 输出投影），核心区别是 **GQA**：
 * Q 头多、KV 头少（真实 24 / 4 = 6:1，演示 2 / 1）——多个 Q 头**共用同一份 K/V**，
 * KV 缓存因此只有 Q 头数的 1/6（1/2）。
 *
 * 与 GDN 的对照叙事：GDN 层把前缀压进固定状态（"记"），这一层对**全部历史**做精确检索（"查"）。
 * 27B 主线是**稠密**全局层（config 无 QSA 字段）；QSA 稀疏索引是 Flash-Next 的替换（v2）。
 * 真实还带 swish 输出门（`attn_output_gate`），演示用 MHA 式直投影、标注真实。
 */
import { matmul, mergeHeads, randMat, rope, softmaxRow, splitHeads, transpose, type Mat } from '$lib/core/mat';
import type {
	DataflowEdge,
	DataflowNode,
	DataflowSpec,
	LayerCtx,
	SemanticsSpec
} from '$lib/core/types';
import { REAL_QWEN3_8 } from '$lib/model/config';

export interface GattnWeights {
	/** [d_model × Q 总数]（真实 5120 × 6144——注意力加宽 1.2×；演示缩成 8×8） */
	W_q: Mat;
	/** [d_model × KV 维] */
	W_k: Mat;
	/** [d_model × KV 维] */
	W_v: Mat;
	/** [Q 总数 × d_model] */
	W_o: Mat;
}

export interface GattnTrace {
	out: Mat;
	x: Mat;
	/** RoPE 后、按头拆之前 [seq × Q 总数] */
	qFlat: Mat;
	/** RoPE 后的 K（只有 1 个 KV 头）[seq × KV 维] */
	kFlat: Mat;
	/** V（1 个 KV 头）[seq × KV 维] */
	vFlat: Mat;
	/** [Q 头][seq × head_dim] */
	q: number[][][];
	/** [KV 头][seq × head_dim]——只有 1 个 */
	k: number[][][];
	v: number[][][];
	scores: number[][][];
	maskedScores: number[][][];
	probs: number[][][];
	headOut: number[][][];
	concat: Mat;
	mask: Mat;
	causal: boolean;
}

const NEG_INF = Number.NEGATIVE_INFINITY;

/** 取这张数据流图、把本步正在算的节点标出来（各步共用同一张图，只换高亮） */
function flow(active: string[], hint?: string): DataflowSpec {
	return { nodes: GATTN_DIAGRAM_NODES, edges: GATTN_DIAGRAM_EDGES, active, hint: hint ?? GATTN_HINT };
}

const GATTN_HINT =
	'X 在左边；Q 头多、K/V 头少（GQA：每 H/kvH 个 Q 头共用同一份 K/V），Q·Kᵀ 得到分数矩阵 S，掩码 + 逐行 softmax 得到 P，乘 V 得到每头的 O_h，拼接后过 W_O。';

export const gattn: SemanticsSpec<GattnTrace> = {
	id: 'gattn',
	slot: 'attention',
	name: 'Gated Attention (GAttn)',
	desc: 'GQA 全局注意力：Q 头多、KV 头少，多个 Q 头共用同一份 K/V；对全部历史精确检索。GDN 1+ 里每 4 层的那个"1"。演示省略两处真实细节（否则会算错读者对结构的第一印象）：① partial RoPE——真实只旋转 Q/K 末尾 25% 的维度，这里整条旋转；② 输出 swish 门控——真实是 (σ(XW_g)⊙O)W_o，演示直投影（见最后一步说明）。',
	formula: '\\mathrm{Attn}(Q,K,V)=\\mathrm{softmax}\\!\\left(\\frac{QK^{\\top}}{\\sqrt{d_h}}+M\\right)V',
	defaultDepth: 'L2',
	maxDepth: 'L2',

	makeWeights(rnd, cfg) {
		const qTotal = cfg.num_heads * cfg.head_dim;
		const kvDim = (cfg.num_key_value_heads ?? cfg.num_heads) * cfg.head_dim;
		return {
			W_q: randMat(cfg.d_model, qTotal, rnd),
			W_k: randMat(cfg.d_model, kvDim, rnd),
			W_v: randMat(cfg.d_model, kvDim, rnd),
			W_o: randMat(qTotal, cfg.d_model, rnd)
		};
	},

	compute(x, ctx) {
		const { num_heads: H, head_dim: dh, seq_len: S, causal, rope_theta: theta = 1e7 } = ctx.cfg;
		const kvH = ctx.cfg.num_key_value_heads ?? H;
		const { W_q, W_k, W_v, W_o } = ctx.w as GattnWeights;

		const qFlat = rope(matmul(x, W_q), theta);
		const kFlat = rope(matmul(x, W_k), theta);
		const vFlat = matmul(x, W_v);

		const q = splitHeads(qFlat, H, dh);
		const k = splitHeads(kFlat, kvH, dh);
		const v = splitHeads(vFlat, kvH, dh);

		const scale = 1 / Math.sqrt(dh);
		const scores: number[][][] = [];
		const maskedScores: number[][][] = [];
		const probs: number[][][] = [];
		const headOut: number[][][] = [];

		// GQA：连续的 H/kvH 个 Q 头共用同一个 KV 头（真实 24 : 4 → 每 6 个 Q 头一组；
		// 演示 kvH=1，所以每个 Q 头都落到第 0 个 KV 头上）
		const kvOf = (h: number) => Math.min(kvH - 1, Math.floor(h / (H / kvH)));
		for (let h = 0; h < H; h++) {
			const raw = matmul(q[h], transpose(k[kvOf(h)])).map((row) => row.map((z) => z * scale));
			const masked = causal
				? raw.map((row, i) => row.map((val, j) => (j <= i ? val : NEG_INF)))
				: raw;
			const p = masked.map(softmaxRow);
			scores.push(raw);
			maskedScores.push(masked);
			probs.push(p);
			headOut.push(matmul(p, v[kvOf(h)]));
		}

		const concat = mergeHeads(headOut, dh);
		const mask = Array.from({ length: S }, (_, i) =>
			Array.from({ length: S }, (_, j) => (causal && j > i ? 0 : 1))
		);

		return {
			out: matmul(concat, W_o),
			x,
			qFlat,
			kFlat,
			vFlat,
			q,
			k,
			v,
			scores,
			maskedScores,
			probs,
			headOut,
			concat,
			mask,
			causal: !!causal
		};
	},

	steps(trace, ctx) {
		const { num_heads: H, head_dim: dh, seq_len: S, d_model: D } = ctx.cfg;
		const { W_q, W_k, W_v, W_o } = ctx.w as GattnWeights;
		const R = REAL_QWEN3_8;
		const realSeq = S;
		const kvDim = (ctx.cfg.num_key_value_heads ?? H) * dh;
		const heads = Array.from({ length: H }, (_, h) => `head ${h} [${S} × ${S}]`);

		const X_REF = {
			name: 'X',
			shape: [S, D],
			data: trace.x,
			realShape: [realSeq, R.d_model],
			handoffId: 'x'
		};

		return [
			// ── 1. Q 投影 + RoPE ───────────────────────────
			{
				id: 'gattn-q',
				diagram: flow(['x', 'q']),
				kind: 'PROJECT',
				label: `Q 投影：X·W_q → Q（${H} 头 × ${dh} 维 = ${D}），再做 RoPE。真实 Q 总数 24×256=6144 > hidden 5120（注意力加宽），演示缩成 Q 总数 = d_model；另外真实只对末尾 25% 的维度做 RoPE（partial RoPE），演示整条旋转`,
				formula: 'Q=\\mathrm{RoPE}(XW_q)',
				tensors: [
					{
						name: 'gattn-q-proj',
						kind: 'matmul',
						shape: [S, D],
						row: 1,
						a: X_REF,
						b: {
							name: 'W_q',
							shape: [D, D],
							data: W_q,
							realShape: [R.d_model, R.num_heads * R.head_dim],
							label: `← Q 投影（${H} 头 × ${dh} 维；真实 ${R.num_heads} 头 × ${R.head_dim} 维）`
						},
						out: {
							name: 'Q',
							shape: [S, D],
							data: trace.qFlat,
							realShape: [realSeq, R.num_heads * R.head_dim],
							label: '← 投影后（RoPE 前）'
						}
					},
					{
						name: 'gattn-q-rope',
						kind: 'transform',
						shape: [S, D],
						row: 1,
						hideInput: true,
						op: 'RoPE',
						input: {
							name: 'Q',
							shape: [S, D],
							data: trace.qFlat,
							realShape: [realSeq, R.num_heads * R.head_dim]
						},
						output: {
							name: 'Q_rope',
							shape: [S, D],
							data: trace.qFlat,
							realShape: [realSeq, R.num_heads * R.head_dim],
							handoffId: 'q',
							label: `↓ 算完按 ${H} 头切开，第 {{step:gattn-score}} 步打分`
						}
					}
				]
			},

			// ── 2. KV 投影（GQA：1 个 KV 头） ──────────────
			{
				id: 'gattn-kv',
				diagram: flow(['x', 'k', 'v']),
				kind: 'PROJECT',
				label: `K / V 投影（并行）：KV 只有 **${ctx.cfg.num_key_value_heads ?? H} 个头**——${H} 个 Q 头共用这一份。这是 GQA 的全部意义：KV 缓存只有 Q 头数的 1/${H / (ctx.cfg.num_key_value_heads ?? H)}`,
				formula: 'K=\\mathrm{RoPE}(XW_k),\\quad V=XW_v',
				tensors: [
					{
						name: 'gattn-k-proj',
						kind: 'matmul',
						shape: [S, kvDim],
						row: 1,
						parallel: true,
						phase: 0,
						chain: 0,
						a: X_REF,
						b: {
							name: 'W_k',
							shape: [D, kvDim],
							data: W_k,
							realShape: [R.d_model, R.num_key_value_heads * R.head_dim],
							label: `← K 投影（1 个 KV 头 × ${dh} 维；真实 ${R.num_key_value_heads} 头）`
						},
						out: {
							name: 'K',
							shape: [S, kvDim],
							data: trace.kFlat,
							realShape: [realSeq, R.num_key_value_heads * R.head_dim],
							label: '← 投影后（RoPE 前）'
						}
					},
					{
						name: 'gattn-k-rope',
						kind: 'transform',
						shape: [S, kvDim],
						row: 1,
						parallel: true,
						phase: 1,
						chain: 0,
						hideInput: true,
						op: 'RoPE（K）',
						input: {
							name: 'K',
							shape: [S, kvDim],
							data: trace.kFlat,
							realShape: [realSeq, R.num_key_value_heads * R.head_dim]
						},
						output: {
							name: 'K_rope',
							shape: [S, kvDim],
							data: trace.kFlat,
							realShape: [realSeq, R.num_key_value_heads * R.head_dim],
							handoffId: 'k',
							label: `↓ 第 {{step:gattn-score}} 步打分用到（${H} 个 Q 头共用）`
						}
					},
					{
						name: 'gattn-v-proj',
						kind: 'matmul',
						shape: [S, kvDim],
						row: 1,
						parallel: true,
						phase: 0,
						chain: 1,
						a: X_REF,
						b: {
							name: 'W_v',
							shape: [D, kvDim],
							data: W_v,
							realShape: [R.d_model, R.num_key_value_heads * R.head_dim],
							label: '← V 投影（与 K 各一份权重）'
						},
						out: {
							name: 'V',
							shape: [S, kvDim],
							data: trace.vFlat,
							realShape: [realSeq, R.num_key_value_heads * R.head_dim],
							handoffId: 'v',
							label: '← 第 {{step:gattn-mask-av}} 步加权求和用到'
						}
					}
				]
			},

			// ── 3. 打分 ───────────────────────────────────
			{
				id: 'gattn-score',
				diagram: flow(['q', 'k', 'S']),
				kind: 'MATMUL',
				label: `打分：每个 Q 头和**同一份 K** 做 Q·Kᵀ/√${dh}。因为 KV 头只有一个，${H} 个头的打分矩阵全都对着同一份 K`,
				formula: 'S_h=\\frac{Q_h K_0^{\\top}}{\\sqrt{d_h}}',
				tensors: [
					{
						name: 'gattn-score-mm',
						kind: 'matmul',
						shape: [S, S],
						a: {
							name: 'Q_0',
							shape: [S, dh],
							data: trace.q[0],
							realShape: [realSeq, R.head_dim],
							handoffId: 'q',
							label: `← 第 {{step:gattn-q}} 步的 Q，按头切开后的 head 0`
						},
						b: {
							name: 'K_0ᵀ',
							shape: [dh, S],
							data: transpose(trace.k[0]),
							realShape: [R.head_dim, realSeq],
							handoffId: 'k',
							label: '← 第 {{step:gattn-kv}} 步的 K（唯一一份，所有头共用）'
						},
						out: {
							name: 'S_0',
							shape: [S, S],
							data: trace.scores[0],
							realShape: [realSeq, realSeq]
						},
						scaleNote: `1/√${dh} = ${(1 / Math.sqrt(dh)).toFixed(2)}`
					},
					{
						name: 'gattn-all-scores',
						kind: 'tiles',
						shape: [H, S, S],
						data: trace.scores,
						tileLabels: heads,
						label: `${H} 个 Q 头各算各的（上面演示 head 0），K 都是同一份`
					}
				]
			},

			// ── 4. 掩码 → softmax → P·V ───────────────────
			{
				id: 'gattn-mask-av',
				diagram: flow(['S', 'P', 'v', 'Oh']),
				kind: 'MASK',
				label: `掩码 → softmax → 用权重对 V 加权求和：先把 j > i 的分数置为 ∅，再逐行归一化成权重 P，最后 P·V 得到本头输出（V 也是唯一的 KV 头那份）`,
				formula:
					'S_{ij}=-\\infty\\ (j>i)\\ \\Rightarrow\\ P_{h,ij}=\\frac{e^{S_{ij}}}{\\sum_{j}e^{S_{ij}}}\\ \\Rightarrow\\ O_h=P_hV_0',
				tensors: [
					{
						name: 'gattn-mask-av',
						kind: 'transform',
						shape: [S, S],
						op: 'softmax',
						preMask: trace.causal ? trace.mask : undefined,
						input: {
							name: 'S_0',
							shape: [S, S],
							data: trace.scores[0],
							realShape: [realSeq, realSeq],
							label: `← 第 {{step:gattn-score}} 步的分数，先掩码：j > i → ∅`
						},
						output: {
							name: 'P_0',
							shape: [S, S],
							data: trace.probs[0],
							realShape: [realSeq, realSeq],
							label: '← 每行归一化后（和为 1）'
						},
						then: {
							op: '× V_0',
							b: {
								name: 'V_0',
								shape: [S, dh],
								data: trace.v[0],
								realShape: [realSeq, R.head_dim],
								handoffId: 'v',
								label: `← 第 {{step:gattn-kv}} 步算出的 V（唯一 KV 头）`
							},
							result: {
								name: 'O_0',
								shape: [S, dh],
								data: trace.headOut[0],
								realShape: [realSeq, R.head_dim],
								label: '← 本头输出'
							}
						}
					}
				]
			},

			// ── 5. 拼接 → 输出投影 ───────────────────────
			{
				id: 'gattn-out',
				diagram: flow(['Oh', 'u']),
				kind: 'CONCAT',
				label: `${H} 个头各自算出 ${dh} 维输出，横向拼接成 ${D} 维，再过一次输出投影得到本层输出（真实输出带 swish 门控，演示直投影）`,
				formula:
					'O=\\underbrace{\\mathrm{Concat}(O_1,\\dots,O_H)}_{H\\times d_h\\ \\rightarrow\\ d_{model}}\\,W_o',
				tensors: [
					{
						name: 'gattn-concat',
						kind: 'concat',
						shape: [S, D],
						parts: trace.headOut.map((h, i) => ({
							name: `head ${i} 的输出`,
							label: `← 第 {{step:gattn-mask-av}} 步 head ${i} 算出的 O_h`,
							shape: [S, dh],
							realShape: [S, R.head_dim],
							data: h
						})),
						result: {
							name: 'Concat',
							label: `← ${H} 个头横向拼起来（下面这次矩阵乘的左操作数）`,
							shape: [S, D],
							realShape: [S, R.num_heads * R.head_dim],
							data: trace.concat
						},
						then: {
							op: '× W_o',
							b: {
								name: 'W_o',
								shape: [D, D],
								data: W_o,
								realShape: [R.num_heads * R.head_dim, R.d_model],
								label: `← 输出投影（真实 6144 → 5120）`
							},
							result: {
								name: 'O',
								shape: [S, D],
								data: trace.out,
								realShape: [realSeq, R.d_model],
								handoffId: 'o',
								label: '↓ 这一层的输出，进 FFN / 残差'
							}
						}
					}
				]
			}
		];
	}
};

export const GATTN_DIAGRAM_NODES: DataflowNode[] = [
	{ id: 'x', label: 'X', sub: '[S × d] 输入', col: 0, row: 1, tone: 'input' },
	{ id: 'q', label: 'Q', sub: 'H 头 · 每头 d_h', col: 2, row: 0, tone: 'head' },
	{ id: 'k', label: 'K', sub: 'kvH 头（共享）', col: 2, row: 2, tone: 'head' },
	{ id: 'v', label: 'V', sub: 'kvH 头（共享）', col: 2, row: 4, tone: 'head' },
	{ id: 'S', label: 'S', sub: 'Q·Kᵀ/√d_h', col: 3, row: 0, tone: 'result' },
	{ id: 'P', label: 'P', sub: '掩码 + softmax', col: 4, row: 0, tone: 'result' },
	{ id: 'Oh', label: 'O_h', sub: 'P·V', col: 4, row: 2, tone: 'result' },
	{ id: 'u', label: 'u', sub: 'Concat → W_O', col: 5, row: 2, tone: 'result' }
];

export const GATTN_DIAGRAM_EDGES: DataflowEdge[] = [
	{ from: 'x', to: 'q', label: 'W_q' },
	{ from: 'x', to: 'k', label: 'W_k' },
	{ from: 'x', to: 'v', label: 'W_v', routeOffset: 34 },
	{ from: 'q', to: 'S' },
	{ from: 'k', to: 'S', routeOffset: 20, label: 'GQA 共享' },
	{ from: 'S', to: 'P' },
	{ from: 'P', to: 'Oh', label: '× V' },
	{ from: 'v', to: 'Oh', label: 'V_h', routeOffset: 30 },
	{ from: 'Oh', to: 'u', label: 'W_O' }
];
