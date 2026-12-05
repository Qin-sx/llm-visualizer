/**
 * GLM-DSA：GLM-5.3-Flash 的**全局稀疏注意力**层（45 层里的 11 层，索引 3/7/11/…/43）。
 *
 * 它是「MLA + DSA（DeepSeek Sparse Attention）」的组合，但有两个 GLM 独有的取舍：
 *
 *   1. **NoPE**：`qk_rope_head_dim = 0`、`mla_use_nope = true`——全局层里**完全没有 RoPE**，
 *      位置信息全部来自前面线性层的短卷积 / 递推，以及这一步的因果掩码；
 *   2. **索引器负责"挑"，主注意力负责"算"**：一个很窄的 indexer（真实 32 头 × 128 维，
 *      主注意力是 64 头 × 256 维）先给每个历史 token 打分，只保留 top-2048 个，
 *      主注意力的分数矩阵因此从 [S × S] 变成"每行只有 top-k 个 1"的稀疏块。
 *      `index_kpool = 4` 时索引器的 Key 还会被 4 个一组池化成 1 个（IndexPool），
 *      让 1M 上下文下的索引器开销再降一档。
 *
 * 与 MHA / MLA 的关系：Q 走低秩（c_Q → RMSNorm → 升维），K/V 走低秩潜向量
 * （c_KV → RMSNorm → 升维出 [k_nope | v]），缓存里只有 c_KV（和索引器自己的 Key）——
 * 这一层的"贵"不在投影，而在**分数矩阵是 [S × S]**；DSA 就是来砍掉这张矩阵的大部分格子。
 *
 * 步骤划分（7 步）：
 *   1  dsa-q          Q 低秩压缩 → RMSNorm → 升维（NoPE）
 *   2  dsa-kv         KV 低秩压缩 → RMSNorm → 升维出 [k_nope | v]
 *   3  dsa-index-q    索引器的 Q（很窄：只为"打分"服务）
 *   4  dsa-index-score 索引器打分 → top-k 选择（0/1 掩码）
 *   5  dsa-attn       稀疏分数 → 掩码 → softmax → P·V
 *   6  dsa-out        拼接各头 → 输出投影 W_O
 *   7  dsa-cache      KV cache：这一层有缓存，KDA 层没有（3:1 混合的分界线）
 */
import { matmul, mergeHeads, randMat, rmsNorm, softmaxRow, splitHeads, transpose, type Mat } from '$lib/core/mat';
import type { DataflowEdge, DataflowNode, DataflowSpec, MatRef, SemanticsSpec, Step } from '$lib/core/types';
import { REAL_GLM } from '$lib/model/config';

export interface GlmDsaWeights {
	/** [d_model × q_lora_rank] —— Q 的下投影 */
	Wdq: Mat;
	/** [q_lora_rank × n_h·qk_nope_head_dim] —— Q 的上投影 */
	Wuq: Mat;
	/** [d_model × kv_lora_rank] —— KV 的下投影（NoPE：没有位置编码段） */
	Wa: Mat;
	/** [kv_lora_rank × n_h·(qk_nope_head_dim + v_head_dim)] —— KV 的上投影 */
	Wukv: Mat;
	/** [d_model × index_n_heads·index_head_dim] —— 索引器的 Q */
	Wiq: Mat;
	/** [d_model × index_n_heads·index_head_dim] —— 索引器的 K */
	Wik: Mat;
	/** [n_h·v_head_dim × d_model] —— 输出投影 */
	Wo: Mat;
	/** 索引器每个头的权重（真实 IndexPool 里也有逐头加权） */
	wIdx: number[];
}

export interface GlmDsaTrace {
	out: Mat;
	x: Mat;
	// ── Q 的低秩路径 ──
	cQ: Mat;
	cQNorm: Mat;
	qFlat: Mat;
	q: number[][][];
	// ── KV 的低秩路径 ──
	cKv: Mat;
	cKvNorm: Mat;
	kvUpFlat: Mat;
	k: number[][][];
	v: number[][][];
	// ── 索引器 ──
	iq: Mat;
	ik: Mat;
	idxScores: number[][][];
	/** 逐头 ReLU + 加权求和后的索引器总分 [S × S]（top-k 就看它） */
	idxLogits: Mat;
	/** top-k 选择（0/1）：每行 true = 被索引器选中 */
	topkMask: Mat;
	// ── 主注意力 ──
	scores: number[][][];
	/** 因果 ∧ top-k 的联合掩码（0/1） */
	mask: Mat;
	probs: number[][][];
	headOut: number[][][];
	concat: Mat;
	/** 每一行保留了几列（top-k 页的 note 用） */
	keptPerRow: number[];
}

const ref = (
	name: string,
	data: Mat,
	shape: [number, number],
	realShape: [number, number],
	tone?: MatRef['tone'],
	label?: string
): MatRef => ({ name, data, shape, realShape, tone, label });

// ── 数据流图 ──────────────────────────────────────────

export const GLM_DSA_NODES: DataflowNode[] = [
	{ id: 'x', label: 'X', sub: '[8 × 8] 输入', col: 0, row: 2, tone: 'input' },
	{ id: 'cq', label: 'c_Q', sub: '[8 × 3] 低秩', col: 1, row: 0, tone: 'latent' },
	{ id: 'ckv', label: 'c_KV', sub: '[8 × 2] 所有头共享', col: 1, row: 3, tone: 'latent' },
	{ id: 'iq', label: 'q^I', sub: '[8 × 4] 索引器', col: 1, row: 5, tone: 'latent' },
	{ id: 'ik', label: 'k^I', sub: '[8 × 4] 索引器', col: 2, row: 5, tone: 'latent' },
	{ id: 'I', label: 'I', sub: '[8 × 8] 索引器打分', col: 3, row: 5, tone: 'result' },
	{ id: 'topk', label: 'top-k', sub: '每行挑几个', col: 4, row: 5, tone: 'result' },
	{ id: 'q', label: 'q', sub: '[8 × 6] 每头 3 维', col: 3, row: 0, tone: 'head' },
	{ id: 'kv', label: '[k_nope | v]', sub: '[8 × 12] 每头 3 + 3', col: 3, row: 3, tone: 'head' },
	{ id: 'attn', label: '稀疏注意力', sub: 'S_h → P_h → O_h', col: 6, row: 2, tone: 'result' },
	{ id: 'cache', label: 'KV Cache', sub: 'c_KV 每 token 2 个数', col: 4, row: 3, tone: 'cache' },
	{ id: 'u', label: 'u', sub: '[8 × 8]', col: 7, row: 2, tone: 'result' }
];

export const GLM_DSA_EDGES: DataflowEdge[] = [
	{ from: 'x', to: 'cq', label: 'W_DQ' },
	{ from: 'x', to: 'ckv', label: 'W_a' },
	{ from: 'x', to: 'iq', label: 'W_iq' },
	{ from: 'x', to: 'ik', label: 'W_ik' },
	{ from: 'cq', to: 'q', label: 'RMSNorm · W_UQ' },
	{ from: 'ckv', to: 'kv', label: 'RMSNorm · W_UKV' },
	{ from: 'iq', to: 'I' },
	{ from: 'ik', to: 'I' },
	{ from: 'I', to: 'topk', label: '批量 top-k' },
	{ from: 'topk', to: 'attn', label: '掩码', dashed: true },
	{ from: 'q', to: 'attn' },
	{ from: 'kv', to: 'attn' },
	{ from: 'ckv', to: 'cache' },
	{ from: 'attn', to: 'u' }
];

function flow(active: string[], hint?: string): DataflowSpec {
	return {
		nodes: GLM_DSA_NODES,
		edges: GLM_DSA_EDGES,
		active,
		hint: hint ?? FLOW_HINT
	};
}

const FLOW_HINT =
	'下面那条支线（q^I / k^I → I → top-k）是索引器：它只负责"每一行该看哪几列"，算完就把掩码交给主注意力。主注意力本身仍是 MLA 的结构（Q 低秩、KV 共享潜向量）。';

export const glmDsa: SemanticsSpec<GlmDsaTrace> = {
	id: 'glm-dsa',
	slot: 'attention',
	name: 'GLM-DSA（NoPE MLA + 稀疏索引）',
	desc: 'GLM-5.3-Flash 的 11 层全局注意力：MLA 的低秩 Q/KV（无 RoPE），外加一个窄索引器挑 top-k 历史 token——分数矩阵只算被选中的格子。',
	formula:
		'q=W^{UQ}\\mathrm{RMSNorm}(xW^{DQ}),\\;\\;[k^{C}|v^{C}]=W^{UKV}\\mathrm{RMSNorm}(xW_a),\\;\\;\\mathrm{mask}=\\mathrm{top\\text{-}k}(I),\\;\\;O=\\mathrm{softmax}(QK^{\\top}/\\sqrt{d})\\,V',
	defaultDepth: 'L2',
	maxDepth: 'L2',

	makeWeights(rnd, cfg) {
		const dn = cfg.qk_nope_head_dim!;
		const dv = cfg.v_head_dim!;
		const H = cfg.num_heads;
		const iH = cfg.index_n_heads ?? 2;
		const iD = cfg.index_head_dim ?? 2;
		const kvl = cfg.kv_lora_rank!;
		return {
			Wdq: randMat(cfg.d_model, cfg.q_lora_rank!, rnd),
			Wuq: randMat(cfg.q_lora_rank!, H * dn, rnd),
			Wa: randMat(cfg.d_model, kvl, rnd),
			Wukv: randMat(kvl, H * (dn + dv), rnd),
			Wiq: randMat(cfg.d_model, iH * iD, rnd),
			Wik: randMat(cfg.d_model, iH * iD, rnd),
			Wo: randMat(H * dv, cfg.d_model, rnd),
			wIdx: Array.from({ length: iH }, () => 0.6 + rnd() * 0.8)
		};
	},

	compute(x, ctx) {
		const { seq_len: S, num_heads: H } = ctx.cfg;
		const dn = ctx.cfg.qk_nope_head_dim!;
		const dv = ctx.cfg.v_head_dim!;
		const iH = ctx.cfg.index_n_heads ?? 2;
		const iD = ctx.cfg.index_head_dim ?? 2;
		const topk = Math.min(ctx.cfg.index_topk ?? 3, S);
		const scale = 1 / Math.sqrt(dn);
		const iScale = 1 / Math.sqrt(iD);
		const { Wdq, Wuq, Wa, Wukv, Wiq, Wik, Wo, wIdx } = ctx.w as GlmDsaWeights;

		// ── Q：低秩压缩 → RMSNorm → 升维（NoPE，不旋转）──
		const cQ = matmul(x, Wdq);
		const cQNorm = rmsNorm(cQ);
		const qFlat = matmul(cQNorm, Wuq);
		const q = splitHeads(qFlat, H, dn);

		// ── KV：低秩压缩 → RMSNorm → 升维出 [k_nope | v] ──
		const cKv = matmul(x, Wa);
		const cKvNorm = rmsNorm(cKv);
		const kvUpFlat = matmul(cKvNorm, Wukv);
		const kFlat = kvUpFlat.map((row) => row.slice(0, H * dn));
		const vFlat = kvUpFlat.map((row) => row.slice(H * dn));
		const k = splitHeads(kFlat, H, dn);
		const v = splitHeads(vFlat, H, dv);

		// ── 索引器：窄 Q / K，逐头打分后 ReLU + 加权求和 ──
		const iq = matmul(x, Wiq);
		const ik = matmul(x, Wik);
		const iqH = splitHeads(iq, iH, iD);
		const ikH = splitHeads(ik, iH, iD);
		// 每头都是 [S × S]：第 i 个 token 的 q^I 与第 j 个 token 的 k^I 做内积（j ≤ i 才有意义，
		// 非因果的那一半留着无害——它会被 top-k 的因果约束挡掉，而且画出来能直观看到"右下三角没用"）
		const idxScores: number[][][] = iqH.map((qh, h) => {
			const kh = ikH[h];
			return qh.map((qr) => kh.map((kr) => qr.reduce((s, vv, i) => s + vv * kr[i], 0) * iScale));
		});
		const idxLogits: Mat = Array.from({ length: S }, (_, i) =>
			Array.from({ length: S }, (_, j) =>
				idxScores.reduce((s, perHead, h) => s + wIdx[h] * Math.max(0, perHead[i][j]), 0)
			)
		);

		// ── top-k 选择：因果 + 每行保留最近的 2 个（always select tail）再补 top-k ──
		const tail = Math.min(2, S);
		const topkMask: Mat = Array.from({ length: S }, (_, i) => {
			const row = new Array<number>(S).fill(0);
			for (let j = 0; j <= i; j++) if (j >= i - tail + 1) row[j] = 1;
			const order = Array.from({ length: i + 1 }, (_, j) => j).sort((a, b) => idxLogits[i][b] - idxLogits[i][a]);
			let kept = row.reduce((s, vv) => s + vv, 0);
			for (const j of order) {
				if (kept >= topk) break;
				if (row[j] === 0) {
					row[j] = 1;
					kept++;
				}
			}
			return row;
		});
		const keptPerRow = topkMask.map((r) => r.reduce((s, vv) => s + vv, 0));

		// ── 主注意力：稀疏分数 → 掩码 → softmax → P·V ──
		const scores: number[][][] = q.map((qh, h) => {
			const kh = k[h];
			return qh.map((qr) => kh.map((kr) => qr.reduce((s, vv, i) => s + vv * kr[i], 0) * scale));
		});
		const mask: Mat = topkMask.map((row, i) => row.map((vv) => (i >= 0 && vv ? 1 : 0)));
		const probs: number[][][] = scores.map((perHead) =>
			perHead.map((row, i) => {
				const kept = row.map((vv, j) => (mask[i][j] ? vv : -Infinity));
				const p = softmaxRow(kept);
				return p.map((vv, j) => (mask[i][j] ? vv : 0));
			})
		);
		const headOut: number[][][] = probs.map((perHead, h) =>
			perHead.map((prow) =>
				Array.from({ length: dv }, (_, c) => prow.reduce((s, pv, j) => s + pv * v[h][j][c], 0))
			)
		);
		const concat = mergeHeads(headOut, dv);
		const out = matmul(concat, Wo);

		return {
			out,
			x,
			cQ,
			cQNorm,
			qFlat,
			q,
			cKv,
			cKvNorm,
			kvUpFlat,
			k,
			v,
			iq,
			ik,
			idxScores,
			idxLogits,
			topkMask,
			scores,
			mask,
			probs,
			headOut,
			concat,
			keptPerRow
		};
	},

	steps(trace, ctx) {
		const { seq_len: S, d_model: D, num_heads: H } = ctx.cfg;
		const dn = ctx.cfg.qk_nope_head_dim!;
		const dv = ctx.cfg.v_head_dim!;
		const ql = ctx.cfg.q_lora_rank!;
		const kvl = ctx.cfg.kv_lora_rank!;
		const iH = ctx.cfg.index_n_heads ?? 2;
		const iD = ctx.cfg.index_head_dim ?? 2;
		const topk = Math.min(ctx.cfg.index_topk ?? 3, S);
		const R = REAL_GLM;
		const { Wdq, Wuq, Wa, Wukv, Wiq, Wik, Wo, wIdx } = ctx.w as GlmDsaWeights;

		const realQ = [R.num_heads * R.qk_nope_head_dim, R.d_model] as [number, number];
		/** 索引器逐头拆开：每个头各是一张 [S × S] 的打分表（ReLU 前的原始分，可正可负） */
		const iqH = splitHeads(trace.iq, iH, iD);
		const ikH = splitHeads(trace.ik, iH, iD);
		const relu = (m: Mat) => m.map((row) => row.map((v) => Math.max(0, v)));
		const realKv = [R.kv_lora_rank, R.num_heads * (R.qk_nope_head_dim + R.v_head_dim)] as [number, number];
		const realIdx = [R.index_n_heads * R.index_head_dim, R.d_model] as [number, number];
		const xRef = ref('X', trace.x, [S, D], [S, R.d_model], 'input');
		const sRef = (name: string, data: Mat, label?: string, tone?: MatRef['tone']) =>
			ref(name, data, [S, S], [S, S], tone, label);

		return [
			// ── 1. Q 低秩 → RMSNorm → 升维 ─────────────────
			{
				id: 'dsa-q',
				diagram: flow(
					['cq', 'q'],
					'Q 走两段：先压到低秩 c_Q（只用来缓存/省算），再升维回每头 3 维。这里**没有 RoPE**。'
				),
				kind: 'PROJECT',
				label: `Q 的低秩路径：先压到 ${ql} 维（真实 ${R.q_lora_rank}），归一化后再升维成每头 ${dn} 维。**注意没有 RoPE**——GLM-5.3-Flash 的全局层是 NoPE MLA（qk_rope_head_dim = 0），位置信息全靠因果掩码和前面线性层留下的痕迹`,
				formula: 'q=W^{UQ}\\,\\mathrm{RMSNorm}(x\\,W^{DQ})',
				tensors: [
					{
						name: 'dsa-q-down',
						kind: 'matmul',
						shape: [S, ql],
						row: 1,
						phase: 0,
						a: xRef,
						b: ref('W_DQ', Wdq, [D, ql], [R.d_model, R.q_lora_rank], 'weight'),
						out: ref('c_Q', trace.cQ, [S, ql], [S, R.q_lora_rank], 'latent', '← 低秩潜向量（真实 1536 维）')
					},
					{
						name: 'dsa-q-norm',
						kind: 'transform',
						shape: [S, ql],
						row: 1,
						phase: 1,
						op: 'RMSNorm',
						input: ref('c_Q', trace.cQ, [S, ql], [S, R.q_lora_rank], 'latent'),
						output: ref('c_Q~', trace.cQNorm, [S, ql], [S, R.q_lora_rank], 'latent', '← 归一化后同时充当下面矩阵乘的左操作数')
					},
					{
						name: 'dsa-q-up',
						kind: 'transform',
						shape: [S, ql],
						row: 1,
						phase: 2,
						hideInput: true,
						op: '× W_UQ',
						opFormula: 'q=W^{UQ}\\tilde c^{Q}',
						input: ref('c_Q~', trace.cQNorm, [S, ql], [S, R.q_lora_rank], 'latent'),
						output: ref(
							'q',
							trace.qFlat,
							[S, H * dn],
							realQ,
							'head',
							`← ${H} 头 × ${dn} 维（真实 ${R.num_heads} 头 × ${R.qk_nope_head_dim} 维，没有 rope 段）`
						)
					},
					{
						name: 'dsa-q-note',
						kind: 'shape',
						wide: true,
						shape: [S, H * dn],
						note: `低秩压缩是 MLA 省缓存的关键：**缓存的是 c_Q / c_KV，不是每头的 q/k/v**。GLM 这一层把 q_lora_rank 定到 ${R.q_lora_rank}、kv_lora_rank 到 ${R.kv_lora_rank}——Q 压到 3/8、KV 压到 1/8，1M 上下文才存得下。`
					}
				]
			},

			// ── 2. KV 低秩 → 升维 ───────────────────────────
			{
				id: 'dsa-kv',
				diagram: flow(
					['ckv', 'kv', 'cache'],
					'KV 这一路只有一个潜向量 c_KV（所有头共享），它同时是缓存里要存的东西。'
				),
				kind: 'PROJECT',
				label: `KV 的低秩路径：一次矩阵乘算出全部头的 [k_nope | v]（真实 ${R.kv_lora_rank} → ${R.num_heads}×(${R.qk_nope_head_dim}+${R.v_head_dim})）。**NoPE 的直接后果：缓存里只有 c_KV 这一份**，MLA 原本要额外存的 64 维 k_pe 在这里没有了`,
				formula: '[\\,k^{C}\\;|\\;v^{C}\\,]=W^{UKV}\\,\\mathrm{RMSNorm}(x\\,W_a)',
				tensors: [
					{
						name: 'dsa-kv-down',
						kind: 'matmul',
						shape: [S, kvl],
						row: 1,
						phase: 0,
						a: xRef,
						b: ref('W_a', Wa, [D, kvl], [R.d_model, R.kv_lora_rank], 'weight', '← KV 下投影（真实 `kv_a_proj_with_mqa`，只是没有 MQA 那段）'),
						out: ref('c_KV', trace.cKv, [S, kvl], [S, R.kv_lora_rank], 'latent', '← 所有头共享的潜向量')
					},
					{
						name: 'dsa-kv-norm',
						kind: 'transform',
						shape: [S, kvl],
						row: 1,
						phase: 1,
						op: 'RMSNorm',
						input: ref('c_KV', trace.cKv, [S, kvl], [S, R.kv_lora_rank], 'latent'),
						output: ref('c_KV~', trace.cKvNorm, [S, kvl], [S, R.kv_lora_rank], 'latent'),
						// 升维：c_KV~ 直接当左操作数，所以只画一次
						then: {
							op: '× W_UKV',
							b: ref('W_UKV', Wukv, [kvl, H * (dn + dv)], realKv, 'weight'),
							result: ref(
								'[k_nope | v]',
								trace.kvUpFlat,
								[S, H * (dn + dv)],
								realKv,
								'head',
								`← 按头切开：每头前 ${dn} 列是 k_nope、后 ${dv} 列是 v`
							)
						}
					},
					{
						name: 'dsa-kv-note',
						kind: 'shape',
						wide: true,
						shape: [S, H * (dn + dv)],
						note: `**NoPE 在这里省了一整块**：DeepSeek 的 MLA 缓存 = c_KV（${R.kv_lora_rank}）+ k_pe（64），GLM 的 = c_KV（${R.kv_lora_rank}）——每 token 少 64 个数，1M 上下文下就是 64M 个数。代价是位置信息必须由别处提供（线性层的短卷积 + 递推 + 因果掩码）。`
					}
				]
			},

			// ── 3. 索引器的 Q ───────────────────────────────
			{
				id: 'dsa-index-q',
				diagram: flow(['iq', 'ik'], '索引器是独立的一套窄投影：q^I / k^I 都不经过 MLA 的低秩路径。'),
				kind: 'PROJECT',
				label: `索引器的 Q：宽度只有 ${iH} 头 × ${iD} 维（真实 ${R.index_n_heads} 头 × ${R.index_head_dim} 维），**比主注意力的 ${H}×${dn}（真实 ${R.num_heads}×${R.qk_nope_head_dim}）窄一个量级**。它只回答一件事：这个历史 token 值不值得看`,
				formula: 'q^{I}=x\\,W^{I}_{q}',
				tensors: [
					{
						name: 'dsa-index-q-mm',
						kind: 'matmul',
						shape: [S, iH * iD],
						a: xRef,
						b: ref('W_iq', Wiq, [D, iH * iD], realIdx, 'weight'),
						out: ref('q^I', trace.iq, [S, iH * iD], [S, R.index_n_heads * R.index_head_dim], 'latent')
					},
					{
						name: 'dsa-index-q-note',
						kind: 'shape',
						wide: true,
						shape: [S, iH * iD],
						note: `索引器的 K（k^I）是同一时刻从 X 投影出来的另一套权重，下一笔画。**为什么要分两套**：主注意力的 Q/K 一旦参与稀疏选择，就没法再"吸收"（absorb）进低秩缓存；索引器独立出来之后，主路径可以完全不变，只是把分数矩阵的列砍掉。`
					}
				]
			},

			// ── 4. 索引器打分 → top-k ──────────────────────
			{
				id: 'dsa-index-score',
				diagram: flow(['iq', 'ik', 'I', 'topk'], '索引器打分 → 逐行 top-k：这一步的输出不是注意力权重，而是"哪些列允许被看"。'),
				kind: 'SELECT',
				label: `索引器打分：**逐头 ReLU 后加权求和**成一张 ${S}×${S} 的打分表 I，每行只留 top-${topk}（真实 top-${R.index_topk}），再加上"最近的 2 个 token 永远保留"。得到的 0/1 矩阵就是下一步注意力掩码的来源`,
				formula: 'I=\\sum_h w_h\\,\\mathrm{ReLU}\\!\\left(\\frac{q^{I}_h k^{I\\top}_h}{\\sqrt{d^{I}}}\\right),\\quad \\mathrm{sel}=\\mathrm{top\\text{-}k}(I)',
				tensors: [
					// 一条横向流水线："双头叠放"的列 → I → top-k。同列的两块共用 phase → 两个头**同步**动画
					...([0, 1] as const).map((h) => ({
						name: `dsa-index-head-${h}`,
						kind: 'matmul' as const,
						shape: [S, S],
						row: 0,
						group: 'heads',
						parallel: true,
						vcenter: true,
						phase: 0,
						chain: 0,
						a: ref(
							`q^I_${h}`,
							iqH[h],
							[S, iD],
							[S, R.index_head_dim],
							'head',
							h === 0 ? `← 索引器第 0 头（演示 ${iH} 头 / 真实 ${R.index_n_heads}）` : '← 第 1 头：另一组投影'
						),
						b: ref(`k^I_${h}ᵀ`, transpose(ikH[h]), [iD, S], [R.index_head_dim, S], 'head'),
						out: sRef(
							`R_${h}`,
							trace.idxScores[h],
							`← 第 ${h} 头的原始打分 q^I_${h}·k^I_${h}ᵀ/√${iD}：**可正可负**`,
							'result'
						)
					})),
					...([0, 1] as const).map((h) => ({
						name: `w_${h}·R̂_${h}`,
						kind: 'matrix' as const,
						shape: [S, S],
						realShape: [S, S],
						row: 0,
						group: 'weighted',
						parallel: true,
						phase: 1,
						chain: 0,
						animated: true,
						cellSize: 20,
						overview: 'term',
						data: relu(trace.idxScores[h]).map((r) => r.map((v) => wIdx[h] * v)),
						label: `← 同一张矩阵上两步走完：负分 → 0（ReLU），再 × w_${h} = ${wIdx[h].toFixed(2)}`
					})),
					// I 与 top-k 各占一列，靠 `vcenter` 垂直居中在两个头中间
					{
						name: 'dsa-index-sum',
						kind: 'sum',
						row: 0,
						group: 'sum',
						parallel: true,
						vcenter: true,
						phase: 3,
						chain: 0,
						cellSize: 20,
						terms: trace.idxScores.map((perHead, h) => ({
							name: `w_${h}·R̂_${h}`,
							data: relu(perHead).map((row) => row.map((v) => wIdx[h] * v)),
							shape: [S, S],
							realShape: [S, S],
							tone: 'head' as MatRef['tone'],
							label: `← R̂_${h}=ReLU(R_${h})，已乘 w_${h} = ${wIdx[h].toFixed(2)}`
						})),
						hiddenTermNames: trace.idxScores.map((_, h) => `w_${h}·R̂_${h}`),
						result: ref(
							'I',
							trace.idxLogits,
							[S, S],
							[S, S],
							'result',
							'← 两行逐元素相加'
						)
					},
					{
						name: 'dsa-index-topk',
						kind: 'mask',
						row: 0,
						group: 'topk',
						parallel: true,
						vcenter: true,
						phase: 4,
						chain: 0,
						shape: [S, S],
						overview: 'top-k',
						cellSize: 20,
						matrixName: 'top-k 选择',
						scores: trace.idxLogits,
						mask: trace.topkMask,
						label: `← 每行留 top-${topk}（真实 ${R.index_topk}），右下角近邻永远保留`
					},
					{
						name: 'dsa-index-note',
						kind: 'shape',
						row: 1,
						wide: true,
						shape: [S, S],
						note:
							`读法：同一列上下的两张矩阵属于同一个头——第 0 头在上、第 1 头在下，两个头**同时**做同一件事（先打分，再在**同一张矩阵**上 ReLU 并乘各自权重）。` +
							`为什么要 ReLU：ReLU 把"这一头对 (i, j) 投的反对票"清零——索引器只筛"值得看的候选"，负分累加会让两个头互相抵消，把真正该看的列挤出 top-k。` +
							`为什么要逐头加权：不同头的分工不同（有的盯局部、有的盯远距离），w_h 让模型自己决定信谁。` +
							`**IndexPool（GLM 独有）**：真实配置 index_kpool = 4 + index_kpool_compress = true——索引器的 Key 每 4 个池化成 1 个，1M 上下文下索引器要打分的历史条目直接少 4 倍（这是"索引器本身也不能 O(L)"的工程回答）。` +
							`本页 8 个 token 太小看不出池化，所以只演示"挑 top-k"这一步。`
					}
				]
			},

			// ── 5. 稀疏注意力 ──────────────────────────────
			{
				id: 'dsa-attn',
				diagram: flow(['q', 'kv', 'topk', 'attn'], '主注意力只算掩码为 1 的格子：一行里 0 的那些列连分数都不算（真实实现是块稀疏 kernel）。'),
				kind: 'MASK',
				label: `稀疏注意力：分数矩阵的 ${S * S} 格里只有被索引器选中的那些参与 softmax，其余直接置 ∅。**这就是 DSA 的全部**：不改变注意力公式，只改变"算哪些格子"`,
				formula: 'S_h=\\frac{Q_hK_h^{\\top}}{\\sqrt{d}},\\quad P_h=\\mathrm{softmax}(S_h\\odot M),\\quad O_h=P_hV_h',
				tensors: [
					{
						name: 'dsa-attn-matmul',
						kind: 'matmul',
						shape: [S, S],
						row: 1,
						parallel: true,
						phase: 0,
						chain: 0,
						a: ref('Q_h', trace.q[0], [S, dn], [S, R.qk_nope_head_dim], 'head', '← 头 0（演示只画一个头）'),
						b: ref('K_hᵀ', transpose(trace.k[0]), [dn, S], [R.qk_nope_head_dim, S], 'head'),
						out: sRef('S_0', trace.scores[0], `← 8×8 全算出来也只有 64 格，换成 1M 上下文就是 10¹² 格——所以必须先挑列`, 'result')
					},
					{
						name: 'dsa-attn-mask',
						kind: 'mask',
						row: 1,
						parallel: true,
						phase: 1,
						chain: 0,
						shape: [S, S],
						overview: '稀疏',
						matrixName: 'S_0 ⊙ M',
						scores: trace.scores[0],
						mask: trace.mask,
						label: `掩码 = 因果 ∧ top-k（来自第 {{step:dsa-index-score}} 步）。上三角是因果、零散的点是被索引器挑中的远处 token——这就是"稀疏全局注意力"的形状`
					},
					{
						name: 'dsa-attn-softmax',
						kind: 'transform',
						row: 2,
						shape: [S, S],
						op: 'softmax',
						preMask: trace.mask,
						input: ref('S_0', trace.scores[0], [S, S], [S, S], 'result'),
						output: ref('P_0', trace.probs[0], [S, S], [S, S], 'result', '← 只在被选中的列上归一化（一行里 0 的列不占分母）'),
						then: {
							op: '× V_0',
							b: ref('V_0', trace.v[0], [S, dv], [S, R.v_head_dim], 'head'),
							result: ref('O_0', trace.headOut[0], [S, dv], [S, R.v_head_dim], 'result')
						}
					},
					{
						name: 'dsa-attn-note',
						kind: 'shape',
						wide: true,
						shape: [S, S],
						note: `**和纯 MLA 的差别只有这张掩码**：softmax、P·V、多头的拼接全都一样。省下来的是分数矩阵的面积（真实 top-${R.index_topk} / 1M ≈ 0.2% 的格子），代价是索引器本身也要算一张 [S × S]——所以它必须窄（${R.index_n_heads}×${R.index_head_dim} vs ${R.num_heads}×${R.qk_nope_head_dim}）并且能池化（IndexPool 4→1）。`
					}
				]
			},

			// ── 6. 拼接 + 输出投影 ─────────────────────────
			{
				id: 'dsa-out',
				diagram: flow(['attn', 'u'], '各头的 O_h 拼成一条，再一次矩阵乘回到 d_model。'),
				kind: 'CONCAT',
				label: `把 ${H} 个头的 O_h 按列拼起来，再过输出投影回到 d_model（真实 ${R.num_heads}×${R.v_head_dim} = ${R.num_heads * R.v_head_dim} → ${R.d_model}）`,
				formula: 'u=\\mathrm{Concat}(O_0,\\dots,O_{H-1})\\,W_O',
				tensors: [
					{
						name: 'dsa-out-concat',
						kind: 'concat',
						shape: [S, H * dv],
						parts: trace.headOut.map((m, h) =>
							ref(`O_${h}`, m, [S, dv], [S, R.v_head_dim], 'head', h === 0 ? '← 每个头各 3 维' : undefined)
						),
						result: ref('Concat', trace.concat, [S, H * dv], [S, R.num_heads * R.v_head_dim], 'result'),
						then: {
							op: '× W_O',
							b: ref('W_O', Wo, [H * dv, D], [R.num_heads * R.v_head_dim, R.d_model], 'weight'),
							result: ref('u', trace.out, [S, D], [S, R.d_model], 'result', '↓ 这一层的输出，进 FFN / 残差')
						}
					}
				]
			},

			// ── 7. KV cache：全局层的代价 ──────────────────
			{
				id: 'dsa-cache',
				diagram: flow(['cache'], '缓存里只有 c_KV 和索引器的 Key——这是 11 层全局层的"固定开销"，34 层线性层则一份都不用存。'),
				kind: 'STORE',
				label: `KV cache：这一层每 token 要存 ${kvl} 个数（真实 ${R.kv_lora_rank}）——**11 层全局层都有这份开销，34 层 KDA 层一份都没有**，这就是 3:1 混合的意义`,
				tensors: [
					{
						name: 'dsa-kv-cache',
						kind: 'kvcache',
						shape: [S, kvl],
						blocks: [
							{
								name: 'c_KV',
								tone: 'latent',
								label: `所有头共享的潜向量（真实 ${R.kv_lora_rank} 维）`,
								size: kvl,
								realSize: R.kv_lora_rank,
								data: trace.cKvNorm
							}
						],
						perToken: kvl,
						realPerToken: R.kv_lora_rank,
						compare: {
							label: 'MHA 同层要缓存 K 和 V',
							parts: [
								{ name: 'K', perToken: H * dn, sub: `${H} 头 × ${dn} 维` },
								{ name: 'V', perToken: H * dv, sub: `${H} 头 × ${dv} 维` }
							],
							realPerToken: 2 * R.num_heads * R.qk_nope_head_dim
						},
						note: `对比同模型里的 KDA 层：**每 token 0 个数**（状态是固定大小、原地更新）。所以 45 层 = 34 × 0 + 11 × ${R.kv_lora_rank} 每 token，比"45 层全 MLA"少 4 倍多——官方口径 KV cache ↓4.44× 就是这么来的。`
					}
				]
			}
		] as Step[];
	}
};
