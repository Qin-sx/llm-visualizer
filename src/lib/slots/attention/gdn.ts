/**
 * Gated DeltaNet（GDN）：Qwen3.8 的线性注意力层。
 *
 * 与 MHA / MLA 的根本区别：**没有 KV 缓存**——历史被压进一个固定大小的状态矩阵
 * $S \in \mathbb{R}^{d_k \times d_v}$（"快速权重记忆"），随 token 就地更新：
 *
 *   $\tilde S_{t-1} = \alpha_t S_{t-1}$                        （遗忘门先衰减旧状态）
 *   $e_t = v_t - \tilde S_{t-1}^{\top} k_t$                    （预测误差：状态对当前 key 的"校准量"）
 *   $S_t = \tilde S_{t-1} + \beta_t\, k_t e_t^{\top}$          （delta rule：按误差写回）
 *   $y_t = S_t^{\top} q_t$                                     （用查询读状态）
 *
 * 其中 $\alpha_t, \beta_t \in (0,1)$ 是数据依赖的门控（Qwen3.8-27B 真实 config 逐字段核实，
 * 递推在 fp32 累加 `mamba_ssm_dtype: float32`，防误差累积）。
 *
 * 步骤划分（7 步，粒度对齐 MLA 的"一个算子一页"）：
 *   1  gdn-qkv    Q / K / V 三个并行投影（**没有 RoPE**，见 gdn-conv 的说明）
 *   2  gdn-conv   kernel = 4 的因果短卷积（逐通道，权重是训练学到的参数）
 *   3  gdn-gates  α（遗忘）/ β（delta）两个门控
 *   4  gdn-pred   预测**循环**（8 轮：每轮 S̃ = αS 出现 → p = kᵀ·S̃）
 *   5  gdn-err    误差**循环**（8 轮：每轮 e = v − p 逐元素相减）
 *   6  gdn-update 状态写回**循环**（8 轮：Δ = k⊗e → S 常驻就地更新）+ 快照栈收尾
 *   7  gdn-read   读出（qᵀ·S）+ 输出投影 Y·W_o
 */
import {
	causalConv,
	matScale,
	matmul,
	randMat,
	zeros,
	type Mat,
	type Vec
} from '$lib/core/mat';
import type {
	DataflowEdge,
	DataflowNode,
	DataflowSpec,
	LayerCtx,
	SemanticsSpec,
	Step
} from '$lib/core/types';
import { REAL_QWEN3_8 } from '$lib/model/config';

/** 每 token 的 σ（数据依赖门控）：β ∈ (0,1) */
const sig = (x: number) => 1 / (1 + Math.exp(-x));
/** softplus：数值稳定的 log(1+e^x)（大 x 时直接返回 x，避免 exp 溢出） */
function softplus(x: number): number {
	return x > 20 ? x : Math.log1p(Math.exp(x));
}

export interface GdnWeights {
	/** [d_model × QK 维]——Q 头 1 个 × 2 维（真实 16 × 128 = 2048） */
	W_q: Mat;
	/** [d_model × QK 维] */
	W_k: Mat;
	/** [d_model × V 维]——V 头 2 个 × 2 维（真实 48 × 128 = 6144） */
	W_v: Mat;
	/**
	 * [d_model × 2]——真实 `in_proj_ba`（checkpoint 里 in_proj_b + in_proj_a 合并）：
	 * 第 0 列 = a（decay 的 logits）、第 1 列 = b（β 的 logits）。
	 * 真实每 V 头一个门控标量，演示合并成每 token 一个（公式不变，见 gdn-gates 页）。
	 */
	W_ab: Mat;
	/** 每 V 头的 decay 对数（真实可学习，演示随机标量）：exp(A_log) = 基础衰减率 */
	A_log: number;
	/** dt_bias：真实初始化为 1（torch.ones，sglang qwen3_5.py:470） */
	dt_bias: number;
	/**
	 * 短卷积核 [4]（逐通道共用，demo 里全通道同值）。
	 * 真实是 depthwise `Conv1d` 的 weight `[conv_dim, 1, d_conv]`——**训练学到的参数**，
	 * 推理时冻结；不是从 x 算出来的（时变的是 α / β 那两个门）。
	 */
	w_conv: Vec;
	/** [V 维 × d_model]——读出后的输出投影 */
	W_o: Mat;
}

export interface GdnTrace {
	out: Mat;
	x: Mat;
	/** 投影后、短卷积前的 Q [seq × qk 维] */
	qProj: Mat;
	/** 投影后、短卷积前的 K [seq × qk 维] */
	kProj: Mat;
	/** 投影后、短卷积前的 V [seq × v 维] */
	vProj: Mat;
	/** 短卷积后的 Q [seq × qk 维]（递推实际用的） */
	qFlat: Mat;
	/** 短卷积后的 K [seq × qk 维] */
	kFlat: Mat;
	/** 短卷积后的 V [seq × v 维] */
	vFlat: Mat;
	/** 门控投影 ab [seq × 2]（第 0 列 a / 第 1 列 b，bands 分段） */
	ab: Mat;
	/** α_t = exp(−exp(A_log)·softplus(a_t + dt_bias)) ∈ (0,1)，遗忘门（先衰减旧状态） */
	alpha: Vec;
	/** β_t = σ(b_t) ∈ (0,1)，delta 更新门 */
	beta: Vec;
	/** 中间量：decay logits = a + dt_bias（gdn-gates 页的 α 链展示用） */
	decayLogits: Vec;
	/** 中间量：softplus(a + dt_bias)（≥ 0） */
	softplusOut: Vec;
	/** 中间量：g = −exp(A_log)·softplus(a + dt_bias)（≤ 0，decay 对数） */
	decayG: Vec;
	/**
	 * 逐 token 的状态快照：`states[0] = 0`，`states[t+1]` = 处理完第 t 个 token 后的 S_t。
	 * 长度 = seq_len + 1，每个 [qk 维 × v 维] = [2 × 4]。
	 */
	states: Mat[];
	/** S̃_t = α_t·S_{t-1}（遗忘门缩放后），每 token 一份 [2 × 4] */
	preScaled: Mat[];
	/** 预测 p_t = k_tᵀ·S̃_t，每 token 一行 [1 × 4] */
	preds: Mat[];
	/** 误差 e_t = v_t − p_t，每 token 一行 [1 × 4] */
	errs: Mat[];
	/** delta 外积 Δ_t = k_t ⊗ e_t [2 × 4]（不单独画视图，由更新页的 sum 项名解释） */
	deltas: Mat[];
	/** 读出 y_t = q_tᵀ·S_t，每 token 一行 [1 × 4] */
	reads: Mat[];
	/** 全部读出行摞成的 [seq × v 维]（输出投影的左操作数） */
	yRows: Mat;
}

/** 取这张数据流图、把本步正在算的节点标出来（各步共用同一张图，只换高亮） */
function flow(active: string[], hint?: string): DataflowSpec {
	return { nodes: GDN_DIAGRAM_NODES, edges: GDN_DIAGRAM_EDGES, active, hint: hint ?? GDN_HINT };
}

const GDN_HINT =
	'x 在左边；q / k / v 从三路投影来，各过一遍 kernel=4 的因果短卷积（层里没有 RoPE），α（遗忘，标量）与 β（写入门）从右边喂进状态 S；S 每 token 就地更新（衰减 + delta rule），读出 y 再投影成 O。';

export const gdn: SemanticsSpec<GdnTrace> = {
	id: 'gdn',
	slot: 'attention',
	name: 'Gated DeltaNet (GDN)',
	desc: '线性注意力：历史压进固定大小的状态 S（delta rule + 遗忘门），缓存不随序列涨；Q/K/V 各投影后先过 kernel=4 的**因果短卷积**，再逐 token 更新状态、用查询读出。层内**没有 RoPE**——位置信息来自短卷积（局部）与状态递推（长程）。',
	formula:
		'\\tilde S_{t-1}=\\alpha_t S_{t-1},\\quad e_t=v_t-\\tilde S_{t-1}^{\\top}k_t,\\quad S_t=\\tilde S_{t-1}+\\beta_t k_t e_t^{\\top},\\quad y_t=S_t^{\\top}q_t',
	defaultDepth: 'L2',
	maxDepth: 'L2',

	makeWeights(rnd, cfg) {
		const qk = cfg.gdn_qk_heads! * cfg.gdn_qk_head_dim!;
		const vd = cfg.gdn_v_heads! * cfg.gdn_v_head_dim!;
		return {
			W_q: randMat(cfg.d_model, qk, rnd),
			W_k: randMat(cfg.d_model, qk, rnd),
			W_v: randMat(cfg.d_model, vd, rnd),
			// 短卷积核：4 个 tap，远端更弱（真实是学出来的，形状像局部平滑）
			w_conv: [0.9, 0.45, 0.25, 0.12],
			W_ab: randMat(cfg.d_model, 2, rnd),
			// A_log 随机（exp(A_log) ∈ (0.37, 1)，保证基础衰减率 < 1）；dt_bias = 1（真实 torch.ones）
			A_log: rnd() * 2 - 2,
			dt_bias: 1,
			W_o: randMat(vd, cfg.d_model, rnd)
		};
	},

	compute(x, ctx) {
		const { seq_len: S } = ctx.cfg;
		const qk = ctx.cfg.gdn_qk_heads! * ctx.cfg.gdn_qk_head_dim!;
		const vd = ctx.cfg.gdn_v_heads! * ctx.cfg.gdn_v_head_dim!;
		const { W_q, W_k, W_v, w_conv, W_ab, A_log, dt_bias, W_o } = ctx.w as GdnWeights;

		// ── 三路投影 + 短卷积 ────────────────────────────
		// sglang 的 GDN 层里**没有 RoPE**（qwen3_5.py:1000 的 forward 不接 positions）：
		// 位置信息全靠这一层 depthwise conv1d（kernel = 4），递推负责长程顺序。
		const qProj = matmul(x, W_q);
		const kProj = matmul(x, W_k);
		const vProj = matmul(x, W_v);
		const qFlat = causalConv(qProj, w_conv);
		const kFlat = causalConv(kProj, w_conv);
		const vFlat = causalConv(vProj, w_conv);
		const ab = matmul(x, W_ab);
		// ── 真实 GDN 门控（sglang fused_gdn_gating：per-V-head 标量，演示合并成每 token）──
		//   g = -exp(A_log) * softplus(a + dt_bias);  alpha = exp(g);  beta = sigmoid(b)
		const expALog = Math.exp(A_log);
		const decayLogits = ab.map((r) => r[0] + dt_bias);
		const softplusOut = decayLogits.map(softplus);
		const decayG = softplusOut.map((s) => -expALog * s);
		const alpha = decayG.map((g) => Math.exp(g));
		const beta = ab.map((r) => sig(r[1]));

		// ── 逐 token 递推（tech report §2.1.1）────────────
		// 状态从全 0 开始（真实如此：线性注意力没有"过去"可压）
		const states: Mat[] = [zeros(qk, vd)];
		const preScaled: Mat[] = [];
		const preds: Mat[] = [];
		const errs: Mat[] = [];
		const deltas: Mat[] = [];
		const reads: Mat[] = [];
		for (let t = 0; t < S; t++) {
			const prev = states[t];
			const a = alpha[t];
			const b = beta[t];
			const st = matScale(prev, a); // S̃ = α·S
			preScaled.push(st);
			// p_t = k_tᵀ·S̃_t → 每列一个标量：[j] = Σ_p k_t[p]·S̃[p][j]
			const kt = kFlat[t];
			const pred = Array.from({ length: vd }, (_, j) =>
				kt.reduce((s, kv, p) => s + kv * st[p][j], 0)
			);
			preds.push([pred]);
			// e_t = v_t − p_t（delta rule 的"预测误差"）
			const err = Array.from({ length: vd }, (_, j) => vFlat[t][j] - pred[j]);
			errs.push([err]);
			// Δ_t = k_t ⊗ e_t（外积）
			const delta = Array.from({ length: qk }, (_, p) => err.map((ej) => kt[p] * ej));
			deltas.push(delta);
			// S_t = S̃ + β·Δ（写回）
			states.push(
				st.map((row, p) => row.map((v, j) => v + b * delta[p][j]))
			);
			// y_t = q_tᵀ·S_t（读更新后的状态）
			const qt = qFlat[t];
			const y = Array.from({ length: vd }, (_, j) =>
				qt.reduce((s, qv, p) => s + qv * states[t + 1][p][j], 0)
			);
			reads.push([y]);
		}

		const yRows = reads.map((r) => r[0]);
		const out = matmul(yRows, W_o);

		return {
			out,
			x,
			qProj,
			kProj,
			vProj,
			qFlat,
			kFlat,
			vFlat,
			ab,
			decayLogits,
			softplusOut,
			decayG,
			alpha,
			beta,
			states,
			preScaled,
			preds,
			errs,
			deltas,
			reads,
			yRows
		};
	},

	steps(trace, ctx) {
		const { seq_len: S, d_model: D } = ctx.cfg;
		const qk = ctx.cfg.gdn_qk_heads! * ctx.cfg.gdn_qk_head_dim!;
		const vd = ctx.cfg.gdn_v_heads! * ctx.cfg.gdn_v_head_dim!;
		const { W_q, W_k, W_v, w_conv, W_ab, A_log, dt_bias, W_o } = ctx.w as GdnWeights;
		const R = REAL_QWEN3_8;
		/** 用第 3 个 token（中间）演示机制 */
		const t = 3;

		const realQk = [R.gdn_qk_heads * R.gdn_qk_head_dim, R.d_model] as [number, number];
		const realV = [R.gdn_v_heads * R.gdn_v_head_dim, R.d_model] as [number, number];
		const realState = [R.gdn_qk_heads * R.gdn_qk_head_dim, R.gdn_v_heads * R.gdn_v_head_dim] as [number, number];
		const stateReal = `真实 [${realState[0]} × ${realState[1]}]（16×128 / 48×128）· 此处演示 [${qk} × ${vd}]`;
		const xRef = {
			name: 'x',
			shape: [S, D],
			data: trace.x,
			realShape: [S, R.d_model]
		};
		// ── 短卷积的讲解矩阵（只看 k 的第 0 个通道，其它通道是同一套动作）──
		// 第 0 行 = 卷积核；第 1~S 行：每格**已经是乘积** w_j·k_{t−j}，最右列 = 卷积后的 k̂_t。
		// 画乘积而不是 k 原值，是为了让「同一行横向相加 = 最右列」真的成立。
		const taps = w_conv.length;
		const convRows: (number | null)[][] = [
			[...w_conv, null],
			...Array.from({ length: S }, (_, i) =>
				Array.from({ length: taps + 1 }, (_, c) =>
					c < taps ? (i - c >= 0 ? w_conv[c] * trace.kProj[i - c][0] : 0) : trace.kFlat[i][0]
				)
			)
		];
		const convRowLabels = ['w', ...Array.from({ length: S }, (_, i) => `t${i}`)];
		/** 写算式用的那一行：最后一行吃满 4 个 tap */
		const exRow = S - 1;
		const exProd = Array.from(
			{ length: taps },
			(_, j) => `${w_conv[j].toFixed(2)}×(${trace.kProj[exRow - j][0].toFixed(2)})`
		).join(' + ');
		const exVal = trace.kFlat[exRow][0].toFixed(2);
		const convNote = `每一项只看**同一列**的 4 个位置（下面逐项列出乘出来的数）：第 t 行第 c 个数 = 这 4 个乘积相加；t−j < 0 的行不存在，按 0 补。v 的每个通道各算一次，上面那张矩阵演示的是 k 的第 0 列。`;

		const sRef = (name: string, data: Mat, label?: string, handoff?: string) => ({
			name,
			shape: [qk, vd],
			data,
			realShape: realState,
			label,
			handoffId: handoff
		});

		return [
			// ── 1. Q / K / V 三路投影（无 RoPE，并成一步）────
			{
				id: 'gdn-qkv',
				diagram: flow(['x', 'q', 'k', 'v']),
				kind: 'PROJECT',
				label: `Q / K / V 三个**独立**投影放在同一步：三者都是 x·W 的 matmul，动作完全一样，只差权重与输出的宽度（K 与 Q 同宽，V 更宽）。**这一层没有 RoPE**——sglang 的 GDN 层 forward 根本不接 positions，位置信息交给下一步的短卷积和状态递推`,
				formula: 'q_t=x_t W_q,\\quad k_t=x_t W_k,\\quad v_t=x_t W_v\\quad(\\text{NoPE})',
				tensors: [
					{
						name: 'gdn-qkv-q',
						kind: 'matmul',
						shape: [S, qk],
						row: 1,
						parallel: true,
						phase: 0,
						chain: 0,
						a: xRef,
						b: {
							name: 'W_q',
							shape: [D, qk],
							data: W_q,
							realShape: [R.d_model, realQk[0]],
							label: '← Q 投影（QK 头 1 个 × 2 维）'
						},
						out: {
							name: 'q',
							shape: [S, qk],
							data: trace.qProj,
							realShape: [S, realQk[0]],
							label: '← 投影后、短卷积前的 Q'
						}
					},
					{
						name: 'gdn-qkv-k',
						kind: 'matmul',
						shape: [S, qk],
						row: 1,
						parallel: true,
						phase: 0,
						chain: 1,
						a: xRef,
						b: {
							name: 'W_k',
							shape: [D, qk],
							data: W_k,
							realShape: [R.d_model, realQk[0]],
							label: '← K 投影（与 Q 各一份权重）'
						},
						out: {
							name: 'k',
							shape: [S, qk],
							data: trace.kProj,
							realShape: [S, realQk[0]],
							label: '← 投影后、短卷积前的 K'
						}
					},
					{
						name: 'gdn-qkv-v',
						kind: 'matmul',
						shape: [S, vd],
						row: 1,
						parallel: true,
						phase: 0,
						chain: 2,
						a: xRef,
						b: {
							name: 'W_v',
							shape: [D, vd],
							data: W_v,
							realShape: [R.d_model, realV[0]],
							label: `← V 投影（V 头 ${ctx.cfg.gdn_v_heads} 个 × ${ctx.cfg.gdn_v_head_dim} 维）`
						},
						out: {
							name: 'v',
							shape: [S, vd],
							data: trace.vProj,
							realShape: [S, realV[0]],
							label: '← 投影后、短卷积前的 V'
						}
					},
					{
						name: 'gdn-qkv-note',
						kind: 'shape',
						wide: true,
						shape: [S, qk],
						note: `Q / K 各 ${ctx.cfg.gdn_qk_heads} 头 × ${ctx.cfg.gdn_qk_head_dim} 维（真实 ${R.gdn_qk_heads} 头 × ${R.gdn_qk_head_dim} 维 = 2048），V 是 ${ctx.cfg.gdn_v_heads} 头 × ${ctx.cfg.gdn_v_head_dim} 维（真实 ${R.gdn_v_heads} × ${R.gdn_v_head_dim} = 6144）——**V 头数比 QK 多**是 GDN 的结构特征：状态是 [QK 维 × V 维] 的值记忆，V 更宽 = 每份记忆装得更满。三路投影没有先后关系，所以并排一起算。`
					}
				]
			},

			// ── 2. 短卷积（kernel = 4，位置信息的来源）──────
			{
				id: 'gdn-conv',
				diagram: flow(['q', 'k', 'v', 'w', 'conv']),
				kind: 'PROJECT',
				label: `短卷积：对 Q / K / V **逐通道**做 kernel = ${taps} 的因果卷积（第 t 行只能看 t、t−1、t−2、t−3）。这是 GDN 层里唯一"看相邻上下文"的地方——它把最近 4 个 token 混进 k，状态写进去的记忆才带局部顺序；真实 sglang 用 depthwise \`Conv1d\`（\`linear_conv_kernel_dim: 4\`），权重是**训练学到的参数**，推理时冻结`,
				formula: '\\hat k_t=\\sum_{j=0}^{3} w_j\\,k_{t-j}\\quad(k_{<0}=0)',
				tensors: [
					{
						name: 'gdn-conv-win',
						kind: 'matrix',
						title: `短卷积：核压着 ${taps} 列往下滑（k 的第 0 通道）`,
						shape: [S + 1, taps + 1],
						row: 0,
						phase: 0,
						// 与下面三个竖式同一动画单元（布局仍在上一行，进度严格共享）
						unit: 'conv',
						sync: true,
						// 和下面 q/k/v 那三张矩阵的格子一样大（22px）
						cellSize: 22,
						data: convRows,
						rowLabels: convRowLabels,
						colLabels: ['kₜ', ...Array.from({ length: taps - 1 }, (_, j) => `k₋${j + 1}`), 'k̂ₜ'],
						// 数字一开始就全在（都是"已经收进来的历史"），只有琥珀框跟着播放一行行往下滑
						animated: true,
						noReveal: true,
						highlightRowGroups: Array.from({ length: S }, (_, i) => [i + 1]),
						// 与 transform 的 currentRow 同式（round），琥珀框才不会比文字早/晚一行
						rowGroupMode: 'round',
						highlightRows: [0, 0],
						label: `← **第 0 行（w，琥珀框）就是卷积核 [${w_conv.map((w) => w.toFixed(2)).join(', ')}]**：第 j 格的 w_j 正压在下面第 j 列上。第 1~${S} 行是 k 的第 0 列右移 0/1/2/3 格（列 j = k_{t−j}，越界补 0）。每一格**已经是乘积** w_j·k_{t−j}，所以**同一行横向相加 = 最右列的 k̂_t**。写成一行就是 ${exProd} = ${exVal}（第 ${exRow} 行）。`
					},
					{
						name: 'gdn-conv-q',
						kind: 'transform',
						shape: [S, qk],
						row: 2,
						parallel: true,
						phase: 0,
						chain: 0,
						unit: 'conv',
						op: '短卷积 (4)',
						detailNote: convNote,
						detailTerms: w_conv.map((coeff, j) => ({ coeff, rowDelta: -j })),
						input: {
							name: 'q',
							shape: [S, qk],
							data: trace.qProj,
							realShape: [S, realQk[0]]
						},
						output: {
							name: 'q̂',
							shape: [S, qk],
							data: trace.qFlat,
							realShape: [S, realQk[0]],
							handoffId: 'q',
							label: '↓ 第 {{step:gdn-read}} 步读出时用到'
						}
					},
					{
						name: 'gdn-conv-k',
						kind: 'transform',
						shape: [S, qk],
						row: 2,
						parallel: true,
						phase: 0,
						chain: 1,
						unit: 'conv',
						op: '短卷积 (4)',
						detailNote: convNote,
						detailTerms: w_conv.map((coeff, j) => ({ coeff, rowDelta: -j })),
						input: {
							name: 'k',
							shape: [S, qk],
							data: trace.kProj,
							realShape: [S, realQk[0]],
							label: '↑ 上面 4 项演示的就是它的**第 0 列**'
						},
						output: {
							name: 'k̂',
							shape: [S, qk],
							data: trace.kFlat,
							realShape: [S, realQk[0]],
							handoffId: 'k',
							label: '↓ 第 {{step:gdn-pred}} 步预测时用到'
						}
					},
					{
						name: 'gdn-conv-v',
						kind: 'transform',
						shape: [S, vd],
						row: 2,
						parallel: true,
						phase: 0,
						chain: 2,
						unit: 'conv',
						op: '短卷积 (4)',
						detailNote: convNote,
						detailTerms: w_conv.map((coeff, j) => ({ coeff, rowDelta: -j })),
						input: {
							name: 'v',
							shape: [S, vd],
							data: trace.vProj,
							realShape: [S, realV[0]]
						},
						output: {
							name: 'v̂',
							shape: [S, vd],
							data: trace.vFlat,
							realShape: [S, realV[0]],
							handoffId: 'v',
							label: '↓ 第 {{step:gdn-err}} 步算误差时用到'
						}
					},
					{
						name: 'gdn-conv-note',
						kind: 'shape',
						wide: true,
						shape: [S, qk],
						note: `卷积核 w = [${w_conv.map((w) => w.toFixed(2)).join(', ')}] 是**训练学到的参数**（depthwise conv1d 的 weight，每个通道一组 4 个 tap），不是从 x 算出来的——时变的是下一步的 α / β。**为什么要有它**：线性注意力把历史压成一个固定状态，单靠状态无法表达"最近几个 token 的顺序"；4 个 tap 的因果卷积把相邻 token 混一遍（越界补 0），局部顺序就进了 k̂。**为什么没有 RoPE**：delta rule 要求状态里的历史 key 与当前 key 在同一坐标系，逐步旋转会把它们转歪，所以 GDN 层内不加位置编码（sglang 里 RoPE 只在全局注意力层）。`
					}
				]
			},

			// ── 3. 门控 α / β（真实 GDN 公式） ──────────────
			{
				id: 'gdn-gates',
				diagram: flow(['x', 'g']),
				kind: 'PROJECT',
				label: `两个数据依赖的门控从同一个投影 in_proj_ba 来（真实 checkpoint 里 in_proj_b 和 in_proj_a 合并）：` +
					`**α = 遗忘门**（先衰减旧状态）、**β = delta 更新门**（决定写多重）。α 不是直接 σ——是 exp(−exp(A_log)·softplus(a + dt_bias))，β 才是 σ(b)`,
				formula:
					'\\alpha_t=\\exp\\!\\left(-e^{A_{\\log}}\\,\\mathrm{softplus}(a_t+b_{\\mathrm{dt}})\\right),\\quad \\beta_t=\\sigma(b_t)',
				tensors: [
					{
						name: 'gdn-gates-mm',
						kind: 'matmul',
						shape: [S, 2],
						row: 1,
						phase: 0,
						a: xRef,
						b: {
							name: 'W_ab',
							shape: [D, 2],
							data: W_ab,
							realShape: [R.d_model, 2],
							label: '← 门控投影（真实 in_proj_ba，两列 = [a | b]）'
						},
						out: {
							name: 'ab',
							shape: [S, 2],
							data: trace.ab,
							realShape: [S, 2],
							label: '← 第 0 列 a（decay 的 logits）、第 1 列 b（β 的 logits）',
							bands: [
								{ axis: 'col', from: 0, to: 0, tone: '#38bdf8' },
								{ axis: 'col', from: 1, to: 1, tone: '#fbbf24' }
							]
						}
					},
					{
						name: 'gdn-gates-alpha',
						kind: 'transform',
						shape: [S, 1],
						row: 1,
						parallel: true,
						phase: 1,
						hideInput: true,
						op: 'α（遗忘门）',
						opFormula:
							'\\alpha_t=\\exp\\!\\left(-e^{A_{\\log}}\\,\\mathrm{softplus}(a_t+b_{\\mathrm{dt}})\\right)',
						highlightCols: [0],
						input: {
							name: 'ab',
							shape: [S, 2],
							data: trace.ab,
							realShape: [S, 2]
						},
						output: {
							name: 'α',
							shape: [S, 1],
							data: trace.alpha.map((a) => [a]),
							realShape: [S, 1],
							label: `← ∈ (0,1) 遗忘门（先衰减旧状态）；e^{A_log} = ${Math.exp(A_log).toFixed(2)}、dt_bias = ${dt_bias}`
						}
					},
					{
						name: 'gdn-gates-beta',
						kind: 'transform',
						shape: [S, 1],
						row: 1,
						parallel: true,
						phase: 1,
						hideInput: true,
						op: 'β（delta 门）',
						opFormula: '\\beta_t=\\sigma(b_t)',
						highlightCols: [1],
						input: {
							name: 'ab',
							shape: [S, 2],
							data: trace.ab,
							realShape: [S, 2]
						},
						output: {
							name: 'β',
							shape: [S, 1],
							data: trace.beta.map((b) => [b]),
							realShape: [S, 1],
							label: '← ∈ (0,1)：控制误差写回多少'
						}
					},
					{
						name: 'gdn-gates-note',
						kind: 'shape',
						wide: true,
						shape: [S, 2],
						note: `**真实公式**（sglang fused_gdn_gating）：α_t = exp(−exp(A_log)·softplus(a_t + dt_bias))、β_t = σ(b_t)。` +
							`中间量链（用第 3 个 token 的演示值）：a+dt_bias = ${trace.decayLogits[3].toFixed(2)} → softplus = ${trace.softplusOut[3].toFixed(2)} → ` +
							`g = −e^{A_log}·softplus = ${trace.decayG[3].toFixed(2)} → α = e^{g} = ${trace.alpha[3].toFixed(2)}。` +
							`真实里 α/β 是**每 V 头一个标量**（in_proj_ba 输出每头 2 列，同头列共享），演示合并成每 token 标量；` +
							`exp(A_log) 是"基础衰减率"（可学习）、dt_bias 初始化为 1。`
					}
				]
			},

			// ── 4. 预测循环（8 轮：S̃ → p） ────────────────
			{
				id: 'gdn-pred',
				diagram: flow(['g', 'S', 'k']),
				kind: 'MATMUL',
				label: `delta rule 的"预测"**循环**：每个 token 都用当前状态预测它对应的值——8 轮顺序播，每轮 = 衰减后的状态 S̃ = α·S_{t−1} 出现 → k_tᵀ 左乘读出 p_t。p_t 就是"状态认为这个 key 对应什么值"，下一步和真正的 v 比出误差`,
				formula: '\\tilde S_t=\\alpha_t S_{t-1},\\quad p_t=k_t^{\\top}\\tilde S_t',
				tensors: [
					{
						name: 'gdn-pred-loop',
						kind: 'loop',
						mode: 'pred',
						shape: [qk, vd],
						row: 1,
						rounds: Array.from({ length: S }, (_, i) => ({
							inputs: [{ name: `k_${i}`, data: trace.kFlat[i], tone: 'input' as const }],
							source: { name: 'S_{t−1}', data: trace.states[i] },
							sourceOp: '\\tilde S=\\alpha_t S_{t-1}',
							transient: { name: 'S̃', data: trace.preScaled[i] },
							result: { name: `p_${i}`, data: trace.preds[i][0] },
							gate: { name: 'α', value: trace.alpha[i] }
						}))
					},
					{
						name: 'gdn-pred-note',
						kind: 'shape',
						wide: true,
						shape: [qk, vd],
						note: `p_t 是**矩阵-向量乘**：一个 token 的 K（[1×2]）左乘衰减后的状态 S̃（[2×4]），状态每一列按 k 的两个分量加权求和 → [1×4]。` +
							`k_tᵀ·S̃ = (S̃ᵀ·k_t)ᵀ（同一向量，论文写列形式、演示按行画）。S̃ 每格 = S_{t−1} × α_t（衰减在 gdn-pred 本页的每轮里演；α_t 标在轮次旁）。8 轮共用同一套公式，${stateReal}。`
					}
				]
			},

			// ── 5. 误差循环（8 轮：e = v − p） ──────────────
			{
				id: 'gdn-err',
				diagram: flow(['k', 'v', 'S']),
				kind: 'ADD',
				label: `delta rule 的"校准量"**循环**：每个 token 的误差 e_t = v_t − p_t（**逐元素相减**）——e 就是"状态欠了多少"，下一步按它写回。8 轮顺序播`,
				formula: 'e_t=v_t-p_t',
				tensors: [
					{
						name: 'gdn-err-loop',
						kind: 'loop',
						mode: 'err',
						shape: [1, vd],
						row: 1,
						rounds: Array.from({ length: S }, (_, i) => ({
							inputs: [
								{ name: `v_${i}`, data: trace.vFlat[i], tone: 'input' },
								{ name: `p_${i}`, data: trace.preds[i][0], tone: 'weight' }
							],
							op: '−',
							result: { name: `e_${i}`, data: trace.errs[i][0] }
						}))
					},
					{
						name: 'gdn-err-note',
						kind: 'shape',
						wide: true,
						shape: [1, vd],
						note: `**误差 e 是 delta rule 的灵魂**：状态不是简单累加 k⊗v，而是按"预测偏差"校准——记得越准、写得越少（这也是 GDN 比 Mamba 式的固定遗忘更省状态的原因）。8 轮共用同一套公式：e_t = v_t − p_t 逐元素相减，p_t 来自第 {{step:gdn-pred}} 步的预测；每轮的实数计算见下方明细。`
					}
				]
			},

			// ── 6. 状态写回循环（8 轮：Δ → S 常驻） + 快照栈收尾 ──
			{
				id: 'gdn-update',
				diagram: flow(['k', 'v', 'g', 'S']),
				kind: 'ADD',
				label: `状态写回**循环**：8 个 token 依次把校准写回状态——每轮 Δ = k_t⊗e_t 出现 → S 就地更新（S ← αS + βΔ）。状态尺寸永远不变，这就是"线性注意力没有 KV 缓存"的全部秘密`,
				formula: 'S_t=\\alpha_t S_{t-1}+\\beta_t\\,(k_t\\otimes e_t)',
				tensors: [
					{
						name: 'gdn-update-loop',
						kind: 'loop',
						mode: 'update',
						shape: [qk, vd],
						row: 1,
						state: sRef(
							'S',
							trace.states[0],
							'← 常驻状态：从全 0 起步，随 8 个 token 就地更新（不是 KV 缓存，是"快速权重记忆"）'
						),
						states: trace.states,
						rounds: Array.from({ length: S }, (_, i) => ({
							inputs: [
								{ name: `e_${i}`, data: trace.errs[i][0], tone: 'weight' },
								{ name: `k_${i}`, data: trace.kFlat[i], tone: 'input' }
							],
							source: { name: 'S_{t−1}', data: trace.states[i] },
							sourceOp: '\\tilde S=\\alpha_t S_{t-1}',
							transient: { name: 'S̃', data: trace.preScaled[i] },
							delta: { name: `Δ_${i}`, data: trace.deltas[i] },
							// β·Δ：Δ 逐格乘 β（写回前的中间结果）
							scaled: {
								name: `β_${i}·Δ_${i}`,
								data: trace.deltas[i].map((row) => row.map((v) => v * trace.beta[i]))
							},
							gate: { name: 'β', value: trace.beta[i] }
						}))
					},
					{
						name: 'gdn-state-stack',
						kind: 'matrix',
						shape: [S * qk, vd],
						row: 2,
						cellSize: 20,
						data: trace.states.slice(1).flat(),
						title: 'S_t 逐 token 演化（8 个快照纵向堆叠）',
						// 逐行揭示（每 2 行 = 一个 token 的 S），方框跟着逐组下移——一组 2 行
						animated: true,
						revealOrder: 'row',
						highlightRowGroups: Array.from({ length: S }, (_, g) => [g * qk, g * qk + qk - 1]),
						overview: 'S_t',
						label: `**每一组 2 行 = 处理完一个 token 后的状态**：第 0 组 = token 0 写入后、最后一组 = 全部写完（S 从全 0 起步，尺寸永远不变）。这 8 个快照就是 GDN 的"全部缓存"——上面循环看"怎么写"，这里看"写成什么样"。`
					},
					{
						name: 'gdn-update-note',
						kind: 'shape',
						wide: true,
						shape: [qk, vd],
						note: `${stateReal}。Δ = k⊗e 是**外积**（不是逐元素乘）：误差 e 整行广播到每一行 key 维。递推在 fp32 累加（真实 config 的 mamba_ssm_dtype: float32，防长期序列的误差累积）。**对比叙事**：这 8 格就是全部"缓存"——全局注意力层的 KV 随序列线性涨，GDN 永远这么多。每轮的 β 数据依赖（per-token），α 的衰减在 gdn-pred 页演过。`
					}
				]
			},

			// ── 7. 读出循环（8 轮：q_tᵀ·S_t → y_t）+ 输出投影 ──
			{
				id: 'gdn-read',
				diagram: flow(['q', 'S', 'y', 'O']),
				kind: 'MATMUL',
				label: `读出**循环**：每个 token 都用**更新后的**状态读出 y_t = q_tᵀ·S_t（刚写进去的记忆自己马上能读）——8 轮顺序播，**每一轮的 y_t 都画出来**。全部 8 行的读出摞成 Y，过一次输出投影回到 d_model`,
				formula: 'y_t=S_t^{\\top}q_t,\\quad O=Y\\,W_o',
				tensors: [
					{
						name: 'gdn-read-loop',
						kind: 'loop',
						mode: 'read',
						shape: [qk, vd],
						row: 1,
						// 与右边的 Y·W_o 并排：内部是两行网格，跳过"最后一块矩阵顶边对齐"
						noAlign: true,
						rounds: Array.from({ length: S }, (_, i) => ({
							inputs: [{ name: `q_${i}`, data: trace.qFlat[i], tone: 'input' }],
							source: { name: 'S_t', data: trace.states[i + 1] },
							result: { name: `y_${i}`, data: trace.reads[i][0] }
						}))
					},
					{
						name: 'gdn-read-out',
						kind: 'matmul',
						shape: [S, D],
						row: 1,
						a: {
							name: 'Y',
							shape: [S, vd],
							data: trace.yRows,
							realShape: [S, realV[0]],
							label: `← 8 个 token 的读出摞成（第 i 行 = y_i = q_iᵀ·S_i；上面循环里逐行画的就是它）`
						},
						b: {
							name: 'W_o',
							shape: [vd, D],
							data: W_o,
							realShape: [realV[0], R.d_model],
							label: '← 输出投影（真实 6144 → 5120）'
						},
						out: {
							name: 'O',
							shape: [S, D],
							data: trace.out,
							realShape: [S, R.d_model],
							handoffId: 'o',
							label: '↓ 这一层的输出，进 FFN / 残差'
						}
					}
				]
			}
		];
	}
};

/**
 * GDN 的数据流图。
 *
 * 状态的"自环"不画成回边（渲染层没有自环先例，画出来可能坏）——循环由
 * k / v / αβ 三条入边 + hint 文字表达："S 每 token 被这三样更新"。
 */
export const GDN_DIAGRAM_NODES: DataflowNode[] = [
	{ id: 'x', label: 'x', col: 0, row: 1, tone: 'input' },
	{ id: 'q', label: 'q̂', sub: `[8 × 2]`, col: 2, row: 0, tone: 'latent' },
	{ id: 'k', label: 'k̂', sub: `[8 × 2]`, col: 2, row: 2, tone: 'latent' },
	{ id: 'v', label: 'v̂', sub: `[8 × 4]`, col: 3, row: 0, tone: 'latent' },
	{ id: 'conv', label: 'conv', sub: 'kernel 4', col: 1, row: 3, tone: 'latent' },
	{ id: 'w', label: 'w', sub: '[4] 卷积核', col: 0, row: 3, tone: 'weight' },
	{ id: 'g', label: 'α, β', sub: '[8 × 2] α | β', col: 4, row: 0, tone: 'latent' },
	{ id: 'S', label: 'S', sub: `[2 × 4] 状态（循环）`, col: 4, row: 2, tone: 'cache' },
	{ id: 'y', label: 'y', sub: '[8 × 4] 读出', col: 5, row: 1, tone: 'result' },
	{ id: 'O', label: 'O', sub: '[8 × 8]', col: 7, row: 1, tone: 'result' }
];

export const GDN_DIAGRAM_EDGES: DataflowEdge[] = [
	{ from: 'x', to: 'q', label: 'W_q' },
	{ from: 'x', to: 'k', label: 'W_k' },
	{ from: 'x', to: 'v', label: 'W_v' },
	{ from: 'x', to: 'g', label: 'W_ab' },
	{ from: 'x', to: 'conv', label: 'q/k/v', enter: 'bottom' },
	{ from: 'w', to: 'conv', label: 'w [4]', enter: 'bottom' },
	{ from: 'conv', to: 'q', label: '短卷积', enter: 'bottom' },
	{ from: 'conv', to: 'k', label: '', enter: 'bottom' },
	{ from: 'conv', to: 'v', label: '', enter: 'bottom' },
	{ from: 'k', to: 'S', label: 'k_t', enter: 'bottom' },
	{ from: 'v', to: 'S', label: 'v_t', enter: 'bottom' },
	{ from: 'g', to: 'S', label: 'α, β', enter: 'bottom' },
	{ from: 'q', to: 'y', label: 'q_t', enter: 'bottom' },
	{ from: 'S', to: 'y', label: 'S_t' },
	{ from: 'y', to: 'O', label: 'W_o' }
];
