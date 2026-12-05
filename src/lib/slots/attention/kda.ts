/**
 * KDA（Kimi Delta Attention）：GLM-5.3-Flash 的线性注意力层（45 层里占 34 层）。
 *
 * 与 GDN 同属 delta rule 家族，**没有 KV 缓存**——历史被压进一个固定大小的状态矩阵
 * $S \in \mathbb{R}^{d_k \times d_v}$，随 token 就地更新：
 *
 *   $g_t = -e^{A_{\log}} \odot \mathrm{softplus}(f_t + b_{\mathrm{dt}})$      （逐通道的对数衰减）
 *   $g_t \leftarrow \max(g_t,\,-5)$                                          （**门下限** gate_lower_bound）
 *   $\alpha_t = \exp(g_t) \in (0,1]$                                          （逐通道遗忘门，作用在 S 的**行**上）
 *   $\tilde S_{t-1} = \mathrm{diag}(\alpha_t)\,S_{t-1}$                        （按通道衰减旧状态）
 *   $e_t = v_t - \tilde S_{t-1}^{\top} k_t$                                   （预测误差）
 *   $S_t = \tilde S_{t-1} + \beta_t\, k_t e_t^{\top}$                          （delta rule 写回）
 *   $y_t = S_t^{\top} q_t$                                                    （用查询读状态）
 *
 * 和 GDN 的两处结构差异（GLM 真实 config 逐字段核实，见 REAL_GLM）：
 *   1. **α 是逐通道向量**（∈ R^{d_k}），不是每头一个标量——所以衰减是"每行一个系数"（diag）；
 *   2. **α 有下限**：`gate_lower_bound = -5`，即每一步至少保留 $e^{-5} \approx 0.67\%$ 的旧信息，
 *      状态不会被门控彻底清零（长上下文学得稳，也是与 Kimi K3 相同的取值）。
 *
 * 另外这一层**不做 RoPE**：GLM-5.3-Flash 全模型 `qk_rope_head_dim = 0`，位置信息由
 * 短卷积（kernel = 4）+ 递推顺序 + 门控衰减携带。
 *
 * 步骤划分（7 步）：
 *   1  kda-qkv    Q / K / V 三个并行 matmul（无 RoPE，三张图只有权重不同）
 *   2  kda-conv   短卷积（kernel = 4，因果、逐通道）+ 位置信息的来源
 *   3  kda-gates  逐通道遗忘门 α（含 −5 下限）与写门 β
 *   4  kda-pred   预测**循环**（8 轮：S̃ = diag(α)·S 出现 → p = kᵀ·S̃）
 *   5  kda-err    误差**循环**（8 轮：e = v − p 逐元素相减）
 *   6  kda-update 状态写回**循环**（8 轮：Δ = k⊗e → S 常驻就地更新）+ 快照栈收尾
 *   7  kda-read   读出（qᵀ·S）+ 输出投影 Y·W_o
 */
import { causalConv, matmul, randMat, zeros, type Mat, type Vec } from '$lib/core/mat';
import type {
	DataflowEdge,
	DataflowNode,
	DataflowSpec,
	LayerCtx,
	SemanticsSpec,
	Step
} from '$lib/core/types';
import { REAL_GLM } from '$lib/model/config';

/** 每 token 的 σ（数据依赖门控）：β ∈ (0,1) */
const sig = (x: number) => 1 / (1 + Math.exp(-x));
/** softplus：数值稳定的 log(1+e^x)（大 x 时直接返回 x，避免 exp 溢出） */
function softplus(x: number): number {
	return x > 20 ? x : Math.log1p(Math.exp(x));
}

export interface KdaWeights {
	/** [d_model × QK 维]——演示 1 头 × 4 维（真实 64 × 128） */
	W_q: Mat;
	/** [d_model × QK 维] */
	W_k: Mat;
	/** [d_model × V 维]——KDA 的 V 头数 = QK 头数（真实 64 × 128） */
	W_v: Mat;
	/**
	 * 短卷积核 [4]（真实 `short_conv_kernel_size = 4`，每通道一套 in_proj_b / in_proj_c 权重，
	 * 演示所有通道共用同一个 4-tap 核）
	 */
	w_conv: Vec;
	/** [d_model × QK 维]——逐通道衰减的 logits（真实 in_proj_a） */
	W_f: Mat;
	/** 每通道的基础衰减率对数 [QK 维]（真实可学习，per-channel）：exp(A_log) */
	A_log: Vec;
	/** dt_bias：真实初始化为 1 */
	dt_bias: number;
	/** [d_model × 1]——写门 β 的 logits（真实 in_proj_b：每头一个标量，演示每 token 一个） */
	W_b: Mat;
	/** [V 维 × d_model]——读出后的输出投影 */
	W_o: Mat;
}

export interface KdaTrace {
	out: Mat;
	x: Mat;
	/** 短卷积**前**的 Q / K / V [seq × qk 维] / [seq × v 维] */
	qProj: Mat;
	kProj: Mat;
	vProj: Mat;
	/** 短卷积**后**的 Q / K / V（真正进状态的那份） */
	qc: Mat;
	kc: Mat;
	vc: Mat;
	/** 逐通道衰减 logits f_t = x·W_f [seq × qk 维] */
	fLogits: Mat;
	/** 中间量：f + dt_bias（kda-gates 页的 α 链展示用） */
	decayLogits: Mat;
	/** 中间量：softplus(f + dt_bias)（≥ 0）[seq × qk 维] */
	softplusOut: Mat;
	/** 中间量：g = −exp(A_log)⊙softplus（≤ 0），**未加下限**的衰减对数 */
	decayG: Mat;
	/** 加了下限之后的 g：g = max(g, gate_lower_bound) */
	decayGClipped: Mat;
	/** 被下限夹住的格子数（0/1 矩阵，画在 note 里） */
	clamped: Mat;
	/** 逐通道遗忘门 α_t = exp(g_t) ∈ (0,1]，[seq × qk 维]——**每行是一个通道的系数** */
	alpha: Mat;
	/** 写门 β_t = σ(b_t) ∈ (0,1)，每 token 标量 */
	beta: Vec;
	/**
	 * 逐 token 的状态快照：`states[0] = 0`，`states[t+1]` = 处理完第 t 个 token 后的 S_t。
	 * 长度 = seq_len + 1，每个 [qk 维 × v 维]。
	 */
	states: Mat[];
	/** S̃_t = diag(α_t)·S_{t-1}（逐通道衰减后），每 token 一份 [qk × vd] */
	preScaled: Mat[];
	/** 预测 p_t = k_tᵀ·S̃_t，每 token 一行 [1 × vd] */
	preds: Mat[];
	/** 误差 e_t = v_t − p_t，每 token 一行 [1 × vd] */
	errs: Mat[];
	/** delta 外积 Δ_t = k_t ⊗ e_t [qk × vd] */
	deltas: Mat[];
	/** β_t·Δ_t（写回前的中间结果） */
	scaledDeltas: Mat[];
	/** 读出 y_t = q_tᵀ·S_t，每 token 一行 [1 × vd] */
	reads: Mat[];
	/** 全部读出行摞成的 [seq × vd]（输出投影的左操作数） */
	yRows: Mat;
	/** 因果短卷积（kernel 4）在每行上实际用到的历史长度（0..3），note 里解释"第 t 行只看前 3 个 token" */
	convTaps: number[];
}

/** 因果短卷积：y_t = Σ_{j=0}^{k−1} w_j · x_{t−j}（x_{<0} = 0） */

/** 取这张数据流图、把本步正在算的节点标出来（各步共用同一张图，只换高亮） */
function flow(active: string[], hint?: string): DataflowSpec {
	return { nodes: KDA_DIAGRAM_NODES, edges: KDA_DIAGRAM_EDGES, active, hint: hint ?? KDA_HINT };
}

const KDA_HINT =
	'x 在左边；q̂ / k̂ / v̂ 从三路投影来（k̂ 先过 kernel=4 因果短卷积），α（逐通道）与 β 从右边喂进状态 S；S 每 token 就地更新（逐通道衰减 + delta rule），读出 y 再投影成 O。';

export const kda: SemanticsSpec<KdaTrace> = {
	id: 'kda',
	slot: 'attention',
	name: 'KDA（Kimi Delta Attention）',
	desc: '线性注意力（GLM-5.3-Flash 的 34 层主力）：短卷积 + 逐通道遗忘门 + delta rule，历史压进固定大小的状态 S，缓存不随序列涨；遗忘门有 −5 下限，旧信息不会被彻底清零。',
	formula:
		'\\tilde S_{t-1}=\\mathrm{diag}(\\alpha_t)S_{t-1},\\quad e_t=v_t-\\tilde S_{t-1}^{\\top}k_t,\\quad S_t=\\tilde S_{t-1}+\\beta_t k_t e_t^{\\top},\\quad y_t=S_t^{\\top}q_t',
	defaultDepth: 'L2',
	maxDepth: 'L2',

	makeWeights(rnd, cfg) {
		const dk = cfg.kda_heads! * cfg.kda_head_dim!;
		const dv = cfg.kda_heads! * cfg.kda_v_head_dim!;
		return {
			W_q: randMat(cfg.d_model, dk, rnd),
			W_k: randMat(cfg.d_model, dk, rnd),
			W_v: randMat(cfg.d_model, dv, rnd),
			// 短卷积核：4 个 tap 都有值，但让远端 tap 更弱（真实是学出来的，形如局部平滑）
			w_conv: [0.9, 0.45, 0.25, 0.12],
			W_f: randMat(cfg.d_model, dk, rnd),
			// A_log 逐通道随机（exp(A_log) ∈ (0.37, 1)，基础衰减率 < 1）；dt_bias = 1（真实 torch.ones）
			A_log: Array.from({ length: dk }, () => rnd() * 2 - 2),
			dt_bias: 1,
			W_b: randMat(cfg.d_model, 1, rnd),
			W_o: randMat(dv, cfg.d_model, rnd)
		};
	},

	compute(x, ctx) {
		const { seq_len: S } = ctx.cfg;
		const dk = ctx.cfg.kda_heads! * ctx.cfg.kda_head_dim!;
		const dv = ctx.cfg.kda_heads! * ctx.cfg.kda_v_head_dim!;
		const bound = ctx.cfg.kda_gate_lower_bound ?? -5;
		const { W_q, W_k, W_v, w_conv, W_f, A_log, dt_bias, W_b, W_o } = ctx.w as KdaWeights;

		// ── 投影 + 短卷积（KDA 的位置信息来源）──────────────
		const qProj = matmul(x, W_q);
		const kProj = matmul(x, W_k);
		const vProj = matmul(x, W_v);
		const qc = causalConv(qProj, w_conv);
		const kc = causalConv(kProj, w_conv);
		const vc = causalConv(vProj, w_conv);

		// ── 逐通道门控（GLM 真实公式）────────────────────────
		//   g = -exp(A_log) * softplus(f + dt_bias);  g = max(g, gate_lower_bound);  α = exp(g)
		const fLogits = matmul(x, W_f);
		const decayLogits = fLogits.map((r) => r.map((v) => v + dt_bias));
		const softplusOut = decayLogits.map((r) => r.map(softplus));
		const decayG = softplusOut.map((r, t) => r.map((v, c) => -Math.exp(A_log[c]) * v));
		const clamped = decayG.map((r) => r.map((v) => (v < bound ? 1 : 0)));
		const decayGClipped = decayG.map((r) => r.map((v) => Math.max(v, bound)));
		const alpha = decayGClipped.map((r) => r.map((g) => Math.exp(g)));
		const beta = matmul(x, W_b).map((r) => sig(r[0]));

		// ── 逐 token 递推（delta rule，衰减是逐通道的 diag）──
		const states: Mat[] = [zeros(dk, dv)];
		const preScaled: Mat[] = [];
		const preds: Mat[] = [];
		const errs: Mat[] = [];
		const deltas: Mat[] = [];
		const scaledDeltas: Mat[] = [];
		const reads: Mat[] = [];
		for (let t = 0; t < S; t++) {
			const prev = states[t];
			const a = alpha[t];
			const b = beta[t];
			// S̃[p][j] = α_t[p] · S_{t−1}[p][j]（**衰减按行**，这就是逐通道门控）
			const st = prev.map((row, p) => row.map((v) => v * a[p]));
			preScaled.push(st);
			// p_t = k_tᵀ·S̃ → [j] = Σ_p k_t[p]·S̃[p][j]
			const kt = kc[t];
			const pred = Array.from({ length: dv }, (_, j) =>
				kt.reduce((s, kv, p) => s + kv * st[p][j], 0)
			);
			preds.push([pred]);
			// e_t = v_t − p_t
			const err = Array.from({ length: dv }, (_, j) => vc[t][j] - pred[j]);
			errs.push([err]);
			// Δ_t = k_t ⊗ e_t
			const delta = Array.from({ length: dk }, (_, p) => err.map((ej) => kt[p] * ej));
			deltas.push(delta);
			const scaled = delta.map((row) => row.map((v) => b * v));
			scaledDeltas.push(scaled);
			// S_t = S̃ + β·Δ
			states.push(st.map((row, p) => row.map((v, j) => v + scaled[p][j])));
			// y_t = q_tᵀ·S_t
			const qt = qc[t];
			const y = Array.from({ length: dv }, (_, j) =>
				qt.reduce((s, qv, p) => s + qv * states[t + 1][p][j], 0)
			);
			reads.push([y]);
		}

		const yRows = reads.map((r) => r[0]);
		const out = matmul(yRows, W_o);
		const convTaps = Array.from({ length: S }, (_, t) => Math.min(t, w_conv.length - 1));

		return {
			out,
			x,
			qProj,
			kProj,
			vProj,
			qc,
			kc,
			vc,
			fLogits,
			decayLogits,
			softplusOut,
			decayG,
			decayGClipped,
			clamped,
			alpha,
			beta,
			states,
			preScaled,
			preds,
			errs,
			deltas,
			scaledDeltas,
			reads,
			yRows,
			convTaps
		};
	},

	steps(trace, ctx) {
		const { seq_len: S, d_model: D } = ctx.cfg;
		const dk = ctx.cfg.kda_heads! * ctx.cfg.kda_head_dim!;
		const dv = ctx.cfg.kda_heads! * ctx.cfg.kda_v_head_dim!;
		const bound = ctx.cfg.kda_gate_lower_bound ?? -5;
		const { W_q, W_k, W_v, w_conv, W_f, A_log, dt_bias, W_o } = ctx.w as KdaWeights;
		const R = REAL_GLM;
		/** 用第 3 个 token（中间）演示机制：它的短卷积已经吃满 4 个 tap */
		const t = 3;

		const realQk: [number, number] = [R.kda_heads * R.kda_head_dim, R.d_model];
		const realV: [number, number] = [R.kda_heads * R.kda_v_head_dim, R.d_model];
		const realState: [number, number] = [R.kda_heads * R.kda_head_dim, R.kda_heads * R.kda_v_head_dim];
		const stateReal = `真实 ${R.kda_heads} 头 × [${R.kda_head_dim} × ${R.kda_v_head_dim}]（每头一个状态矩阵）· 此处演示单头 [${dk} × ${dv}]`;
		const xRef = {
			name: 'x',
			shape: [S, D],
			data: trace.x,
			realShape: [S, R.d_model] as [number, number]
		};
		const sRef = (name: string, data: Mat, label?: string, handoff?: string) => ({
			name,
			shape: [dk, dv] as [number, number],
			data,
			realShape: realState,
			label,
			handoffId: handoff
		});
		const alphaRow = (i: number) => ({ name: `α_${i}`, data: trace.alpha[i], tone: 'weight' as const });

		/*
		 * 短卷积的两张讲解图：卷积核 + 逐项加权求和（kda-conv 页最上面两行）。
		 *
		 * 只看第 0 个通道：k 的第 c 列与 q / v 的第 c 列互不相干，逐通道是同一套动作，
		 * 画一个通道就够。求和拆成 4 个**独立项**而不是一张乘积矩阵，是为了回答
		 * "到底乘了哪个数"：第 j 项 = k 的第 0 列整体下移 j 行（即 k_{t−j}，越界补 0），
		 * 系数 w_j 印在那一项的表头上（`× 0.90`）——读者一眼能看到
		 * 「k_t × w₀ + k_{t−1} × w₁ + k_{t−2} × w₂ + k_{t−3} × w₃」。
		 */
		const taps = w_conv.length;
		/**
		 * 一张矩阵讲完整个短卷积（只看第 0 个通道）。
		 *
		 * 第 0 行是**核**（琥珀框出来，行标 `w`）：第 j 格的 w_j 就压在下面第 j 列上。
		 * 第 1~S 行是 k 的第 0 列在时间轴上右移 0/1/2/3 格（列 j = k_{t−j}，t−j<0 补 0），
		 * 最右列 = 4 个 tap 乘各自列头的核、横向相加后的 k̂_t。
		 *
		 * 画成一张（而不是"核 + 矩阵"两块）是因为两块视图在页面网格里各占一格、
		 * 会左右错开——合成一张，核才真的压在它乘的那几列正上方。
		 */
		// 每一格都是**乘积** w_j·k_{t−j}（不是 k 原值）——这样「横向一加 = 最右列」真的成立，
		// 读者不用自己做乘法；k 的原值在下面 k [8 × 4] 矩阵的第 0 列
		const convRows: (number | null)[][] = [
			[...w_conv, null],
			...Array.from({ length: S }, (_, t) =>
				Array.from({ length: taps + 1 }, (_, c) =>
					c < taps
						? t - c >= 0
							? w_conv[c] * trace.kProj[t - c][0]
							: 0
						: trace.kc[t][0]
				)
			)
		];
		const convRowLabels = ['w', ...Array.from({ length: S }, (_, t) => `t${t}`)];
		/** 写示例用的那一行：最后一行吃满 4 个 tap，能看到完整的和 */
		const exRow = S - 1;
		const exProd = Array.from(
			{ length: taps },
			(_, j) => `${w_conv[j].toFixed(2)}×(${trace.kProj[exRow - j][0].toFixed(2)})`
		).join(' + ');
		const exVal = trace.kc[exRow][0].toFixed(2);

		return [
			// ── 1. Q / K / V 投影（三步并一步）──────────────
			{
				id: 'kda-qkv',
				diagram: flow(['x', 'q', 'k', 'v']),
				kind: 'PROJECT',
				label: `Q / K / V 三个**独立**投影放在同一步：三者都是 x·W 的 matmul，**没有 RoPE**（GLM-5.3-Flash 全部 45 层 qk_rope_head_dim = 0），所以三张图只有权重不同、动作完全一样，并排一起看更省事。V 头数与 QK **相同**（各 ${ctx.cfg.kda_heads} 头）——状态是每头一个 [key 维 × 值维] 的方阵，QK / V 同宽才能做"预测误差"这种自洽的更新`,
				formula: 'q_t=x_t W_q,\\quad k_t=x_t W_k,\\quad v_t=x_t W_v\\quad(\\text{NoPE})',
				tensors: [
					{
						name: 'kda-qkv-q',
						kind: 'matmul',
						shape: [S, dk],
						row: 1,
						parallel: true,
						phase: 0,
						chain: 0,
						a: xRef,
						b: {
							name: 'W_q',
							shape: [D, dk],
							data: W_q,
							realShape: [R.d_model, realQk[0]],
							label: '← Q 投影（真实 64 头 × 128 维）'
						},
						out: {
							name: 'q',
							shape: [S, dk],
							data: trace.qProj,
							realShape: [S, realQk[0]],
							label: '← 投影后、短卷积前的 Q'
						}
					},
					{
						name: 'kda-qkv-k',
						kind: 'matmul',
						shape: [S, dk],
						row: 1,
						parallel: true,
						phase: 0,
						chain: 1,
						a: xRef,
						b: {
							name: 'W_k',
							shape: [D, dk],
							data: W_k,
							realShape: [R.d_model, realQk[0]],
							label: '← K 投影（与 Q 各一份权重）'
						},
						out: {
							name: 'k',
							shape: [S, dk],
							data: trace.kProj,
							realShape: [S, realQk[0]],
							label: '← 投影后、短卷积前的 K'
						}
					},
					{
						name: 'kda-qkv-v',
						kind: 'matmul',
						shape: [S, dv],
						row: 1,
						parallel: true,
						phase: 0,
						chain: 2,
						a: xRef,
						b: {
							name: 'W_v',
							shape: [D, dv],
							data: W_v,
							realShape: [R.d_model, realV[0]],
							label: `← V 投影（${ctx.cfg.kda_heads} 头 × ${ctx.cfg.kda_v_head_dim} 维，头数 = QK）`
						},
						out: {
							name: 'v',
							shape: [S, dv],
							data: trace.vProj,
							realShape: [S, realV[0]],
							handoffId: 'v',
							label: '↓ 第 {{step:kda-err}} 步算误差时用到'
						}
					},
					{
						name: 'kda-qkv-note',
						kind: 'shape',
						wide: true,
						shape: [S, dk],
						note: `Q / K / V 各 ${ctx.cfg.kda_heads} 头 × ${ctx.cfg.kda_head_dim} 维（真实 ${R.kda_heads} 头 × ${R.kda_head_dim} 维），三个投影的头数、维度都一样，只是权重各一份。**和 GDN / Qwen3.8 最大的区别之一**：那两类在线性层里还保留 RoPE（或 partial-RoPE），KDA 在 GLM 里完全不用位置编码——递归本身就有先后、短卷积再补一层局部顺序，RoPE 反而会和"状态随 token 递推"重复表达同一件事。所以这里没有「加位置编码」那一步可画，三个投影并成一步正是这个原因。`
					}
				]
			},

			// ── 2. 短卷积（位置信息的来源）──────────────────
			{
				id: 'kda-conv',
				diagram: flow(['q', 'k', 'v', 'w', 'conv']),
				kind: 'PROJECT',
				label: `短卷积：对 Q / K / V **逐通道**做 kernel = ${w_conv.length} 的因果卷积（第 t 行只能看 t、t−1、t−2、t−3）。这是 KDA 里唯一"看局部上下文"的地方——它把相邻几个 token 混进 k，状态写进去的记忆才带顺序；GLM 真实配置 short_conv_kernel_size = 4`,
				formula: '\\hat k_t=\\sum_{j=0}^{3} w_j\\,k_{t-j}\\quad(k_{<0}=0)',
				tensors: [
					{
						name: 'kda-conv-win',
						kind: 'matrix',
						title: '短卷积：核压着 4 列往下滑（k 的第 0 通道）',
						shape: [S + 1, taps + 1],
						row: 0,
						phase: 0,
						// 与下面三个竖式同一动画单元（布局仍在上一行，进度严格共享）
						unit: 'conv',
						sync: true,
						// 和下面 q/k/v 那三张 [8 × 4] 的格子一样大（22px）
						cellSize: 22,
						data: convRows,
						rowLabels: convRowLabels,
						// 列头用下标写法（kₜ / kₜ₋₁ …）——32px 一格放不下 LaTeX 竖排的 k_{t−1}
						colLabels: [
							'kₜ',
							...Array.from({ length: taps - 1 }, (_, j) => `k₋${j + 1}`),
							'k̂ₜ'
						],
						// 动画：数字一开始就全在（都是"已经收进来的历史"），
						// 只有琥珀框跟着播放**一行行往下滑**——滑到哪一行，就是在算哪个 token 的 k̂
						animated: true,
						noReveal: true,
						highlightRowGroups: Array.from({ length: S }, (_, t) => [t + 1]),
						// 与 transform 的 currentRow 同式（round），琥珀框才不会比文字早/晚一行
						rowGroupMode: 'round',
						// 只留核那一行的静态框：结果列不再常驻画框（否则"两个固定框"会盖过滑窗）
						highlightRows: [0, 0],
						label: `← **第 0 行（w，琥珀框）就是卷积核 [${w_conv.map((w) => w.toFixed(2)).join(', ')}]**：第 j 格的 w_j 正压在下面第 j 列上。第 1~${S} 行是 k 的第 0 列右移 0/1/2/3 格（列 j = k_{t−j}，越界补 0）。每一格**已经是乘积** w_j·k_{t−j}（w_j = 它正上方那个数），所以**同一行横向相加 = 最右列的 k̂_t**——这就是「4 个权重压在 4 个相邻位置上」的全部含义`
					},
					{
						name: 'kda-conv-q',
						kind: 'transform',
						shape: [S, dk],
						row: 2,
						parallel: true,
						phase: 0,
						chain: 0,
						unit: 'conv',
						op: '短卷积 (4)',
						detailNote: `每一项只看**同一列**的 4 个位置（下面逐项列出乘出来的数）：第 t 行第 c 个数 = 这 4 个乘积相加；t−j < 0 的行不存在，按 0 补（所以最上面几行只有 1~3 个非零项）。q 的每个通道各算一次，上面那张矩阵演示的就是 c = 0。`,
						detailTerms: w_conv.map((coeff, j) => ({ coeff, rowDelta: -j })),
						input: {
							name: 'q',
							shape: [S, dk],
							data: trace.qProj,
							realShape: [S, realQk[0]]
						},
						output: {
							name: 'q̂',
							shape: [S, dk],
							data: trace.qc,
							realShape: [S, realQk[0]],
							handoffId: 'q',
							label: '↓ 第 {{step:kda-read}} 步读出时用到'
						}
					},
					{
						name: 'kda-conv-k',
						kind: 'transform',
						shape: [S, dk],
						row: 2,
						parallel: true,
						phase: 0,
						chain: 1,
						unit: 'conv',
						op: '短卷积 (4)',
						detailNote: `每一项只看**同一列**的 4 个位置（下面逐项列出乘出来的数）：第 t 行第 c 个数 = 这 4 个乘积相加；t−j < 0 的行不存在，按 0 补（所以最上面几行只有 1~3 个非零项）。k 的每个通道各算一次，上面那张矩阵演示的就是 c = 0。`,
						detailTerms: w_conv.map((coeff, j) => ({ coeff, rowDelta: -j })),
						input: {
							name: 'k',
							shape: [S, dk],
							data: trace.kProj,
							realShape: [S, realQk[0]],
							label: '↑ 上面 4 项演示的就是它的**第 0 列**'
						},
						output: {
							name: 'k̂',
							shape: [S, dk],
							data: trace.kc,
							realShape: [S, realQk[0]],
							handoffId: 'k',
							label: '↓ 第 {{step:kda-pred}} 步预测时用到'
						}
					},
					{
						name: 'kda-conv-v',
						kind: 'transform',
						shape: [S, dv],
						row: 2,
						parallel: true,
						phase: 0,
						chain: 2,
						unit: 'conv',
						op: '短卷积 (4)',
						detailNote: `每一项只看**同一列**的 4 个位置（下面逐项列出乘出来的数）：第 t 行第 c 个数 = 这 4 个乘积相加；t−j < 0 的行不存在，按 0 补（所以最上面几行只有 1~3 个非零项）。v 的每个通道各算一次，上面那张矩阵演示的就是 c = 0。`,
						detailTerms: w_conv.map((coeff, j) => ({ coeff, rowDelta: -j })),
						input: {
							name: 'v',
							shape: [S, dv],
							data: trace.vProj,
							realShape: [S, realV[0]]
						},
						output: {
							name: 'v̂',
							shape: [S, dv],
							data: trace.vc,
							realShape: [S, realV[0]],
							label: '↓ 第 {{step:kda-err}} 步算误差时用到'
						}
					},
					{
						name: 'kda-conv-note',
						kind: 'shape',
						wide: true,
						shape: [S, dk],
						note: `**怎么读上面那张矩阵**：第 0 行的 4 个格子是核；往下每一行是一个 token（行标 t0…t7），它这一行的 4 格**已经是乘积** w_j·k_{t−j}——w_j 就是正上方那格的数；4 格横向相加 = 这一行最右格的 k̂_t。点 ▶ 播一下：琥珀框会从 t0 一行行滑到 t7，滑到哪一行就是在算哪个 token 的 k̂。` +
							`以第 ${exRow} 行为例：${exProd} = **${exVal}**。` +
							`**为什么每列要往下挪**：第 t 个 token 只能看它自己和之前 3 个 token，所以第 j 列取的是 t−j 那一行的 k；t−j < 0 的行不存在，按 0 补（每列最上面那串 0 就是补的，不影响求和）。` +
							`**"滑窗"就是同一件事**：同一组 ${taps} 个权重沿 token 顺序往下滑，每滑一行就在新的 4 个位置上各乘一次、加出下一个 k̂。` +
							`下面三块 q̂ / k̂ / v̂ 只是把这套动作在全部 ${dk} 个通道上各做一遍（每个通道一套自己的 ${taps} 个权重，演示里 ${dk} 个通道共用同一套）。` +
							`**为什么要卷积**：线性层的状态是"按写入顺序"累积的，但每一步只看当前 token，token 之间没有"谁在谁后面"的显式信号。短卷积把最近的 ${taps} 个 token 叠进 k / q / v，**k 里带上 t−1、t−2、t−3 的痕迹**，写进状态的每个 key 就自带局部顺序，等效于一个极短程的位置编码。`
					}
				]
			},

			// ── 3. 逐通道遗忘门 + 写门 ──────────────────────
			{
				id: 'kda-gates',
				diagram: flow(['x', 'g']),
				kind: 'PROJECT',
				label: `门控：**α 是逐通道的**（每个 key 通道一个衰减系数，${dk} 个值），不是 GDN 那种每头一个标量——所以旧状态是"按行各自衰减"。而且 α **有下限**：g 被夹在 ${bound}，每步至少保留 e^${bound} ≈ ${(Math.exp(bound) * 100).toFixed(2)}% 的旧信息`,
				formula:
					'g_t=\\max\\!\\left(-e^{A_{\\log}}\\odot\\mathrm{softplus}(f_t+b_{\\mathrm{dt}}),\\;-5\\right),\\quad \\alpha_t=e^{g_t},\\quad \\beta_t=\\sigma(b_t)',
				tensors: [
					{
						name: 'kda-gates-mm',
						kind: 'matmul',
						shape: [S, dk],
						row: 1,
						phase: 0,
						a: xRef,
						b: {
							name: 'W_f',
							shape: [D, dk],
							data: W_f,
							realShape: [R.d_model, realQk[0]],
							label: '← 逐通道衰减 logits 的投影（真实 in_proj_a）'
						},
						out: {
							name: 'f',
							shape: [S, dk],
							data: trace.fLogits,
							realShape: [S, realQk[0]],
							label: '← 每个 token 一行，每一格 = 一个通道的衰减 logit'
						}
					},
					{
						name: 'kda-gates-alpha',
						kind: 'transform',
						shape: [S, dk],
						row: 1,
						phase: 1,
						hideInput: true,
						op: 'α（逐通道遗忘门）',
						opFormula:
							'\\alpha_t=\\exp\\!\\left(\\max\\left(-e^{A_{\\log}}\\odot\\mathrm{softplus}(f_t+b_{\\mathrm{dt}}),-5\\right)\\right)',
						input: {
							name: 'f',
							shape: [S, dk],
							data: trace.fLogits,
							realShape: [S, realQk[0]]
						},
						output: {
							name: 'α',
							shape: [S, dk],
							data: trace.alpha,
							realShape: [S, realQk[0]],
							handoffId: 'alpha',
							label: `← ∈ (0,1] 逐通道遗忘门；dt_bias = ${dt_bias}，下限 ${bound}`
						}
					},
					{
						name: 'kda-gates-note',
						kind: 'shape',
						wide: true,
						shape: [S, dk],
						note: `第 ${t + 1} 个 token 的中间量：f + dt_bias = [${trace.decayLogits[t].map((v) => v.toFixed(2)).join(', ')}] → softplus = [${trace.softplusOut[t].map((v) => v.toFixed(2)).join(', ')}] → g（未加下限）= [${trace.decayG[t].map((v) => v.toFixed(2)).join(', ')}]` +
							` → 其中 ${trace.clamped[t].reduce((s, v) => s + v, 0)} 个通道被 ${bound} 夹住 → α = [${trace.alpha[t].map((v) => v.toFixed(2)).join(', ')}]。` +
							`**下限为什么重要**：α 没有下限时，某个通道的衰减可以一路乘到 0，状态被"焊死"（梯度也断了）；夹在 e^{${bound}} ≈ ${(Math.exp(bound) * 100).toFixed(1)}% 保证任何旧信息最多衰到这一步、永远不会彻底消失。` +
							`β_t = σ(b_t) 仍是每 token 一个标量（写多重），逐通道的只有 α。`
					}
				]
			},

			// ── 4. 预测循环（8 轮：S̃ → p）─────────────────
			{
				id: 'kda-pred',
				diagram: flow(['g', 'S', 'k']),
				kind: 'MATMUL',
				label: `delta rule 的"预测"**循环**：8 轮顺序播，每轮 = 状态先按**逐通道**门控衰减（S̃ = diag(α)·S_{t−1}，每行乘自己那个系数）→ 用 k_tᵀ 读出 p_t。p_t 是"状态认为这个 key 对应什么值"`,
				formula: '\\tilde S_t=\\mathrm{diag}(\\alpha_t)S_{t-1},\\quad p_t=k_t^{\\top}\\tilde S_t',
				tensors: [
					{
						name: 'kda-pred-loop',
						kind: 'loop',
						mode: 'pred',
						shape: [dk, dv],
						row: 1,
						rounds: Array.from({ length: S }, (_, i) => ({
							inputs: [{ name: `k_${i}`, data: trace.kc[i], tone: 'input' as const }, alphaRow(i)],
							source: { name: 'S_{t−1}', data: trace.states[i] },
							sourceOp: '\\tilde S=\\mathrm{diag}(\\alpha_t)S_{t-1}',
							transient: { name: 'S̃', data: trace.preScaled[i] },
							result: { name: `p_${i}`, data: trace.preds[i][0] }
						}))
					},
					{
						name: 'kda-pred-note',
						kind: 'shape',
						wide: true,
						shape: [dk, dv],
						note: `衰减是**按行**的：S̃ 的第 p 行整行乘 α_t[p]（输入条里的 α 就是这 ${dk} 个系数）。GDN 那种"每头一个标量"只会整块缩，KDA 可以让不同 key 通道以不同速度遗忘——` +
							`这正是它比"整块衰减"表达力更强的地方（也是 GLM 把 34 层都交给它的原因之一）。p_t = k_tᵀ·S̃ 是矩阵-向量乘：一个 token 的 k（[1×${dk}]）左乘 S̃（[${dk}×${dv}]）→ [1×${dv}]，${stateReal}。`
					}
				]
			},

			// ── 5. 误差循环（8 轮：e = v − p）──────────────
			{
				id: 'kda-err',
				diagram: flow(['k', 'v', 'S']),
				kind: 'ADD',
				label: `"校准量"**循环**：每个 token 的误差 e_t = v_t − p_t（**逐元素相减**）——e 就是"状态欠了多少"，下一步按它写回。8 轮顺序播`,
				formula: 'e_t=v_t-p_t',
				tensors: [
					{
						name: 'kda-err-loop',
						kind: 'loop',
						mode: 'err',
						shape: [1, dv],
						row: 1,
						rounds: Array.from({ length: S }, (_, i) => ({
							inputs: [
								{ name: `v_${i}`, data: trace.vc[i], tone: 'input' },
								{ name: `p_${i}`, data: trace.preds[i][0], tone: 'weight' }
							],
							op: '−',
							result: { name: `e_${i}`, data: trace.errs[i][0] }
						}))
					},
					{
						name: 'kda-err-note',
						kind: 'shape',
						wide: true,
						shape: [1, dv],
						note: `e 来自第 {{step:kda-pred}} 步的 p 与真正的 v̂（短卷积后的 v）之差。**delta rule 的核心**：状态不是盲目累加 k⊗v，而是只写"预测错的那部分"——越准写得越少，状态容量就省下来了。8 轮共用同一套公式，逐轮实数见上方。`
					}
				]
			},

			// ── 6. 状态写回循环 + 快照栈 ───────────────────
			{
				id: 'kda-update',
				diagram: flow(['k', 'v', 'g', 'S']),
				kind: 'ADD',
				label: `状态写回**循环**：8 个 token 依次写回——每轮 Δ = k_t⊗e_t 出现 → β·Δ → S 就地更新（S ← diag(α)S + βΔ）。**这一层没有 KV 缓存**：状态尺寸 ${dk}×${dv} 永远不变，这就是 34 层线性层能扛 1M 上下文的原因`,
				formula: 'S_t=\\mathrm{diag}(\\alpha_t)S_{t-1}+\\beta_t\\,(k_t\\otimes e_t)',
				tensors: [
					{
						name: 'kda-update-loop',
						kind: 'loop',
						mode: 'update',
						shape: [dk, dv],
						row: 1,
						state: sRef(
							'S',
							trace.states[0],
							'← 常驻状态：从全 0 起步，随 8 个 token 就地更新（不是 KV 缓存，是"快速权重记忆"）'
						),
						states: trace.states,
						rounds: Array.from({ length: S }, (_, i) => ({
							inputs: [
								{ name: `e_${i}`, data: trace.errs[i][0], tone: 'weight' as const },
								{ name: `k_${i}`, data: trace.kc[i], tone: 'input' as const },
								alphaRow(i)
							],
							source: { name: 'S_{t−1}', data: trace.states[i] },
							sourceOp: '\\tilde S=\\mathrm{diag}(\\alpha_t)S_{t-1}',
							transient: { name: 'S̃', data: trace.preScaled[i] },
							delta: { name: `Δ_${i}`, data: trace.deltas[i] },
							scaled: { name: `β_${i}·Δ_${i}`, data: trace.scaledDeltas[i] },
							gate: { name: 'β', value: trace.beta[i] }
						}))
					},
					{
						name: 'kda-state-stack',
						kind: 'matrix',
						shape: [S * dk, dv],
						row: 2,
						cellSize: 20,
						data: trace.states.slice(1).flat(),
						title: `S_t 逐 token 演化（8 个快照纵向堆叠，每个 ${dk}×${dv}）`,
						animated: true,
						revealOrder: 'row',
						highlightRowGroups: Array.from({ length: S }, (_, g) => [g * dk, g * dk + dk - 1]),
						overview: 'S_t',
						label: `**每一组 ${dk} 行 = 处理完一个 token 后的状态**：第 0 组 = token 0 写入后、最后一组 = 全部写完。这 8 个快照就是 KDA 的"全部缓存"——尺寸与序列长度无关。`
					},
					{
						name: 'kda-update-note',
						kind: 'shape',
						wide: true,
						shape: [dk, dv],
						note: `${stateReal}。Δ = k⊗e 是**外积**：误差 e 整行广播到每一行 key 维；衰减 diag(α) 只作用在旧状态的行上，两项相加才是新状态。**对比叙事**：全局注意力层的 KV 缓存随序列线性涨（1M 上下文时是几十 GB），KDA 永远只占这一小块——官方口径 45 层里 34 层线性、11 层稀疏全局，KV cache 比纯 MLA 版本少 4.44×。`
					}
				]
			},

			// ── 7. 读出循环 + 输出投影 ─────────────────────
			{
				id: 'kda-read',
				diagram: flow(['q', 'S', 'y', 'O']),
				kind: 'MATMUL',
				label: `读出**循环**：每个 token 用**更新后**的状态读出 y_t = q_tᵀ·S_t（刚写进去的记忆马上能读）——8 轮顺序播、每轮 y_t 都画出来。全部读出摞成 Y，再过输出投影回到 d_model`,
				formula: 'y_t=S_t^{\\top}q_t,\\quad O=Y\\,W_o',
				tensors: [
					{
						name: 'kda-read-loop',
						kind: 'loop',
						mode: 'read',
						shape: [dk, dv],
						row: 1,
						noAlign: true,
						rounds: Array.from({ length: S }, (_, i) => ({
							inputs: [{ name: `q_${i}`, data: trace.qc[i], tone: 'input' as const }],
							source: { name: 'S_t', data: trace.states[i + 1] },
							result: { name: `y_${i}`, data: trace.reads[i][0] }
						}))
					},
					{
						name: 'kda-read-out',
						kind: 'matmul',
						shape: [S, D],
						row: 1,
						a: {
							name: 'Y',
							shape: [S, dv],
							data: trace.yRows,
							realShape: [S, realV[0]],
							label: '← 8 个 token 的读出摞成（第 i 行 = y_i = q_iᵀ·S_i）'
						},
						b: {
							name: 'W_o',
							shape: [dv, D],
							data: W_o,
							realShape: [realV[0], R.d_model],
							label: '← 输出投影（真实 8192 → 4096）'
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
		] as Step[];
	}
};

/**
 * KDA 的数据流图。
 *
 * 与 GDN 那张图同构，但多了**短卷积**（conv）与**逐通道的 α**（画成一条独立的入边，
 * 强调它作用在状态的行上）。
 */
export const KDA_DIAGRAM_NODES: DataflowNode[] = [
	{ id: 'x', label: 'x', col: 0, row: 1, tone: 'input' },
	{ id: 'q', label: 'q̂', sub: '[8 × 4]', col: 2, row: 0, tone: 'latent' },
	{ id: 'k', label: 'k̂', sub: '[8 × 4]', col: 2, row: 2, tone: 'latent' },
	{ id: 'v', label: 'v̂', sub: '[8 × 4]', col: 3, row: 0, tone: 'latent' },
	{ id: 'conv', label: 'conv', sub: 'kernel 4', col: 1, row: 3, tone: 'latent' },
	{ id: 'w', label: 'w', sub: '[4] 卷积核', col: 0, row: 3, tone: 'weight' },
	{ id: 'g', label: 'α, β', sub: '[8 × 4] 逐通道 + 标量', col: 4, row: 0, tone: 'latent' },
	{ id: 'S', label: 'S', sub: '[4 × 4] 状态（循环）', col: 4, row: 2, tone: 'cache' },
	{ id: 'y', label: 'y', sub: '[8 × 4] 读出', col: 5, row: 1, tone: 'result' },
	{ id: 'O', label: 'O', sub: '[8 × 8]', col: 7, row: 1, tone: 'result' }
];

export const KDA_DIAGRAM_EDGES: DataflowEdge[] = [
	{ from: 'x', to: 'q', label: 'W_q' },
	{ from: 'x', to: 'k', label: 'W_k' },
	{ from: 'x', to: 'v', label: 'W_v' },
	{ from: 'x', to: 'g', label: 'W_f' },
	{ from: 'x', to: 'conv', label: 'q/k/v', enter: 'bottom' },
	{ from: 'w', to: 'conv', label: 'w [4]', enter: 'bottom' },
	{ from: 'conv', to: 'k', label: '短卷积', enter: 'bottom' },
	{ from: 'k', to: 'S', label: 'k_t', enter: 'bottom' },
	{ from: 'v', to: 'S', label: 'v_t', enter: 'bottom' },
	{ from: 'g', to: 'S', label: 'α, β', enter: 'bottom' },
	{ from: 'q', to: 'y', label: 'q_t', enter: 'bottom' },
	{ from: 'S', to: 'y', label: 'S_t' },
	{ from: 'y', to: 'O', label: 'W_o' }
];
