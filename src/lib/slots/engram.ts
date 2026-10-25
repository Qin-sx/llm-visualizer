/**
 * Engram：门控 n-gram 哈希记忆（DeepSeek V4.1）——查表代替计算。
 *
 * 挂在层输入流（mHC 残差流）上的独立阶段，真实在注意力之前：
 * token 文本先**规范化**（大小写/空白不敏感）成压缩 id，取"自己 + 前 n−1 个前驱"
 * 滚动 XOR + 素数取模得到**行号**，从 fp8 大表**按行号取行（没有任何乘法）**，
 * 经 wkv 投影出每条流一个 key + 一个共享 value，门控 `σ(带符号√|dot|) ∈ (0,1)`
 * 把 value 加回每条残差流。
 *
 * 真实 196B 参数（两张 ~3.84 亿行 × 256 维 fp8 表 ≈ 98 GB/张）几乎零激活；此处演示缩到
 * 7 行 × 4 维，行号也只演示 3-gram / 4-gram 两列（真实 (n−1)·H = 3×8 = 24 列）。
 *
 * 记忆注入的效果（论文出处：《Conditional Memory via Scalable Lookup: A New Axis of
 * Sparsity for Large Language Models》，arXiv:2601.07372）——
 * "For instance, the representations formed at layer 5 of Engram-27B align most closely
 * with those at approximately layer 12 of the MoE baseline."
 * 即查表记忆让表示"提前成熟"：Engram-27B 第 5 层的表示 ≈ MoE 基线第 12 层，
 * 浅层就达到基线更深层才有的表示质量（页面 gate 步有对应的中文标注）。
 */
import { register } from '$lib/core/registry';
import { matmul, randMat, type Mat } from '$lib/core/mat';
import type { LayerCtx, MatRef, MatrixBand, SemanticsSpec, SlotTrace, Step, TensorView } from '$lib/core/types';
import { REAL_V4_1 } from '$lib/model/config';

// ── 演示缩放 ──────────────────────────────────────────────
/**
 * 行号的 6 个素数桶：3 个 n-gram 大小（2g/3g/4g）× 2 头 = 6 列
 * （真实 (n−1)·H = 3×8 = **24 列**，缩一半头数）。
 * 列序：0/1 = 2-gram 头0/头1、2/3 = 3-gram 头0/头1、4/5 = 4-gram 头0/头1。
 */
const PRIMES = [5, 7, 11, 13, 17, 19] as const;
/** 表行数 = 最大素数（行号 0..18）——比最小表大，能看清 key/value 对应 */
const TABLE_ROWS = PRIMES[PRIMES.length - 1];
/** 查表取的 2 列：3-gram 头0（%11）与 4-gram 头0（%17）——演示"真实 24 列全查、取其中 2 列拼接" */
const LOOKUP_COLS = [2, 4] as const;
/** 表行向量宽（真实 engram_head_dim 256） */
const EMB_DIM = 4;
/** 每条流 key 的宽（真实 = d_model 5120；演示缩到 4 维保住 matmul 格子 ≥ 20px） */
const KEY_DIM = 4;
/** 越界 lookback 的 PAD 压缩 id（真实 = `engram_pad_token_id` 的压缩值；演示取 99 不撞 0..18） */
const PAD = 99;

export interface EngramWeights {
	/** token id → 压缩 id（演示：小写化后去重；真实是 HF normalizers 全链） */
	tokenMap: number[];
	/** 每个前驱 shift 一个奇数乘子（真实按 (层, lookback) 的固定 RNG 生成） */
	multipliers: number[];
	/** fp8 大表 `[TABLE_ROWS × EMB_DIM]`（真实 384,006,168 × 256） */
	table: Mat;
	/** `[EMB_DIM, KEY_DIM·2 + VALUE_DIM]`：查出的行向量 → key0 | key1 | 共享 value */
	wkv: Mat;
	/** 门控的可学系数（初始全 1；推理静态），长度 KEY_DIM */
	qWeight: number[];
	kWeight: number[];
}

export interface EngramTrace extends SlotTrace {
	/** 门控加回结果 `[S·hc, D]`（行 = (token, 流) 对，流 0 的 S 行在前） */
	out: Mat;
	/** 演示 token 文本（cfg.engram_tokens，长度 S） */
	tokens: string[];
	/** 规范化后的压缩 id `[S]` */
	compressed: number[];
	/** 前驱窗口 `[S, 4]`：行 i = [自己, 前 1, 前 2, 前 3]（越界 PAD） */
	window: Mat;
	/** 窗口 × 奇数乘子 `[S, 4]`（每 shift 一个乘子，滚动 XOR 的输入） */
	products: Mat;
	/** 滚动 XOR 折叠 `[S, 3]`：列 0/1/2 = 2-gram / 3-gram / 4-gram 各一个滚动 XOR */
	xor: Mat;
	/** 行号 `[S, 6]`：3 个 n-gram 大小 × 2 头 = 6 个素数桶（真实 3×8 = 24 列） */
	hashIds: Mat;
	/** 查 3-gram 头0 桶行号取出的行 `[S, EMB_DIM]` */
	emb3: Mat;
	/** 查 4-gram 头0 桶行号取出的行 `[S, EMB_DIM]` */
	emb4: Mat;
	/** 拼接结果 `[S, EMB_DIM·2]`：每 token 的 3-gram 行 + 4-gram 行**首尾拼接**（不是累加） */
	e: Mat;
	/** wkv 投影 `[S, KEY_DIM·2 + VALUE_DIM]` = [key0 | key1 | value] */
	kv: Mat;
	/** 门控 `[S·hc]`（每 (token, 流) 一个标量） */
	gate: number[];
	/** gate ⊙ value `[S·hc, D]`（value 按 token 广播到两条流） */
	gatedValue: Mat;
	/** 层输入流摊平 `[S·hc, D]`（compute 的输入） */
	x: Mat;
}

const VALUE_DIM = (cfg: { d_model: number }) => cfg.d_model;

function makeEngramWeights(rnd: () => number, cfg: { d_model: number; engram_tokens?: string[] }): EngramWeights {
	const tokens = cfg.engram_tokens!;
	// 规范化：小写后去重（保序）。"The" 与 "the" 落到同一个压缩 id——大小写不敏感
	const keys = [...new Set(tokens.map((t) => t.toLowerCase()))];
	const tokenMap = tokens.map((t) => keys.indexOf(t.toLowerCase()));
	const vd = VALUE_DIM(cfg);
	return {
		tokenMap,
		// 每 shift 一个奇数乘子（真实 `compute_hash_multipliers` 的 RNG 布局：odd、不溢出 int64）
		multipliers: [3, 7, 11, 13],
		table: randMat(TABLE_ROWS, EMB_DIM, rnd),
		// 输入 = 拼接后的 e（2 行 × EMB_DIM）；输出 = key0 | key1 | 共享 value
		wkv: randMat(EMB_DIM * 2, KEY_DIM * 2 + vd, rnd),
		qWeight: Array.from({ length: KEY_DIM }, () => 1),
		kWeight: Array.from({ length: KEY_DIM }, () => 1)
	};
}

/** `σ(copysign(√|dot|, dot))`——带符号平方根，与 sglang 训练 kernel 对齐 */
function signedSqrtGate(dot: number, clamp = 1e-6): number {
	const z = Math.sign(dot) * Math.sqrt(Math.max(Math.abs(dot), clamp));
	return 1 / (1 + Math.exp(-z));
}

function engramCompute(x: Mat, ctx: LayerCtx): EngramTrace {
	const cfg = ctx.cfg;
	const w = ctx.w as EngramWeights;
	const S = cfg.seq_len;
	const hc = cfg.hc_mult ?? 1;
	const D = cfg.d_model;
	const vd = VALUE_DIM(cfg);
	const tokens = cfg.engram_tokens!;
	const eps = cfg.hc_eps ?? 1e-6;

	// 1. 规范化 → 压缩 id
	const compressed = tokens.map((_, i) => w.tokenMap[i]);

	// 2. 前驱窗口（越界 PAD）
	const window: Mat = Array.from({ length: S }, (_, i) =>
		[0, 1, 2, 3].map((s) => (i - s >= 0 ? compressed[i - s] : PAD))
	);

	// 3. 滚动哈希三动作（真实 `compute_engram_hash_ids`：compressed × odd multiplier → XOR 折叠 → % prime）
	//    ① 每个前驱 shift 的压缩 id × 奇数乘子；② 滚动 XOR（第 i 步 = 前 i+1 个 shift 的异或）；
	//    ③ 各 n-gram 大小按各头自己的素数桶取模 → 行号
	const products: Mat = window.map((row) => row.map((c, s) => c * w.multipliers[s]));
	const xor: Mat = products.map((p) => {
		const x2 = p[0] ^ p[1]; // 2-gram（自己 ⊕ 前 1）
		const x3 = x2 ^ p[2]; // 3-gram（再 ⊕ 前 2）
		const x4 = x3 ^ p[3]; // 4-gram（再 ⊕ 前 3）
		return [x2, x3, x4];
	});
	const hashIds: Mat = xor.map((row) =>
		PRIMES.map((p, h) => ((row[Math.floor(h / 2)] % p) + p) % p)
	); // 列 h = 第 floor(h/2) 个 n-gram 的第 h%2 个头

	// 4. 查表：取 3-gram 头0 与 4-gram 头0 两列（真实 24 列全查、24 行拼接），每 token 两行首尾拼接 → e
	const emb3 = hashIds.map((row) => w.table[row[LOOKUP_COLS[0]]].slice());
	const emb4 = hashIds.map((row) => w.table[row[LOOKUP_COLS[1]]].slice());
	const e: Mat = emb3.map((r3, i) => [...r3, ...emb4[i]]); // [S, EMB_DIM·2]

	// 5. wkv 投影：key0 | key1 | 共享 value
	const kv = matmul(e, w.wkv); // [S, KEY_DIM·2 + vd]

	// 6. 门控加回：摊平流（行 = (token, 流)），gate 逐行、value 按 token 广播
	const weight = Array.from({ length: KEY_DIM }, (_, d) => w.qWeight[d] * w.kWeight[d]);
	const rows = S * hc;
	const gate: number[] = [];
	const gatedValue: Mat = [];
	const out: Mat = [];
	for (let i = 0; i < rows; i++) {
		const k = Math.floor(i / S); // 流
		const t = i % S; // token
		const xr = x[i].slice();
		const key = kv[t].slice(k * KEY_DIM, (k + 1) * KEY_DIM);
		const value = kv[t].slice(KEY_DIM * 2); // 共享 value（vd 维）
		const rstdX = 1 / Math.sqrt(xr.reduce((s, v) => s + v * v, 0) / D + eps);
		const rstdK = 1 / Math.sqrt(key.reduce((s, v) => s + v * v, 0) / KEY_DIM + eps);
		let dot = 0;
		for (let d = 0; d < KEY_DIM; d++) dot += xr[d] * weight[d] * key[d];
		dot *= rstdX * rstdK * Math.pow(KEY_DIM, -0.5);
		const g = signedSqrtGate(dot);
		gate.push(g);
		const gv = value.map((v) => g * v);
		gatedValue.push(gv);
		out.push(xr.map((xv, d) => xv + gv[d]));
	}

	return {
		out,
		tokens,
		compressed,
		window,
		products,
		xor,
		hashIds,
		emb3,
		emb4,
		e,
		kv,
		gate,
		gatedValue,
		x
	};
}

function engramSteps(trace: EngramTrace, ctx: LayerCtx): Step[] {
	const cfg = ctx.cfg;
	const w = ctx.w as EngramWeights;
	const S = cfg.seq_len;
	const D = cfg.d_model;
	const hc = cfg.hc_mult ?? 1;
	const vd = VALUE_DIM(cfg);
	const real = REAL_V4_1;
	const rows = S * hc;
	/** 真实表尺寸：第一张表（384,006,168 行 × 256 维） */
	const realTable: [number, number] = [real.engram_num_embeddings[0], real.engram_head_dim];
	/** 真实 wkv：[24·256 输入, 5120·(4+1) 输出] */
	const realWkv: [number, number] = [
		(real.engram_max_ngram_size - 1) * real.engram_n_heads * real.engram_head_dim,
		real.d_model * (real.hc_mult + 1)
	];
	const realX: [number, number] = [S * real.hc_mult, real.d_model];

	// ── 门控链中间量（steps 里从 trace 重建，数值与 compute 的 gate 一致）──
	/** 打分用的 x 前 4 维（dot 只看流的前 KEY_DIM 维；真实再乘 q⊙k 权重——推理固定、初始全 1） */
	const xDot: Mat = trace.x.map((row) => row.slice(0, KEY_DIM));
	/** 每 (token, 流) 行的 key：前 S 行 = key0（流 0）、后 S 行 = key1（流 1），从 kv 按流切 */
	const gateKey: Mat = Array.from({ length: rows }, (_, i) => {
		const k = Math.floor(i / S);
		const t = i % S;
		return trace.kv[t].slice(k * KEY_DIM, (k + 1) * KEY_DIM);
	});
	/** x ⊙ key（逐元素） */
	const xk: Mat = xDot.map((row, i) => row.map((v, d) => v * gateKey[i][d]));
	/** 行求和 → 未归一化的 dot */
	const dotRaw: Mat = xk.map((row) => [row.reduce((a, b) => a + b, 0)]);
	/** ×rsqrt 归一化（逐行：rsqrt(mean(x²)+ε)·rsqrt(mean(key²)+ε)·√(1/KEY_DIM)） */
	const eps = cfg.hc_eps ?? 1e-6;
	const dot: Mat = dotRaw.map((row, i) => {
		const rstdX = 1 / Math.sqrt(trace.x[i].reduce((s, v) => s + v * v, 0) / D + eps);
		const rstdK = 1 / Math.sqrt(gateKey[i].reduce((s, v) => s + v * v, 0) / KEY_DIM + eps);
		return [row[0] * rstdX * rstdK * Math.pow(KEY_DIM, -0.5)];
	});
	/** 共享 value 按 token 广播成 [16×D]（kv 后 vd 列，两流共用同一份） */
	const valueFull: Mat = Array.from({ length: rows }, (_, i) => trace.kv[i % S].slice(KEY_DIM * 2));

	const ref = (name: string, shape: number[], data: Mat | undefined, realShape: number[], label: string, tone: MatRef['tone'], handoffId?: string, rowLabels?: string[], bands?: MatrixBand[]): MatRef => ({
		name,
		shape,
		data,
		realShape,
		label,
		tone,
		handoffId,
		rowLabels,
		bands
	});

	return [
		// ── 第 1 步：规范化 ─────────────────────────────
		{
			id: 'engram-normalize',
			kind: 'ACT',
			label:
				`先规范化再当 key：每个 token 的文本压掉大小写 / 空白 / 重音才变成压缩 id（真实词表 129280 → 压缩 ${real.engram_compressed_vocab_size}）。` +
				`矩阵左边是原始单词、右边（压缩后）是小写形式——**"The" 与 "the" 是同一个压缩 id**，所以同一个词永远查同一行。`,
			formula: 'c_i = \\mathrm{norm}(\\mathrm{tok}_i)',
			tensors: [
				{
					name: 'engram-normalize',
					kind: 'transform',
					shape: [S, 1],
					op: '规范化',
					input: ref(
						'token id',
						[S, 1],
						trace.tokens.map((_, i) => [i]),
						[S, 1],
						'原始 token',
						'input',
						undefined,
						trace.tokens
					),
					output: ref(
						'压缩 id',
						[S, 1],
						trace.compressed.map((c) => [c]),
						[S, 1],
						'压缩 id',
						'result',
						undefined,
						trace.tokens.map((t) => t.toLowerCase())
					)
				}
			]
		},

		// ── 第 2 步：滚动哈希（同一页三个先后动画：×乘子 → 滚动 XOR → %素数）──
		{
			id: 'engram-hash',
			kind: 'ACT',
			label:
				`滚动哈希在同一页分三个动画、**先后播放**：` +
				`① **× 奇数乘子**——窗口里的每个前驱 shift 乘一个奇数乘子（真实按 (层, lookback) 的固定 RNG 生成，这里 ${trace.products[0]?.map((_, s) => w.multipliers[s]).join(' / ')}）；` +
				`② **滚动 XOR** 折叠——第 i 步的异或 = 前 i+1 个 shift 的乘积（2-gram = p₀⊕p₁、3-gram = 再⊕p₂、4-gram = 再⊕p₃），**逐列揭示**（2-gram 列 → 3-gram 列 → 4-gram 列），products 上的琥珀框跟随当前列（前 2 格 → 前 3 格 → 前 4 格）；` +
				`③ **% 素数**——每个 n-gram 大小按各头自己的**素数桶**取模 → 行号（同一串 token（含大小写 / 空白差异）永远落到同一行号；真实每层 (n−1)·H = 3×8 = **24 列**，演示缩到 3×2 = 6 列）。`,
			formula: 'p_s = m_s\\,c_{i-s},\\quad x_k = x_{k-1}\\oplus p_{k-1},\\quad h = x\\bmod p',
			tensors: [
				{
					name: 'engram-hash',
					kind: 'transform',
					shape: [S, 4],
					op: '× 乘子',
					// 滚动 XOR（then 段）逐列揭示时，products 的琥珀框跟随当前列组
					highlightColGroups: [
						[0, 1],
						[0, 1, 2],
						[0, 1, 2, 3]
					],
					highlightColGroupsSolo: true,
					revealOrder: 'col',
					input: ref(
						'窗口',
						[S, 4],
						trace.window,
						[S, 4],
						'第 i 行 = [自己, 前 1, 前 2, 前 3]（压缩 id，越界 PAD）',
						'input'
					),
					output: ref(
						'products',
						[S, 4],
						trace.products,
						[S, 4],
						'压缩 id × m_s（琥珀框 = 当前这列滚动 XOR 用到的格子）',
						'result',
						'engram-products'
					),
					then: {
						op: '滚动 XOR',
						result: ref(
							'xor',
							[S, 3],
							trace.xor,
							[S, real.engram_max_ngram_size - 1],
							`2-gram = p₀⊕p₁、3-gram = 再⊕p₂、4-gram = 再⊕p₃（滚动累积）；真实 3 个 n-gram 大小各一个滚动值，取模后 ×8 头才变 24 列`,
							'result',
							'engram-xor'
						)
					},
					tail: {
						op: '% 素数',
						result: ref(
							'行号',
							[S, 6],
							trace.hashIds,
							[S, (real.engram_max_ngram_size - 1) * real.engram_n_heads],
							`2-gram %${PRIMES[0]}/%${PRIMES[1]}、3-gram %${PRIMES[2]}/%${PRIMES[3]}、4-gram %${PRIMES[4]}/%${PRIMES[5]}（每 n-gram 2 头）——真实 3×8 = 24 列`,
							'result'
						)
					}
				}
			]
		},

		// ── 第 3 步：查表 + 拼接（同一页；e₃|e₄ 一个矩阵按列切分）──
		{
			id: 'engram-lookup',
			kind: 'LOAD',
			label:
				`按行号查表并**同一页并排拼成 e**：每 token 查**两行**（3-gram 头0 与 4-gram 头0），` +
				`并排进 e 的同一行——**左半 = 3-gram 头0、右半 = 4-gram 头0**（列带标出两类来源）。` +
				`e 只有**一个矩阵**，拼接 = "按列并排"，每一行原样排进、**不求和**（拼接不是累加）；` +
				`真实 24 列全查、24 行拼 6144 维。`,
			formula: 'e_i = \\left[\\,E[h_{3\\text{-gram,}0}]_i \\mid E[h_{4\\text{-gram,}0}]_i\\,\\right]',
			tensors: [
				{
					name: 'engram-lookup',
					kind: 'lookup',
					shape: [S, EMB_DIM * 2],
					perRow: 2,
					keyName: '行号（每 token 两个：3-gram 头0 + 4-gram 头0）',
					keyLabels: Array.from({ length: S }, (_, i) => [`t${i}·3g`, `t${i}·4g`]).flat(),
					table: ref(
						'E',
						[TABLE_ROWS, EMB_DIM],
						w.table,
						realTable,
						`fp8 表：真实 ${real.engram_num_embeddings[0].toLocaleString()} 行 × ${real.engram_head_dim} 维 ≈ 98 GB（演示 ${TABLE_ROWS} 行 × ${EMB_DIM} 维）；左侧 = key（行号）`,
						'cache',
						undefined,
						Array.from({ length: TABLE_ROWS }, (_, i) => `#${i}`)
					),
					keys: Array.from({ length: S }, (_, i) => [trace.hashIds[i][LOOKUP_COLS[0]], trace.hashIds[i][LOOKUP_COLS[1]]]).flat(),
					rows: Array.from({ length: S }, (_, i) => [trace.emb3[i], trace.emb4[i]]).flat(),
					result: ref(
						'e₃ | e₄',
						[S, EMB_DIM * 2],
						trace.e,
						[S, (real.engram_max_ngram_size - 1) * real.engram_n_heads * real.engram_head_dim],
						'← 每 token 两次查表并排进同一行：左 4 列 = 3-gram 头0、右 4 列 = 4-gram 头0（真实 24 行 → 6144 维）',
						'result',
						'engram-e',
						undefined,
						[
							{ axis: 'col', from: 0, to: EMB_DIM - 1, tone: '#38bdf8' },
							{ axis: 'col', from: EMB_DIM, to: EMB_DIM * 2 - 1, tone: '#fbbf24' }
						]
					)
				}
			]
		},

		// ── 第 4 步：wkv 投影 ──────────────────────────
		{
			id: 'engram-wkv',
			kind: 'PROJECT',
			label:
				`拼接后的 e 过 wkv 投影：**每条流一个 key**（判断"这个记忆和当前输入像不像"）+ **一个共享 value**（记忆的内容）。` +
				`演示缩到 key ${KEY_DIM} 维 × ${hc} 流 + value ${vd} 维；真实 [${realWkv.join(' × ')}]。`,
			formula: 'kv = e\\,W_{\\mathrm{wkv}},\\quad kv=[\\mathrm{key}_0 \\mid \\mathrm{key}_1 \\mid v]',
			tensors: [
				{
					name: 'engram-wkv',
					kind: 'matmul',
					shape: [S, KEY_DIM * 2 + vd],
					a: ref('e', [S, EMB_DIM * 2], trace.e, [S, realWkv[0]], '← 第 {{step:engram-lookup}} 步查表并排拼出的 e（左 3-gram 右 4-gram，8 维）', 'latent', 'engram-e'),
					b: ref('W_wkv', [EMB_DIM * 2, KEY_DIM * 2 + vd], w.wkv, realWkv, `投影权重（真实 [${realWkv.join(' × ')}]）`, 'weight'),
					out: ref('kv', [S, KEY_DIM * 2 + vd], trace.kv, [S, realWkv[1]], `key0（${KEY_DIM} 列）| key1（${KEY_DIM} 列）| 共享 value（${vd} 列；value 两流共用同一份）`, 'result', 'engram-kv'),
					highlightCols: [KEY_DIM * 2, KEY_DIM * 2 + 1, KEY_DIM * 2 + 2, KEY_DIM * 2 + 3, KEY_DIM * 2 + 4, KEY_DIM * 2 + 5, KEY_DIM * 2 + 6, KEY_DIM * 2 + 7]
				}
			]
		},

		// ── 第 5 步：打分链（x⊙key → Σ → ×rsqrt → σ，产出 gate）──
		{
			id: 'engram-gate',
			kind: 'ACT',
			label:
				`打分链同一页**先后播**：` +
				`① **x ⊙ key**——每条流拿自己的 key 逐元素相乘（前 ${S} 行 = key0 配流 0、后 ${S} 行 = key1 配流 1，从 kv 按流切；真实每维再乘 q⊙k 权重，推理固定、初始全 1，此处折叠）；` +
				`② **Σ → ×rsqrt → σ**——行求和得 dot、逐行 RMS 归一化、再 σ(copysign(√|dot|, dot)) ∈ (0,1)：熟词门开大、生词门关死。` +
				`**下一页**用这个 gate 缩放 value（gate ⊙ v → x + gate·v）。`,
			formula:
				'\\mathrm{gate}=\\sigma\\!\\left(\\mathrm{copysign}\\big(\\sqrt{|\\mathrm{dot}|},\\,\\mathrm{dot}\\big)\\right),\\qquad \\mathrm{dot} = \\left(\\sum_d x\\cdot(q\\odot k)\\cdot\\mathrm{key}\\right)\\cdot\\mathrm{rsqrt}',
			tensors: [
				{
					name: 'engram-gate-mul',
					kind: 'ewise',
					shape: [rows, KEY_DIM],
					row: 1,
					cellSize: 24,
					a: ref(
						'x[:4]',
						[rows, KEY_DIM],
						trace.x.map((row) => row.slice(0, KEY_DIM)),
						[rows, real.d_model],
						'流输入的前 4 维（打分只看前 KEY_DIM 维；真实每维再乘 q⊙k 权重——推理固定、初始全 1，此处折叠）',
						'input'
					),
					b: ref(
						'key',
						[rows, KEY_DIM],
						gateKey,
						[rows, real.d_model],
						`← 第 {{step:engram-wkv}} 步 kv 按流切：前 ${S} 行 = key0（配流 0）、后 ${S} 行 = key1（配流 1）`,
						'latent'
					),
					out: ref('xk', [rows, KEY_DIM], xk, [rows, real.d_model], '← 逐元素乘积 x ⊙ key（dot 的被加项）', 'result')
				},
				{
					name: 'engram-gate-sigma',
					kind: 'transform',
					shape: [rows, 1],
					row: 1,
					cellSize: 24,
					hideInput: true,
					op: 'Σ 行求和',
					input: ref('xk', [rows, KEY_DIM], xk, [rows, real.d_model], '← 上一步 x ⊙ key（逐元素乘积）', 'latent'),
					output: ref('dot_raw', [rows, 1], dotRaw, [rows, 1], 'Σ_d x·key——还没归一化', 'latent'),
					then: {
						op: '×rsqrt',
						result: ref(
							'dot',
							[rows, 1],
							dot,
							[rows, 1],
							'·rsqrt(x²)·rsqrt(key²)·√(1/4)（逐行 RMS 归一化，真实 sglang: dot·rstd）',
							'result'
						)
					},
					tail: {
						op: 'σ(带符号√)',
						result: ref(
							'gate',
							[rows, 1],
							trace.gate.map((g) => [g]),
							[rows, 1],
							'σ(copysign(√|dot|, dot)) ∈ (0,1)——软开关：熟词门开大、生词门关死',
							'result'
						)
					}
				}
			]
		},

		// ── 第 6 步：乘积 + 加回（gate ⊙ v → gate·v → x + gate·v，gate·v 只画一次）──
		{
			id: 'engram-gate-mul',
			kind: 'ADD',
			label:
				`乘积 + 加回` +
				`① **gate ⊙ v**——gate [16×1]，乘的时候广播到 ${D} 列）逐元素乘**共享 value**（kv 后 ${vd} 列，按 token 广播到两条流）→ gate·v；` +
				`② **gate·v + x → x'**——gate·v 逐行相加`,
			formula: 'x^\\prime = x + \\mathrm{gate}\\,v',
			tensors: [
				{
					name: 'engram-gate-note',
					kind: 'shape',
					wide: true,
					accent: true,
					shape: [rows, D],
					note:
						`记忆注入让表示"提前成熟"：论文实测 **Engram-27B 在第 5 层形成的表示，与 MoE 基线约在第 12 层的表示最接近**——` +
						`查表记忆让下游层"带着答案跑"，浅层就达到基线更深层才有的表示质量。` +
						`（来源：《Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models》，arXiv:2601.07372）`
				},
				{
					name: 'engram-gate-mul-ewise',
					kind: 'ewise',
					shape: [rows, D],
					row: 1,
					cellSize: 24,
					hideCalc: true,
					// 总览节点：没有具名操作数（default case），靠 overview 声明输入侧
					overview: 'gate ⊙ v → gate·v',
					a: ref(
						'gate',
						[rows, 1],
						trace.gate.map((g) => [g]),
						[rows, 1],
						`← 第 {{step:engram-gate}} 步 σ 链算出的 gate`,
						'result'
					),
					b: ref(
						'v',
						[rows, D],
						valueFull,
						[rows, real.d_model],
						`← 第 {{step:engram-wkv}} 步 kv 的后 ${vd} 列（共享 value，按 token 广播到两条流）`,
						'latent'
					),
					out: ref('gate·v', [rows, D], trace.gatedValue, realX, '← 门控缩放后的记忆内容（乘积）', 'result'),
					// 第二段：gate·v 只画一次，接着 +x → x'（同一个图里先后播）
					then: {
						op: '+',
						term: ref('x', [rows, D], trace.x, realX, `层输入流摊平（前 ${S} 行 = 流 0、后 ${S} 行 = 流 1；真实 ${real.hc_mult} 条流 × ${real.d_model} 维）`, 'input'),
						result: ref("x'", [rows, D], trace.out, realX, '注入记忆后的残差流（接下来注意力 pre-mix 从它混合）', 'result')
					}
				},
				{
					name: 'engram-gate-mul-calc',
					kind: 'shape',
					wide: true,
					accent: true,
					row: 3,
					shape: [rows, D],
					// 总览节点：作为输出侧（x′ = x + gate·v）
					overview: "x′（x + gate·v）",
					note:
						`逐元素相乘的**数值过程**（第 0 行示例，gate 单列广播到 ${D} 列）：` +
						Array.from({ length: 4 }, (_, d) => {
							const g = trace.gate[0];
							const v = valueFull[0][d];
							const p = g * v;
							return `gate[0][0](${g.toFixed(2)}) × v[0][${d}](${v.toFixed(2)}) = ${p.toFixed(2)}`;
						}).join('、') +
						` …（每行 ${D} 列）；v = kv 后 ${vd} 列共享 value，按 token 广播到两条流`
				}
			]
		}
	];
}

export const engram: SemanticsSpec<EngramTrace> = {
	id: 'engram',
	slot: 'engram',
	name: 'Engram（n-gram 哈希记忆）',
	desc: '查表代替计算：token 先规范化成压缩 id、滚动哈希得到行号，从 fp8 大表按行号取行（无乘法），wkv 投影出 key/value 后门控加回残差流。196B 参数几乎零激活——熟悉的词串直接查出来，不认识的交给计算。',
	formula: 'x^\\prime = x + \\sigma\\!\\left(\\mathrm{copysign}\\big(\\sqrt{|\\mathrm{dot}|},\\,\\mathrm{dot}\\big)\\right) v,\\qquad e=E\\big[h(\\mathrm{norm}(t))\\big]',
	defaultDepth: 'L2',
	maxDepth: 'L2',

	makeWeights(rnd, cfg) {
		return makeEngramWeights(rnd, cfg);
	},

	compute(x, ctx) {
		return engramCompute(x, ctx);
	},

	steps(trace, ctx) {
		return engramSteps(trace, ctx);
	}
};

register(engram);
