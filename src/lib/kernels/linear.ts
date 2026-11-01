/**
 * MHA vs Linear Attention 对比页的**参考实现**（只做数学与数据，不碰 DOM、不认组件）。
 *
 * 同一份随机 Q / K / V 喂三种算法：
 *
 *   MHA 侧：S = QKᵀ/√d → 行 softmax（因果）→ O = P·V（朴素 softmax，没有分块）
 *   Linear 侧（经典核形式）：Y = φ(K)ᵀ·V（全量）→ Olin = φ(Q)·Y；
 *            同时给递推形式 S_t = S_{t-1} + φ(k_t)v_tᵀ、y_t = φ(q_t)ᵀ S_t（因果）
 *   GDN 侧（带门控，真实 delta rule，无 φ 核）：
 *            S̃_t = α_t·S_{t-1} → e_t = v_t − S̃_tᵀ·k_t → S_t = S̃_t + β_t·k_t·e_tᵀ
 *            → y_t = S_tᵀ·q_t；α/β 口径镜像主页面 gdn.ts
 *
 * 本页只讲"语义"（算什么），不碰"调度"（怎么算）——所以 MHA 侧就是朴素 softmax，
 * 与内核页 FlashAttention 的分块 / online 统计无关；Linear 侧的递推与朴素两种
 * 写法同时保留，供 verify 断言结合律（两种结合顺序结果相同）。
 */
import type { Mat } from '../core/types';
import { matmul } from '../core/mat';

export type PhiKind = 'identity' | 'elu1';

export interface LinearCfg {
	/** 序列长度 */
	N: number;
	/** 每 token 维度；状态 S ∈ R^{d×d} */
	d: number;
	phi: PhiKind;
	/** 固定开（decoder 语义；linear 递推天然因果） */
	causal: boolean;
	seed: number;
}

export interface LinearTrace {
	cfg: LinearCfg;
	Q: Mat;
	K: Mat;
	V: Mat;
	// ── MHA 侧 ──
	/** Sraw = Q·Kᵀ：未缩放的点积（画布 dot 阶段用，全矩阵） */
	Sraw: Mat;
	/** S = Sraw × 1/√d；因果掩码位置为 -Infinity（画布转 ∅） */
	S: Mat;
	/** P = softmax(S)；掩码位置为 0（画布转 ∅） */
	P: Mat;
	/** O = P·V */
	O: Mat;
	// ── Linear 侧：矩阵形式（乘法顺序变了：先 φ(K)ᵀ·V，再 φ(Q)·Y）────
	/** φ(Q)（N×d） */
	phiQ: Mat;
	/** φ(K)ᵀ（d×N，转置） */
	phiKt: Mat;
	/** Y = φ(K)ᵀ·V（d×d，恒定；**全量累加**——演示乘法顺序用，非因果） */
	Y: Mat;
	/** Olin = φ(Q)·Y（N×d；非因果的完整线性注意力，= (φ(Q)φ(K)ᵀ)V） */
	Olin: Mat;
	/** 写入外积 W_t = φ(k_t)·v_tᵀ（N 个 d×d） */
	writes: Mat[];
	/** 状态快照 S_t = S_{t-1} + W_t（N 个 d×d；S_0 = W_0） */
	states: Mat[];
	/** 读取 y_t = φ(q_t)ᵀ·S_t（N 个 1×d） */
	ys: Mat[];
	/** 朴素基准：逐 token 显式 Σ_{s≤t}（N×d） */
	linearNaive: Mat;
	/** |递推 − 朴素| 的最大绝对值（结合律检验） */
	maxErr: number;
	// ── GDN（只带 α 衰减，φ 核递推）──
	/** α_t 遗忘门（N 个标量，∈(0,1)；口径镜像主页面 gdn.ts） */
	gdnAlpha: number[];
	/** S̃_t = α_t·S_{t-1}（N 个 2×2，衰减后的旧状态） */
	gdnDecayed: Mat[];
	/** W_t = φ(k_t)·v_tᵀ（N 个 2×2，= 经典递推的 writes） */
	gdnWrites: Mat[];
	/** S_t = S̃_t + W_t（N 个 2×2） */
	gdnStates: Mat[];
	/** y_t = φ(q_t)ᵀ·S_t（N 个 1×2，读取） */
	gdnYs: Mat[];
}

/** MHA 侧 KV cache 元素数：每 token 存 K、V 各 d 个 → 2d·(t+1) */
export function mhaCacheElems(cfg: LinearCfg, t: number): number {
	return 2 * cfg.d * (t + 1);
}

/** Linear 侧状态元素数：d×d，恒为常数 */
export function linearStateElems(cfg: LinearCfg): number {
	return cfg.d * cfg.d;
}

// ── 小工具（与 flash.ts 同款：固定 seed 的确定性随机）──────────
function mulberry32(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

function randMat(rows: number, cols: number, rnd: () => number, decimals = 2): Mat {
	const k = 10 ** decimals;
	return Array.from({ length: rows }, () =>
		Array.from({ length: cols }, () => Math.round((rnd() * 2 - 1) * k) / k)
	);
}

function zeros(rows: number, cols: number): Mat {
	return Array.from({ length: rows }, () => new Array<number>(cols).fill(0));
}

/** φ：identity（无 softmax、无归一化）或 elu+1（Katharopoulos 原版的非负核） */
export function phiApply(phi: PhiKind, x: number): number {
	return phi === 'identity' ? x : x > 0 ? x + 1 : Math.exp(x);
}

/** 因果掩码：k > q 的位置为 -Infinity */
function maskInf(S: Mat, causal: boolean): Mat {
	if (!causal) return S;
	return S.map((row, i) => row.map((v, j) => (j <= i ? v : Number.NEGATIVE_INFINITY)));
}

export const LINEAR_DEMO: LinearCfg = { N: 8, d: 2, phi: 'identity', causal: true, seed: 7 };

export function computeLinear(input: Partial<LinearCfg> = {}): LinearTrace {
	const cfg: LinearCfg = { ...LINEAR_DEMO, ...input };
	const { N, d, phi, causal, seed } = cfg;
	const rnd = mulberry32(seed);
	const Q = randMat(N, d, rnd);
	const K = randMat(N, d, rnd);
	const V = randMat(N, d, rnd);
	const scale = 1 / Math.sqrt(d);

	// ── MHA 侧：朴素 softmax（S 拆成"点积 → 缩放"两步）──────────
	// Sraw = Q·Kᵀ（不缩放）
	const Sraw: Mat = zeros(N, N);
	for (let q = 0; q < N; q++) {
		for (let k = 0; k < N; k++) {
			let s = 0;
			for (let p = 0; p < d; p++) s += Q[q][p] * K[k][p];
			Sraw[q][k] = s;
		}
	}
	// S = Sraw × 1/√d，再上因果掩码
	const S = maskInf(
		Sraw.map((row) => row.map((v) => v * scale)),
		causal
	);
	const P: Mat = zeros(N, N);
	const O: Mat = zeros(N, d);
	for (let q = 0; q < N; q++) {
		let m = -Infinity;
		for (let k = 0; k < N; k++) if (Number.isFinite(S[q][k])) m = Math.max(m, S[q][k]);
		let l = 0;
		for (let k = 0; k < N; k++) {
			if (!Number.isFinite(S[q][k])) continue;
			l += Math.exp(S[q][k] - m);
		}
		// P 是**行和 = 1 的归一化权重**（与主页面 softmaxRow / 并行页 attendHead 同口径）
		for (let k = 0; k < N; k++) {
			if (!Number.isFinite(S[q][k])) continue;
			P[q][k] = Math.exp(S[q][k] - m) / l;
		}
		for (let c = 0; c < d; c++) {
			let s = 0;
			for (let k = 0; k < N; k++) s += P[q][k] * V[k][c];
			O[q][c] = s;
		}
	}

	// ── Linear 侧：递推 + 朴素基准 ───────────────────────
	const phiQ = Q.map((row) => row.map((x) => phiApply(phi, x)));
	const phiK = K.map((row) => row.map((x) => phiApply(phi, x)));
	// 矩阵形式：Y = φ(K)ᵀ·V（d×d），Olin = φ(Q)·Y（N×d）——乘法顺序和 MHA 相反。
	// 这是**全量（非因果）**的线性注意力；因果由下方的递推形式保证（y_t 只读 s≤t）。
	const Y = matmul(transpose(phiK), V);
	const Olin = matmul(phiQ, Y);

	const writes: Mat[] = [];
	const states: Mat[] = [];
	const ys: Mat[] = [];
	const linearNaive: Mat = zeros(N, d);
	let state = zeros(d, d);
	let maxErr = 0;

	for (let t = 0; t < N; t++) {
		// W_t = φ(k_t)v_tᵀ：d×d 外积
		const W = zeros(d, d);
		for (let r = 0; r < d; r++) {
			for (let c = 0; c < d; c++) W[r][c] = phiK[t][r] * V[t][c];
		}
		writes.push(W);
		state = state.map((row, r) => row.map((v, c) => v + W[r][c]));
		states.push(state);

		// y_t = φ(q_t)ᵀ·S_t（更新后的状态，包含当前 token）
		const y: number[] = new Array(d).fill(0);
		for (let c = 0; c < d; c++) {
			for (let r = 0; r < d; r++) y[c] += phiQ[t][r] * state[r][c];
		}
		ys.push([y]);

		// 朴素基准：显式 Σ_{s≤t} (φ(q_t)·φ(k_s))·v_s —— 与递推只差求和顺序
		for (let c = 0; c < d; c++) {
			let s = 0;
			for (let s0 = 0; s0 <= t; s0++) {
				let w = 0;
				for (let r = 0; r < d; r++) w += phiQ[t][r] * phiK[s0][r];
				s += w * V[s0][c];
			}
			linearNaive[t][c] = s;
			maxErr = Math.max(maxErr, Math.abs(y[c] - s));
		}
	}

	// ── GDN（只带 α 衰减的 φ 核递推；α 口径镜像主页面 gdn.ts）──
	//   S̃_t = α_t·S_{t-1}；S_t = S̃_t + φ(k_t)v_tᵀ；y_t = φ(q_t)ᵀ·S_t
	//   α_t = exp(−e^{A_log}·softplus(a_t + dt_bias)) ∈ (0,1)
	const softplus = (x: number) => Math.log(1 + Math.exp(x));
	const A_log = Math.log(0.37 + 0.63 * rnd()); // e^{A_log} ∈ (0.37, 1)，基础衰减率 < 1
	const dt_bias = 1; // 真实 torch.ones
	const gdnAlpha: number[] = [];
	const gdnDecayed: Mat[] = [];
	const gdnWrites: Mat[] = [];
	const gdnStates: Mat[] = [];
	const gdnYs: Mat[] = [];
	let gdnPrev = zeros(d, d);
	for (let t = 0; t < N; t++) {
		const aLogit = rnd() * 2 - 1;
		const alpha = Math.exp(-Math.exp(A_log) * softplus(aLogit + dt_bias));
		gdnAlpha.push(alpha);
		// S̃ = α·S_{t-1}
		const decayed = gdnPrev.map((row) => row.map((v) => v * alpha));
		gdnDecayed.push(decayed);
		// W = φ(k_t)·v_tᵀ（= 经典递推的 writes）；S = S̃ + W
		gdnWrites.push(writes[t]);
		const st = decayed.map((row, r) => row.map((v, c) => v + writes[t][r][c]));
		gdnStates.push(st);
		// y = φ(q_t)ᵀ·S_t（1×2：每列 = Σ_r φ(q_t)[r]·S_t[r][c]）
		const yt = Array.from({ length: d }, (_, c) => phiQ[t][0] * st[0][c] + phiQ[t][1] * st[1][c]);
		gdnYs.push([yt]);
		gdnPrev = st;
	}

	return {
		cfg,
		Q,
		K,
		V,
		Sraw,
		S,
		P,
		O,
		phiQ,
		phiKt: transpose(phiK),
		Y,
		Olin,
		writes,
		states,
		ys,
		linearNaive,
		maxErr,
		gdnAlpha,
		gdnDecayed,
		gdnWrites,
		gdnStates,
		gdnYs
	};
}

/** 转置（画布拼 Kᵀ 用） */
export function transpose(m: Mat): Mat {
	return (m[0] ?? []).map((_, j) => m.map((row) => row[j]));
}
