/**
 * Attention 的 TP 切分（MHA）。
 *
 * 一条完整的切分链（与 sglang 的并行线性层一一对应）：
 *
 *   QKV 投影：列并行（ColumnParallelLinear）——按**头**切输出维，每卡只算自己的头；
 *   本地注意力：每个头独立算 S / softmax / P·V，**不需要通信**；
 *   O 投影：行并行（RowParallelLinear）——按头拼接维切输入，每卡算一个部分和；
 *   all-reduce：把各卡的部分和逐元素相加，得到完整输出。
 *
 * 页面上的所有数字都来自同一份权重：分片是完整权重切片，
 * `Σ partial = out` 是数值恒等式（`reduceErr` 记录误差，verify 会断言）。
 */
import {
	matmul,
	mergeHeads,
	softmaxRow,
	splitHeads,
	transpose,
	zeros,
	type Mat
} from '$lib/core/mat';
import { headsPerRank, type ParallelCfg, type TpSize } from './config';
import { makeAttnWeights, type AttnWeights } from './weights';

export interface LocalHead {
	/** 完整模型里的头号 */
	h: number;
	q: Mat;
	k: Mat;
	v: Mat;
	/** Q·Kᵀ/√dh */
	s: Mat;
	/** 因果掩码后（−∞ 表示屏蔽） */
	masked: Mat;
	/** softmax(S_masked) */
	p: Mat;
	/** P·V，本头输出 [S × dh] */
	o: Mat;
}

export interface AttnRank {
	rank: number;
	/** 本 rank 负责的头号 */
	heads: number[];
	/** 在 W_Q/W_K/W_V 里的列区间 [起, 止) */
	col: [number, number];
	/** 在 W_O 里的行区间 [起, 止) */
	row: [number, number];
	Wq: Mat;
	Wk: Mat;
	Wv: Mat;
	Wo: Mat;
	/** 本 rank 的 Q/K/V 拼接矩阵 [S × 本 rank 头数·dh] */
	q: Mat;
	k: Mat;
	v: Mat;
	local: LocalHead[];
	/** 本 rank 的头输出拼接 [S × 本 rank 头数·dh] */
	concat: Mat;
	/** 行并行 O 投影的部分和 [S × d] */
	partial: Mat;
}

export interface AttnTpTrace {
	cfg: ParallelCfg;
	tp: TpSize;
	weights: AttnWeights;
	x: Mat;
	/** 完整模型（TP=1）的逐头结果 [H][S × dh] */
	q: Mat[];
	k: Mat[];
	v: Mat[];
	scores: Mat[];
	masked: Mat[];
	probs: Mat[];
	headOut: Mat[];
	/** 头拼接 [S × H·dh] 与最终输出 [S × d] */
	concat: Mat;
	out: Mat;
	ranks: AttnRank[];
	/** all-reduce 之后的结果 */
	reduced: Mat;
	/** |Σ partial − out| 的最大绝对值 */
	reduceErr: number;
}

/** 单头注意力：S → mask → softmax → P·V（完整模型与分片共用同一段实现） */
export function attendHead(q: Mat, k: Mat, v: Mat, causal: boolean) {
	const dh = q[0].length;
	const scale = 1 / Math.sqrt(dh);
	const s = matmul(q, transpose(k)).map((row) => row.map((z) => z * scale));
	const masked = causal
		? s.map((row, i) => row.map((val, j) => (j <= i ? val : Number.NEGATIVE_INFINITY)))
		: s;
	const p = masked.map(softmaxRow);
	const o = matmul(p, v);
	return { s, masked, p, o };
}

export function causalMask(rows: number, cols: number): Mat {
	return Array.from({ length: rows }, (_, i) =>
		Array.from({ length: cols }, (_, j) => (j <= i ? 1 : 0))
	);
}

export function buildAttentionTp(cfg: ParallelCfg, tp: TpSize): AttnTpTrace {
	const { seq_len: S, num_heads: H, head_dim: dh, causal, d_model: D } = cfg;
	const w = makeAttnWeights(cfg);

	// ── 完整模型（TP=1）：基准 ───────────────────────────
	const qFlat = matmul(w.x, w.Wq);
	const kFlat = matmul(w.x, w.Wk);
	const vFlat = matmul(w.x, w.Wv);
	const qAll = splitHeads(qFlat, H, dh);
	const kAll = splitHeads(kFlat, H, dh);
	const vAll = splitHeads(vFlat, H, dh);

	const scores: Mat[] = [];
	const masked: Mat[] = [];
	const probs: Mat[] = [];
	const headOut: Mat[] = [];
	for (let h = 0; h < H; h++) {
		const r = attendHead(qAll[h], kAll[h], vAll[h], causal);
		scores.push(r.s);
		masked.push(r.masked);
		probs.push(r.p);
		headOut.push(r.o);
	}

	const concatAll = mergeHeads(headOut, dh);
	const out = matmul(concatAll, w.Wo);

	// ── 每个 rank：列并行 → 本地注意力 → 行并行 ─────────
	const hp = headsPerRank(cfg, tp);
	const ranks: AttnRank[] = [];
	for (let r = 0; r < tp; r++) {
		const heads = Array.from({ length: hp }, (_, i) => r * hp + i);
		const col: [number, number] = [r * hp * dh, (r + 1) * hp * dh];
		const row: [number, number] = [r * hp * dh, (r + 1) * hp * dh];

		const Wq = w.Wq.map((line) => line.slice(col[0], col[1]));
		const Wk = w.Wk.map((line) => line.slice(col[0], col[1]));
		const Wv = w.Wv.map((line) => line.slice(col[0], col[1]));
		const Wo = w.Wo.slice(row[0], row[1]);

		const q = matmul(w.x, Wq);
		const k = matmul(w.x, Wk);
		const v = matmul(w.x, Wv);

		const localQ = splitHeads(q, hp, dh);
		const localK = splitHeads(k, hp, dh);
		const localV = splitHeads(v, hp, dh);

		const local: LocalHead[] = heads.map((h, i) => {
			const a = attendHead(localQ[i], localK[i], localV[i], causal);
			return { h, q: localQ[i], k: localK[i], v: localV[i], ...a };
		});

		const concat = mergeHeads(
			local.map((x) => x.o),
			dh
		);
		// 行并行：只乘 W_O 的对应行块，得到 [S × d] 的部分和
		const partial = matmul(concat, Wo);

		ranks.push({
			rank: r,
			heads,
			col,
			row,
			Wq,
			Wk,
			Wv,
			Wo,
			q,
			k,
			v,
			local,
			concat,
			partial
		});
	}

	// ── all-reduce：逐元素相加 ───────────────────────────
	const reduced = zeros(S, D);
	for (const r of ranks) {
		for (let i = 0; i < S; i++) {
			for (let j = 0; j < D; j++) reduced[i][j] += r.partial[i][j];
		}
	}

	let reduceErr = 0;
	for (let i = 0; i < S; i++) {
		for (let j = 0; j < D; j++) {
			reduceErr = Math.max(reduceErr, Math.abs(reduced[i][j] - out[i][j]));
		}
	}

	return {
		cfg,
		tp,
		weights: w,
		x: w.x,
		q: qAll,
		k: kAll,
		v: vAll,
		scores,
		masked,
		probs,
		headOut,
		concat: concatAll,
		out,
		ranks,
		reduced,
		reduceErr
	};
}

/** 当前 rank 的聚焦头：TP<H 时一个 rank 有多个头，页面只展开第一头，其余在注解里说明 */
export function focusHead(rank: AttnRank): LocalHead {
	return rank.local[0];
}

/** 每个 rank 持有的 KV cache 元素数（K 与 V 各 S×dh×本 rank 头数） */
export function kvElements(trace: AttnTpTrace): number {
	const r = trace.ranks[0];
	return 2 * trace.cfg.seq_len * trace.cfg.head_dim * r.heads.length;
}

/** 不切分时一张卡上的 KV cache 元素数 */
export function kvElementsFull(trace: AttnTpTrace): number {
	return 2 * trace.cfg.seq_len * trace.cfg.head_dim * trace.cfg.num_heads;
}

/** 每卡参数量（Q/K/V/O 四个投影之和） */
export function attnParams(trace: AttnTpTrace): number {
	const r = trace.ranks[0];
	const n = (m: Mat) => m.length * (m[0]?.length ?? 0);
	return n(r.Wq) + n(r.Wk) + n(r.Wv) + n(r.Wo);
}

export function attnParamsFull(trace: AttnTpTrace): number {
	const n = (m: Mat) => m.length * (m[0]?.length ?? 0);
	const w = trace.weights;
	return n(w.Wq) + n(w.Wk) + n(w.Wv) + n(w.Wo);
}
