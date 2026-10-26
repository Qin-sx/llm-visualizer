/**
 * MoE 的 TP 切分（专家内 TP，不是 EP）。
 *
 * 与 EP 的区别先用一句话钉住：
 *   - **TP**：每个 rank 都持有**全部专家**，但每个专家只存 `1/tp` 的中间维；
 *   - **EP**：每个 rank 只持有**一部分专家**，专家权重完整。
 *
 * 因此 TP 下路由（W_router）在每个 rank 上复制、token 不分发；
 * 每个专家内部：
 *
 *   W_up   [d × mi]  按列切（中间维）  → 每卡 [d × mi/tp]
 *   W_down [mi × d]  按行切（中间维）  → 每卡 [mi/tp × d]
 *   U_r = X·W_up[r] → SiLU → O_r = H_r·W_down[r]   （部分和，形状已经和最终输出一样）
 *   Σ_r O_r = 该专家的完整输出
 *
 * 所有专家算完后按门控权重加权求和，再加共享专家；因为加法线性，
 * 实现里可以把"各专家、各 rank"的部分和先本地累加，最后只做一次 all-reduce。
 */
import {
	mulberry32,
	matmul,
	randMat,
	silu,
	softmaxRows,
	topK,
	zeros,
	type Mat
} from '$lib/core/mat';
import { streamSeed } from '$lib/model/init';
import { moeInterPerRank, type ParallelCfg, type TpSize } from './config';
import { makeMoeWeights, type FfnPair, type MoeWeights } from './weights';

export interface ExpertFull {
	e: number;
	/** 分给该专家的 token 下标 */
	tokens: number[];
	/** 这批 token 的输入 [t × d] */
	X: Mat;
	/** 升维 + SiLU：U [t × mi]、H [t × mi] */
	U: Mat;
	H: Mat;
	/** 降维输出 [t × d] */
	O: Mat;
}

export interface ExpertShard {
	e: number;
	rank: number;
	Wup: Mat;
	Wdown: Mat;
	U: Mat;
	H: Mat;
	/** 行并行 down 投影的部分和 [t × d] */
	partial: Mat;
}

export interface MoeRank {
	rank: number;
	expertShards: ExpertShard[];
	sharedShard: ExpertShard;
	/** 本 rank 上按门控权重累加后的 routed 部分和 [S × d] */
	routedPartial: Mat;
	/** routedPartial + 共享专家的部分和 */
	outPartial: Mat;
}

export interface MoeTpTrace {
	cfg: ParallelCfg;
	tp: TpSize;
	weights: MoeWeights;
	x: Mat;
	routerLogits: Mat;
	routerProbs: Mat;
	/** [S][E]：每行只保留 top-k 的权重，其余 0 */
	g: Mat;
	topkIdx: number[][];
	topkW: number[][];
	experts: ExpertFull[];
	expertLoad: number[];
	ranks: MoeRank[];
	routed: Mat;
	sharedOut: Mat;
	out: Mat;
	/** |Σ_r routedPartial − routed| 的最大绝对值 */
	routedErr: number;
	/** |Σ_r outPartial − out| 的最大绝对值 */
	outErr: number;
}

function ffnForward(X: Mat, pair: FfnPair): { U: Mat; H: Mat; O: Mat } {
	if (!X.length) return { U: [], H: [], O: [] };
	const U = matmul(X, pair.Wup);
	const H = U.map((row) => row.map(silu));
	const O = matmul(H, pair.Wdown);
	return { U, H, O };
}

function addInto(target: Mat, src: Mat, scale = 1) {
	for (let i = 0; i < target.length; i++) {
		for (let j = 0; j < target[i].length; j++) target[i][j] += scale * src[i][j];
	}
}

function maxDiff(a: Mat, b: Mat): number {
	let m = 0;
	for (let i = 0; i < a.length; i++)
		for (let j = 0; j < a[i].length; j++) m = Math.max(m, Math.abs(a[i][j] - b[i][j]));
	return m;
}

/** 与 attention 共用同一份输入 X（同一个随机流），让两个板块讲的是"同一层" */
function sharedInput(cfg: ParallelCfg): Mat {
	return randMat(
		cfg.seq_len,
		cfg.d_model,
		mulberry32(streamSeed(cfg.seed, 'parallel-x'))
	);
}

export function buildMoeTp(cfg: ParallelCfg, tp: TpSize): MoeTpTrace {
	const { seq_len: S, d_model: D, num_routed_experts: E, top_k: K } = cfg;
	const w = makeMoeWeights(cfg);
	const x = sharedInput(cfg);

	// 路由：每个 rank 复制同一份 W_router，因此 top-k 结果在所有 rank 上一致
	const routerLogits = matmul(x, w.Wrouter);
	const routerProbs = softmaxRows(routerLogits);
	const topkIdx: number[][] = [];
	const topkW: number[][] = [];
	const g = Array.from({ length: S }, () => new Array<number>(E).fill(0));
	for (let t = 0; t < S; t++) {
		const idx = topK(routerProbs[t], K);
		const raw = idx.map((e) => routerProbs[t][e]);
		const sum = raw.reduce((a, b) => a + b, 0) || 1;
		const wts = raw.map((v) => v / sum);
		topkIdx.push(idx);
		topkW.push(wts);
		idx.forEach((e, j) => (g[t][e] = wts[j]));
	}

	// 每个专家分到的 token 批次（完整模型）
	const expertTokens: number[][] = Array.from({ length: E }, () => []);
	for (let t = 0; t < S; t++) for (const e of topkIdx[t]) expertTokens[e].push(t);

	const experts: ExpertFull[] = expertTokens.map((tokens, e) => {
		const X = tokens.map((t) => x[t]);
		const { U, H, O } = ffnForward(X, w.experts[e]);
		return { e, tokens, X, U, H, O };
	});
	const expertLoad = expertTokens.map((t) => t.length);

	// 完整 routed 输出：每个 token 的 top-k 专家输出加权求和
	const routed = zeros(S, D);
	for (let t = 0; t < S; t++) {
		for (let j = 0; j < K; j++) {
			const e = topkIdx[t][j];
			const pos = experts[e].tokens.indexOf(t);
			if (pos < 0) continue;
			const row = experts[e].O[pos];
			for (let d = 0; d < D; d++) routed[t][d] += topkW[t][j] * row[d];
		}
	}
	const shared = ffnForward(x, w.shared);
	const sharedOut = shared.O;
	const out = routed.map((row, i) => row.map((v, j) => v + sharedOut[i][j]));

	// ── 每个 rank：全部专家、各持 1/tp 中间维 ────────────
	const mp = moeInterPerRank(cfg, tp);
	const ranks: MoeRank[] = [];
	for (let r = 0; r < tp; r++) {
		const c0 = r * mp;
		const c1 = (r + 1) * mp;

		const expertShards: ExpertShard[] = w.experts.map((pair, e) => {
			const Wup = pair.Wup.map((row) => row.slice(c0, c1));
			const Wdown = pair.Wdown.slice(c0, c1);
			const { U, H, O } = ffnForward(experts[e].X, { Wup, Wdown });
			return { e, rank: r, Wup, Wdown, U, H, partial: O };
		});

		const sharedWup = w.shared.Wup.map((row) => row.slice(c0, c1));
		const sharedWdown = w.shared.Wdown.slice(c0, c1);
		const sharedPart = ffnForward(x, { Wup: sharedWup, Wdown: sharedWdown });
		const sharedShard: ExpertShard = {
			e: -1,
			rank: r,
			Wup: sharedWup,
			Wdown: sharedWdown,
			U: sharedPart.U,
			H: sharedPart.H,
			partial: sharedPart.O
		};

		const routedPartial = zeros(S, D);
		for (let t = 0; t < S; t++) {
			for (let j = 0; j < K; j++) {
				const e = topkIdx[t][j];
				const pos = experts[e].tokens.indexOf(t);
				if (pos < 0) continue;
				const row = expertShards[e].partial[pos];
				for (let d = 0; d < D; d++) routedPartial[t][d] += topkW[t][j] * row[d];
			}
		}
		const outPartial = routedPartial.map((row, i) =>
			row.map((v, j) => v + sharedShard.partial[i][j])
		);

		ranks.push({ rank: r, expertShards, sharedShard, routedPartial, outPartial });
	}

	// ── 恒等式：各 rank 部分和相加 = 完整结果 ─────────────
	const routedSum = zeros(S, D);
	const outSum = zeros(S, D);
	for (const r of ranks) {
		addInto(routedSum, r.routedPartial);
		addInto(outSum, r.outPartial);
	}

	return {
		cfg,
		tp,
		weights: w,
		x,
		routerLogits,
		routerProbs,
		g,
		topkIdx,
		topkW,
		experts,
		expertLoad,
		ranks,
		routed,
		sharedOut,
		out,
		routedErr: maxDiff(routedSum, routed),
		outErr: maxDiff(outSum, out)
	};
}

/** 页面演示用：token 数最多的专家（避免空批次） */
export function busiestExpert(trace: MoeTpTrace): ExpertFull {
	return [...trace.experts].sort((a, b) => b.tokens.length - a.tokens.length)[0];
}

/** 每卡专家参数量（全部专家的 1/tp） */
export function moeParamsPerRank(trace: MoeTpTrace): number {
	const n = (m: Mat) => m.length * (m[0]?.length ?? 0);
	const shards = trace.ranks[0].expertShards;
	const shared = trace.ranks[0].sharedShard;
	return (
		shards.reduce((s, x) => s + n(x.Wup) + n(x.Wdown), 0) +
		n(shared.Wup) +
		n(shared.Wdown)
	);
}

/** 不切分时每卡专家参数量 */
export function moeParamsFull(trace: MoeTpTrace): number {
	const n = (m: Mat) => m.length * (m[0]?.length ?? 0);
	return (
		trace.weights.experts.reduce((s, p) => s + n(p.Wup) + n(p.Wdown), 0) +
		n(trace.weights.shared.Wup) +
		n(trace.weights.shared.Wdown)
	);
}
