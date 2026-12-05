/**
 * 上下文并行（Context Parallel）：**预填充 CP（PCP）** 与 **解码 CP（DCP）**。
 *
 * 和 TP 的区别只有一句话：TP 切的是**权重**（每张卡的 token 一样、参数不一样），
 * CP 切的是 **token / KV cache**（每张卡的参数一样、看到的上下文不一样）。
 *
 *   PCP（预填充）：把一个长 prompt 的 token 切成 `2C` 块，rank r 拿第 r 块和第
 *   `2C-1-r` 块（zigzag）。每卡只算自己那几个 token 的 Q/K/V，然后把 K/V
 *   all-gather 成全量，于是每卡只算**自己那几行**的注意力输出。
 *   因为每卡算的是不同的行，结尾**不需要 all-reduce**——这一点和 TP 完全相反。
 *
 *   DCP（解码）：TP 已经把 MLA 的头切完了，可 KV 只有一个头，切不动，
 *   于是每卡都存一份全量 KV。DCP 改成按**位置**分条：`p mod C = r`，
 *   每卡只存 1/C。代价是每卡看到的 key 只是一部分，softmax 不完整，
 *   所以每卡返回 `(partial O_r, LSE_r)`，一次 packed all-to-all 交换后
 *   用 log-sum-exp 精确合并——数学上与全量 attention 逐位相同（差浮点顺序）。
 *
 * verify 会断言「分片合并 == 全量」，所以图上的数字不是示意。
 */
import {
	matmul,
	mulberry32,
	randMat,
	softmaxRow,
	softmaxRows,
	transpose,
	type Mat,
	type Vec
} from '$lib/core/mat';
import { MIN_PHASE_MS, MS_PER_CELL } from '$lib/core/steps';
import { streamSeed } from '$lib/model/init';
import type { ParallelCfg } from './config';
import type { CpPhaseId, ParallelPhase, ParallelProgram } from './program';

export type CpKind = 'pcp' | 'dcp';

/**
 * 预填充 CP 的切分策略（对应 sglang 的 `--cp-strategy`）：
 *
 *   zigzag     把序列切成 2C 个连续块，rank r 拿第 r 块与第 2C−1−r 块。
 *              便宜块（只看得到几个 key）和贵块（看得到全部）配对，各卡工作量几乎相等。
 *   interleave 直接按展平下标分配：rank r 拿第 r, r+C, r+2C… 个 token。
 *              每个 rank 的 token 均匀散布在整条序列上——DSA 这类必须按页对齐的模型
 *              只能用它（zigzag 在 DSA 上不可用）。
 */
export type PcpStrategy = 'zigzag' | 'interleave';

/** CP 度：2 或 4（`seq_len=8` 时分别切成 2 个 token / 1 个 token 的块） */
export type CpSize = 2 | 4;

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** 取某个 head 的输出列 [h·dh, (h+1)·dh) */
function headCols(m: Mat, head: number, dh: number): Mat {
	return m.map((row) => row.slice(head * dh, head * dh + dh));
}

/** 因果掩码：第 i 行只看得到第 0..i 列 */
function causalMask(m: Mat): Mat {
	return m.map((row, i) => row.map((val, j) => (j <= i ? val : -Infinity)));
}

const logsumexp = (xs: Vec) => {
	const m = Math.max(...xs);
	let s = 0;
	for (const x of xs) s += Math.exp(x - m);
	return m + Math.log(s);
};

const maxAbsDiff = (a: Mat | Vec, b: Mat | Vec): number => {
	const flat = (m: Mat | Vec): Vec => (Array.isArray(m[0]) ? (m as Mat).flat() : (m as Vec));
	const fa = flat(a);
	const fb = flat(b);
	let e = 0;
	for (let i = 0; i < fa.length; i++) e = Math.max(e, Math.abs(fa[i] - fb[i]));
	return e;
};

/** 按策略把 S 个 token 切成块，并把块分给 rank */
export function layoutBlocks(S: number, cp: CpSize, strategy: PcpStrategy): CpBlock[] {
	if (strategy === 'interleave') {
		// 展平下标直接对 C 取模：rank r 拿第 r, r+C, r+2C… 个 token（每块只有 1 个）
		return range(S).map((i) => ({ i, pos: [i], rank: i % cp }));
	}
	const nb = 2 * cp;
	const blk = Math.floor(S / nb);
	return range(nb).map((i) => ({
		i,
		pos: range(blk).map((j) => i * blk + j),
		rank: i < cp ? i : nb - 1 - i
	}));
}

// ── 预填充 CP（zigzag / interleave） ──────────────────────
export interface CpBlock {
	/** 块号 */
	i: number;
	/** 这块里的 token 全局位置 */
	pos: number[];
	/** 归哪个 rank */
	rank: number;
}

export interface PrefillRank {
	rank: number;
	blocks: number[];
	/** 本卡负责的 token 全局位置（按 zigzag 顺序：早块在前、晚块在后） */
	pos: number[];
	/** 本地 Q/K/V [n × dh] */
	q: Mat;
	k: Mat;
	v: Mat;
	/** 本地行 × 全部 key 的分数（已按全局位置做因果掩码，−∞ = 不看） */
	scores: Mat;
	/** softmax(S_masked) */
	p: Mat;
	/** 本地输出 [n × dh] */
	o: Mat;
	/** 每行看得到几个 key（第 0 块只有 2 个，最后一块 8 个） */
	visible: number[];
}

export interface PrefillCpTrace {
	cfg: ParallelCfg;
	cp: CpSize;
	strategy: PcpStrategy;
	/** 完整 prompt：S 个 token 的激活 [S × d] */
	x: Mat;
	Wq: Mat;
	Wk: Mat;
	Wv: Mat;
	/** 完整模型（CP=1）的 Q/K/V（head 0）[S × dh] */
	qAll: Mat;
	kAll: Mat;
	vAll: Mat;
	/** 全量 attention 的输出，作为分片结果的参照 */
	oFull: Mat;
	blocks: CpBlock[];
	ranks: PrefillRank[];
	/** 每张卡要看多少个 key（= 因果掩码下本卡的工作量，用来比两种切法的负载平衡） */
	work: number[];
	/** 分片结果写回后与全量的最大误差（应为 0） */
	err: number;
}

export function buildPrefillCp(
	cfg: ParallelCfg,
	cp: CpSize,
	strategy: PcpStrategy = 'zigzag'
): PrefillCpTrace {
	const S = cfg.seq_len;
	const D = cfg.d_model;
	const dh = cfg.head_dim;

	const x = randMat(S, D, mulberry32(streamSeed(cfg.seed, 'parallel-x')));
	const rnd = mulberry32(streamSeed(cfg.seed, 'parallel-attn'));
	const Wq = randMat(D, D, rnd);
	const Wk = randMat(D, D, rnd);
	const Wv = randMat(D, D, rnd);

	const scale = 1 / Math.sqrt(dh);
	const qAll = matmul(x, headCols(Wq, 0, dh));
	const kAll = matmul(x, headCols(Wk, 0, dh));
	const vAll = matmul(x, headCols(Wv, 0, dh));

	const scores = causalMask(matmul(qAll, transpose(kAll)).map((r) => r.map((c) => c * scale)));
	const pAll = softmaxRows(scores);
	const oFull = matmul(pAll, vAll);

	const blocks = layoutBlocks(S, cp, strategy);

	const ranks: PrefillRank[] = range(cp).map((rank) => {
		const mine = blocks.filter((b) => b.rank === rank);
		const pos = mine.flatMap((b) => b.pos);
		return {
			rank,
			blocks: mine.map((b) => b.i),
			pos,
			q: pos.map((i) => qAll[i]),
			k: pos.map((i) => kAll[i]),
			v: pos.map((i) => vAll[i]),
			scores: pos.map((i) => scores[i]),
			p: pos.map((i) => pAll[i]),
			o: pos.map((i) => oFull[i]),
			visible: pos.map((i) => i + 1)
		};
	});

	// 写回：每个位置恰好被一个 rank 算出来，拼接后应与全量逐位相同
	const back: Mat = range(S).map(() => [0, 0]);
	let err = 0;
	for (const r of ranks) {
		r.pos.forEach((pos, k) => {
			back[pos] = r.o[k];
			err = Math.max(err, maxAbsDiff(r.o[k], oFull[pos]));
		});
	}

	const work = ranks.map((r) => r.visible.reduce((s, v) => s + v, 0));

	return { cfg, cp, strategy, x, Wq, Wk, Wv, qAll, kAll, vAll, oFull, blocks, ranks, work, err };
}

// ── 解码 CP（按位置分条 + LSE 合并） ──────────────────────
export interface DecodeRank {
	rank: number;
	/** 本卡拥有的位置（p mod C = r） */
	owned: number[];
	k: Mat;
	v: Mat;
	/** 本地分数（只在 own 的 key 上）*/
	scores: Vec;
	p: Vec;
	/** 局部输出 O_r [dh] */
	o: Vec;
	/** 局部 log-sum-exp */
	lse: number;
	/** 本地已经归一化，所以 O_r = Σ p_i·v_i */
}

export interface DecodeCpTrace {
	cfg: ParallelCfg;
	cp: CpSize;
	/** 新 token 的 query [dh] */
	q: Vec;
	/** 新 token 在序列里的位置（= 已有 KV 长度） */
	pos: number;
	/** 全量 KV（每卡在 TP 下都有一份） */
	kAll: Mat;
	vAll: Mat;
	/** 全量 attention 的参考输出 */
	ref: Vec;
	ranks: DecodeRank[];
	/** 合并后的输出与参考值的最大误差 */
	err: number;
	mergeLse: number;
	merged: Vec;
}

export function buildDecodeCp(cfg: ParallelCfg, cp: CpSize): DecodeCpTrace {
	const S = cfg.seq_len;
	const D = cfg.d_model;
	const dh = cfg.head_dim;

	const x = randMat(S, D, mulberry32(streamSeed(cfg.seed, 'parallel-x')));
	const rnd = mulberry32(streamSeed(cfg.seed, 'parallel-attn'));
	const Wq = randMat(D, D, rnd);
	const Wk = randMat(D, D, rnd);
	const Wv = randMat(D, D, rnd);

	// 已有 KV 是 S 个位置；新 token 借最后一个 token 的向量当 query
	const kAll = matmul(x, headCols(Wk, 0, dh));
	const vAll = matmul(x, headCols(Wv, 0, dh));
	const q = matmul([x[S - 1]], headCols(Wq, 0, dh))[0];

	const scale = 1 / Math.sqrt(dh);
	const scoresAll = kAll.map((row) => row.reduce((s, val, d) => s + val * q[d], 0) * scale);
	const pAll = softmaxRow(scoresAll);
	const ref = range(dh).map((d) => vAll.reduce((s, row, i) => s + row[d] * pAll[i], 0));

	const ranks: DecodeRank[] = range(cp).map((rank) => {
		const owned = range(S).filter((i) => i % cp === rank);
		const scores = owned.map((i) => scoresAll[i]);
		const p = softmaxRow(scores);
		const o = range(dh).map((d) => owned.reduce((s, i, t) => s + vAll[i][d] * p[t], 0));
		return {
			rank,
			owned,
			k: owned.map((i) => kAll[i]),
			v: owned.map((i) => vAll[i]),
			scores,
			p,
			o,
			lse: logsumexp(scores)
		};
	});

	const mergeLse = logsumexp(ranks.map((r) => r.lse));
	const merged = range(dh).map((d) =>
		ranks.reduce((s, r) => s + Math.exp(r.lse - mergeLse) * r.o[d], 0)
	);

	return {
		cfg,
		cp,
		q,
		pos: S,
		kAll,
		vAll,
		ref,
		ranks,
		err: maxAbsDiff(merged, ref),
		mergeLse,
		merged
	};
}

// ── 时间轴 ────────────────────────────────────────────────
function ms(cells: number, perCell = MS_PER_CELL): number {
	return Math.max(MIN_PHASE_MS, Math.round(cells * perCell));
}

function pcpPhases(
	cp: CpSize,
	S: number,
	strategy: PcpStrategy
): Omit<ParallelPhase, 'startMs'>[] {
	const nb = 2 * cp;
	const blk = Math.floor(S / nb);
	const perRank = Math.floor(S / cp);
	const interleave = strategy === 'interleave';
	return [
		{
			id: 'pcp-split',
			title: interleave
				? `切 token：${S} 个 token 按 i mod ${cp} 交错分给各卡`
				: `切 token：${S} 个 token 切成 ${nb} 块，zigzag 配对`,
			hint: interleave
				? `rank r 拿第 r, ${cp}+r, ${2 * cp}+r… 个 token：每卡 ${perRank} 个，均匀散布在整条序列上`
				: `rank r 拿第 r 块和第 ${nb}−1−r 块：早块便宜、晚块贵，配对后每卡工作量接近`,
			durationMs: ms(nb * 2, 460)
		},
		{
			id: 'pcp-qkv',
			title: '本地 Q/K/V：只对自己那几个 token 做投影',
			hint: `每卡 ${perRank} 个 token → Q/K/V 各 ${perRank} 行；权重是完整的，没有被切`,
			durationMs: ms(perRank * 2)
		},
		{
			id: 'pcp-gather',
			title: 'KV all-gather：每卡拿到全部 K/V',
			hint: '因果注意力要看全部历史 key，所以只汇总 K/V；Q 留在本地不动',
			durationMs: ms(cp * S * 2, 420)
		},
		{
			id: 'pcp-attn',
			title: '本地注意力：Q_local × K_all',
			hint: interleave
				? '按全局位置做因果掩码：越靠后的 token 要看的 key 越多，交错切法的工作量因此不完全相等'
				: '按全局位置做因果掩码：第 0 块只看得到自己，最后一块看得到全部',
			durationMs: ms(perRank * S, 55)
		},
		{
			id: 'pcp-out',
			title: '拼回输出：每卡算的是不同的行',
			hint: interleave
				? '每卡把自己那几个 token 的输出写到对应位置，拼起来就是完整 prompt'
				: '第 0 块输出前几个 token、最后一块输出末尾 token，拼起来就是完整 prompt',
			durationMs: ms(perRank * 2)
		},
		{
			id: 'pcp-handoff',
			title: '交给 decode：这段 prompt 的 KV 已经就绪',
			hint: '通信只有两段 all-gather：先把 K 凑齐、再把 V 凑齐；每张卡算的是不同的 token',
			durationMs: ms(cp * 3, 460)
		}
	];
}

function dcpPhases(cp: CpSize, S: number): Omit<ParallelPhase, 'startMs'>[] {
	return [
		{
			id: 'dcp-q',
			title: '先落 Q：只有一个新 token，所以只有一行',
			hint: 'absorbed MLA 只有一个 KV 头，TP 切不动它；于是这条 query 在每张卡上都有一份完整副本',
			durationMs: ms(S * 2)
		},
		{
			id: 'dcp-layout',
			title: `再把 KV 按位置切开：p mod ${cp} = r`,
			hint: `8 个位置依次分给 p mod ${cp} 的那张卡，每张卡的 K/V 矩阵跟着一行行长出来；每卡只存 ${S / cp} 个，逻辑容量 ×${cp}`,
			durationMs: ms(S * cp, 420)
		},
		{
			id: 'dcp-attn',
			title: '本地注意力：只用自己那 1/C 的 KV',
			hint: `每卡只见 ${S / cp} 个 key，softmax 是不完整的 → 同时留下 partial O_r 与 LSE_r`,
			durationMs: ms((S / cp) * 2, 55)
		},
		{
			id: 'dcp-a2a',
			title: 'packed all-to-all：partial O 与 LSE 一次交换',
			hint: '每层只有这一次集合通信；O 和 LSE 打包在同一份 payload 里',
			durationMs: ms(cp * 4, 460)
		},
		{
			id: 'dcp-merge',
			title: 'LSE 精确合并',
			hint: 'lse = logsumexp(lse_r)，o = Σ exp(lse_r − lse)·o_r；除浮点顺序外与全量相同',
			durationMs: ms(cp * 3, 460)
		},
		{
			id: 'dcp-next',
			title: '回到 TP 的头布局，继续下一层',
			hint: 'KV 仍按位置分条存着，下一层直接复用；省下的是显存与读写，不是算力',
			durationMs: ms(cp * 3, 420)
		}
	];
}

export function buildCpProgram(
	kind: CpKind,
	cp: CpSize,
	cfg: ParallelCfg,
	strategy: PcpStrategy = 'zigzag'
): ParallelProgram {
	const raw =
		kind === 'pcp' ? pcpPhases(cp, cfg.seq_len, strategy) : dcpPhases(cp, cfg.seq_len);
	let t = 0;
	const phases: ParallelPhase[] = raw.map((p) => {
		const startMs = t;
		t += p.durationMs;
		return { ...p, startMs };
	});
	return { kind, tp: cp, phases, totalMs: t };
}

export const CP_PHASES: Record<CpKind, CpPhaseId[]> = {
	pcp: ['pcp-split', 'pcp-qkv', 'pcp-gather', 'pcp-attn', 'pcp-out', 'pcp-handoff'],
	dcp: ['dcp-q', 'dcp-layout', 'dcp-attn', 'dcp-a2a', 'dcp-merge', 'dcp-next']
};
