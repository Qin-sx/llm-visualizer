/**
 * FlashAttention 的**分块参考实现**（只做数学与数据，不碰 DOM、不认组件）。
 *
 * `computeFlash()` 按嵌套循环逐块算，保留每块的 online 统计量（m、ℓ、Õ）与中间量。
 * 循环顺序（FA1 = KV 外层 / Q 内层）与时间轴在 `program.ts` 里；这里只负责"算得对"。
 *
 * 与主页面 llm 流程的关系：主线讲的是「模型算什么」（语义），这里讲的是
 * 「同一份 softmax 在 GPU 上怎么被分块执行」（调度）。所以它是独立模块，
 * 不是 attention 插槽的 SemanticsSpec / ImplementationSpec。
 */
import type { Mat } from '../core/types';

export interface FlashCfg {
	/** 序列长度 */
	N: number;
	/** 每头维度 */
	d: number;
	/** Q 行块大小 */
	Br: number;
	/** KV 列块大小 */
	Bc: number;
	/** 是否因果（decoder-only） */
	causal: boolean;
	seed: number;
}

export interface BlockRange {
	index: number;
	from: number;
	/** 开区间上界（不含） */
	to: number;
}

export interface FlashBlock {
	index: number;
	i: number;
	j: number;
	q0: number;
	q1: number;
	k0: number;
	k1: number;
	/** 缩放后的分数块 S_ij（含被掩码的位置，展示用） */
	S: Mat;
	/** 1 = 保留，0 = 掩码 */
	mask: Mat;
	/** S_ij − m̃（逐行减行最大值；被 mask 的位置为 -Infinity） */
	Sshift: Mat;
	/** 块内未归一化权重 exp(S − m̃)，被掩码处为 0 */
	P: Mat;
	/** P · V_j（未乘 e^{m̃−m_new} 的局部贡献） */
	PV: Mat;
	mTilde: number[];
	lTilde: number[];
	mOld: number[];
	lOld: number[];
	scaleOld: number[];
	scaleNew: number[];
	mNew: number[];
	lNew: number[];
	OOld: Mat;
	ONew: Mat;
}

export interface FlashSkipped {
	i: number;
	j: number;
	reason: 'causal';
}

export interface FlashFinal {
	i: number;
	from: number;
	to: number;
	m: number[];
	l: number[];
	/** 归一化前的累加器 Õ（画"O = Õ / ℓ"这一步用） */
	Otilde: Mat;
	/** 归一化后的输出块 */
	O: Mat;
}

export interface FlashTrace {
	cfg: FlashCfg;
	Q: Mat;
	K: Mat;
	V: Mat;
	/** 缩放后的完整分数（未掩码） */
	Sfull: Mat;
	/** 1/0 的完整因果掩码 */
	maskFull: Mat;
	qBlocks: BlockRange[];
	kvBlocks: BlockRange[];
	blocks: FlashBlock[];
	skipped: FlashSkipped[];
	finals: FlashFinal[];
	/** FlashAttention 的输出 */
	O: Mat;
	/** 朴素 softmax(QKᵀ/√d)·V 的输出 */
	naiveO: Mat;
	/** 全部元素的最大绝对误差 */
	maxAbsErr: number;
}

/**
 * 演示尺寸：N=16、B=4。块矩阵 4×4 / 4×8，数字在 20px 格子里仍然读得清；
 * 块数是 4×4（因果下 10 块）。序列长度取小是刻意的：这是"机制演示"，不是性能基准。
 */
export const FLASH_DEFAULT: FlashCfg = {
	N: 16,
	d: 8,
	Br: 4,
	Bc: 4,
	causal: true,
	seed: 7
};

/** 可选的块大小（都能整除 16，避免边角不整块） */
export const FLASH_BLOCK_CHOICES = [4, 8];

// ── 小工具 ────────────────────────────────────────────────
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

function sliceRows(m: Mat, from: number, to: number): Mat {
	return m.slice(from, to).map((r) => r.slice());
}

function sliceCols(m: Mat, from: number, to: number): Mat {
	return m.map((r) => r.slice(from, to));
}

/** 分块：要求 len 能被 blk 整除（调用方保证） */
function chunk(len: number, blk: number): BlockRange[] {
	return Array.from({ length: Math.ceil(len / blk) }, (_, index) => ({
		index,
		from: index * blk,
		to: Math.min(len, (index + 1) * blk)
	}));
}

function transpose(m: Mat): Mat {
	return (m[0] ?? []).map((_, j) => m.map((row) => row[j]));
}

/** C = A · B（尺寸不做检查，调用方保证） */
function matmul(a: Mat, b: Mat): Mat {
	const n = a.length;
	const k = b.length;
	const m = b[0]?.length ?? 0;
	const out = zeros(n, m);
	for (let i = 0; i < n; i++) {
		for (let p = 0; p < k; p++) {
			const av = a[i][p];
			if (av === 0) continue;
			for (let j = 0; j < m; j++) out[i][j] += av * b[p][j];
		}
	}
	return out;
}

function rowMax(v: number[]): number {
	let m = -Infinity;
	for (const x of v) if (x > m) m = x;
	return m;
}

// ── 计算 ──────────────────────────────────────────────────
export function computeFlash(input: Partial<FlashCfg> = {}): FlashTrace {
	const cfg: FlashCfg = { ...FLASH_DEFAULT, ...input };
	const { N, d, Br, Bc, causal, seed } = cfg;
	if (N % Br !== 0 || N % Bc !== 0) {
		throw new Error(`[flash] N=${N} 必须能被 Br=${Br}、Bc=${Bc} 整除`);
	}
	const rnd = mulberry32(seed);
	const Q = randMat(N, d, rnd);
	const K = randMat(N, d, rnd);
	const V = randMat(N, d, rnd);
	const scale = 1 / Math.sqrt(d);

	// 完整分数 + 因果掩码
	const Sfull: Mat = zeros(N, N);
	for (let q = 0; q < N; q++) {
		for (let k = 0; k < N; k++) {
			let s = 0;
			for (let p = 0; p < d; p++) s += Q[q][p] * K[k][p];
			Sfull[q][k] = s * scale;
		}
	}
	const maskFull: Mat = Array.from({ length: N }, (_, q) =>
		Array.from({ length: N }, (_, k) => (!causal || k <= q ? 1 : 0))
	);

	// 朴素注意力（作为数值基准）
	const naiveO: Mat = zeros(N, d);
	for (let q = 0; q < N; q++) {
		let m = -Infinity;
		for (let k = 0; k < N; k++) if (maskFull[q][k]) m = Math.max(m, Sfull[q][k]);
		let l = 0;
		const p = new Array<number>(N).fill(0);
		for (let k = 0; k < N; k++) {
			if (!maskFull[q][k]) continue;
			p[k] = Math.exp(Sfull[q][k] - m);
			l += p[k];
		}
		for (let c = 0; c < d; c++) {
			let s = 0;
			for (let k = 0; k < N; k++) s += p[k] * V[k][c];
			naiveO[q][c] = s / l;
		}
	}

	// FlashAttention：Q 块外层、KV 块内层
	const qBlocks = chunk(N, Br);
	const kvBlocks = chunk(N, Bc);
	const accM = new Array<number>(N).fill(-Infinity);
	const accL = new Array<number>(N).fill(0);
	const accO = zeros(N, d);
	const blocks: FlashBlock[] = [];
	const skipped: FlashSkipped[] = [];
	const finals: FlashFinal[] = [];

	for (const qb of qBlocks) {
		for (const kb of kvBlocks) {
			// 整块都在因果线右侧：连块都不用读
			if (causal && kb.from > qb.to - 1) {
				skipped.push({ i: qb.index, j: kb.index, reason: 'causal' });
				continue;
			}
			const q0 = qb.from;
			const q1 = qb.to;
			const k0 = kb.from;
			const k1 = kb.to;
			const S = sliceRows(Sfull, q0, q1).map((r) => r.slice(k0, k1));
			const mask = sliceRows(maskFull, q0, q1).map((r) => r.slice(k0, k1));
			const mOld = accM.slice(q0, q1);
			const lOld = accL.slice(q0, q1);
			const OOld = sliceRows(accO, q0, q1);

			const P = zeros(q1 - q0, k1 - k0);
			const Sshift = zeros(q1 - q0, k1 - k0);
			const mTilde = new Array<number>(q1 - q0).fill(-Infinity);
			const lTilde = new Array<number>(q1 - q0).fill(0);
			for (let r = 0; r < q1 - q0; r++) {
				let mt = -Infinity;
				for (let c = 0; c < k1 - k0; c++) if (mask[r][c]) mt = Math.max(mt, S[r][c]);
				mTilde[r] = mt;
				for (let c = 0; c < k1 - k0; c++) {
					Sshift[r][c] = mask[r][c] ? S[r][c] - mt : -Infinity;
				}
				if (mt === -Infinity) continue;
				let lt = 0;
				for (let c = 0; c < k1 - k0; c++) {
					if (!mask[r][c]) continue;
					P[r][c] = Math.exp(Sshift[r][c]);
					lt += P[r][c];
				}
				lTilde[r] = lt;
			}
			const PV = matmul(P, sliceRows(V, k0, k1));

			const mNew = new Array<number>(q1 - q0);
			const lNew = new Array<number>(q1 - q0);
			const scaleOld = new Array<number>(q1 - q0);
			const scaleNew = new Array<number>(q1 - q0);
			const ONew = zeros(q1 - q0, d);
			for (let r = 0; r < q1 - q0; r++) {
				if (mTilde[r] === -Infinity) {
					// 这一行在这个块里全被掩码（只可能出现在 Br ≠ Bc 的边角块）
					mNew[r] = mOld[r];
					lNew[r] = lOld[r];
					scaleOld[r] = 1;
					scaleNew[r] = 0;
				} else {
					mNew[r] = Math.max(mOld[r], mTilde[r]);
					scaleOld[r] = mOld[r] === -Infinity ? 0 : Math.exp(mOld[r] - mNew[r]);
					scaleNew[r] = Math.exp(mTilde[r] - mNew[r]);
					lNew[r] = scaleOld[r] * lOld[r] + scaleNew[r] * lTilde[r];
				}
				for (let c = 0; c < d; c++) {
					ONew[r][c] = scaleOld[r] * OOld[r][c] + scaleNew[r] * PV[r][c];
				}
			}
			// 写回全局累加器
			for (let r = 0; r < q1 - q0; r++) {
				accM[q0 + r] = mNew[r];
				accL[q0 + r] = lNew[r];
				for (let c = 0; c < d; c++) accO[q0 + r][c] = ONew[r][c];
			}

			const block: FlashBlock = {
				index: blocks.length,
				i: qb.index,
				j: kb.index,
				q0,
				q1,
				k0,
				k1,
				S,
				mask,
				Sshift,
				P,
				PV,
				mTilde,
				lTilde,
				mOld,
				lOld,
				scaleOld,
				scaleNew,
				mNew,
				lNew,
				OOld,
				ONew
			};
			blocks.push(block);
		}

		// 这个 Q 块扫完了：归一化
		const m = accM.slice(qb.from, qb.to);
		const l = accL.slice(qb.from, qb.to);
		const Otilde = sliceRows(accO, qb.from, qb.to);
		const O = zeros(qb.to - qb.from, d);
		for (let r = 0; r < qb.to - qb.from; r++) {
			const denom = l[r] || 1;
			for (let c = 0; c < d; c++) O[r][c] = accO[qb.from + r][c] / denom;
		}
		finals.push({ i: qb.index, from: qb.from, to: qb.to, m, l, Otilde, O });
	}

	const O: Mat = zeros(N, d);
	for (const f of finals) {
		for (let r = 0; r < f.to - f.from; r++) {
			for (let c = 0; c < d; c++) O[f.from + r][c] = f.O[r][c];
		}
	}

	let maxAbsErr = 0;
	for (let q = 0; q < N; q++) {
		for (let c = 0; c < d; c++) {
			maxAbsErr = Math.max(maxAbsErr, Math.abs(O[q][c] - naiveO[q][c]));
		}
	}

	return {
		cfg,
		Q,
		K,
		V,
		Sfull,
		maskFull,
		qBlocks,
		kvBlocks,
		blocks,
		skipped,
		finals,
		O,
		naiveO,
		maxAbsErr
	};
}

export { sliceRows, sliceCols, transpose, matmul };
