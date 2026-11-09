/**
 * MTP 演示序列：**示意用的假 logits**，只为把「谁预测谁、错位多少」画清楚。
 *
 * 论文 §2.2 的记号（arXiv 2412.19437）：
 *   第 k 个深度的模块读入 h^{k-1}_i 与 Emb(t_{i+k})，输出 h^k_i，
 *   再去预测槽位 i + k + 1 —— 深度越深，同一个位置 i 能看的「未来」越远，
 *   但**每个深度仍然只在自己那一条格子上算一次**，这就是因果链（teacher forcing）。
 *
 * 这里取 T = 7（prompt 长度）、D = 2（与论文 Figure 3 一致；V3 线上实际用 D = 1）。
 */

/**
 * 槽位 1..T+1：第 T+1 个是待预测的「下一个 token」。
 *
 * 词表与 `flow.ts` 是**同一份**（9 个词，含「完成」）：图上标出来的词、
 * 图上写的 CE、下钻动画里那几个真实矩阵算出来的 argmax 必须是同一套东西，
 * 否则用户点开「深度 2」看到「完成」，图上却写着别的词。
 */
export { WORDS } from './flow';
import { WORDS as W, LOSS as FLOSS, MISS_WORD, SAMPLE } from './flow';

/** prompt 长度（参与计算的 token 个数） */
export const T = 7;

/** 图示深度数（0 = 主模型，1..D = MTP 模块） */
export const D = 2;

/** 槽位总数。槽位 1..T 是已知 token，槽位 T+1 是要预测的下一个。 */
export const SLOTS = T + 1;

/** 深度 k 的第 i 个格子，输出的是哪个槽位 */
export function outSlot(k: number, i: number): number {
	return i + k + 1;
}

/** 深度 k 能算几个位置：i = 1..T-k（再往后就没有 t_{i+k} 可读了） */
export function cellsOf(k: number): number {
	return T - k;
}

/** 深度 k 的损失覆盖的槽位闭区间（eq.24：2+k .. T+1） */
export function lossRange(k: number): [number, number] {
	return [2 + k, T + 1];
}

/**
 * 训练视图固定看的位置：i = 5（深度 2 能算到的最后一个位置，i ≤ T−2）。
 * 三个深度分别预测槽位 6 / 7 / 8，正好是一句话里连续三个词。
 */
export const POS = 5;

/**
 * 故意留的一次「猜错」：深度 2 在槽位 8 上给出替代词。
 * 用来解释为什么深度越深损失越大（越远越依赖自己前面的预测）。
 */
export const MISS = { k: 2, slot: 8, word: MISS_WORD } as const;

/**
 * 三个深度的 CE：直接从下钻动画用的那份样本里取（`flow.ts` 算出来的真值），
 * 所以图上、账本上、矩阵里永远是同一个数。
 */
export const LOSS = FLOSS;

/** eq.25 里的 λ（DeepSeek-V3 训练取值量级） */
export const LAMBDA = 0.3;

/** L = L_main + (λ/D)(L¹ + L²) */
export function totalLoss(): number {
	return LOSS.main + (LAMBDA / D) * (LOSS.mtp1 + LOSS.mtp2);
}

/** 深度 k 的第 i 格最终吐出什么词（i = POS 时取真实矩阵的 argmax，别的位置按真值示意） */
export function predict(k: number, i: number): string {
	const slot = outSlot(k, i);
	if (k === MISS.k && slot === MISS.slot) return MISS.word;
	if (i === POS) {
		const p = k === 0 ? SAMPLE.p0 : k === 1 ? SAMPLE.p1 : SAMPLE.p2;
		const arg = p.reduce((b, x, j) => (x > p[b] ? j : b), 0);
		return W[arg];
	}
	return W[slot - 1];
}

/** 这一格是不是被标成「猜错」 */
export function isMiss(k: number, i: number): boolean {
	return k === MISS.k && outSlot(k, i) === MISS.slot;
}

/** 每个深度贡献的参数模块（给「参数账」用） */
const SUBS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];

/** 0 → '₀'，12 → '₁₂'（SVG 里懒得开 MathML，直接写 Unicode 下标） */
export function sub(n: number): string {
	return String(n)
		.split('')
		.map((c) => SUBS[Number(c)] ?? c)
		.join('');
}

/** 上标：0 → '⁰'（h⁰、P⁰ 这类记号） */
const SUPS = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];

export function sup(n: number): string {
	return String(n)
		.split('')
		.map((c) => SUPS[Number(c)] ?? c)
		.join('');
}
