/**
 * LM Head 阶段：最后一层的隐藏态 → 词表上的分数（logits）→ 概率 → 预测。
 *
 * 两个要点：
 *   1. 预测下一个 token **只需要最后一个位置**的隐藏态，所以这里只算一行
 *      （真实模型里也是一个 `[1, d_model] · [d_model, vocab]` 的矩阵乘）。
 *   2. 词表有 12 个（真实 129280），logits 是一行 12 个数——正好能逐格写出来。
 */
import type { StageSpec } from '$lib/core/flow';
import type { Mat, Vec } from '$lib/core/mat';
import { REAL_R1 } from '$lib/model/config';
import { rmsNorm } from '$lib/core/mat';

export interface HeadData {
	/** 最后一层的隐藏态整块 [seq × d_model]（`final-norm` 页要逐行播） */
	hidden: Mat;
	/** 最后一个位置的隐藏态 [d_model] */
	last: Vec;
	/** 词表投影矩阵 [d_model × vocab] */
	table: Mat;
	/** 该位置的 logits [vocab] */
	logits: Vec;
	/** softmax 之后 [vocab] */
	probs: Vec;
	/** 展示概率最高的前几个 */
	topN: number;
}

export const nextTokenHead: StageSpec<HeadData> = {
	id: 'lm-head',
	slot: 'lm-head',
	scope: 'model',
	depth: 'L1',
	title: 'LM Head',
	sub: '隐藏态 → 词表分数 → 下一个 token',
	desc: '取最后一个位置的隐藏态，与词表矩阵相乘得到每个 token 的分数（logits），softmax 之后就是词表上的概率分布。',

	steps({ hidden, last, table, logits, probs, topN }, cfg) {
		const { vocab_size: V, d_model: D, seq_len: S } = cfg;
		const lastIdx = S - 1;
		const top = probs
			.map((p, i) => ({ p, i }))
			.sort((a, b) => b.p - a.p)
			.slice(0, topN);

		// 最后一层输出 → RMSNorm → LM Head。演示里 LM Head 直接用 x_L 算 logits：
		// 不含可学 γ 的 RMSNorm 只是整行乘一个正标量 1/rms(x)，正缩放不改变 argmax，
		// 所以两种算法的**预测 token 相同**，数字不必重算。
		const lastRow: Mat = [last];
		const normedRow = rmsNorm(lastRow);
		const normedAll = rmsNorm(hidden);

		return [
			{
				id: 'final-norm',
				kind: 'PROJECT',
				label: `模型最后一层之后还要做一次 RMSNorm 才交给 LM Head——分母是这一行 ${D} 个数的均方根（${Math.sqrt(
					lastRow[0].reduce((a, v) => a + v * v, 0) / D
				).toFixed(2)}），整行除以它，所以这一步只缩放、不改变方向。真实模型还乘一个学出来的 γ（这里省略）。`,
				formula: 'z=\\mathrm{RMSNorm}(x_{L})=\\frac{x_{L}}{\\sqrt{\\tfrac1D\\sum_k x_{L,k}^2}}',
				tensors: [
					{
						name: 'final-norm-view',
						kind: 'transform',
						shape: [S, D],
						cellSize: 34,
						op: 'RMSNorm',
						input: {
							name: 'X_L',
							shape: [S, D],
							data: hidden,
							realShape: [S, REAL_R1.d_model],
							label: '← 最后一层的输出（每行一个位置）'
						},
						output: {
							name: 'Z',
							shape: [S, D],
							data: normedAll,
							realShape: [S, REAL_R1.d_model],
							label: `↓ 只有最后一行（第 ${lastIdx} 个位置）会进词表投影`
						},
						detailNote:
							'演示里词表投影直接用 x_L 算 logits：这一步只是把整行乘一个正标量，softmax 之后 top-1 不变，所以两种算法给出同一个预测 token。真实模型一定会做这一步（并且带可学的 γ）'
					}
				]
			},
			{
				id: 'lm-head-project',
				kind: 'PROJECT',
				label: `预测下一个 token 只需要最后一个位置（前面 ${lastIdx} 个位置的输出在这一步用不上）：把它与词表矩阵相乘，得到 ${V} 个 token 各自的分数（logits），softmax 之后就是概率——分数最高的那个就是模型的预测。`,
				formula: 'z=x_{L}\\,W_{\\mathrm{head}},\\qquad p=\\mathrm{softmax}(z)',
				tensors: [
					{
						name: 'head-matmul',
						kind: 'matmul',
						shape: [1, V],
						a: {
							name: `x_L[${lastIdx}]`,
							shape: [1, D],
							data: [last],
							realShape: [1, REAL_R1.d_model],
							label: `← 最后一层第 ${lastIdx} 个位置的隐藏态`
						},
						b: {
							name: 'W_head',
							shape: [D, V],
							data: table,
							realShape: [REAL_R1.d_model, REAL_R1.vocab_size],
							label: '← 词表矩阵：每一列对应一个 token'
						},
						out: {
							name: 'logits',
							shape: [1, V],
							data: [logits],
							realShape: [1, REAL_R1.vocab_size],
							label: '↓ 每个 token 一个分数，还没有归一化'
						}
					},
					{
						name: 'head-probs',
						label: `softmax 之后概率最高的 ${topN} 个（其余 ${V - topN} 个更低）`,
						kind: 'bars',
						shape: [V],
						data: top.map((t) => Number(t.p.toFixed(3))),
						labels: top.map((t) => `#${t.i}`),
						animated: true
					}
				]
			}
		];
	}
};
