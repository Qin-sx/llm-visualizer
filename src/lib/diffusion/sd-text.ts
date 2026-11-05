/**
 * CLIP 文本编码器的下钻：一句话怎么变成那张 77 × 768 的条件矩阵 `c`。
 *
 * 这一页要和 UNet 里的 cross-attention 对着看：
 * **文本侧被压缩成 77 行，图像侧的 4096 个 token 每一行都来查这 77 行**。
 * 所以编码器做的事不是"理解"，而是把每个 token 变成一行"能被查询的键值"。
 *
 * 与 SD1.5 的两个细节对齐：
 *   - 因果掩码：第 i 个 token 只能看见 0..i（和 GPT 一样），不是双向注意力；
 *   - 只交出最后一层隐状态（77 × 768），不做 SDXL 那种 pooled 拼接。
 */
import { matAdd, matmul, mulberry32, randMat, silu, softmaxRows, transpose } from '$lib/core/mat';
import type { Mat } from '$lib/core/mat';
import type { Step } from '$lib/core/types';
import { REAL, SD, ref } from './sd';

const rnd = mulberry32(20241107);

/** 词表（真实 49408 × 768）：12 个词够演示 */
const VOCAB = randMat(12, SD.dTxt, rnd, 0.9);
/** 演示用的 6 个 token id（真实最多 77 个，第 77 位是 EOS） */
const PROMPT = [2, 5, 1, 7, 4, 0];

const POS = randMat(SD.nTxt, SD.dTxt, rnd, 0.4);
const W_Q = randMat(SD.dTxt, SD.dTxt, rnd);
const W_K = randMat(SD.dTxt, SD.dTxt, rnd);
const W_V = randMat(SD.dTxt, SD.dTxt, rnd);
const W_1 = randMat(SD.dTxt, SD.dTxt, rnd);
const W_2 = randMat(SD.dTxt, SD.dTxt, rnd);

/** 自注意力的分数矩阵：文本线性层里是 77 × 77（不是图像的 4096 × 4096） */
const REAL_SCORES: [number, number] = [77, 77];

/** 下三角为 1、上三角为 0 —— 第 i 行只能看 0..i 列 */
function causalMask(n: number): Mat {
	return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (j <= i ? 1 : 0)));
}

/** 先按掩码把上三角压成 −∞，再逐行 softmax（等价于 PyTorch 里的 masked_fill + softmax） */
function maskedSoftmax(scores: Mat, mask: Mat): Mat {
	const masked = scores.map((row, i) => row.map((v, j) => (mask[i][j] ? v : -1e9)));
	return softmaxRows(masked);
}

export function buildSdTextSteps(): Step[] {
	// ① 切词 + 查表：6 个 id → 6 × 8 的嵌入
	const tok = PROMPT.map((i) => VOCAB[i].slice());
	// ② 位置编码：CLIP 的 77 个位置各有自己的向量（演示只画前 6 个）
	const emb = tok.map((row, i) => row.map((v, j) => v + POS[i][j]));
	// ③ 投影出 q / k / v
	const q = matmul(emb, W_Q);
	const k = matmul(emb, W_K);
	const v = matmul(emb, W_V);
	const kT = transpose(k);
	// ④ 分数、掩码、softmax、加权求和
	const scores = matmul(q, kT);
	const mask = causalMask(SD.nTxt);
	const probs = maskedSoftmax(scores, mask);
	const att = matmul(probs, v);
	// ⑤ FFN + 残差（这一段在 12 层里重复 12 次）
	const ffn = matAdd(matmul(siluRows(att), W_2), att);
	// ⑥ 最后一层隐状态就是 c
	const c = ffn;

	const tokRef = ref('t-emb', tok, REAL.text);
	const posRef = ref('t-pos', POS, REAL.text);
	const embRef = ref('t-x', emb, REAL.text);
	const qRef = ref('t-q', q, REAL.text);
	const kRef = ref('t-k', k, REAL.text);
	const vRef = ref('t-v', v, REAL.text);
	const qkRef = ref('t-KT', kT, [REAL.text[1], REAL.text[0]]);
	const sRef = ref('t-S', scores, REAL_SCORES);
	const pRef = ref('t-P', probs, REAL_SCORES);
	const aRef = ref('t-O', att, REAL.text);
	const fRef = ref('t-F', ffn, REAL.text);

	return [
		{
			id: 'txt-tok',
			kind: 'LOAD',
			label: '切词 + 查表：77 个 token，每个 768 维',
			formula: 'x_i = E[\\text{id}_i]',
			tensors: [
				{
					kind: 'lookup',
					name: 't-vocab',
					shape: [12, SD.dTxt],
					keyName: 'token id',
					table: ref('t-vocab', VOCAB, [49408, 768], { label: '词表（真实 49408 词）' }),
					keys: PROMPT,
					rows: tok,
					result: tokRef
				}
			]
		},
		{
			id: 'txt-pos',
			kind: 'ADD',
			label: '加位置编码：第几个词 ≠ 第几个位置',
			formula: 'x_i = E[\\text{id}_i] + P_i',
			tensors: [
				{
					kind: 'ewise',
					name: 't-emb',
					shape: [SD.nTxt, SD.dTxt],
					a: tokRef,
					b: posRef,
					out: embRef,
					op: '+',
					highlightRows: [0, SD.nTxt - 1]
				}
			]
		},
		{
			id: 'txt-q',
			kind: 'MATMUL',
			label: 'Q 投影：每行一个"我要查什么"',
			formula: 'q = x \\cdot W_Q',
			tensors: [
				{
					kind: 'matmul',
					name: 't-q',
					shape: [SD.nTxt, SD.dTxt],
					a: embRef,
					b: ref('t-wq', W_Q, REAL.w768),
					out: qRef
				}
			]
		},
		{
			id: 'txt-kv',
			kind: 'MATMUL',
			label: 'K / V 投影：每行一个"我能被谁查到 + 被查到给什么"',
			formula: 'k = x \\cdot W_K,\\; v = x \\cdot W_V',
			tensors: [
				{
					kind: 'matmul',
					name: 't-k',
					shape: [SD.nTxt, SD.dTxt],
					a: embRef,
					b: ref('t-wk', W_K, REAL.w768),
					out: kRef,
					row: 1,
					group: 'k',
					parallel: true
				},
				{
					kind: 'matmul',
					name: 't-v',
					shape: [SD.nTxt, SD.dTxt],
					a: embRef,
					b: ref('t-wv', W_V, REAL.w768),
					out: vRef,
					row: 1,
					group: 'v',
					parallel: true
				}
			]
		},
		{
			id: 'txt-qk',
			kind: 'MATMUL',
			label: 'q · kᵀ：每个词对其它词的分数',
			formula: 'S = q k^{\\top} / \\sqrt{d}',
			tensors: [
				{
					kind: 'matmul',
					name: 't-S',
					shape: [SD.nTxt, SD.nTxt],
					a: qRef,
					b: qkRef,
					out: sRef,
					scaleNote: '除以 \\sqrt{d} 之前先看原始点积'
				}
			]
		},
		{
			id: 'txt-sm',
			kind: 'SOFTMAX',
			label: '因果关系：第 i 个词只能看见它自己左边的词',
			formula: 'P = \\mathrm{softmax}(S \\odot M)',
			tensors: [
				{
					kind: 'transform',
					name: 't-P',
					shape: [SD.nTxt, SD.nTxt],
					input: sRef,
					output: pRef,
					preMask: mask,
					op: 'softmax（上三角置 −∞）',
					opFormula: '\\mathrm{softmax}(S \\odot M)',
					revealOrder: 'row'
				}
			]
		},
		{
			id: 'txt-av',
			kind: 'MATMUL',
			label: 'P · v：把"被查到的内容"按权重加起来',
			formula: 'O = P v',
			tensors: [
				{
					kind: 'matmul',
					name: 't-O',
					shape: [SD.nTxt, SD.dTxt],
					a: pRef,
					b: vRef,
					out: aRef
				}
			]
		},
		{
			id: 'txt-ffn',
			kind: 'ACT',
			label: 'FFN + 残差：这一套在 CLIP 的 12 层里各来一次',
			formula: 'x = \\mathrm{SiLU}(O W_1) W_2 + O',
			tensors: [
				{
					kind: 'transform',
					name: 't-F',
					shape: [SD.nTxt, SD.dTxt],
					input: aRef,
					output: fRef,
					op: 'SiLU 升维 → 降维 → 加回',
					opFormula: '\\mathrm{SiLU}(OW_1)W_2 + O'
				}
			]
		},
		{
			id: 'txt-out',
			kind: 'NARRATE',
			label: '最后一层隐状态，就是那张 77 × 768 的 c',
			formula: 'c = x^{(12)}',
			tensors: [
				{
					kind: 'transform',
					name: 't-c',
					shape: [SD.nTxt, SD.dTxt],
					input: fRef,
					output: ref('t-c-out', c, REAL.text),
					op: '原样交出（不做池化）',
					opFormula: 'c = x^{(12)}'
				}
			]
		}
	];
}

/** 逐元素 SiLU（`mat.ts` 只有标量版），FFN 里对每个格子各算一次 */
function siluRows(m: Mat): Mat {
	return m.map((row) => row.map((v) => silu(v)));
}
