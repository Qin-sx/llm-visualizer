/**
 * UNet block 的下钻动画：`xₜ, t, c` 进一个 block，出来一个 block 输出。
 *
 * 讲的是 SD 里「一个 block 到底做了什么」——ResBlock（含时间条件）→ attn1 自注意力
 * （图像内部互看）→ attn2 交叉注意力（文本进图像）→ 两条残差。顺序与 SD1.5 一致。
 *
 * 为什么用 `Step[]` 而不是 `/kernel/` 那套 `program + 游标`：这里的粒度是
 * 「一个算子一页」，与主页面完全同构，`StepPanel` 直接复用；`program` 那套是为
 * FlashAttention 那种「同一份数学在分块上跑很多遍」准备的，用在这里是杀鸡用牛刀。
 */
import { matAdd, matmul, silu, softmaxRows, transpose } from '$lib/core/mat';
import type { Mat } from '$lib/core/mat';
import type { Step } from '$lib/core/types';
import { REAL, ref, SD, SIN_EMB, TEMB, TEMB_BROADCAST, W } from './sd';

/** 逐元素 silu + 行归一化，近似 GroupNorm → SiLU */
function gnSilu(m: Mat): Mat {
	return m.map((row) => {
		const mean = row.reduce((a, b) => a + b, 0) / row.length;
		const dev = Math.sqrt(row.reduce((a, b) => a + (b - mean) ** 2, 0) / row.length) + 1e-5;
		return row.map((v) => silu((v - mean) / dev));
	});
}

/** 缩放点积注意力的分数：`q·kᵀ / √d` */
function scaled(s: Mat): Mat {
	const k = Math.sqrt(SD.d);
	return s.map((r) => r.map((v) => v / k));
}

export function buildUnetSteps(): Step[] {
	// 这个 `h0` 是 **block 的输入**：`conv_in`（4 通道 → 320）之后、已经进了 UNet 特征空间。
	// 它跟采样页那个 `x₀`（真·潜变量，4 通道）不是一回事。
	const xLat = W.xLat; // 4 通道的真·潜变量
	const h0 = matmul(xLat, W.convIn); // conv_in：4 通道 → 320（教学 4 → 8）
	const xHat = gnSilu(h0);
	const h = matmul(xHat, W.conv1);
	const hT = matAdd(h, TEMB_BROADCAST);
	const h2 = matmul(hT, W.conv2);
	const x1 = matAdd(h2, h0);

	// SpatialTransformer 里 attention 是成对的，顺序与 SD1.5 的 BasicTransformerBlock 一致：
	// attn1 = 自注意力（图像自己），attn2 = 交叉注意力（读文本 c）
	const S2 = scaled(matmul(x1, transpose(x1)));
	const P2 = softmaxRows(S2);
	const O2 = matmul(P2, x1);
	const x2 = matAdd(O2, x1);

	const c = W.c;
	const q = matmul(x2, W.q);
	const k = matmul(c, W.k);
	const v = matmul(c, W.v);
	const S = scaled(matmul(q, transpose(k)));
	const P = softmaxRows(S);
	const O = matmul(P, v);
	const out = matAdd(O, x2);

	return [
		{
			id: 'unet-time',
			kind: 'PROJECT',
			label: `时间步 t = ${0.6} 不是插进网络当输入，而是先编码成 ${SD.d} 维向量 temb，再逐元素加到每个 ResBlock 的中间特征上——「现在有多吵」靠这个信号告诉网络。`,
			formula: '\\mathrm{temb} = \\mathrm{SiLU}(\\sin(t \\cdot f_i) \\cdot W_t)',
			tensors: [
				{
					name: 'sin-t',
					kind: 'row',
					shape: [SD.d],
					data: SIN_EMB[0],
					label: '正弦编码（不同频率的 sin/cos，位置越远频率越低）'
				},
				{
					name: 'temb-tf',
					kind: 'transform',
					shape: [1, SD.d],
					op: 'MLP',
					opFormula: '\\mathrm{temb} = \\mathrm{SiLU}(W_t \\sin(t))',
					input: ref('sin-t-mat', SIN_EMB, [1, 320], { label: '正弦编码' }),
					output: ref('temb', TEMB, [1, 320], { label: 'temb：一个 ResBlock 只加一次，广播到所有 token' })
				}
			]
		},
		{
			id: 'unet-in',
			kind: 'MATMUL',
			label:
				'第一件事不是 ResBlock，而是 conv_in：把 4 通道的潜变量一次性拉宽到 320。UNet 里只有这一次是「窄 → 宽」，之后所有 block 都在 320 维里工作——所以这里才是潜变量与特征的分界线。',
			formula: 'h_0 = x_t \\cdot W_{in}',
			tensors: [
				{
					name: 'unet-in-mm',
					kind: 'matmul',
					shape: [SD.nImg, SD.d],
					a: ref('x-t', xLat, REAL.latent, { label: '带噪潜变量：4 个位置 × 4 通道' }),
					b: ref('W-in', W.convIn, [4, 320], { label: '[4 × 320]（4 通道 → conv_in 宽度）' }),
					out: ref('h0', h0, REAL.hidden, { label: 'conv_in 之后：进了 UNet 的 320 维特征空间' })
				}
			]
		},
		{
			id: 'unet-norm',
			kind: 'ACT',
			label: 'ResBlock 的第一件事是归一化再激活：GroupNorm 把每个 token 的通道拉回均值 0 方差 1，SiLU 再给一点非线性。投影到网格上看，是逐行的缩放与平移——没有跨 token 的交流。',
			formula: '\\hat{x} = \\mathrm{SiLU}(\\mathrm{GN}(x))',
			tensors: [
				{
					name: 'unet-norm-tf',
					kind: 'transform',
					shape: [SD.nImg, SD.d],
					op: 'GN + SiLU',
					opFormula: '\\hat{x} = \\mathrm{SiLU}(\\mathrm{GN}(x))',
					input: ref('h0', h0, REAL.hidden, { label: 'block 输入：conv_in 之后的特征（4 个 patch token）' }),
					output: ref('x-hat', xHat, REAL.hidden, { label: '每行自身归一化，行与行互不影响' })
				}
			]
		},
		{
			id: 'unet-conv1',
			kind: 'MATMUL',
			label: '3×3 卷积在「每格都能写字」的尺度下等价于一次矩阵乘：每个 token 的 8 维向量乘上 8×8 权重，得到新的 8 维。真实的 3×3 卷积还会看邻居 patch，这里为了能逐格展示只保留通道混合的部分。',
			formula: 'h = \\hat{x} \\cdot W_1',
			tensors: [
				{
					name: 'unet-conv1-mm',
					kind: 'matmul',
					shape: [SD.nImg, SD.d],
					a: ref('x-hat', xHat, REAL.hidden),
					b: ref('W1', W.conv1, REAL.weight, { label: '[320 × 320]' }),
					out: ref('h', h, REAL.hidden)
				}
			]
		},
		{
			id: 'unet-temb-add',
			kind: 'ADD',
			label: '时间条件在这里注入：把 temb 逐元素加到每个 token 上。同一个 temb 加到所有 token，所以「这一层现在处理的是 t=0.6」这个信息对所有位置一致。',
			formula: '\\tilde{h} = h + \\mathrm{temb}',
			tensors: [
				{
					name: 'unet-temb-ew',
					kind: 'ewise',
					shape: [SD.nImg, SD.d],
					a: ref('h', h, REAL.hidden),
					b: ref('temb-bc', TEMB_BROADCAST, REAL.hidden, { label: 'temb 广播到 4 个 token' }),
					out: ref('h-tilde', hT, REAL.hidden),
					op: '+'
				}
			]
		},
		{
			id: 'unet-conv2',
			kind: 'MATMUL',
			label: '第二个卷积把通道再混一次。ResBlock 内部是「归一化 → 卷积 → 注入时间 → 归一化 → 卷积」两段，卷积负责换特征、归一化负责稳住尺度。',
			formula: 'h_2 = \\tilde{h} \\cdot W_2',
			tensors: [
				{
					name: 'unet-conv2-mm',
					kind: 'matmul',
					shape: [SD.nImg, SD.d],
					a: ref('h-tilde', hT, REAL.hidden),
					b: ref('W2', W.conv2, REAL.weight),
					out: ref('h2', h2, REAL.hidden)
				}
			]
		},
		{
			id: 'unet-res1',
			kind: 'ADD',
			label: '残差汇合：block 的输入原封不动加到输出上。卷积只负责学「改多少」，不负责重建整体——所以二十多个 block 叠起来也不会把信号磨平。',
			formula: 'x_1 = h_2 + x',
			tensors: [
				{
					name: 'unet-res1-sum',
					kind: 'sum',
					shape: [SD.nImg, SD.d],
					terms: [ref('h2', h2, REAL.hidden), ref('h0', h0, REAL.hidden)],
					result: ref('x1', x1, REAL.hidden)
				}
			]
		},
		{
			id: 'unet-self-qk',
			kind: 'MATMUL',
			label: 'SpatialTransformer 的第一件事是自注意力：同一份 x 既当 q 又当 k。真实形状是 4096 × 4096 的方阵（64×64 展平，每个位置都要和所有位置打分），这里只画 4 个 token 的 4×4。',
			formula: 'S_2 = X X^{\\top} / \\sqrt{d}',
			tensors: [
				{
					name: 'unet-self-qk-mm',
					kind: 'matmul',
					shape: [SD.nImg, SD.nImg],
					a: ref('x1', x1, REAL.hidden),
					b: ref('x1-t', transpose(x1), [REAL.hidden[1], REAL.hidden[0]], { label: '同一份 x₁ 转置' }),
					out: ref('S2', S2, REAL.selfScores)
				}
			]
		},
		{
			id: 'unet-self-sm',
			kind: 'SOFTMAX',
			label: 'softmax 之后再用权重把 x 加权求和。Self-Attention 的作用是「整张图保持风格一致」——左上角的 patch 能直接和右下角的 patch 交换信息。',
			formula: 'O_2 = \\mathrm{softmax}(S_2) \\cdot X',
			tensors: [
				{
					name: 'unet-self-sm-tf',
					kind: 'transform',
					shape: [SD.nImg, SD.nImg],
					op: 'softmax',
					opFormula: 'P_2 = \\mathrm{softmax}(S_2)',
					input: ref('S2', S2, REAL.selfScores),
					output: ref('P2', P2, REAL.selfScores),
					then: {
						op: '·V',
						b: ref('x1', x1, REAL.hidden),
						result: ref('O2', O2, REAL.hidden)
					}
				}
			]
		},
		{
			id: 'unet-res2',
			kind: 'ADD',
			label: '自注意力的输出残差回主干：注意力只负责学「改多少」，原特征原封不动加回来。至此图像 token 之间已经交换过信息。',
			formula: 'x_2 = O_2 + x_1',
			tensors: [
				{
					name: 'unet-res2-sum',
					kind: 'sum',
					shape: [SD.nImg, SD.d],
					terms: [ref('O2', O2, REAL.hidden), ref('x1', x1, REAL.hidden)],
					result: ref('x2', x2, REAL.hidden)
				}
			]
		},
		{
			id: 'unet-cross-q',
			kind: 'MATMUL',
			label: '接着是交叉注意力：把图像特征投影成 query。q 的每一行是一个 patch token 想问的问题——「我这一块需要一个什么样的词来描述」。',
			formula: 'q = x_2 \\cdot W_q',
			tensors: [
				{
					name: 'unet-cross-q-mm',
					kind: 'matmul',
					shape: [SD.nImg, SD.d],
					a: ref('x2', x2, REAL.hidden),
					b: ref('Wq', W.q, REAL.weight, { label: '320 × 320' }),
					out: ref('q', q, REAL.hidden, { label: '4 个 token × 8 维' })
				}
			]
		},
		{
			id: 'unet-cross-kv',
			kind: 'MATMUL',
			label: `文本侧则投影成 key 和 value——同一份 c 乘两个不同的矩阵。真实形状是 ${REAL.text[0]} 个 token × ${REAL.text[1]} 维，投影到 320 维后仍然是 ${REAL.text[0]} 行（行数 = token 数，不变），所以交叉注意力的分数矩阵是「4096 行 × 77 列」：图找词，不是词找图。`,
			formula: 'k = c \\cdot W_k,\\quad v = c \\cdot W_v',
			tensors: [
				{
					name: 'unet-kv-k',
					kind: 'matmul',
					row: 1,
					parallel: true,
					group: 'k',
					shape: [SD.nTxt, SD.d],
					a: ref('c', c, REAL.text, { label: '文本条件（6 个 token）' }),
					b: ref('Wk', W.k, REAL.proj, { label: '768 → 320' }),
					out: ref('k', k, REAL.kv)
				},
				{
					name: 'unet-kv-v',
					kind: 'matmul',
					row: 1,
					parallel: true,
					group: 'v',
					shape: [SD.nTxt, SD.d],
					a: ref('c', c, REAL.text, { label: '同一份 c' }),
					b: ref('Wv', W.v, REAL.proj),
					out: ref('v', v, REAL.kv)
				}
			]
		},
		{
			id: 'unet-cross-qk',
			kind: 'MATMUL',
			label: '分数矩阵：每个图像 token 对每个文本 token 打一个分，再除 √d 抵消维度带来的放大。形状 [4 × 6] 正好是「4 块图 × 6 个词」，横着看一行就是一块图在扫所有词。',
			formula: 'S = Q K^{\\top} / \\sqrt{d}',
			tensors: [
				{
					name: 'unet-cross-qk-mm',
					kind: 'matmul',
					shape: [SD.nImg, SD.nTxt],
					a: ref('q', q, REAL.hidden),
					b: ref('k-t', transpose(k), [REAL.kv[1], REAL.kv[0]], { label: 'kᵀ（转置只是为了能乘）' }),
					out: ref('S', S, REAL.scores)
				}
			]
		},
		{
			id: 'unet-cross-sm',
			kind: 'SOFTMAX',
			label: '按行做 softmax：每一块图在 6 个词上的分数变成和为 1 的权重。没有 mask——图像 token 可以随便看任何词，这是它与语言模型注意力最大的区别。',
			formula: 'P = \\mathrm{softmax}(S)',
			tensors: [
				{
					name: 'unet-cross-sm-tf',
					kind: 'transform',
					shape: [SD.nImg, SD.nTxt],
					op: 'softmax',
					opFormula: 'P_{i,:} = \\mathrm{softmax}(S_{i,:})',
					input: ref('S', S, REAL.scores),
					output: ref('P', P, REAL.scores, { label: '每行和为 1' })
				}
			]
		},
		{
			id: 'unet-cross-av',
			kind: 'MATMUL',
			label: '用权重把 value 加权求和回图像侧：权重大的词贡献大。注意这是「把文本信息搬进图像特征」，输出形状又回到 [4 × 8]，与输入同形——否则残差加不回去。',
			formula: 'O = P \\cdot V',
			tensors: [
				{
					name: 'unet-cross-av-mm',
					kind: 'matmul',
					shape: [SD.nImg, SD.d],
					a: ref('P', P, REAL.scores),
					b: ref('v', v, REAL.kv),
					out: ref('O', O, REAL.hidden)
				}
			]
		},
		{
			id: 'unet-out',
			kind: 'ADD',
			label: '交叉注意力的残差：block 输出 = 交叉前的特征 + 注意力增量。整个 UNet 就是 22 个 ResBlock + 16 个注意力块串起来，中间夹 3 次下采样和 3 次上采样。',
			formula: 'x_{out} = x_2 + O',
			tensors: [
				{
					name: 'unet-out-sum',
					kind: 'sum',
					shape: [SD.nImg, SD.d],
					terms: [ref('x2', x2, REAL.hidden), ref('O', O, REAL.hidden)],
					result: ref('x-out', out, REAL.hidden, { label: '交给下一个 block / 上采样段' })
				}
			]
		}
	];
}
