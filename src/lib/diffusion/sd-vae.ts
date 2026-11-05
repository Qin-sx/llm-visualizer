/**
 * SD1.5 解码器的下钻（面板 ①）：潜变量怎么变成一张能看的图。
 *
 * 和 FLUX 那页讲同一件事（空间一路 ×2、通道一路变小、最后一层才出现像素），
 * 只是起点不同：**SD 的潜空间只有 4 个通道**，FLUX 是 16。通道少意味着"细节仓库"
 * 更窄，所以 SD 的 64×64 要撑到 512×512 多了 8 倍面积——解码器的负担更重。
 */
import { matAdd, matmul, mulberry32, randMat, silu } from '$lib/core/mat';
import type { Mat } from '$lib/core/mat';
import type { Step } from '$lib/core/types';
import { ref } from './sd';

const rnd = mulberry32(20241108);

/**
 * 解码器的教学口径：
 *   - token（空间位置）只演示一次 ×2：4 → 16（真实 4096 → 16384 → 65536 → 262144）；
 *   - 通道 4 → 512 → 256 → 128 → 3 压成 4 → 8 → 6 → 3。
 * 三次 ×2 全铺开的话 `matmul` 的输出格子会到 36 个一行，越过 45 列红线。
 */
const vLat = randMat(4, 4, rnd, 0.8);
const vW1 = randMat(4, 8, rnd);
const vW2 = randMat(8, 6, rnd);
const vW3 = randMat(6, 3, rnd);

/**
 * 最近邻 2× 上采样：每个 token 原样铺成 2×2 的方块，通道数不变。
 *
 * 关键在于**铺成方块**而不是"一行连着复制 4 份"：潜变量的 4 个 token 是 2×2 的空间网格
 * （a b / c d），×2 之后是
 *     a a b b
 *     a a b b
 *     c c d d
 *     c c d d
 * 所以重复是"每 2 行一组、行内每 2 列一组"，不是"连续 4 行一样"。
 */
function up2(x: Mat, cols = 2): Mat {
	const out: Mat = [];
	const rows = Math.max(1, Math.floor(x.length / cols));
	for (let r = 0; r < rows; r++) {
		const line: Mat = [];
		for (let c = 0; c < cols; c++) {
			const cell = x[r * cols + c];
			for (let k = 0; k < 2; k++) line.push(cell.slice());
		}
		// 竖直方向也复制一份：空间行 ×2
		for (let k = 0; k < 2; k++) for (const cell of line) out.push(cell.slice());
	}
	return out;
}

/** 演示空间的宽度：16 个 token = 4×4 的像素网格 */
const CONV_W = 4;
/** 3×3 卷积核（非对称，这样 2×2 方块里的 4 个复制品才会取到不同的值） */
const CONV_K = [
	[0.02, 0.05, 0.01],
	[0.1, 0.55, 0.15],
	[0.03, 0.06, 0.03]
];

/**
 * 3×3 卷积：每个像素 = 它周围 8 个邻居按核加权 + 自己。
 *
 * 邻域必须是二维的（左右 + 上下）：2×2 方块里 4 个复制品的差别只在"位置"，
 * 位置只能靠二维邻域体现。
 */
function conv3(x: Mat, w = CONV_W): Mat {
	const h = Math.max(1, Math.round(x.length / w));
	const at = (r: number, c: number) =>
		x[Math.min(h - 1, Math.max(0, r)) * w + Math.min(w - 1, Math.max(0, c))];
	return x.map((row, i) => {
		const r = Math.floor(i / w);
		const c = i % w;
		return row.map((_, j) => {
			let sum = 0;
			for (let dr = -1; dr <= 1; dr++)
				for (let dc = -1; dc <= 1; dc++) sum += CONV_K[dr + 1][dc + 1] * at(r + dr, c + dc)[j];
			return sum;
		});
	});
}

function vaeParts() {
	const c1 = matmul(vLat, vW1);
	const up = up2(c1);
	const mix = conv3(up);
	const c2 = matmul(mix, vW2);
	const rgb = matmul(c2, vW3);
	return { c1, up, mix, c2, rgb };
}

export function buildSdVaeSteps(): Step[] {
	const v = vaeParts();

	return [
		{
			id: 'vae-in',
			kind: 'MATMUL',
			label:
				'解码器第一层不是上采样，而是一次 3×3 卷积：把 4 个通道升到 512（演示 4 → 8）。扩散模型把通道轴当"细节仓库"——64×64 的格子里要装下 512×512 的画面，升通道就是先把仓库打开。',
			formula: 'h = \\mathrm{conv}_{3\\times3}(z)',
			tensors: [
				{
					name: 'vae-conv1',
					kind: 'matmul',
					shape: [4, 8],
					a: ref('vae-z', vLat, [4096, 4], { label: '潜变量 z：4 通道、64×64' }),
					b: ref('vae-w1', vW1, [4, 512], { label: '卷积核（这里只画当前 token 那一列）' }),
					out: ref('vae-h1', v.c1, [4096, 512], { label: '升维后：512 通道' })
				}
			]
		},
		{
			id: 'vae-up1',
			kind: 'RESCALE',
			label:
				'上采样不"插值"：每个 token 原样铺成 2×2 的方块，空间就 ×2 了——所以下钻里看到的重复是"每 2 行一组、行内每 2 列一组"，而不是连续 4 行一样。紧随其后的 3×3 卷积才让这 4 个复制品互相看、各自长出不同的值。',
			formula: '\\mathrm{up}_{2}(h)\\ \\Rightarrow\\ h \\in \\mathbb{R}^{4n \\times d}',
			tensors: [
				{
					name: 'vae-up1-tf',
					kind: 'transform',
					shape: [16, 8],
					op: '最近邻 ×2（每个 token → 2×2 方块）',
					opFormula: 'h_{2r+p,\\,2c+q} = h_{r,c}',
					input: ref('vae-up1-in', v.c1, [4096, 512]),
					output: ref('vae-up1-out', v.up, [16384, 512], { label: '空间 ×2：4096 → 16384 个位置' })
				}
			]
		},
		{
			id: 'vae-conv',
			kind: 'RESCALE',
			label:
				'最近邻复制本身不产生任何新信息——所以上采样刚做完时，2×2 方块里的 4 个像素是**一模一样的颜色**（只是拍一张"马赛克"）。真正让它们变得不同的是紧跟的 3×3 卷积：每个像素把自己和邻居混在一起，取多少取决于它站在方块里的位置（角落 / 边 / 中心）。这一页看的就是复制品开始分道扬镳的那一步。',
			formula: 'h_i \\leftarrow 0.6\\,h_i + 0.3\\,h_{i-1} + 0.1\\,h_{i+1}',
			tensors: [
				{
					name: 'vae-conv-mix',
					kind: 'transform',
					shape: [16, 8],
					op: '3×3 卷积（每个像素看周围 8 个邻居）',
					opFormula: 'h_i \\leftarrow 0.6\\,h_i + 0.3\\,h_{i-1} + 0.1\\,h_{i+1}',
					input: ref('vae-conv-in', v.up, [16384, 512], { label: '上采样刚做完：方块内仍然一模一样' }),
					output: ref('vae-mix', v.mix, [16384, 512], { label: '混过邻域：方块里出现了差异' })
				}
			]
		},
		{
			id: 'vae-up2',
			kind: 'MATMUL',
			label:
				'每一级上采样都跟着一次卷积，通道同时减半（真实 512 → 256 → 128）。所以解码器是“空间变大、通道变小”的一条斜坡，和编码器严格对称——这也是为什么 4 个通道能还原出细节。上一步已经混过邻域，这一步只负责降通道，方块里的差异就此被保留、并沿着通道继续被重塑。',
			formula: 'h \\leftarrow \\mathrm{SiLU}(\\mathrm{GN}(\\mathrm{conv}_{3\\times3}(h)))',
			tensors: [
				{
					name: 'vae-conv2',
					kind: 'matmul',
					shape: [16, 6],
					a: ref('vae-h2', v.mix, [16384, 512], { label: '混完邻域、准备降通道' }),
					b: ref('vae-w2', vW2, [512, 256], { label: '通道减半的那层卷积' }),
					out: ref('vae-h3', v.c2, [16384, 256], { label: '通道 512 → 256' })
				}
			]
		},
		{
			id: 'vae-rgb',
			kind: 'MATMUL',
			label:
				'最后一级卷积把通道压到 3——这一步之后才第一次出现"像素"，之前那些"看不懂的通道组合"被完整撑开了。本页只展开一次 ×2（真实要三次），所以矩阵停在 128×128；真实解码器的终点是 512×512。',
			formula: '\\mathrm{RGB} = \\mathrm{conv}_{3\\times3}(h)',
			tensors: [
				{
					name: 'vae-out',
					kind: 'matmul',
					shape: [16, 3],
					a: ref('vae-h4', v.c2, [16384, 256]),
					b: ref('vae-w3', vW3, [256, 3], { label: '最后一层：3 个输出通道' }),
					out: ref('vae-rgb', v.rgb, [16384, 3], { label: 'RGB：可以显示的图像了' })
				}
			]
		}
	];
}

/** 逐元素 SiLU（`mat.ts` 只有标量版）——留给后续可能的激活页复用 */
export function siluMat(m: Mat): Mat {
	return m.map((row) => row.map((x) => silu(x)));
}

/** 残差加（与 `matAdd` 同义，单独导出便于断言页对照） */
export const addMat = matAdd;
