/**
 * 采样循环的下钻动画：一步 DDIM 到底做了什么。
 *
 * 为什么值得单独拆一页：扩散和 LLM 最大的认知差别就在这里——模型只负责
 * 「猜噪声」，真正把画面推进的是外面这个**几十行的数值循环**（CFG + 调度器）。
 * 只画 UNet 会让人以为模型直接吐出图像。
 *
 * 真实实现每步 2 次 UNet 前向（有条件 / 无条件）+ 若干标量运算；演示里
 * 一次前向用一页 `transform` 表示，标量运算（CFG 的组合系数、ᾱ 表）放在 `sum` 的
 * 逐项权重里——这样读者能看到"系数真的乘在每一格上"。
 */
import { matAdd, matmul, matScale, silu } from '$lib/core/mat';
import type { Mat } from '$lib/core/mat';
import type { Step } from '$lib/core/types';
import { ALPHA_BAR, REAL, ref, SD, W } from './sd';

function gnSilu(m: Mat): Mat {
	return m.map((row) => {
		const mean = row.reduce((a, b) => a + b, 0) / row.length;
		const dev = Math.sqrt(row.reduce((a, b) => a + (b - mean) ** 2, 0) / row.length) + 1e-5;
		return row.map((v) => silu((v - mean) / dev));
	});
}

export function buildSamplerSteps(): Step[] {
	// 第 t 步的输入：干净潜变量掺了噪声（演示用固定比例，真实是 ᾱ_t 决定）。
	// **整个采样循环都在 4 通道里跑**——潜变量 4 通道，模型预测的也是 4 通道的噪声，
	// 所以这一页从头到尾都是 4 列，不经过 UNet 内部的 320 维。
	const xt = W.xLat.map((row) => row.map((v) => v * 0.6 + 0.4));

	const epsC = gnSilu(matmul(xt, W.predC)); // 有条件
	const epsU = gnSilu(matmul(xt, W.predU)); // 无条件

	const { w } = SD;
	// ε = ε_u + w(ε_c − ε_u) = (1 − w)·ε_u + w·ε_c
	const epsHat = matAdd(matScale(epsU, 1 - w), matScale(epsC, w));

	const aBar = 0.29; // ᾱ_t
	const aPrev = 0.72; // ᾱ_{t−1}
	const x0Hat = xt.map((row) => row.map((v, j) => (v - Math.sqrt(1 - aBar) * epsHat[0][j]) / Math.sqrt(aBar)));
	const xPrev = x0Hat.map((row, i) => row.map((v, j) => Math.sqrt(aPrev) * v + Math.sqrt(1 - aPrev) * epsHat[i][j]));

	return [
		{
			id: 'samp-unet',
			kind: 'PROJECT',
			label: `同一个 UNet 跑两遍：一遍带文本条件 c（就是面板 ④ 交出来的那张 77 × 768），一遍喂空条件 ∅。两次输出都还是 4 × 4 的「预测噪声」，只是方向不同——有条件的那个更贴提示词。`,
			formula: '\\varepsilon_c = \\mathrm{UNet}(x_t, t, c),\\quad \\varepsilon_u = \\mathrm{UNet}(x_t, t, \\varnothing)',
			tensors: [
				{
					name: 'samp-unet-c',
					kind: 'transform',
					row: 1,
					parallel: true,
					group: 'cond',
					shape: [SD.nImg, 4],
					op: 'UNet(·, t, c)',
					input: ref('xt', xt, REAL.latent, { label: '本步的带噪潜变量' }),
					output: ref('eps-c', epsC, REAL.latent, { label: '有条件预测' })
				},
				{
					name: 'samp-unet-u',
					kind: 'transform',
					row: 1,
					parallel: true,
					group: 'uncond',
					shape: [SD.nImg, 4],
					op: 'UNet(·, t, ∅)',
					input: ref('xt', xt, REAL.latent, { label: '同一份 x_t' }),
					output: ref('eps-u', epsU, REAL.latent, { label: '无条件预测' })
				}
			]
		},
		{
			id: 'samp-cfg',
			kind: 'ADD',
			label: `CFG 不是"两个结果取平均"，而是把无条件的方向减掉、再把有条件的方向放大 ${w} 倍：等价于 (1−${w})·ε_u + ${w}·ε_c。系数写在每一项上，逐行相同——它作用在每个 token 的每一维。`,
			formula: '\\hat{\\varepsilon} = \\varepsilon_u + w(\\varepsilon_c - \\varepsilon_u)',
			tensors: [
				{
					name: 'samp-cfg-sum',
					kind: 'sum',
					shape: [SD.nImg, 4],
					terms: [ref('eps-u', epsU, REAL.latent, { label: 'ε_u' }), ref('eps-c', epsC, REAL.latent, { label: 'ε_c' })],
					// weights[j][t]：第 j 项在第 t 行的系数
					weights: [
						Array.from({ length: SD.nImg }, () => +(1 - w).toFixed(2)),
						Array.from({ length: SD.nImg }, () => w)
					],
					result: ref('eps-hat', epsHat, REAL.latent, { label: `ε̂（w = ${w}）` })
				}
			]
		},
		{
			id: 'samp-x0',
			kind: 'RESCALE',
			label: 'DDIM 的第一步不是直接减噪声，而是先反推「这一版图像干净的版本应该长什么样」：用 x_t 减去按 ᾱ_t 缩放过的 ε̂，再除掉 √ᾱ_t。ᾱ_t 越小（噪声越重）除得越狠，所以早期步的 x̂₀ 很模糊、后期才清晰。',
			formula: '\\hat{x}_0 = \\frac{x_t - \\sqrt{1-\\bar\\alpha_t}\\,\\hat\\varepsilon}{\\sqrt{\\bar\\alpha_t}}',
			tensors: [
				{
					name: 'samp-x0-tf',
					kind: 'transform',
					shape: [SD.nImg, 4],
					op: '− √(1−ᾱₜ)·ε̂',
					opFormula: '\\hat{x}_0 = (x_t - \\sqrt{1-\\bar\\alpha_t}\\,\\hat\\varepsilon)/\\sqrt{\\bar\\alpha_t}',
					input: ref('xt', xt, REAL.latent),
					output: ref('x0-hat', x0Hat, REAL.latent, { label: '当前这一步对「干净图」的估计' })
				},
				{
					name: 'samp-abar',
					kind: 'row',
					shape: [ALPHA_BAR.length],
					data: ALPHA_BAR,
					labels: ['t=3', 't=2', 't=1', 't=0'],
					label: 'ᾱ 表（演示只取 4 个位置）：从几乎全噪声到干净'
				}
			]
		},
		{
			id: 'samp-prev',
			kind: 'RESCALE',
			label: '第二步才落回 x_{t−1}：拿 x̂₀ 乘 √ᾱ_{t−1}，再把同一份 ε̂ 按 √(1−ᾱ_{t−1}) 加回去。所以每一步都"先猜干净、再按计划加回一部分噪声"——这是 DDIM 能用 20~50 步的原因（DDPM 必须逐步走 1000 步）。',
			formula: 'x_{t-1} = \\sqrt{\\bar\\alpha_{t-1}}\\,\\hat{x}_0 + \\sqrt{1-\\bar\\alpha_{t-1}}\\,\\hat\\varepsilon',
			tensors: [
				{
					name: 'samp-prev-tf',
					kind: 'transform',
					shape: [SD.nImg, 4],
					op: '× √ᾱₜ₋₁',
					opFormula: 'x_{t-1} = \\sqrt{\\bar\\alpha_{t-1}}\\,\\hat{x}_0 + \\sqrt{1-\\bar\\alpha_{t-1}}\\,\\hat\\varepsilon',
					input: ref('x0-hat', x0Hat, REAL.latent),
					output: ref('x-prev-scaled', xPrev.map((r) => r.map((v) => v * 0.98)), REAL.latent, { label: '缩放到 t−1 的量级' }),
					tail: {
						op: '+ √(1−ᾱₜ₋₁)·ε̂',
						result: ref('x-prev', xPrev, REAL.latent, { label: '下一轮的输入（回边指回 x_t）' })
					}
				}
			]
		}
	];
}
