/**
 * 扩散模型板块的登记表：**一张图 + 若干下钻**打包成一个模型。
 *
 * 页面上"换模型"换的就是这个结构：`poster` 交给 `Poster.svelte` 渲染，
 * `drills` 里的 `Step[]` 交给 `StepPanel` + `createPlayer` 播放。
 * 两者之间唯一的约定是字符串 id（`PosterNode.drill` / `PosterNode.picks`），
 * 所以再加一个模型不用动 `arch/` 与 `core/` 的任何代码。
 */
import type { PosterSpec } from '$lib/arch/types';
import type { Step } from '$lib/core/types';
import { SD15_POSTER } from '$lib/arch/posters/sd15';
import { FLUX_POSTER } from '$lib/arch/posters/flux';
import { buildSamplerSteps } from './sampler';
import { buildUnetSteps } from './unet';
import { buildDoubleSteps, buildFlowSteps, buildSingleSteps, buildTextSteps, buildVaeSteps } from './flux';
import { buildSdTextSteps } from './sd-text';
import { buildSdVaeSteps } from './sd-vae';

export interface DrillContent {
	id: string;
	/** 展开区标题 */
	title: string;
	/** 一句话：这一段在讲什么 */
	desc: string;
	/** 这一段动画的步骤（交给 StepPanel + core/timeline 播放） */
	steps: Step[];
	/**
	 * 步骤 → 短名（2~5 字），只用于 chip 与播放条提示。
	 * 为什么不直接截断 `step.label`：label 是给人读的一整句话，截断后全是残句。
	 */
	shorts: Record<string, string>;
}

export interface DiffusionModel {
	id: string;
	/** 下拉 / 切换按钮上的名字 */
	name: string;
	/** 一句话卖点，写在切换按钮下面 */
	blurb: string;
	/** 页面导语 */
	desc: string;
	poster: PosterSpec;
	drills: Record<string, DrillContent>;
}

const SD15: DiffusionModel = {
	id: 'sd15',
	name: 'Stable Diffusion 1.5',
	blurb: 'UNet · CLIP · CFG + DDIM',
	desc: 'SD1.5 的全部计算就这条纵线：文本编码 → 加噪 → 在 UNet 里循环去噪 T 次（每步含一次 CFG 组合）→ 调度器回跳 → VAE 解码出图。',
	poster: SD15_POSTER,
	drills: {
		unet: {
			id: 'unet',
			title: '一个 UNet block 里发生了什么',
			desc: '时间步 t 先变成 temb 注入 ResBlock；两次卷积 + 残差之后进 SpatialTransformer：attn1 让图像 token 互相看，attn2 把文本搬进图像，各自带一条残差。',
			steps: buildUnetSteps(),
			shorts: {
				'unet-in': 'conv_in 升维',
				'unet-time': '时间编码',
				'unet-norm': 'GroupNorm',
				'unet-conv1': '卷积 1',
				'unet-temb-add': '+ temb',
				'unet-conv2': '卷积 2',
				'unet-res1': '残差 1',
				'unet-self-qk': '自注意力 QKᵀ',
				'unet-self-sm': 'softmax·V',
				'unet-res2': '自注意力残差',
				'unet-cross-q': 'Q 投影',
				'unet-cross-kv': 'K V 投影',
				'unet-cross-qk': '交叉 QKᵀ',
				'unet-cross-sm': 'softmax',
				'unet-cross-av': '加权 ·V',
				'unet-out': '交叉残差'
			}
		},
		vae: {
			id: 'vae',
			title: 'VAE 解码：4 个通道怎么撑出一张图',
			desc: '潜变量不是缩小的图片，它存的是"人眼不敏感"的那部分信息：通道少、空间小。解码器做的事是空间一路 ×2、通道一路减小，最后一层压到 3 通道才第一次出现像素。',
			steps: buildSdVaeSteps(),
			shorts: {
				'vae-in': '升维卷积',
				'vae-up1': '×2 上采样',
				'vae-conv': '卷积混邻域',
				'vae-up2': '卷积降通道',
				'vae-rgb': '出 RGB'
			}
		},
		text: {
			id: 'text',
			title: '文本编码器：一句话怎么变成 77 × 768 的条件矩阵',
			desc: 'CLIP 只做一件事：把每个 token 变成一行"能被查询的键值"。它用因果掩码（第 i 个词只能看见左边），12 层之后交出最后一层隐状态——不池化，也不拼接。图像侧的 4096 个 token 每一行都来查这 77 行。',
			steps: buildSdTextSteps(),
			shorts: {
				'txt-tok': '切词查表',
				'txt-pos': '加位置编码',
				'txt-q': 'Q 投影',
				'txt-kv': 'K V 投影',
				'txt-qk': '分数 q·kᵀ',
				'txt-sm': '因果掩码 + softmax',
				'txt-av': '加权 ·v',
				'txt-ffn': 'FFN + 残差',
				'txt-out': '交出 c'
			}
		},
		sampler: {
			id: 'sampler',
			title: '一步采样：CFG 组合 + DDIM 回跳',
			desc: 'UNet 只负责猜噪声；真正把画面从 t 推到 t−1 的是外面这个循环：两次前向 → CFG 加权组合 → 先估 x̂₀ → 再按 ᾱ 加回一部分噪声。',
			steps: buildSamplerSteps(),
			shorts: {
				'samp-unet': '两次前向',
				'samp-cfg': 'CFG 组合',
				'samp-x0': '估 x̂₀',
				'samp-prev': '回跳 t−1'
			}
		}
	}
};

const FLUX: DiffusionModel = {
	id: 'flux',
	name: 'FLUX.1',
	blurb: 'MMDiT · T5 + CLIP · 整流流',
	desc: 'FLUX 的主线更短：两个文本编码器 → 19 个双流 block + 38 个单流 block 循环去噪 → 模型每步预测速度 v，Euler 沿 v 走一步 → VAE 解码。没有 CFG，也没有 ᾱ 表。',
	poster: FLUX_POSTER,
	drills: {
		'flux-double': {
			id: 'flux-double',
			title: '一个双流 block：只有 softmax 是合并的',
			desc: '文本与图像各自归一化、各自投影，拼成一条 10 行序列做一次联合注意力，再拆回去各自过 MLP。双流的"双"就双在权重不共享，唯一合流的地方是那一次 softmax。',
			steps: buildDoubleSteps(),
			shorts: {
				'dbl-time': '时间编码',
				'dbl-mod': '调制向量',
				'dbl-norm': '两流 adaLN',
				'dbl-proj': '两流 Q 投影',
				'dbl-cat': '拼成一条',
				'dbl-qk': '联合 QKᵀ',
				'dbl-sm': 'softmax',
				'dbl-av': '加权 ·V',
				'dbl-split': '拆回两流',
				'dbl-mlp': '两流 MLP',
				'dbl-out': '残差 ×2'
			}
		},
		'flux-single': {
			id: 'flux-single',
			title: '一个单流 block：文本从此不再被"查询"',
			desc: '文本 token 与图像 token 拼成一条序列，用一套权重做注意力和 MLP。文本从外部条件变成了序列里的邻居，38 个块都这样走。',
			steps: buildSingleSteps(),
			shorts: {
				'sgl-cat': '并成一条',
				'sgl-norm': 'adaLN',
				'sgl-proj': 'Q 投影',
				'sgl-qk': '联合 QKᵀ',
				'sgl-sm': 'softmax',
				'sgl-av': '加权 ·V',
				'sgl-mlp': 'MLP',
				'sgl-out': '残差'
			}
		},
		vae: {
			id: 'vae',
			title: 'VAE 解码：把 16 通道撑成一张图',
			desc: '潜变量不是缩小的图片，它是"未解码的中间表示"：通道多、空间小。解码器做的事情是空间一路 ×2、通道一路减小，最后一层压到 3 通道才第一次出现像素。',
			steps: buildVaeSteps(),
			shorts: {
				'vae-in': '升维卷积',
				'vae-up1': '×2 上采样',
				'vae-conv': '卷积混邻域',
				'vae-up2': '卷积降通道',
				'vae-rgb': '出 RGB'
			}
		},
		text: {
			id: 'text',
			title: '两个文本编码器：一条进序列，一条进调制',
			desc: 'T5 给出 512 个 token 的序列表示，投影后作为"序列里的行"进入主干；CLIP 只交出一个池化向量，和 temb 拼成调制向量。两条路各管一件事，这也是 FLUX 与 SD1.5 最本质的差别。',
			steps: buildTextSteps(),
			shorts: {
				'txt-tok': '切词查表',
				'txt-t5': 'T5 编码',
				'txt-proj': 'txt_in 投影',
				'txt-clip': 'CLIP 编码',
				'txt-pool': '池化',
				'txt-mod': '拼调制向量'
			}
		},
		flow: {
			id: 'flow',
			title: '一步采样：整流流 + Euler',
			desc: '模型预测"从 x₀ 指向 ε 的速度"，采样就是沿这个速度走一小步。shift 决定步数怎么分配，最后一步直接反推干净图。',
			steps: buildFlowSteps(),
			shorts: {
				'flow-shift': '时间调度',
				'flow-v': '预测速度',
				'flow-euler': 'Euler 步',
				'flow-x0': '反推 x₀'
			}
		}
	}
};

export const DIFFUSION_MODELS: DiffusionModel[] = [SD15, FLUX];

export const DEFAULT_MODEL = SD15.id;

export function getDiffusionModel(id: string | null | undefined): DiffusionModel {
	return DIFFUSION_MODELS.find((m) => m.id === id) ?? SD15;
}

/** SD1.5 的下钻表（老代码 / 老断言还在按名字引用它） */
export const SD_DRILLS = SD15.drills;
