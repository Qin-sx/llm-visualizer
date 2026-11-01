/**
 * 原图清单：页面「结构图」区的唯一数据源。
 *
 * 每张图都必须是**官方或明确署名**的来源；图注写「看什么」，不写「多厉害」。
 * 文件放在 `static/hw/`，`FigureGallery` 按 `chips` 过滤出当前芯片的那几张。
 * 只收官方或明确署名的图；拿不到官方图就不放，不拿示意图顶替。
 */
import type { ChipId } from './types';

export interface Figure {
	id: string;
	file: string;
	title: string;
	chip: string;
	/** 这张图归属哪几颗芯片（决定选中芯片时显示哪些图） */
	chips: ChipId[];
	what: string;
	credit: string;
	url: string;
}

export const FIGURES: Figure[] = [
	{
		id: 'a100-die',
		file: 'nvidia-a100-die.png',
		title: 'A100 整卡（GA100）',
		chip: 'A100',
		chips: ['a100'],
		what: '8 个 GPC 围着中央 L2，两侧是 HBM2 与 NVLink 3；看的是「计算 → L2 → 显存」这一层的比例。',
		credit: '© NVIDIA',
		url: 'https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/'
	},
	{
		id: 'a100-sm',
		file: 'nvidia-a100-sm.png',
		title: 'A100 的一个 SM（4 个分区）',
		chip: 'A100',
		chips: ['a100'],
		what: '4 个分区，每区一个 warp scheduler、16,384×32-bit 寄存器堆和一片三代 Tensor Core；底部是 192KB 的 L1 数据缓存/共享内存——它同时扮演 smem 与 L1，这就是「一键配置」那套 carveout。',
		credit: '© NVIDIA',
		url: 'https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/'
	},
	{
		id: 'h100-gpu',
		file: 'nvidia-h100-gpu.png',
		title: 'H100 整卡（144 SM 版图）',
		chip: 'H100',
		chips: ['h100'],
		what: '同一套版式放大到 132 SM（图上标 144 的满配），中央 L2 变成两块，外圈换成 HBM3。',
		credit: '© NVIDIA',
		url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/'
	},
	{
		id: 'h100-sm',
		file: 'nvidia-h100-sm.png',
		title: 'H100 的一个 SM',
		chip: 'H100',
		chips: ['h100'],
		what: '4 个分区，每区 16,384×32-bit 寄存器 + 一个四代 Tensor Core；底部 TMA 与 256KB L1/smem 是 Hopper 新增的两级。',
		credit: '© NVIDIA',
		url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/'
	},
	{
		id: 'b200-chip',
		file: 'nvidia-b200-chip.png',
		title: 'B200 整卡：两颗 die 拼成一颗 GPU',
		chip: 'B200',
		chips: ['b200'],
		what: '左右两个 die 由 10 TB/s 的 NV-HBI 对接，对外是一颗 GPU；每个 die 4 个 GPC、各自一块 L2、各自 4 个 HBM 控制器，外圈是 NVLink 5。图上 160 SM 是 die 上的物理数量，B200 出货启用 148 个（与上表一致）。',
		credit: '© NVIDIA（版图）/ Cornell Virtual Workshop（标注）',
		url: 'https://cvw.cac.cornell.edu/gpu-architecture/horizon-gpus-blackwell-b200/blackwell_chip'
	},
	{
		id: 'b200-sm',
		file: 'nvidia-b200-sm.png',
		title: 'B200 的一个 SM（TMEM 视角）',
		chip: 'B200',
		chips: ['b200'],
		what: '每分区多了一块 64KB 的 Tensor Memory（TMEM）——累加器从寄存器搬到专用存储，这是 Blackwell 与 Hopper 最直观的差别。',
		credit: '© Cornell Virtual Workshop（据 NVIDIA 材料绘制）',
		url: 'https://cvw.cac.cornell.edu/gpu-architecture/horizon-gpus-blackwell-b200'
	},
	{
		id: 'a910b-core',
		file: 'ascend-910b-aicore.png',
		title: '910B 的一个 AI Core（A2）',
		chip: '910B',
		chips: ['a910b'],
		what: 'AIC 与 AIV 两块并排：左边 MTE2→L1→L0A/L0B→Cube→L0C，右边 UB→Vector；中间的连线是搬运与指令队列。',
		credit: 'CANN learning hub（CANN Open Software License Agreement v2.0）',
		url: 'https://gitcode.com/cann/cann-learning-hub'
	},
	{
		id: 'a950-core-official',
		file: 'ascend-950-aicore-official.webp',
		title: '昇腾 950 AI Core 硬件架构（官方版）',
		chip: '950',
		chips: ['a950'],
		what: '官方原图：AIC 侧 L1 → LOA/LOB（另有一组 MX 缩放缓冲）→ Cube → LOC → FixPipe；AIV 侧 UB 外面并排 SIMT 执行域（Warp Scheduler + SIMT Register File）与 SIMD 执行域（Vector Register File + Aux Scalar），两个 Scalar 之间靠 SSBuffer 通信。',
		credit: '© Huawei CANN / PyPTO 文档',
		url: 'https://pypto.gitcode.com/guide/programming_guide/pro/programming_paradigm/SIMD/abstract_hardware_architecture.html'
	},
	{
		id: 'a950-core',
		file: 'ascend-950-aicore.png',
		title: '950 的 AI Core（第三代达芬奇）',
		chip: '950',
		chips: ['a950'],
		what: '一个 AIC（Cube 16×16×16、L0C 256KB）配两个 AIV（各 64×FP32 或 128×FP16 通道 + UB 256KB）——1:2 的比例是这一代的结构性变化。',
		credit: '© 华为《昇腾 950 NPU 架构白皮书》',
		url: 'https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf'
	},
	{
		id: 'a950-vector',
		file: 'ascend-950-vector-core.png',
		title: '950 的 Vector Core：SIMD 与 SIMT 两条前端',
		chip: '950',
		chips: ['a950'],
		what: '上半是 SIMD（OoO Dispatch、Vector Register File 按 Lane 切），下半是 SIMT（warp scheduler、SIMT Register File）——同一个核里两种编程模型并存。',
		credit: '© 华为《昇腾 950 NPU 架构白皮书》',
		url: 'https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf'
	},
	{
		id: 'a950-package',
		file: 'ascend-950-package.png',
		title: '950 的封装：两颗 die',
		chip: '950',
		chips: ['a950'],
		what: '左右两颗 die 各带自己的 L2 与 AI Core，中间走 D2D；外圈是 PCIe 5、UB CTRL、DVPP、Security Core 与 Linx816 CPU。',
		credit: '© 华为《昇腾 950 NPU 架构白皮书》',
		url: 'https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf'
	},
];

/** 选中某颗芯片时要展示的图 */
export function figuresFor(chip: ChipId): Figure[] {
	return FIGURES.filter((f) => f.chips.includes(chip));
}
