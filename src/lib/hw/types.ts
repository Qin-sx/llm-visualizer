/**
 * 硬件机制页的类型定义。
 *
 * 这一版只描述**架构本身**：有哪些存储层、每层多大、一条 MMA 覆盖多大一块。
 * attention 的分块（Br/Bc、容量账、指令数）不进页面——页面只讲架构差异本身。
 */

export type ChipId = 'a100' | 'h100' | 'b200' | 'a910b' | 'a950';

/** 厂商公开 / 源码推断 / 估算 —— 页面上的三色徽标 */
export type Confidence = 'vendor' | 'inferred' | 'estimated';

export type MemLevelId =
	| 'gm'
	| 'l2'
	| 'smem'
	| 'reg'
	| 'tmem'
	| 'tc'
	| 'l1'
	| 'l0a'
	| 'l0b'
	| 'l0c'
	| 'ub'
	| 'vector'
	| 'cube';

/** 图上按颜色区分：存储蓝、计算绿（与官方图的图例一致） */
export type MemKind = 'storage' | 'compute';

export interface MemLevel {
	id: MemLevelId;
	label: string;
	/** 容量（KB）；undefined = 未公开 */
	capacityKB?: number;
	kind: MemKind;
	confidence: Confidence;
	note?: string;
}

export interface MmaShape {
	name: string;
	m: number;
	n: number;
	k: number;
	issuer: 'warp' | 'warpgroup' | 'cta-pair' | 'cube';
	confidence: Confidence;
	note?: string;
}

export type ArchFamily = 'sm80' | 'sm90' | 'sm100' | 'ascend';

export interface ChipProfile {
	id: ChipId;
	short: string;
	name: string;
	family: 'nvidia' | 'ascend';
	archFamily: ArchFamily;
	/** 工艺 / 发布，一句话 */
	process: string;
	/** 矩阵核数量：GPU 是 SM 数，昇腾是 AIC 数 */
	cores: number;
	coreLabel: string;
	/** 昇腾的 AIV 数（GPU 没有这一级） */
	aivs?: number;
	memLevels: MemLevel[];
	/** 规格表里那行阶梯的节点顺序（比 memLevels 短：只挑主路径） */
	ladderIds: MemLevelId[];
	mma: MmaShape;
	/** 谁来搬数据：cp.async / TMA+mbarrier / MTE2+MTE3+flag 之类 */
	moveInstr: string;
	/** 支持的数据精度，一行写完 */
	precisions: string;
	bandwidthGBs: number;
	/** FP16 / BF16 dense 峰值（TFLOPS） */
	denseTFLOPS: number;
	precisionLabel: string;
	/** 这一代最值得记的一句差别 */
	feature: string;
	confidence: Confidence;
	sources: string[];
	note?: string;
}
