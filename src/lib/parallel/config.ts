/**
 * 并行机制板块的缩放配置。
 *
 * 与主页面（模型机制）**不共用** `MODEL_CFG`：机制页有自己的配置，
 * 不把并行度、聚焦 rank 这类参数塞进主页面的控件。
 *
 * 维度取：`d_model = 4`、`moe_intermediate = 8`，
 * 于是 `W_up^(E) = [4 × 8]`、`W_down^(E) = [8 × 4]`，TP=2 时每卡 `[4 × 4]`。
 * attention 侧 `num_heads × head_dim = d_model = 4`（2 头 × 2 维）。
 */

export interface ParallelCfg {
	/** 序列长度：4 个 token，score 矩阵 4×4，能逐格显示数字 */
	seq_len: number;
	d_model: number;
	/** 2 个头、每头 2 维 → TP=2 时正好一头一卡 */
	num_heads: number;
	head_dim: number;

	/** MoE：4 个路由专家、top-2、每个专家中间维 8（TP=2 时每卡 4 维） */
	num_routed_experts: number;
	top_k: number;
	moe_intermediate: number;
	num_shared_experts: number;

	causal: boolean;
	seed: number;
}

export const PARALLEL_CFG: ParallelCfg = {
	seq_len: 4,
	d_model: 4,
	num_heads: 2,
	head_dim: 2,

	num_routed_experts: 4,
	top_k: 2,
	moe_intermediate: 8,
	num_shared_experts: 1,

	causal: true,
	seed: 42
};

/**
 * 上下文并行（CP）的配置：prompt 更长，才能看出"切 token"的效果。
 * `seq_len = 8`：CP=2 时每块 2 个 token（2C=4 块），CP=4 时每块 1 个 token。
 */
export const CP_CFG: ParallelCfg = { ...PARALLEL_CFG, seq_len: 8 };

/** CP 档位：2 或 4 */
export const CP_CHOICES = [2, 4] as const;
export type CpSizeChoice = (typeof CP_CHOICES)[number];

/** TP 档位：必须能整除头数与专家中间维（d_model=4 → attention 最多切到 2） */
export const TP_CHOICES = [1, 2] as const;
export type TpSize = (typeof TP_CHOICES)[number];

/** 聚焦哪个 rank（null = 全部） */
export type FocusRank = number | null;

/**
 * rank 色板：只表示**归属**，不表示数值大小。
 * 同一 rank 在「完整矩阵的分块」「rank 卡」「partial 矩阵」「all-reduce 的项」里始终同色。
 */
export const RANK_COLORS = ['#0d9488', '#7c3aed', '#e11d48', '#475569'] as const;

export function rankColor(rank: number): string {
	return RANK_COLORS[rank % RANK_COLORS.length];
}

/** rank 卡片的状态（页面与 RankLane 共用，避免组件里导出类型） */
export type RankState = 'idle' | 'hold' | 'compute' | 'comm' | 'done';

/** 每个 rank 分到几个注意力头 */
export function headsPerRank(cfg: ParallelCfg, tp: number): number {
	return cfg.num_heads / tp;
}

/** 每个 rank 分到多少专家中间维 */
export function moeInterPerRank(cfg: ParallelCfg, tp: number): number {
	return cfg.moe_intermediate / tp;
}
