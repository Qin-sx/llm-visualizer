/**
 * 并行机制的时间轴：把每一页（phase）显式建模，而不是拍平成"第 N 步"。
 *
 * 与内核页同一套结构：一条线性时间（可拖动 / 倒放），页面状态由 `cursorAt(t)` 反推。
 * 时长按每页**动画工作量**算，而不是手写一堆魔法数：
 *   - 切分页：切 `tp` 块 → 与 tp 成正比；
 *   - 矩阵页：`行 × 列` 格数；
 *   - all-reduce：`行数 × 参与 rank 数`。
 */
import { MIN_PHASE_MS, MS_PER_CELL } from '$lib/core/steps';
import type { ParallelCfg, TpSize } from './config';
import { headsPerRank, moeInterPerRank } from './config';
import type { AttnTpTrace } from './attention-tp';
import { busiestExpert, type MoeTpTrace } from './moe-tp';

export type ParallelKind = 'attention' | 'moe' | 'pcp' | 'dcp';

export type AttentionPhaseId =
	| 'shard'
	| 'local-qkv'
	| 'local-attn'
	| 'softmax'
	| 'av'
	| 'partial-o'
	| 'all-reduce';

export type MoePhaseId =
	| 'moe-split'
	| 'moe-up'
	| 'moe-act'
	| 'moe-down'
	| 'moe-all-reduce'
	| 'moe-combine';

/** 上下文并行（CP）：预填充用 zigzag 切 token，解码按位置分条 KV */
export type CpPhaseId =
	| 'pcp-split'
	| 'pcp-qkv'
	| 'pcp-gather'
	| 'pcp-attn'
	| 'pcp-out'
	| 'pcp-handoff'
	| 'dcp-layout'
	| 'dcp-q'
	| 'dcp-attn'
	| 'dcp-a2a'
	| 'dcp-merge'
	| 'dcp-next';

export type ParallelPhaseId = AttentionPhaseId | MoePhaseId | CpPhaseId;

export interface ParallelPhase {
	id: ParallelPhaseId;
	title: string;
	/** 页内一句话结论（面包屑 / 底部提示用） */
	hint: string;
	startMs: number;
	durationMs: number;
}

export interface ParallelProgram {
	kind: ParallelKind;
	/** TP 度（TP 页）或 CP 度（CP 页）：两者只会有一个有意义 */
	tp: number;
	phases: ParallelPhase[];
	totalMs: number;
}

export interface ParallelCursor {
	phase: ParallelPhase;
	phaseIndex: number;
	/** 当前页内的进度 0..1 */
	progress: number;
}

/** 至少 `MIN_PHASE_MS`，否则小矩阵一闪而过 */
function ms(cells: number, perCell = MS_PER_CELL): number {
	return Math.max(MIN_PHASE_MS, Math.round(cells * perCell));
}

function attentionPhases(cfg: ParallelCfg, tp: TpSize, trace: AttnTpTrace) {
	const { seq_len: S, d_model: D, head_dim: dh } = cfg;
	const hp = headsPerRank(cfg, tp);
	const rows: Omit<ParallelPhase, 'startMs'>[] = [
		{ id: 'shard', title: '切分并加载：QKV 列切 / W_O 行切', hint: `顶部虚线扫过切分位置，同时各卡填入自己的列块 / 行块；X 一开始就在`, durationMs: ms(tp * 4, 420) },
		{ id: 'local-qkv', title: `rank 本地算 Q/K/V`, hint: `切分结束后再开始：X × 本卡的 W_Q/W_K/W_V 列块`, durationMs: ms(Math.max(S * hp * dh, S * D)) },
		{ id: 'local-attn', title: '本地注意力：S 与因果掩码', hint: 'Q·Kᵀ → S；上三角置 −∞，得到 mask 后 S', durationMs: ms(2 * S * S, 55) },
		{ id: 'softmax', title: 'softmax：mask 后 S → P', hint: '逐行归一化得到注意力权重 P；此时还没有乘 V', durationMs: ms(S * S, 55) },
		{ id: 'av', title: 'P·V：得到本地输出 O', hint: `每个头 P × V → O；拼成本卡的 O_r [S × ${hp * dh}]，先有 P 才有 O`, durationMs: ms(S * hp * dh, 55) },
		{ id: 'partial-o', title: '行并行 O 投影：先算部分和', hint: `每卡得到 [S × ${D}]，但只是部分和`, durationMs: ms(S * D) },
		{ id: 'all-reduce', title: 'all-reduce：部分和相加', hint: `每层 attention 只有这一次通信`, durationMs: ms(S * tp, 180) }
	];
	// trace 只是为了让时长随实际头数变化；引用一下避免 lint 认为未使用
	void trace;
	return rows;
}

function moePhases(cfg: ParallelCfg, tp: TpSize, trace: MoeTpTrace) {
	const { seq_len: S, d_model: D, moe_intermediate: MI } = cfg;
	const t = Math.max(1, busiestExpert(trace).tokens.length);
	const mp = moeInterPerRank(cfg, tp);
	const rows: Omit<ParallelPhase, 'startMs'>[] = [
		{ id: 'moe-split', title: '切分：W_up 列切 / W_down 行切', hint: `W_up ${MI} → ${mp} 维/卡；每个 rank 都持有全部专家`, durationMs: ms(tp * 3, 420) },
		{ id: 'moe-up', title: '本地升维：U_r = X·W_up[r]', hint: `${t} 个 token × 本卡的 ${mp} 维中间通道`, durationMs: ms(t * mp) },
		{ id: 'moe-act', title: '本地激活：H_r = SiLU(U_r)', hint: '逐元素，不需要跨卡', durationMs: ms(t * mp) },
		{ id: 'moe-down', title: '本地降维：Z_r = H_r·W_down[r]', hint: `每卡得到 [t × ${D}] 的部分和`, durationMs: ms(t * D) },
		{ id: 'moe-all-reduce', title: 'all-reduce：Z = Σ_r Z_r', hint: '各卡部分和相加 = 该专家的完整输出', durationMs: ms(t * tp, 220) },
		{ id: 'moe-combine', title: '门控 + 共享专家 → y', hint: 'top-k 权重加权求和，再叠加始终激活的共享专家', durationMs: ms(S * D, 55) }
	];
	return rows;
}

export function buildParallelProgram(
	kind: ParallelKind,
	tp: TpSize,
	cfg: ParallelCfg,
	attn: AttnTpTrace,
	moe: MoeTpTrace
): ParallelProgram {
	const raw = kind === 'attention' ? attentionPhases(cfg, tp, attn) : moePhases(cfg, tp, moe);
	let t = 0;
	const phases: ParallelPhase[] = raw.map((p) => {
		const startMs = t;
		t += p.durationMs;
		return { ...p, startMs };
	});
	return { kind, tp, phases, totalMs: t };
}

export function cursorAt(phases: ParallelPhase[], timeMs: number): ParallelCursor {
	const t = Math.max(0, timeMs);
	let lo = 0;
	let hi = phases.length - 1;
	while (lo < hi) {
		const mid = (lo + hi + 1) >> 1;
		if (phases[mid].startMs <= t + 1e-6) lo = mid;
		else hi = mid - 1;
	}
	const p = phases[lo];
	const progress =
		p.durationMs > 0 ? Math.min(1, Math.max(0, (t - p.startMs) / p.durationMs)) : 1;
	return { phase: p, phaseIndex: lo, progress };
}
