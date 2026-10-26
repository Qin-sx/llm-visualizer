/**
 * 并行机制板块的确定性权重。
 *
 * **独立随机流**（`streamSeed(seed, 'parallel-*')`）：与主页面 / 内核页的数字互不影响，
 * 以后调整主页面插件也不会让这里的值整体移位。
 *
 * 抽取顺序一经确定就不要改——改顺序等于换一组权重，文档里记录的数字全部失效。
 */
import { mulberry32, normalizeRows, randFfnPair, randMat, type Mat } from '$lib/core/mat';
import { streamSeed } from '$lib/model/init';
import type { ParallelCfg } from './config';

export interface AttnWeights {
	/** 输入激活 [S × d]，每个 rank 一份完整副本 */
	x: Mat;
	Wq: Mat;
	Wk: Mat;
	Wv: Mat;
	/** 输出投影 [H·dh × d]，行并行时按行切 */
	Wo: Mat;
}

export interface FfnPair {
	Wup: Mat;
	Wdown: Mat;
}

export interface MoeWeights {
	Wrouter: Mat;
	experts: FfnPair[];
	shared: FfnPair;
}

export function makeAttnWeights(cfg: ParallelCfg): AttnWeights {
	const { seq_len: S, d_model: D } = cfg;
	const x = randMat(S, D, mulberry32(streamSeed(cfg.seed, 'parallel-x')));

	const rnd = mulberry32(streamSeed(cfg.seed, 'parallel-attn'));
	const Wq = randMat(D, D, rnd);
	const Wk = randMat(D, D, rnd);
	const Wv = randMat(D, D, rnd);
	const Wo = randMat(D, D, rnd);
	return { x, Wq, Wk, Wv, Wo };
}

export function makeMoeWeights(cfg: ParallelCfg): MoeWeights {
	const { d_model: D, num_routed_experts: E, moe_intermediate: MI } = cfg;
	const rnd = mulberry32(streamSeed(cfg.seed, 'parallel-moe'));

	// 与主线 deepseek-moe 同一处理：路由权重按行归一化，避免"范数最大的专家通吃"
	const Wrouter = normalizeRows(randMat(D, E, rnd));
	const experts = Array.from({ length: E }, () => randFfnPair(rnd, D, MI));
	const shared = randFfnPair(rnd, D, MI);
	return { Wrouter, experts, shared };
}
