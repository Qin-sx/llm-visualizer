/**
 * InferRSI 几张全图的画板口径：与全站共用一套语义色（`$lib/arch/theme`）。
 *
 * 这一页画的是「一个优化循环怎么转」，不是某个模型怎么算，所以颜色的含义
 * 只借了「谁在算」这一层：蓝 = 输入/机器侧、橙 = 模型在判断、绿 = 通过的产物、
 * 红 = 循环与失败、灰 = 只记账不算东西。
 */
import { TONES } from '$lib/arch/theme';

export const FIG = TONES;
export const FLOW = '#475569';
export const LOOP = '#b91c1c';
export const LEAD = '#94a3b8';
export const DIM = '#64748b';
export const PANEL_EDGE = '#cbd5e1';
