/**
 * 几张「流程全图」的共用画板口径。
 *
 * 与 poster 用同一套语义色（`$lib/arch/theme`），但这里画的是**一张完整的流程图**，
 * 不是可点开的总图：坐标按 1080 宽手摆，SVG 自带 viewBox，缩小放大都不糊。
 */
import { TONES } from '$lib/arch/theme';

export const FIG = TONES;
export const FLOW = '#475569';
export const LOOP = '#b91c1c';
export const LEAD = '#94a3b8';
export const DIM = '#64748b';
export const PANEL = '#ffffff';
export const PANEL_EDGE = '#cbd5e1';
