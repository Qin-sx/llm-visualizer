/**
 * poster 的配色板——与全站同一套语义色。
 *
 * 取值范围沿用全站：蓝=张量/IO、橙=注意力数学、
 * 绿=卷积/上采样、红=循环状态。**同一颜色在图里始终表示同一类东西**，
 * 换模型（LLM / SD / 以后的其他）也沿用这套语义，读者才不用重新学图例。
 */
import type { Tone } from './types';

export interface ToneStyle {
	fill: string;
	stroke: string;
	/** 框里文字色 */
	fg: string;
}

export const TONES: Record<Tone, ToneStyle> = {
	io: { fill: '#dbe8fa', stroke: '#6d94cc', fg: '#1e293b' },
	attn: { fill: '#fde9cf', stroke: '#e09a3e', fg: '#1e293b' },
	ffn: { fill: '#d9f0d0', stroke: '#79b565', fg: '#1e293b' },
	state: { fill: '#fad7d7', stroke: '#cf6a6a', fg: '#1e293b' },
	white: { fill: '#ffffff', stroke: '#94a3b8', fg: '#1e293b' },
	in: { fill: '#fdf4c8', stroke: '#d8b64a', fg: '#1e293b' },
	tensor: { fill: '#b9edf3', stroke: '#4aa9b8', fg: '#1e293b' },
	out: { fill: '#b6f2a4', stroke: '#4faa3c', fg: '#1e293b' },
	op: { fill: '#fbd2d7', stroke: '#d28c97', fg: '#1e293b' },
	bar: { fill: '#8cc63f', stroke: '#5e9426', fg: '#1e293b' }
};

/** 连线颜色：数据流 / 循环回边 / 面板引出线 */
export const LINE = {
	flow: '#475569',
	loop: '#b91c1c',
	leader: '#94a3b8'
} as const;

/** 形状标注灰 */
export const DIM = '#64748b';
