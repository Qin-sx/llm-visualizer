<script lang="ts">
	/**
	 * 流程图里的一个框：标题 + 可选副标题，居中。
	 * 只用 `<g>`，由父级 SVG 决定 viewBox 与 marker——各张全图共用同一套外观。
	 */
	import { TONES } from '$lib/arch/theme';
	import type { Tone } from '$lib/arch/types';

	interface Props {
		x: number;
		y: number;
		w: number;
		h: number;
		title: string;
		sub?: string;
		tone?: Tone;
		fs?: number;
		rx?: number;
	}

	let {
		x,
		y,
		w,
		h,
		title,
		sub = '',
		tone = 'white',
		fs = 12.5,
		rx = 8
	}: Props = $props();

	const t = $derived(TONES[tone] ?? TONES.white);
	const tx = $derived(x + w / 2);
	const cy = $derived(sub ? y + h / 2 - 7 : y + h / 2);
</script>

<g>
	<rect
		{x}
		{y}
		width={w}
		height={h}
		{rx}
		fill={t.fill}
		stroke={t.stroke}
		stroke-width="1.3"
	/>
	<text
		x={tx}
		y={cy}
		text-anchor="middle"
		dominant-baseline="middle"
		font-size={fs}
		font-weight="650">{title}</text
	>
	{#if sub}
		<text
			x={tx}
			y={cy + 17}
			text-anchor="middle"
			dominant-baseline="middle"
			font-size="10.5"
			fill="#475569">{sub}</text
		>
	{/if}
</g>
