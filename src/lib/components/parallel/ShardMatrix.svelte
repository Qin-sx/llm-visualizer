<script lang="ts">
	/**
	 * 带**切分过程**的矩阵：完整权重按 rank 分组，切分位置用**虚线**表示，
	 * 并随页内进度从一端扫到另一端（`progress` 0→1）。
	 *
	 * 与 `MatrixGrid.bands` 的区别：`bands` 的浅色虚线表示"同一矩阵里的两类东西"
	 * （如滑窗 token 与压缩条目）；这里的黑色虚线表示**切分位置**——同一个张量被分到不同卡上。
	 * 两种语义不能混用同一种线型。
	 */
	import type { Mat } from '$lib/core/types';
	import { rankColor } from '$lib/parallel/config';
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';

	let {
		title,
		data,
		shape,
		cellSize = 20,
		axis = 'col',
		/** 切分边界（不含 0 与末尾），单位是列/行下标 */
		cuts = [],
		/** 每一块的归属标签（通常 `rank 0`…） */
		labels = [],
		focus = null,
		highlight = null,
		note,
		showValues = true,
		/** 0..1：切分线的扫描进度；不传 = 直接显示完整切分 */
		progress = 1
	}: {
		title: string;
		data: Mat;
		shape?: [number, number];
		cellSize?: number;
		axis?: 'col' | 'row';
		cuts?: number[];
		labels?: string[];
		focus?: number | null;
		highlight?: number | null;
		note?: string;
		showValues?: boolean;
		progress?: number;
	} = $props();

	const rows = $derived(data.length);
	const cols = $derived(data[0]?.length ?? 0);
	const w = $derived(cols * cellSize);
	const h = $derived(rows * cellSize);

	/** 每一组的区间：由 cuts 与总长度切出来 */
	const groups = $derived.by(() => {
		const bounds = [0, ...cuts.slice().sort((a, b) => a - b), axis === 'col' ? cols : rows];
		const out: { from: number; to: number }[] = [];
		for (let i = 0; i + 1 < bounds.length; i++) out.push({ from: bounds[i], to: bounds[i + 1] });
		return out;
	});

	const dimmed = (i: number) => focus !== null && focus !== i;
	const focused = (i: number) => focus === i || highlight === i;

	// 用 title + axis 拼一个稳定 id（同页不会出现同名同轴的两块）
	const clipId = $derived(`cut-${axis}-${title.replace(/[^a-zA-Z0-9_-]/g, '')}`);
	/**
	 * 扫描前沿：**列切时是一把竖刀从左往右走**（切出列块），
	 * 行切时是一把横刀从上往下走（切出行块）。刀走过的位置才显示虚线。
	 */
	const sweep = $derived(
		axis === 'col'
			? { x1: w * progress, y1: 0, x2: w * progress, y2: h }
			: { x1: 0, y1: h * progress, x2: w, y2: h * progress }
	);
</script>

<div class="sm">
	<div class="head">
		<span class="nm">{title}</span>
		{#if shape}<span class="sz">[{shape.join(' × ')}]</span>{/if}
	</div>
	{#if labels.length}
		<div class="legend">
			{#each labels as label, i (i)}
				<span class="lg" style={`--c:${rankColor(i)}`}>{label}</span>
			{/each}
		</div>
	{/if}
	{#if note}<div class="note">{note}</div>{/if}

	<div class="grid" style={`width:${w}px;height:${h}px`}>
		<MatrixGrid {data} {cellSize} {showValues} />
		<svg class="overlay" width={w} height={h} aria-hidden="true">
			<defs>
				<clipPath id={clipId}>
					{#if axis === 'col'}
						<rect x="0" y="0" width={Math.max(0, w * progress)} height={h} />
					{:else}
						<rect x="0" y="0" width={w} height={Math.max(0, h * progress)} />
					{/if}
				</clipPath>
			</defs>

			<!-- 归属只留一层很淡的底色；真正的语义交给虚线 -->
			{#each groups as g, i (i)}
				<rect
					x={axis === 'col' ? g.from * cellSize : 0}
					y={axis === 'row' ? g.from * cellSize : 0}
					width={axis === 'col' ? (g.to - g.from) * cellSize : w}
					height={axis === 'row' ? (g.to - g.from) * cellSize : h}
					fill={rankColor(i)}
					opacity={dimmed(i) ? 0.015 : 0.04}
					pointer-events="none"
				/>
			{/each}

			<!-- 聚焦块：其余块蒙白，当前块用虚线描边 -->
			{#each groups as g, i (i)}
				{#if dimmed(i)}
					<rect
						x={axis === 'col' ? g.from * cellSize : 0}
						y={axis === 'row' ? g.from * cellSize : 0}
						width={axis === 'col' ? (g.to - g.from) * cellSize : w}
						height={axis === 'row' ? (g.to - g.from) * cellSize : h}
						fill="#f8fafc"
						opacity="0.55"
						pointer-events="none"
					/>
				{:else if focused(i)}
					<rect
						x={axis === 'col' ? g.from * cellSize : 0}
						y={axis === 'row' ? g.from * cellSize : 0}
						width={axis === 'col' ? (g.to - g.from) * cellSize : w}
						height={axis === 'row' ? (g.to - g.from) * cellSize : h}
						fill="none"
						stroke={rankColor(i)}
						stroke-width="2"
						stroke-dasharray="5 4"
						pointer-events="none"
					/>
				{/if}
			{/each}

			<!-- 切分线：虚线，随进度从一端扫到另一端 -->
			<g clip-path={`url(#${clipId})`}>
				{#each cuts as cut (cut)}
					{#if axis === 'col'}
						<line
							x1={cut * cellSize}
							y1="0"
							x2={cut * cellSize}
							y2={h}
							stroke="#0f172a"
							stroke-width="2"
							stroke-dasharray="5 4"
							pointer-events="none"
						/>
					{:else}
						<line
							x1="0"
							y1={cut * cellSize}
							x2={w}
							y2={cut * cellSize}
							stroke="#0f172a"
							stroke-width="2"
							stroke-dasharray="5 4"
							pointer-events="none"
						/>
					{/if}
				{/each}
			</g>

			<!-- 正在切的那一刀：琥珀色扫描前沿 + 一条淡色刀带 -->
			{#if progress > 0 && progress < 1 && cuts.length}
				{#if axis === 'col'}
					<rect x={w * progress - 2} y="0" width="4" height={h} fill="#f59e0b" opacity="0.22" />
				{:else}
					<rect x="0" y={h * progress - 2} width={w} height="4" fill="#f59e0b" opacity="0.22" />
				{/if}
				<line
					x1={sweep.x1}
					y1={sweep.y1}
					x2={sweep.x2}
					y2={sweep.y2}
					stroke="#f59e0b"
					stroke-width="2.5"
					stroke-dasharray="4 3"
					pointer-events="none"
				/>
			{/if}
		</svg>
	</div>
</div>

<style>
	.sm {
		display: flex;
		flex-direction: column;
		gap: 0.18rem;
		min-width: 0;
	}
	.head {
		display: flex;
		align-items: baseline;
		gap: 0.3rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.nm {
		font-size: 0.72rem;
		font-weight: 700;
		color: #334155;
	}
	.sz {
		font-size: 0.6rem;
		color: #4f46e5;
	}
	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 0.5rem;
	}
	.lg {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.58rem;
		color: var(--c);
	}
	.lg::before {
		content: '';
		display: inline-block;
		width: 0.4rem;
		height: 0.4rem;
		margin-right: 0.22rem;
		border-radius: 1px;
		background: var(--c);
		vertical-align: middle;
	}
	.note {
		font-size: 0.6rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.grid {
		position: relative;
	}
	.overlay {
		position: absolute;
		inset: 0;
		pointer-events: none;
	}
</style>
