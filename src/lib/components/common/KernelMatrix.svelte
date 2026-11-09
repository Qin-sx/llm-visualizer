<script lang="ts">
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';

	/**
	 * 内核页的小矩阵卡片：标题 + 可选注解 + 矩阵网格。
	 *
	 * 和主线的 `Tensor` 视图不是一套东西——内核页要自己控制"当前块 / 揭示进度"，
	 * 所以直接用更底层的 `MatrixGrid`。这只是排版封装，不含任何 FlashAttention 语义。
	 */
	let {
		title,
		data,
		shape,
		note,
		cellSize = 20,
		showValues = true,
		reveal,
		highlightRows,
		highlightCols,
		highlightCell,
		highlightBox,
		shapeBelow = false
	}: {
		title: string;
		data: (number | null)[][];
		shape?: [number, number];
		note?: string;
		cellSize?: number;
		showValues?: boolean;
		reveal?: number;
		highlightRows?: [number, number];
		highlightCols?: number[];
		highlightCell?: [number, number] | null;
		highlightBox?: [number, number, number, number];
		/** 形状 [r × c] 放到标题下一行，避免标题过宽 */
		shapeBelow?: boolean;
	} = $props();
</script>

<div class="km">
	<div class="km-head" class:below={shapeBelow}>
		<span class="nm">{title}</span>
		{#if shape}<span class="sz">[{shape.join(' × ')}]</span>{/if}
	</div>
	{#if note}<div class="km-note">{note}</div>{/if}
	<MatrixGrid
		{data}
		{cellSize}
		{showValues}
		{reveal}
		{highlightRows}
		{highlightCols}
		{highlightCell}
		{highlightBox}
	/>
</div>

<style>
	.km {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
		min-width: 0;
	}
	.km-head {
		display: flex;
		align-items: baseline;
		gap: 0.3rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.km-head.below {
		flex-direction: column;
		align-items: flex-start;
		gap: 0.05rem;
	}
	.nm {
		font-size: 0.74rem;
		font-weight: 700;
		color: #334155;
	}
	.sz {
		font-size: 0.62rem;
		color: #4f46e5;
	}
	.km-note {
		font-size: 0.6rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		max-width: 22rem;
	}
</style>
