<script lang="ts">
	/**
	 * all-reduce 的**纯矩阵**版本：`Z_0 + Z_1 + … → Σ → Z`。
	 *
	 * 不带"已加 N/M 行"、不带公式——并行机制页只要看到各卡部分和与最终结果。
	 * 结果 `Z` 随 `progress` 逐格揭示。
	 */
	import type { Mat } from '$lib/core/types';
	import FlowMat from '$lib/components/common/FlowMat.svelte';

	let {
		terms,
		labels,
		result,
		progress = 1,
		cellSize = 20
	}: {
		terms: Mat[];
		labels?: string[];
		result: Mat;
		progress?: number;
		cellSize?: number;
	} = $props();
</script>

<div class="ar">
	{#each terms as term, i (i)}
		<FlowMat
			title={labels?.[i] ?? `Z_${i}`}
			data={term}
			shape={[term.length, term[0]?.length ?? 0]}
			reveal={1}
			{cellSize}
		/>
		{#if i < terms.length - 1}<span class="op">+</span>{/if}
	{/each}
	<span class="op sigma">Σ →</span>
	<FlowMat
		title="Z"
		data={result}
		shape={[result.length, result[0]?.length ?? 0]}
		reveal={progress}
		{cellSize}
	/>
</div>

<style>
	.ar {
		display: flex;
		align-items: flex-end;
		gap: 0.45rem;
		overflow-x: auto;
		padding-bottom: 0.1rem;
	}
	.op {
		align-self: center;
		color: #4338ca;
		font-size: 0.8rem;
		font-weight: 700;
		white-space: nowrap;
	}
	.sigma {
		font-size: 0.95rem;
	}
</style>
