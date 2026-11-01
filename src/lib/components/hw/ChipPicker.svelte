<script lang="ts">
	/** 五颗芯片的分段选择器；切换后解剖台、规格高亮与结构图同时跟着变 */
	import { CHIPS, CHIP_ORDER } from '$lib/hw/chips';
	import type { ChipId } from '$lib/hw/types';

	let { value, onChange }: { value: ChipId; onChange: (id: ChipId) => void } = $props();
</script>

<div class="picker">
	{#each CHIP_ORDER as id (id)}
		{@const c = CHIPS[id]}
		<button class="chip" class:on={value === id} onclick={() => onChange(id)} title={c.name}>
			<span class="short">{c.short}</span>
			<span class="fam">{c.family === 'nvidia' ? c.archFamily.toUpperCase() : '达芬奇'}</span>
		</button>
	{/each}
</div>

<style>
	.picker {
		display: inline-flex;
		gap: 2px;
		padding: 2px;
		border: 1px solid #e2e8f0;
		border-radius: 10px;
		background: #f8fafc;
	}
	.chip {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.05rem;
		padding: 0.26rem 0.6rem;
		border: 0;
		border-radius: 8px;
		background: transparent;
		color: #64748b;
		cursor: pointer;
	}
	.chip:hover {
		color: #4338ca;
		background: #eef2ff;
	}
	.chip.on {
		background: #fff;
		color: #3730a3;
		box-shadow: 0 1px 2px rgb(15 23 42 / 0.1);
	}
	.short {
		font-size: 0.78rem;
		font-weight: 600;
	}
	.fam {
		font-size: 0.56rem;
		opacity: 0.75;
		letter-spacing: 0.02em;
	}
	.chip.on .fam {
		color: #6366f1;
	}
</style>
