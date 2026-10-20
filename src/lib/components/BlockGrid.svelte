<script lang="ts">
	import type { FlashBlock } from '$lib/kernels/flash';

	/**
	 * 分块调度网格：行 = Q 块，列 = KV 块。
	 *
	 * 三态 + 一态：待算 / 正在算 / 已并进 Õ / 因果跳过（整块不读）。
	 * 点已算或待算的格子可以跳到那一步——它只是"步骤索引的另一种写法"。
	 */
	let {
		qCount,
		kvCount,
		blockMap,
		statusOf,
		activeIndex,
		activeQ,
		activeKV,
		onpick,
		onskip
	}: {
		qCount: number;
		kvCount: number;
		blockMap: Map<string, FlashBlock>;
		statusOf: (b: FlashBlock) => 'pending' | 'active' | 'done';
		activeIndex: number | null;
		activeQ?: number | null;
		activeKV?: number | null;
		onpick: (b: FlashBlock) => void;
		/** 跳过块也可以点：跳到那条 ⌈整块跳过⌋ 阶段 */
		onskip?: (q: number, kv: number) => void;
	} = $props();

	/** 格子边长：4 列时可以放到 70px，8 列（块更小）时自动缩到 ~53px，避免撑破卡片 */
	const tile = $derived(Math.max(28, Math.min(60, Math.floor(300 / kvCount))));
</script>

<div class="grid-wrap" style={`--n: ${kvCount}; --tile: ${tile}px`}>
	<div class="corner">Q \ KV</div>
	{#each Array.from({ length: kvCount }, (_, j) => j) as j (j)}
		<div class="colhead" class:on={activeKV === j}>KV{j}</div>
	{/each}

	{#each Array.from({ length: qCount }, (_, i) => i) as i (i)}
		<div class="rowhead" class:on={activeQ === i}>Q{i}</div>
		{#each Array.from({ length: kvCount }, (_, j) => j) as j (j)}
			{@const b = blockMap.get(`${i}:${j}`)}
			{#if b}
				{@const st = statusOf(b)}
				<button
					class="tile {st}"
					class:act={activeIndex === b.index}
					title={`Q${i} × KV${j}：行 ${b.q0}–${b.q1 - 1}、列 ${b.k0}–${b.k1 - 1}`}
					onclick={() => onpick(b)}
				>
					<span class="ij">{i}·{j}</span>
					<span class="st">{st === 'done' ? '✓' : st === 'active' ? '算' : '待'}</span>
				</button>
			{:else}
				<button
					class="tile skip"
					class:act={activeQ === i && activeKV === j}
					title={`Q${i} × KV${j} 整块在因果线右侧：不读、不算。点它看这一阶段`}
					onclick={() => onskip?.(i, j)}
				>
					·
				</button>
			{/if}
		{/each}
	{/each}
</div>

<div class="legend">
	<span><i class="sw pending"></i>待算</span>
	<span><i class="sw active"></i>正在算</span>
	<span><i class="sw done"></i>已并进 Õ</span>
	<span><i class="sw skip"></i>因果跳过</span>
</div>

<style>
	.grid-wrap {
		display: grid;
		grid-template-columns: auto repeat(var(--n), var(--tile));
		justify-content: start;
		gap: 3px;
	}
	.corner,
	.colhead,
	.rowhead {
		display: flex;
		align-items: center;
		justify-content: center;
		font-size: 0.58rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	/* 左栏收窄后 "Q \ KV" 会折成三行，强制一行 */
	.corner {
		white-space: nowrap;
	}
	.colhead {
		padding-bottom: 1px;
	}
	.rowhead {
		padding-right: 4px;
	}
	.colhead.on,
	.rowhead.on {
		color: #4338ca;
		font-weight: 700;
	}
	.tile {
		position: relative;
		aspect-ratio: 1;
		min-width: 0;
		border: 1px solid #e2e8f0;
		border-radius: 5px;
		background: #ffffff;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		cursor: pointer;
		padding: 0;
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		line-height: 1.05;
		transition:
			background 0.15s,
			border-color 0.15s,
			transform 0.15s;
	}
	.tile .ij {
		font-size: 0.6rem;
	}
	.tile .st {
		font-size: 0.52rem;
		opacity: 0.85;
	}
	.tile.pending {
		background: #f8fafc;
	}
	.tile.done {
		background: #eef2ff;
		border-color: #c7d2fe;
		color: #4338ca;
	}
	.tile.active {
		background: #fef3c7;
		border-color: #f59e0b;
		color: #b45309;
		transform: scale(1.04);
		z-index: 1;
	}
	.tile.act {
		box-shadow: 0 0 0 2px rgb(245 158 11 / 0.35);
	}
	.tile.skip {
		aspect-ratio: 1;
		border-style: dashed;
		background: repeating-linear-gradient(
			135deg,
			#f8fafc,
			#f8fafc 4px,
			#f1f5f9 4px,
			#f1f5f9 8px
		);
		border-color: #e2e8f0;
		color: #cbd5e1;
		cursor: pointer;
		font-size: 0.7rem;
	}
	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 0.6rem;
		font-size: 0.62rem;
		color: #94a3b8;
		margin-top: 0.45rem;
	}
	.legend span {
		display: inline-flex;
		align-items: center;
		gap: 0.2rem;
	}
	.sw {
		width: 0.6rem;
		height: 0.6rem;
		border-radius: 2px;
		border: 1px solid #e2e8f0;
		display: inline-block;
	}
	.sw.pending {
		background: #f8fafc;
	}
	.sw.active {
		background: #fef3c7;
		border-color: #f59e0b;
	}
	.sw.done {
		background: #eef2ff;
		border-color: #c7d2fe;
	}
	.sw.skip {
		background: #f1f5f9;
		border-style: dashed;
	}
</style>
