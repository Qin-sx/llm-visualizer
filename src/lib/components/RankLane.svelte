<script lang="ts">
	/**
	 * 一排 rank 卡片：显示每个 rank 在本页持有什么、在做什么。
	 *
	 * 它替代内核页的「外层 / 内层」进度条——这一页没有二维循环，
	 * 读者需要的是"现在轮到哪张卡、它在算还是在等通信"。
	 */
	import { rankColor, type RankState } from '$lib/parallel/config';

	let {
		tp,
		focus = null,
		states = [],
		captions = [],
		onPick
	}: {
		tp: number;
		focus?: number | null;
		states?: RankState[];
		captions?: string[];
		onPick?: (rank: number) => void;
	} = $props();

	const STATE_LABEL: Record<RankState, string> = {
		idle: '等待',
		hold: '持有分片',
		compute: '本地计算',
		comm: 'all-reduce',
		done: '完成'
	};
</script>

<div class="lane">
	{#each Array.from({ length: tp }, (_, r) => r) as r (r)}
		<button
			class="rank"
			class:on={focus === r}
			class:dim={focus !== null && focus !== r}
			style={`--c:${rankColor(r)}`}
			onclick={() => onPick?.(r)}
			title={`聚焦 rank ${r}`}
		>
			<span class="top">
				<span class="dot"></span>
				<span class="id">rank {r}</span>
			</span>
			<span class="cap">{captions[r] ?? '—'}</span>
			<span class="st" data-state={states[r] ?? 'idle'}>{STATE_LABEL[states[r] ?? 'idle']}</span>
		</button>
	{/each}
</div>

<style>
	.lane {
		display: flex;
		flex-wrap: wrap;
		gap: 0.45rem;
	}
	.rank {
		flex: 1 1 8.5rem;
		min-width: 7.5rem;
		display: flex;
		flex-direction: column;
		gap: 0.12rem;
		padding: 0.4rem 0.55rem;
		border: 1px solid #e2e8f0;
		border-left: 3px solid var(--c);
		border-radius: 0.5rem;
		background: color-mix(in srgb, var(--c) 5%, #fff);
		text-align: left;
		cursor: pointer;
		font: inherit;
		transition: opacity 0.15s, box-shadow 0.15s;
	}
	.rank:hover {
		box-shadow: 0 1px 6px rgb(15 23 42 / 0.08);
	}
	.rank.on {
		box-shadow: 0 0 0 2px color-mix(in srgb, var(--c) 55%, transparent);
	}
	.rank.dim {
		opacity: 0.45;
	}
	.top {
		display: flex;
		align-items: center;
		gap: 0.3rem;
	}
	.dot {
		width: 0.5rem;
		height: 0.5rem;
		border-radius: 999px;
		background: var(--c);
	}
	.id {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.72rem;
		font-weight: 700;
		color: #1e293b;
	}
	.cap {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.6rem;
		color: #64748b;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.st {
		font-size: 0.58rem;
		color: #94a3b8;
	}
	.st[data-state='compute'] {
		color: #b45309;
	}
	.st[data-state='comm'] {
		color: #4338ca;
	}
	.st[data-state='done'] {
		color: #047857;
	}
</style>
