<script lang="ts">
	/**
	 * all-reduce 的视觉：N 个同形部分和 ──Σ──▶ 一个完整结果。
	 *
	 * 逐行相加（不是逐格乱闪）：第 r 行出现时，每个 partial 的第 r 行一起高亮，
	 * 读者能看到"结果里的每个数 = 各卡同一位置的数之和"。
	 */
	import type { Mat } from '$lib/core/types';
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';

	let {
		terms,
		labels,
		colors,
		result,
		progress = 0,
		cellSize = 18,
		title = 'all-reduce',
		badge
	}: {
		terms: Mat[];
		labels: string[];
		colors: string[];
		result: Mat;
		progress?: number;
		cellSize?: number;
		title?: string;
		badge?: string;
	} = $props();

	const rows = $derived(result.length);
	const cols = $derived(result[0]?.length ?? 0);
	const doneRows = $derived(Math.min(rows, Math.round(progress * rows)));
	const current = $derived(Math.min(Math.max(0, rows - 1), doneRows));
	const shownResult = $derived(
		result.map((row, i) => (i < doneRows ? row : row.map(() => null)))
	);
	const active = $derived(progress < 1 ? ([current, current] as [number, number]) : null);
</script>

<div class="ar">
	<div class="head">
		<span class="nm">{title}</span>
		{#if badge}<span class="badge">{badge}</span>{/if}
		<span class="sz">[{rows} × {cols}] · 已加 {doneRows}/{rows} 行</span>
	</div>

	<div class="row">
		{#each terms as term, i (i)}
			<div class="term">
				<div class="tl" style={`--c:${colors[i % colors.length]}`}>{labels[i] ?? `term ${i}`}</div>
				<MatrixGrid data={term} {cellSize} highlightRows={active ?? undefined} />
			</div>
		{/each}

		<div class="op">
			<span class="sigma">Σ</span>
			<span class="arrow">→</span>
		</div>

		<div class="out">
			<div class="tl out-l" style="--c:#4f46e5">结果</div>
			<MatrixGrid data={shownResult} {cellSize} highlightRows={active ?? undefined} />
		</div>
	</div>
</div>

<style>
	.ar {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
		min-width: 0;
	}
	.head {
		display: flex;
		align-items: baseline;
		gap: 0.5rem;
		flex-wrap: wrap;
	}
	.nm {
		font-size: 0.74rem;
		font-weight: 700;
		color: #334155;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.badge {
		padding: 0.05rem 0.4rem;
		border-radius: 999px;
		background: #eef2ff;
		color: #4338ca;
		font-size: 0.58rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.sz {
		font-size: 0.6rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.row {
		display: flex;
		align-items: center;
		flex-wrap: wrap;
		gap: 0.55rem;
	}
	.term,
	.out {
		display: flex;
		flex-direction: column;
		gap: 0.12rem;
	}
	.tl {
		font-size: 0.6rem;
		color: var(--c);
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: nowrap;
	}
	.tl::before {
		content: '';
		display: inline-block;
		width: 0.4rem;
		height: 0.4rem;
		margin-right: 0.22rem;
		border-radius: 1px;
		background: var(--c);
		vertical-align: middle;
	}
	.op {
		display: flex;
		align-items: center;
		gap: 0.3rem;
		color: #4338ca;
	}
	.sigma {
		font-size: 1.35rem;
		font-weight: 700;
	}
	.arrow {
		font-size: 0.9rem;
		color: #94a3b8;
	}
	.out-l {
		font-weight: 700;
	}
</style>
