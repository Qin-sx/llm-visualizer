<script lang="ts">
	import type { FlashBlock } from '$lib/kernels/flash';
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';
	import KernelMatrix from '$lib/components/common/KernelMatrix.svelte';

	/**
	 * ℓ̃ = rowsum(P̃)：把 P̃ 一列一列加到行和里。
	 *
	 * 为什么单独演：m̃ 有专属的 `max` 阶段（一行一个数、按行推进），ℓ̃ 是**对称**的
	 * 那个量——只是方向反过来，**一列加一次**、每行各攒一个和。不演的话 ℓ̃ 会
	 * 在 P̃ 旁边凭空出现一个数，读者看不出它和 P̃ 的关系。
	 *
	 * 进度映射：`done = ⌊progress × 列数⌋ + 1`（1..cols），
	 * 左边 P̃ 按列揭示到第 `done` 列、当前列琥珀框出，右边的 ℓ̃ 显示**前 done 列的行和**。
	 * 加到最后一列时 `partial == b.lTilde`（同一累加顺序），直接换成正式标题。
	 */
	let { b, progress }: { b: FlashBlock; progress: number } = $props();

	const rows = $derived(b.q1 - b.q0);
	const cols = $derived(b.k1 - b.k0);
	/** 已经加进去的列数，1..cols（progress = 0 时也先把第一列摆出来） */
	const done = $derived(Math.min(cols, Math.max(1, Math.floor(progress * cols) + 1)));
	const curCol = $derived(done - 1);
	const doneAll = $derived(done >= cols);

	/** 前 done 列的逐行和：ℓ̃ 的"进行中"值 */
	const partial = $derived(
		Array.from({ length: rows }, (_, r) => b.P[r].slice(0, done).reduce((a, v) => a + v, 0))
	);

	/** 本列的值（高亮用；只是给人一个"这一列正在被加"的锚点） */
	const colNow = $derived(b.P.map((row) => row[curCol]));
	/** 只露出前 done 列：后面的列留空（不用 MatrixGrid 的 reveal，避免它把"下一列"也标成忙列） */
	const shownP = $derived(b.P.map((row) => row.map((v, c) => (c <= curCol ? v : null))));
</script>

<div class="rs">
	<div class="grid-wrap">
		<div class="col-head">
			<span>P̃ = exp(S − m̃)</span>
			<span>第 {curCol + 1} / {cols} 列</span>
		</div>
		<MatrixGrid data={shownP} cellSize={20} highlightCols={[curCol]} />
		<div class="cap">琥珀 = 本列；已加进去的列留在左边</div>
	</div>

	<div class="op">
		<span class="sigma">Σ</span>
		<span class="by">逐行</span>
	</div>

	<div class="sum">
		<KernelMatrix
			title={doneAll ? 'ℓ̃ = rowsum(P̃)' : `ℓ̃（前 ${done} 列）`}
			data={partial.map((v) => [v])}
			shape={[rows, 1]}
			shapeBelow
			cellSize={20}
		/>
		<div class="cap">
			{#if doneAll}
				行和 = 本块的 softmax 分母
			{:else}
				已加 {done} / {cols} 列：ℓ̃ ← ℓ̃ + P̃[:, {curCol}]
			{/if}
		</div>
	</div>

	<div class="now">
		<span class="now-label">本列</span>
		<div class="now-cells">
			{#each colNow as v, r (r)}
				<span class="now-cell">{v.toFixed(2)}</span>
			{/each}
		</div>
	</div>
</div>

<style>
	.rs {
		display: flex;
		align-items: flex-start;
		gap: 0.8rem;
		flex-wrap: wrap;
	}
	.grid-wrap,
	.sum {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
		min-width: 0;
	}
	.col-head {
		display: flex;
		align-items: baseline;
		gap: 0.4rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.74rem;
		font-weight: 700;
		color: #334155;
	}
	.col-head span:last-child {
		font-size: 0.62rem;
		font-weight: 400;
		color: #4f46e5;
	}
	.cap {
		font-size: 0.66rem;
		color: #64748b;
		max-width: 20rem;
	}
	.op {
		align-self: center;
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.1rem;
		color: #94a3b8;
	}
	.sigma {
		font-size: 1.5rem;
		font-weight: 700;
		line-height: 1;
	}
	.by {
		font-size: 0.6rem;
	}
	.now {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
		align-self: center;
	}
	.now-label {
		font-size: 0.62rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.now-cells {
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.66rem;
		color: #b45309;
		background: #fffbeb;
		border: 1px solid #fcd34d;
		border-radius: 0.3rem;
		padding: 0.2rem 0.4rem;
	}
	.now-cell {
		text-align: right;
	}
</style>
