<script lang="ts">
	import type { FlashBlock } from '$lib/kernels/flash';
	import KernelMatrix from './KernelMatrix.svelte';

	/**
	 * online 更新的两行分支：
	 *
	 *   Õ_old ⊙ e^(m−m′)  = [Õ_old ⊙ e] ─┐
	 *                                      ├─ + ──▶ [Õ_new]
	 *   P̃V_j  ⊙ e^(m̃−m′) = [P̃V ⊙ e]   ─┘
	 *
	 * 两个乘积矩阵各画一次，Õ_new 放在右侧、两行之间垂直居中。
	 * 进度按 40% / 40% / 20% 切三段；每段内部按行推进。
	 * 缩放因子是**每行一个数**，画成 [rows × 1] 的竖列，和左边矩阵的行对齐。
	 */
	let { b, progress }: { b: FlashBlock; progress: number } = $props();

	const rows = $derived(b.q1 - b.q0);
	const d = $derived(b.OOld[0]?.length ?? 0);

	const oldScaled = $derived(b.OOld.map((row, r) => row.map((v) => b.scaleOld[r] * v)));
	const newScaled = $derived(b.PV.map((row, r) => row.map((v) => b.scaleNew[r] * v)));
	const colOld = $derived(b.scaleOld.map((v) => [v]));
	const colNew = $derived(b.scaleNew.map((v) => [v]));

	const stage = $derived(progress < 0.4 ? 0 : progress < 0.8 ? 1 : 2);
	const p1 = $derived(Math.min(1, Math.max(0, progress / 0.4)));
	const p2 = $derived(Math.min(1, Math.max(0, (progress - 0.4) / 0.4)));
	const p3 = $derived(Math.min(1, Math.max(0, (progress - 0.8) / 0.2)));

	const row1 = $derived(Math.min(rows - 1, Math.floor(p1 * rows)));
	const row2 = $derived(Math.min(rows - 1, Math.floor(p2 * rows)));
	const row3 = $derived(Math.min(rows - 1, Math.floor(p3 * rows)));

	const reveal1 = $derived((row1 + 1) / rows);
	const reveal2 = $derived((row2 + 1) / rows);
	const reveal3 = $derived((row3 + 1) / rows);
</script>

<div class="rv">
	<div class="lr">
		<div class="arow" class:active={stage === 0}>
			<div class="chain">
				<KernelMatrix
					title="Õ_old"
					data={b.OOld}
					shape={[rows, d]}
					cellSize={20}
					highlightRows={[row1, row1]}
				/>
				<span class="op">⊙</span>
				<KernelMatrix
					title="e^(m−m′)"
					data={colOld}
					shape={[rows, 1]}
					shapeBelow
					cellSize={20}
					highlightRows={[row1, row1]}
				/>
				<span class="op">=</span>
				<KernelMatrix
					title="Õ_old ⊙ e"
					data={oldScaled}
					shape={[rows, d]}
					cellSize={20}
					reveal={reveal1}
				/>
			</div>
			<div class="cap">① 旧累加器逐行乘 e^(m−m′)</div>
		</div>

		<div class="arow" class:active={stage === 1}>
			<div class="chain">
				<KernelMatrix
					title="P̃Vⱼ"
					data={b.PV}
					shape={[rows, d]}
					cellSize={20}
					highlightRows={[row2, row2]}
				/>
				<span class="op">⊙</span>
				<KernelMatrix
					title="e^(m̃−m′)"
					data={colNew}
					shape={[rows, 1]}
					shapeBelow
					cellSize={20}
					highlightRows={[row2, row2]}
				/>
				<span class="op">=</span>
				<KernelMatrix
					title="P̃V ⊙ e"
					data={newScaled}
					shape={[rows, d]}
					cellSize={20}
					reveal={reveal2}
				/>
			</div>
			<div class="cap">② 本块贡献逐行乘 e^(m̃−m′)</div>
		</div>
	</div>

	<div class="join">
		<span class="plus">+</span>
		<span class="arrow">──▶</span>
	</div>

	<div class="result">
		<KernelMatrix
			title="Õ_new"
			data={b.ONew}
			shape={[rows, d]}
			cellSize={20}
			highlightRows={[row3, row3]}
			reveal={reveal3}
		/>
		<div class="cap">③ 两行逐行相加</div>
	</div>
</div>

<style>
	.rv {
		display: grid;
		grid-template-columns: minmax(0, 1fr) auto auto;
		align-items: center;
		column-gap: 0.8rem;
	}
	.lr {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
		min-width: 0;
	}
	.arow {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
	}
	.chain {
		display: flex;
		align-items: flex-start;
		gap: 0.5rem;
		flex-wrap: wrap;
	}
	.op {
		align-self: center;
		font-size: 1.05rem;
		font-weight: 700;
		color: #94a3b8;
	}
	.cap {
		font-size: 0.66rem;
		color: #64748b;
	}
	.arow.active .cap {
		color: #4338ca;
		font-weight: 600;
	}
	.join {
		display: flex;
		align-items: center;
		gap: 0.3rem;
		color: #94a3b8;
	}
	.plus {
		font-size: 1.25rem;
		font-weight: 700;
	}
	.arrow {
		font-size: 1rem;
	}
	.result {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
	}
</style>
