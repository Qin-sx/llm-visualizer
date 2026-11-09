<script lang="ts">
	import type { FlashBlock } from '$lib/kernels/flash';
	import KernelMatrix from '$lib/components/common/KernelMatrix.svelte';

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
	/** ℓ 的两个乘积项：和上面 Õ 的两行一一对应，各跟各的阶段逐行出现 */
	const lOldScaled = $derived(b.lOld.map((v, r) => b.scaleOld[r] * v));
	const lTildeScaled = $derived(b.lTilde.map((v, r) => b.scaleNew[r] * v));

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

<!-- 只有一个根元素：父级 .anim 是 flex row，多根会把 ℓ 那块排到右边去 -->
<div class="wrap">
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

	<!--
		ℓ 的那一行：和上面 Õ 走**同一个** m′ 与同一组缩放因子。
		每行一个数、不参与矩阵乘，所以单独放在下排；O = Õ / ℓ 的分母就是它。
		和上面一样**分三块**，各跟各的阶段：
		  ① ℓ（旧）⊙ e^(m−m′)   —— 跟随第 ① 段逐行出现
		  ② ℓ̃ ⊙ e^(m̃−m′)      —— 跟随第 ② 段逐行出现
		  ③ ℓ′                  —— 跟随第 ③ 段逐行出现
		铺成横排（[1 × rows]，按行展开：第 1 个数 = 第 1 行），和 Õ 的横向矩阵同向。
	-->
	<div class="lrow">
		<div class="lcap">ℓ 与 Õ 同一组因子（每行一个数，按行展开）</div>
		<div class="lchain">
			<span class="lpart" class:on={stage === 0}>
				<KernelMatrix
					title="ℓ（旧）⊙ e^(m−m′)"
					data={[lOldScaled]}
					shape={[1, rows]}
					shapeBelow
					cellSize={20}
					reveal={reveal1}
					highlightCols={[row1]}
				/>
			</span>
			<span class="lpart" class:on={stage === 2}><span class="op">+</span></span>
			<span class="lpart" class:on={stage === 1}>
				<KernelMatrix
					title="ℓ̃ ⊙ e^(m̃−m′)"
					data={[lTildeScaled]}
					shape={[1, rows]}
					shapeBelow
					cellSize={20}
					reveal={reveal2}
					highlightCols={[row2]}
				/>
			</span>
			<span class="lpart" class:on={stage === 2}><span class="op">=</span></span>
			<span class="lpart" class:on={stage === 2}>
				<KernelMatrix
					title="ℓ′（更新后）"
					data={[b.lNew]}
					shape={[1, rows]}
					shapeBelow
					cellSize={20}
					reveal={reveal3}
					highlightCols={[row3]}
				/>
			</span>
		</div>
		<div class="lformula">ℓ′ = e^(m−m′)·ℓ + e^(m̃−m′)·ℓ̃　—— 最后 O = Õ / ℓ</div>
	</div>
</div>

<style>
	.wrap {
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
		min-width: 0;
	}
	.rv {
		display: grid;
		/* 三列都按内容定宽：链子里 nowrap，窄屏交给 .anim 横向滚动，不会互相压住 */
		grid-template-columns: max-content max-content max-content;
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
		/* 每个阶段是一行：Õ_old ⊙ e = 乘积 / P̃V ⊙ e = 乘积，绝不折行 */
		flex-wrap: nowrap;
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
	.lrow {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		margin-top: 0.7rem;
		padding-top: 0.6rem;
		border-top: 1px dashed #e2e8f0;
	}
	.lcap {
		font-size: 0.66rem;
		color: #64748b;
	}
	.lchain {
		display: flex;
		align-items: flex-start;
		flex-wrap: wrap;
		gap: 0.45rem;
	}
	/* 一个“运算单元”（一张卡片，或 op + 卡片）：整块换行，操作符不会孤零零落在行首 */
	.lpart {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
	}
	/* 当前阶段对应的那一块：连接符和卡片标题变靛蓝，和上面正在动的那一行呼应 */
	.lpart.on .op {
		color: #4338ca;
	}
	.lpart.on :global(.km .nm) {
		color: #4338ca;
	}
	.lformula {
		font-size: 0.68rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		color: #4338ca;
	}
</style>
