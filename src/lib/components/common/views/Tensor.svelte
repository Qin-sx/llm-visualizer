<script lang="ts">
	/**
	 * 张量视图分发器：渲染层只认识 shape / row / matrix / tiles / bars / matmul /
	 * mask / concat / transform / sum / lookup / kvcache / loop 十三种，完全不知道它们来自哪个算子。
	 *
	 * `progress`（当前步内进度 0..1）会传给需要做动画的视图。
	 */
	import type { TensorView } from '$lib/core/types';
	import ConcatView from '$lib/components/common/views/ConcatView.svelte';
	import KvCacheView from '$lib/components/common/views/KvCacheView.svelte';
	import LoopView from '$lib/components/common/views/LoopView.svelte';
	import LookupView from '$lib/components/common/views/LookupView.svelte';
	import MaskView from '$lib/components/common/views/MaskView.svelte';
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';
	import MatmulView from '$lib/components/common/views/MatmulView.svelte';
	import ShapeTag from '$lib/components/common/ShapeTag.svelte';
	import SumView from '$lib/components/common/views/SumView.svelte';
	import TransformView from '$lib/components/common/views/TransformView.svelte';
	import ValueRow from '$lib/components/common/ValueRow.svelte';
	import Emph from '$lib/components/common/Emph.svelte';
	import { realLabel } from '$lib/components/common/realShape';

	/**
	 * `cellSize`：标了 `fillWidth` 的行由 `StepPanel` 量出来（"占满可用宽度"的格子边长），
	 * 原样透给带格子网格的视图；没有就由各视图自己按列数兜底。
	 */
	let {
		view,
		progress = 0,
		compact = false,
		cellSize,
		scanRows
	}: { view: TensorView; progress?: number; compact?: boolean; cellSize?: number; scanRows?: [number, number] | null } = $props();

	const barMax = $derived(view.kind === 'bars' ? Math.max(1, ...view.data) : 1);
	/** 已长出来的柱子数（不带动画的分布一次画满） */
	const barDone = $derived(
		view.kind === 'bars' && view.animated ? Math.round(progress * view.data.length) : Infinity
	);
</script>

<div
	class="tensor"
	class:wide={view.wide ||
		view.kind === 'matmul' ||
		view.kind === 'mask' ||
		view.kind === 'concat' ||
		view.kind === 'transform' ||
		view.kind === 'sum' ||
		view.kind === 'lookup' ||
		view.kind === 'kvcache' ||
		view.kind === 'loop' ||
		view.kind === 'ewise' ||
		// tiles 是"并排的几个小矩阵"（各头分数、复制出来的 K/V），
		// 落在默认的 220px 网格列里会折成 3+1 两行，占满整行才排得开
		view.kind === 'tiles'}
	data-tensor={view.name}
>
	<!-- mask 视图自带表头（要和并排的 transform 对齐），所以不用这里的通用标签行；
	     matrix 视图的注释由 matrix 分支自己管理（有 title → head/real/src 三行，无 title → label），
	     这里渲染会跟 src/label 重复 -->
	{#if view.label && view.kind !== 'matmul' && view.kind !== 'mask' && view.kind !== 'matrix'}
		<div class="label"><Emph text={view.label} /></div>
	{/if}

	{#if view.kind === 'shape'}
		<div>
			<ShapeTag name={view.name} shape={view.shape} note={view.note} accent={view.accent} />
		</div>
	{:else if view.kind === 'row'}
		<ValueRow
			data={view.data}
			labels={view.labels}
			scaleMax={view.scaleMax}
			reveal={view.animated ? progress : undefined}
			revealGroup={view.revealGroup}
		/>
	{:else if view.kind === 'matrix'}
		<!-- 有 `title`（显示名）时画一个和 transform / matmul 同款的表头——`matrix` 的
		     `name` 是内部 id，不给人看（如压缩器的结果矩阵 `v̄`）。
		     后面两行（真实尺寸 / 来源注解）和 mask 视图同款：**有内容才显示**，没有就塞
		     不换行空格占位，这样和并排的矩阵顶边才对得齐（见 feedback_visual_verify）。 -->
		{#if view.title}
			<div class="matrix-head">
				<span class="nm">{view.title}</span>
				<span class="sz">[{view.shape.join(' × ')}]</span>
			</div>
			<div class="real">{view.realShape ? realLabel({ name: view.name, shape: view.shape, realShape: view.realShape }) : '\u00a0'}</div>
			<div class="src"><Emph text={view.label ?? '\u00a0'} /></div>
		{:else}
			{#if view.label}
				<div class="label"><Emph text={view.label} /></div>
			{/if}
		{/if}
		<MatrixGrid
			data={view.data}
			cellSize={cellSize ?? view.cellSize ?? (compact ? 22 : 26)}
			highlightCell={view.highlight ?? null}
			highlightRows={view.highlightRows}
			highlightCols={view.highlightCols}
			rowLabels={view.rowLabels}
			colLabels={view.colLabels}
			reveal={view.animated && !view.noReveal ? progress : undefined}
			revealOrder={view.revealOrder}
			revealGroup={view.revealGroup}
			groupRows={view.groupRows}
			highlightBlockSize={view.highlightBlockSize}
			highlightBlockProgress={view.animated ? progress : undefined}
			highlightBlockRatio={view.highlightBlockRatio}
			pickRows={view.pickRows}
			highlightColGroups={view.highlightColGroups}
			highlightColProgress={view.animated ? progress : undefined}
			highlightColRatio={view.highlightColRatio}
			highlightColSteps={view.highlightColSteps}
			highlightRowGroups={view.highlightRowGroups}
			rowGroupMode={view.rowGroupMode}
			highlightRowProgress={view.animated ? progress : undefined}
			scanRows={scanRows}
		/>
	{:else if view.kind === 'tiles'}
		<div class="flex flex-wrap gap-3">
			{#each view.data as m, i (i)}
				<div>
					{#if view.tileLabels?.[i]}
						<div class="tile-label">{view.tileLabels[i]}</div>
					{/if}
					<MatrixGrid data={m} cellSize={15} showValues={false} />
				</div>
			{/each}
		</div>
	{:else if view.kind === 'bars'}
		<div class="flex flex-col gap-1">
			{#each view.data as v, i (i)}
				<div class="flex items-center gap-2">
					<span class="w-16 shrink-0 text-[10px] text-slate-500">{view.labels?.[i] ?? i}</span>
					<div
						class="h-3 rounded-sm bg-indigo-500"
						style={`width:${i < barDone ? Math.max(2, (v / barMax) * 130) : 0}px`}
					></div>
					<span class="text-[10px] text-slate-400">{i < barDone ? v : ''}</span>
				</div>
			{/each}
		</div>
	{:else if view.kind === 'matmul'}
		<MatmulView {view} {progress} {compact} cellSize={cellSize ?? view.cellSize} />
	{:else if view.kind === 'ewise'}
		<!-- 逐元素二元运算和矩阵乘共用同一个 2×2 视图（排布、动画都一样，只是没有 Σ） -->
		<MatmulView {view} {progress} {compact} cellSize={cellSize ?? view.cellSize} />
	{:else if view.kind === 'mask'}
		<MaskView {view} {progress} {compact} cellSize={cellSize ?? view.cellSize} />
	{:else if view.kind === 'concat'}
		<ConcatView {view} {progress} />
	{:else if view.kind === 'transform'}
		<TransformView {view} {progress} {compact} cellSize={cellSize ?? view.cellSize} {scanRows} />
	{:else if view.kind === 'sum'}
		<SumView {view} {progress} {compact} />
	{:else if view.kind === 'lookup'}
		<LookupView {view} {progress} />
	{:else if view.kind === 'kvcache'}
		<KvCacheView {view} {progress} />
	{:else if view.kind === 'loop'}
		<LoopView {view} {progress} {compact} />
	{/if}
</div>

<style>
	.tensor {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
		min-width: 0;
	}
	.label {
		font-size: 0.7rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.tile-label {
		font-size: 0.6rem;
		color: #94a3b8;
		margin-bottom: 0.15rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	/* matrix 视图的表头（有 `title` 时）：和 transform / matmul 的 `.head` 同款，
	   名字 + 尺寸都是等宽字体，顶边才好跟同行矩阵对齐 */
	.matrix-head {
		display: flex;
		align-items: baseline;
		gap: 0.35rem;
		padding: 0 0.3rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		/* 窄矩阵（如 [16 × 4] 快照栈）的表头比格子宽：让尺寸整体折到下一行，
		   而不是把 "[16 × 4]" 拆成 "…[16 ×" / "4]" 两半 */
		flex-wrap: wrap;
		row-gap: 0.1rem;
	}
	.matrix-head .sz {
		white-space: nowrap;
	}
	.matrix-head .nm {
		font-size: 0.78rem;
		font-weight: 700;
		color: #334155;
	}
	.matrix-head .sz {
		font-size: 0.66rem;
		color: #4f46e5;
		white-space: nowrap;
	}
	/* 真实尺寸行 / 来源注解行——和 mask / sum / matmul 的 `.real` / `.src` 同款，
	   顶边对齐靠"没有内容也渲染一个不换行空格占位"保证 */
	.real {
		padding: 0 0.3rem;
		font-size: 0.58rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		/* 真实尺寸串很长，整体换行而不是断在数字中间 */
		white-space: nowrap;
	}
	.src {
		padding: 0 0.3rem;
		font-size: 0.6rem;
		color: #059669;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
</style>
