<script lang="ts">
	/**
	 * 并行机制的**流程图**：把整条 TP 数据流摊成一行，当前页高亮。
	 *
	 * 权重切开 → 各卡独立算 → 部分和 → all-reduce。
	 * 这里只画"步骤节点"，具体的矩阵（含虚线切分）在下面的详情卡里放大。
	 * 节点可点：直接跳到那一页。
	 */
	import { rankColor } from '$lib/parallel/config';
	import type { ParallelKind, ParallelPhaseId } from '$lib/parallel/program';

	interface FlowNode {
		id: ParallelPhaseId;
		title: string;
		tag: string;
	}

	let {
		kind,
		tp,
		currentId,
		onPick
	}: {
		kind: ParallelKind;
		tp: number;
		currentId: ParallelPhaseId;
		onPick?: (id: ParallelPhaseId) => void;
	} = $props();

	const attentionNodes: FlowNode[] = [
		{ id: 'shard', title: '切分 + 加载', tag: '列切 / 行切' },
		{ id: 'local-qkv', title: '各卡算 Q/K/V', tag: 'X × 本卡列块' },
		{ id: 'local-attn', title: 'S + 因果掩码', tag: 'Q·Kᵀ → mask 后 S' },
		{ id: 'softmax', title: 'softmax → P', tag: 'mask 后 S 逐行归一化' },
		{ id: 'av', title: 'P·V → O', tag: 'P 算完才出 O' },
		{ id: 'partial-o', title: '部分和', tag: '各卡 [S × d]' },
		{ id: 'all-reduce', title: 'all-reduce', tag: 'Σ 部分和' }
	];

	const moeNodes: FlowNode[] = [
		{ id: 'moe-split', title: '切专家权重', tag: 'W_up 列 / W_down 行' },
		{ id: 'moe-up', title: '本地升维', tag: 'U_r = X·W_up[r]' },
		{ id: 'moe-act', title: '本地激活', tag: 'H_r = SiLU(U_r)' },
		{ id: 'moe-down', title: '本地降维', tag: 'Z_r = H_r·W_down[r]' },
		{ id: 'moe-all-reduce', title: 'all-reduce', tag: 'Z = Σ_r Z_r' },
		{ id: 'moe-combine', title: '门控 + 共享', tag: 'y' }
	];

	const nodes = $derived(kind === 'attention' ? attentionNodes : moeNodes);
	const current = $derived(nodes.findIndex((n) => n.id === currentId));
</script>

<div class="flow">
	<div class="track">
		{#each nodes as n, i (n.id)}
			<button
				class="node"
				class:on={currentId === n.id}
				class:done={current >= 0 && i < current}
				onclick={() => onPick?.(n.id)}
				title={`跳到「${n.title}」`}
			>
				<span class="idx">{i + 1}</span>
				<span class="nt">{n.title}</span>
				<span class="tag">{n.tag}</span>
			</button>
			{#if i < nodes.length - 1}
				<span class="arrow" aria-hidden="true">→</span>
			{/if}
		{/each}
	</div>

	<div class="legend">
		<span class="l"><i class="dash"></i>虚线 = 切分位置（详情页里随进度扫过）</span>
		<span class="l ranks">
			{#each Array.from({ length: tp }, (_, r) => r) as r (r)}
				<i class="sw" style={`--c:${rankColor(r)}`}></i>rank {r}
			{/each}
		</span>
	</div>
</div>

<style>
	.flow {
		display: flex;
		flex-direction: column;
		gap: 0.45rem;
	}
	.track {
		display: flex;
		flex-wrap: wrap;
		align-items: stretch;
		gap: 0.3rem;
	}
	.node {
		flex: 1 1 8.2rem;
		min-width: 7.2rem;
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: 0.05rem;
		padding: 0.35rem 0.5rem;
		border: 1px solid #e2e8f0;
		border-radius: 0.5rem;
		background: #f8fafc;
		text-align: left;
		cursor: pointer;
		font: inherit;
		opacity: 0.55;
		transition:
			opacity 0.15s,
			border-color 0.15s,
			box-shadow 0.15s;
	}
	.node:hover {
		opacity: 0.85;
	}
	.node.done {
		opacity: 0.8;
		border-color: #c7d2fe;
		background: #eef2ff;
	}
	.node.on {
		opacity: 1;
		border-color: #4f46e5;
		background: #ffffff;
		box-shadow: 0 0 0 2px rgb(79 70 229 / 0.15);
	}
	.idx {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.55rem;
		color: #94a3b8;
	}
	.nt {
		font-size: 0.7rem;
		font-weight: 700;
		color: #1e293b;
		white-space: nowrap;
	}
	.tag {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.58rem;
		color: #64748b;
		white-space: nowrap;
	}
	.arrow {
		align-self: center;
		color: #94a3b8;
		font-size: 0.8rem;
	}
	.legend {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.4rem 1rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.58rem;
		color: #94a3b8;
	}
	.l {
		display: inline-flex;
		align-items: center;
		gap: 0.25rem;
	}
	.dash {
		width: 1.1rem;
		height: 0;
		border-top: 2px dashed #0f172a;
	}
	.ranks {
		gap: 0.35rem;
	}
	.sw {
		width: 0.45rem;
		height: 0.45rem;
		border-radius: 1px;
		background: var(--c);
	}
	@media (max-width: 1000px) {
		/* 窄屏节点会换行，箭头留在行尾会指错方向；直接去掉 */
		.arrow {
			display: none;
		}
		.node {
			flex-basis: 30%;
		}
	}
</style>
