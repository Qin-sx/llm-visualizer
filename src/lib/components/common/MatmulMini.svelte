<script lang="ts">
	/**
	 * 极简矩阵乘布局：**只有三块矩阵**。
	 *
	 *        [ B ]        ← 权重
	 *   [ A ][ C ]        ← 输入 / 输出
	 *
	 * 不带进度文字、不带公式、不带逐项展开——并行机制页只要"矩阵摆在哪、数值是多少"。
	 * 动画只做一件事：`C` 随 `progress` 逐格揭示。
	 */
	import type { Mat } from '$lib/core/types';
	import FlowMat from '$lib/components/common/FlowMat.svelte';

	export interface MiniMat {
		name: string;
		data: Mat;
		shape: [number, number];
		note?: string;
	}

	let {
		a,
		b,
		out,
		progress = 1,
		aReveal = 1,
		bReveal = 1,
		cellSize = 20
	}: {
		a: MiniMat;
		b: MiniMat;
		out: MiniMat;
		progress?: number;
		/** 左操作数的揭示进度（用于"上一步刚算出来的 Y"） */
		aReveal?: number;
		/** 右操作数的揭示进度（用于权重切分） */
		bReveal?: number;
		cellSize?: number;
	} = $props();
</script>

<div class="mm">
	<div class="spot b">
		<FlowMat title={b.name} data={b.data} shape={b.shape} note={b.note} {cellSize} reveal={bReveal} />
	</div>
	<div class="spot a">
		<FlowMat title={a.name} data={a.data} shape={a.shape} note={a.note} {cellSize} reveal={aReveal} />
	</div>
	<div class="spot c">
		<FlowMat
			title={out.name}
			data={out.data}
			shape={out.shape}
			note={out.note}
			{cellSize}
			reveal={progress}
		/>
	</div>
</div>

<style>
	.mm {
		display: grid;
		grid-template-columns: auto auto;
		grid-template-areas:
			'. b'
			'a c';
		align-items: end;
		justify-content: start;
		gap: 0.3rem 0.5rem;
	}
	.spot.b {
		grid-area: b;
	}
	.spot.a {
		grid-area: a;
	}
	.spot.c {
		grid-area: c;
	}
</style>
