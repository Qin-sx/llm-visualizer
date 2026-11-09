<script lang="ts">
	/**
	 * 流程图里的一个矩阵块：**上面一行形状标注**，下面是带真实数字的矩阵。
	 *
	 * 与 `KernelMatrix` 的分工：`KernelMatrix` 只管矩阵本身；这里补上参考图里
	 * `(b,s,h)` / `(b,s,h)*(h,h'/N)` 这种"操作数形状"标注，让流程图的每块矩阵
	 * 都能一眼看出它是什么、从哪来。
	 */
	import KernelMatrix from '$lib/components/common/KernelMatrix.svelte';

	let {
		title,
		data,
		shape,
		shapeText,
		note,
		cellSize = 22,
		reveal
	}: {
		title: string;
		data: (number | null)[][];
		shape: [number, number];
		/** 覆盖默认的 `(行, 列)` 标注，如 `(3,8)*(8,2)` */
		shapeText?: string;
		note?: string;
		cellSize?: number;
		reveal?: number;
	} = $props();
</script>

<div class="fm">
	<div class="shp">{shapeText ?? `(${shape[0]}, ${shape[1]})`}</div>
	<KernelMatrix {title} {data} {shape} {cellSize} {note} {reveal} />
</div>

<style>
	.fm {
		display: flex;
		flex-direction: column;
		gap: 0.12rem;
		flex: 0 0 auto;
	}
	.shp {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.56rem;
		color: #64748b;
		white-space: nowrap;
	}
</style>
