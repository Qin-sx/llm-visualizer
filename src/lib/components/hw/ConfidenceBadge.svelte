<script lang="ts">
	/** 可信度徽标：厂商公开 / 源码推断 / 估算 */
	import type { Confidence } from '$lib/hw/types';

	let { level, compact = false }: { level: Confidence; compact?: boolean } = $props();

	const MAP: Record<Confidence, { text: string; title: string; cls: string }> = {
		vendor: { text: '厂商公开', title: '来自厂商白皮书 / 官方文档', cls: 'vendor' },
		inferred: { text: '源码推断', title: '从 FA 源码或第三方代码反推', cls: 'inferred' },
		estimated: { text: '估算', title: '公开资料不全，按已知值外推', cls: 'estimated' }
	};
	const m = $derived(MAP[level]);
</script>

<span class="badge {m.cls}" class:compact title={m.title}>{m.text}</span>

<style>
	.badge {
		display: inline-block;
		padding: 0.05rem 0.34rem;
		border-radius: 4px;
		border: 1px solid;
		font-size: 0.62rem;
		line-height: 1.5;
		white-space: nowrap;
	}
	.compact {
		font-size: 0.56rem;
		padding: 0 0.24rem;
	}
	.vendor {
		color: #166534;
		border-color: #bbf7d0;
		background: #f0fdf4;
	}
	.inferred {
		color: #92400e;
		border-color: #fde68a;
		background: #fffbeb;
	}
	.estimated {
		color: #9a3412;
		border-color: #fed7aa;
		background: #fff7ed;
	}
</style>
