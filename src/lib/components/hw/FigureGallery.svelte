<script lang="ts">
	/**
	 * 结构图：只显示**当前选中芯片**的官方原图。
	 *
	 * 每张卡片 = 图（可点开原图）+ 一句话「看什么」+ 署名 + 出处链接。
	 * 图片文件在 `static/hw/`，清单在 `$lib/hw/sources.ts`。
	 */
	import { base } from '$app/paths';
	import { figuresFor } from '$lib/hw/sources';
	import type { ChipProfile } from '$lib/hw/types';

	let { chip }: { chip: ChipProfile } = $props();

	const figs = $derived(figuresFor(chip.id));
</script>

<div class="grid">
	{#each figs as f (f.id)}
		<figure id={'fig-' + f.id}>
			<a
				class="shot"
				href="{base}/hw/{f.file}"
				target="_blank"
				rel="noopener noreferrer"
				title="在新标签页打开原图"
			>
				<img src="{base}/hw/{f.file}" alt={f.title} loading="lazy" />
			</a>
			<figcaption>
				<div class="head">
					<strong>{f.title}</strong>
					<span class="tag">{f.chip}</span>
				</div>
				<p>{f.what}</p>
				<p class="src">
					<span class="credit">{f.credit}</span>
					<a href={f.url} target="_blank" rel="noopener noreferrer">出处 ↗</a>
				</p>
			</figcaption>
		</figure>
	{/each}
</div>

{#if figs.length === 0}
	<p class="empty">这颗芯片还没有公开的架构图。</p>
{/if}

<style>
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(20rem, 1fr));
		gap: 1rem;
	}
	figure {
		margin: 0;
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		overflow: hidden;
		display: flex;
		flex-direction: column;
	}
	.shot {
		display: flex;
		align-items: center;
		justify-content: center;
		background: #f8fafc;
		border-bottom: 1px solid #f1f5f9;
		padding: 0.6rem;
		min-height: 14rem;
	}
	.shot img {
		width: 100%;
		max-height: 22rem;
		object-fit: contain;
	}
	figcaption {
		padding: 0.65rem 0.75rem 0.75rem;
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
	}
	.head {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.4rem;
	}
	strong {
		font-size: 0.8rem;
		color: #1e293b;
	}
	.tag {
		font-size: 0.64rem;
		color: #4338ca;
		background: #eef2ff;
		border-radius: 999px;
		padding: 0.1rem 0.45rem;
		white-space: nowrap;
	}
	p {
		margin: 0;
		font-size: 0.73rem;
		line-height: 1.6;
		color: #64748b;
	}
	.src {
		display: flex;
		justify-content: space-between;
		gap: 0.5rem;
		font-size: 0.66rem;
		color: #94a3b8;
	}
	.credit {
		flex: 1;
	}
	a {
		color: #6366f1;
		text-decoration: none;
		white-space: nowrap;
	}
	a:hover {
		text-decoration: underline;
	}
	.empty {
		color: #94a3b8;
		font-size: 0.76rem;
	}
</style>
