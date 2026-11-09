<script lang="ts">
	/**
	 * 硬件机制 · 第四板块。
	 *
	 * 这一页回答一个问题：**NVIDIA 与昇腾的架构差在哪**——存储阶梯有几级、一条 MMA 多大、
	 * 谁来搬数据。不跑注意力数学、不做分块算例、不预测性能。
	 *
	 * 页面最底下一节是原图与出处：图都来自官方（NVIDIA 博客 / Cornell / CANN / 950 白皮书）。
	 */
	import { onMount } from 'svelte';
	import TopNav from '$lib/components/common/TopNav.svelte';
	import ChipAnatomy from '$lib/components/hardware/ChipAnatomy.svelte';
	import ChipPicker from '$lib/components/hardware/ChipPicker.svelte';
	import SpecTable from '$lib/components/hardware/SpecTable.svelte';
	import FigureGallery from '$lib/components/hardware/FigureGallery.svelte';
	import ConfidenceBadge from '$lib/components/hardware/ConfidenceBadge.svelte';
	import { CHIPS, CHIP_ORDER, capOf, perCoreTFLOPS } from '$lib/hw/chips';
	import type { ChipId } from '$lib/hw/types';

	let chipId = $state<ChipId>('a100');

	const chip = $derived(CHIPS[chipId]);

	onMount(() => {
		const q = new URLSearchParams(window.location.search);
		const c = q.get('chip');
		if (c && (CHIP_ORDER as string[]).includes(c)) chipId = c as ChipId;
	});

	$effect(() => {
		const q = new URLSearchParams({ chip: chipId });
		history.replaceState(null, '', `${location.pathname}?${q}`);
	});

	const ISSUER: Record<string, string> = {
		warp: '一个 warp 发射',
		warpgroup: '一个 warpgroup（4 warp）发射',
		'cta-pair': '单线程发射、两个 CTA 协同',
		cube: '一条指令驱动阵列'
	};
</script>

<svelte:head>
	<title>硬件机制 · NVIDIA 与昇腾的架构差异</title>
	<meta
		name="description"
		content="A100 / H100 / B200 / 昇腾 910B / 昇腾 950 的存储阶梯、MMA 粒度与搬运方式对照，附官方架构原图与出处。"
	/>
</svelte:head>

<div class="page">
	<TopNav active="hardware" />

	<header class="header">
		<h1>硬件机制</h1>
		<p class="lead">
			同样一段 attention，NVIDIA 让你<strong>管线程与寄存器</strong>，昇腾让你<strong>管 Buffer 与搬运</strong>。
		</p>
	</header>

	<div class="controls">
		<div class="group">
			<span class="k">芯片</span>
			<ChipPicker value={chipId} onChange={(id) => (chipId = id)} />
		</div>
	</div>

	<section class="card">
		<div class="card-head">
			<h2>五代规格对照</h2>
			<span class="meta-text">点一列切换解剖台与结构图</span>
		</div>
		<SpecTable active={chipId} onpick={(id) => (chipId = id)} />
	</section>

	<div class="grid">
		<section class="card">
			<div class="card-head">
				<h2>解剖台 · {chip.short}</h2>
				<div class="meta">
					<span class="arch">{chip.family === 'nvidia' ? chip.archFamily.toUpperCase() : '达芬奇'}</span>
					<ConfidenceBadge level={chip.confidence} />
				</div>
			</div>
			<ChipAnatomy {chip} />
			{#if chip.note}
				<p class="note">{chip.note}</p>
			{/if}
		</section>

		<section class="card">
			<div class="card-head"><h2>三条差别</h2><span class="meta-text">{chip.name}</span></div>

			<dl class="diffs">
				<div>
					<dt>阶梯</dt>
					<dd>
						{#if chip.family === 'nvidia'}
							四级：HBM → L2 → smem/L1（{capOf(chip, 'smem')}KB）→ 寄存器{capOf(chip, 'tmem')
								? ` / TMEM ${capOf(chip, 'tmem')}KB`
								: ''}。softmax 就在寄存器里完成，中间结果不回显存。
						{:else}
							六级：HBM → L2 → L1（{capOf(chip, 'l1')}KB）→ L0A/L0B → Cube → L0C（{capOf(chip, 'l0c')}KB）→
							UB（{capOf(chip, 'ub')}KB）→ Vector。softmax 在 Vector 上做，S 要从 L0C 搬到 UB。
						{/if}
					</dd>
				</div>
				<div>
					<dt>一条指令</dt>
					<dd>
						<code>{chip.mma.name}</code>，{ISSUER[chip.mma.issuer]}。
						{#if chip.mma.note}{chip.mma.note}。{/if}
					</dd>
				</div>
				<div>
					<dt>搬运</dt>
					<dd>
						{#if chip.family === 'nvidia'}
							{#if chip.archFamily === 'sm80'}
								<code>cp.async</code> 双缓冲：warp 自己发拷贝，靠 <code>wait_group</code> 对齐。
							{:else if chip.archFamily === 'sm90'}
							TMA（<code>cp.async.bulk.tensor</code>）+ mbarrier：单线程发起整块搬运，consumer 用 <code>wgmma</code> 直接从 smem 取。
							{:else}
							TMA 进 smem、累加器在 TMEM：S/P 在 TMEM 两个 slot 里 ping-pong，寄存器不再是瓶颈。
							{/if}
						{:else}
							MTE2 搬进来、MTE3 搬出去，靠 flag/事件同步；Cube 与 Vector 是两个独立单元，
							可以按轮次错开——这也是「效率高不等于更快」那一节说的事。
						{/if}
					</dd>
				</div>
			</dl>

			<p class="verdict">{chip.feature}</p>

			<dl class="facts">
				<div><dt>单核峰值</dt><dd>{perCoreTFLOPS(chip).toFixed(1)} TFLOPS / {chip.coreLabel}</dd></div>
				<div><dt>精度口径</dt><dd>{chip.precisionLabel} dense</dd></div>
			</dl>

			<p class="src">
				数据：
				{#each chip.sources as s, i (s)}
					<a href={s} target="_blank" rel="noreferrer">[{i + 1}]</a>
				{/each}

			</p>
		</section>
	</div>

	<section class="figures card">
		<div class="fig-head">
			<h2>结构图 · {chip.short}</h2>
			<span class="meta-text">点图可打开原图</span>
		</div>
		<p class="fig-intro">
			各家自己的架构图，能看清「谁喂谁」的那一层。NVIDIA 公开到 SM，昇腾公开到 AI Core 与 Vector Core。
		</p>
		<FigureGallery {chip} />
	</section>

	<footer class="foot">
		<p>
			口径：峰值均为 FP16 / BF16 dense（整卡）；平衡点 = 整卡峰值 ÷ 带宽，单位 FLOP/B，与块大小无关。
			910B 取 B2 代表（24 AIC / 48 AIV、1.8GHz），950 取 950PR Server 版（32 AIC / 64 AIV）。
			标注「估算」的字段来自第三方整理，厂商未公开。
		</p>
	</footer>
</div>

<style>
	.page {
		max-width: 1180px;
		margin: 0 auto;
		padding: 0 1.2rem 3rem;
		color: #0f172a;
	}
	.header {
		margin: 1.1rem 0 0.9rem;
	}
	h1 {
		margin: 0 0 0.35rem;
		font-size: 1.45rem;
		letter-spacing: -0.01em;
	}
	.lead {
		margin: 0;
		max-width: 64rem;
		font-size: 0.82rem;
		line-height: 1.75;
		color: #475569;
	}
	.lead strong {
		color: #1e293b;
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 1.2rem;
		padding: 0.5rem 0 0.8rem;
		border-bottom: 1px solid #e2e8f0;
		margin-bottom: 1rem;
	}
	.group {
		display: flex;
		align-items: center;
		gap: 0.5rem;
	}
	.k {
		font-size: 0.68rem;
		color: #94a3b8;
		letter-spacing: 0.06em;
		text-transform: uppercase;
	}
	.card {
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.9rem 1rem 1rem;
	}
	.card-head {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.6rem;
		margin-bottom: 0.7rem;
	}
	h2 {
		margin: 0;
		font-size: 0.9rem;
	}
	.meta {
		display: flex;
		align-items: center;
		gap: 0.45rem;
	}
	.arch {
		font-size: 0.66rem;
		color: #64748b;
		letter-spacing: 0.05em;
	}
	.meta-text {
		font-size: 0.68rem;
		color: #94a3b8;
	}
	.grid {
		display: grid;
		grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
		gap: 1rem;
		margin: 1rem 0;
	}
	.diffs {
		margin: 0;
		display: flex;
		flex-direction: column;
		gap: 0.75rem;
	}
	.diffs div {
		display: grid;
		grid-template-columns: 3.6rem minmax(0, 1fr);
		gap: 0.6rem;
	}
	dt {
		font-size: 0.7rem;
		color: #94a3b8;
	}
	dd {
		margin: 0;
		font-size: 0.76rem;
		line-height: 1.7;
		color: #334155;
	}
	code {
		font-size: 0.72rem;
		background: #f1f5f9;
		padding: 0.05rem 0.25rem;
		border-radius: 4px;
	}
	.verdict {
		margin: 0.9rem 0 0;
		padding: 0.6rem 0.7rem;
		background: #eef2ff;
		border-left: 3px solid #6366f1;
		border-radius: 0.35rem;
		font-size: 0.78rem;
		line-height: 1.65;
		color: #312e81;
	}
	.facts {
		display: flex;
		gap: 1.4rem;
		margin: 0.75rem 0 0;
	}
	.facts dt {
		font-size: 0.66rem;
	}
	.facts dd {
		font-size: 0.78rem;
		font-weight: 600;
		color: #1e293b;
	}
	.note {
		margin: 0.6rem 0 0;
		font-size: 0.7rem;
		color: #94a3b8;
	}
	.src {
		margin: 0.7rem 0 0;
		font-size: 0.68rem;
		color: #94a3b8;
	}
	.src a {
		color: #6366f1;
		text-decoration: none;
	}
	.figures {
		margin-top: 1rem;
	}
	.fig-head {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.6rem;
		margin-bottom: 0.35rem;
	}
	.fig-intro {
		margin: 0 0 0.8rem;
		font-size: 0.74rem;
		line-height: 1.7;
		color: #64748b;
		max-width: 62rem;
	}
	.foot {
		margin-top: 2rem;
		padding-top: 0.9rem;
		border-top: 1px solid #e2e8f0;
		font-size: 0.68rem;
		line-height: 1.8;
		color: #94a3b8;
	}
	.foot p {
		margin: 0 0 0.35rem;
	}
	@media (max-width: 880px) {
		.grid {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
