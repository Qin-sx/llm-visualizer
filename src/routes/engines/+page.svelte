<script lang="ts">
	/**
	 * 引擎对比板块：一张总图当目录，下面是四条流程的完整画法。
	 *
	 * 这一页不换模型、也没有逐帧动画：读者要的是"三种引擎各自怎么走"，
	 * 而不是看某个算子被放大。所以版式是「总图 → 四张大图 → 对照表」的纵向阅读顺序，
	 * 每张图自带结论，滚一遍就看完。
	 */
	import TopNav from '$lib/components/common/TopNav.svelte';
	import Poster from '$lib/components/common/Poster.svelte';
	import { ENGINES_POSTER } from '$lib/arch/posters/engines';
	import { ENGINE_COMPARE } from '$lib/engines/registry';
	import FigCore from '$lib/engines/figs/FigCore.svelte';
	import FigDiff from '$lib/engines/figs/FigDiff.svelte';
	import FigOmni from '$lib/engines/figs/FigOmni.svelte';
	import FigTimeline from '$lib/engines/figs/FigTimeline.svelte';

	const poster = ENGINES_POSTER;
</script>

<main>
	<header>
		<div class="brand">
			<h1>引擎对比<span>Visualizer</span></h1>
			<p>先分清三个引擎各是什么，再分别看它们的流程</p>
		</div>
		<div class="hdr-right">
			<TopNav active="engines" />
			<div class="badge">教学缩放版 · 随机权重</div>
		</div>
	</header>

	<p class="lead">
		三种引擎不是三个并列框架，而是三层：<strong>A</strong> 和 <strong>B</strong> 是单模型引擎（一个进程跑一个模型），<strong
			>C</strong
		> 是把它们当 stage 串起来的编排层。下面先是三张卡的总览，再是四条流程的完整画法。
	</p>

	<Poster spec={poster} pinned={false} badge={false} caption="虚线框 = 同一结构重复多次；虚线引线 = 放大到右侧看细节。" />

	<!-- 总图只给骨架；四张大图把每条流程走完整 -->
	<section class="flows">
		<div class="flows-head">
			<h2>四个流程</h2>
			<p>上面三张卡只是骨架。这里把每条流程走完整：回边在哪里、代价落在哪里、和另外两条差在哪里。</p>
		</div>
		<FigCore />
		<FigDiff />
		<FigOmni />
		<FigTimeline />
	</section>

	<!-- 最后一屏：同一件事，三种答案 -->
	<section class="cmp">
		<div class="cmp-head">
			<h2>同一件事，三种答案</h2>
			<p>行是同一个问题，列是三种引擎的答法。</p>
		</div>
		<table>
			<thead>
				<tr>
					<th></th>
					<th><span class="k a">A</span> 单模型 · 逐 token</th>
					<th><span class="k b">B</span> 单模型 · 逐去噪步</th>
					<th><span class="k c">C</span> 多模型 · 多进程</th>
				</tr>
			</thead>
			<tbody>
				{#each ENGINE_COMPARE as row (row.key)}
					<tr>
						<th scope="row">{row.key}</th>
						<td>{row.core}</td>
						<td>{row.diff}</td>
						<td>{row.omni}</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</section>
</main>

<style>
	main {
		max-width: 1400px;
		margin: 0 auto;
		padding: 1.5rem 1.25rem 6rem;
		display: flex;
		flex-direction: column;
		gap: 1rem;
	}
	header {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: 1rem;
	}
	.brand h1 {
		margin: 0;
		font-size: 1.6rem;
		font-weight: 800;
		letter-spacing: -0.02em;
		color: #0f172a;
	}
	.brand h1 span {
		color: #4f46e5;
	}
	.brand p {
		margin: 0.2rem 0 0;
		font-size: 0.8rem;
		color: #64748b;
	}
	.hdr-right {
		display: flex;
		align-items: center;
		gap: 0.6rem;
	}
	.badge {
		padding: 0.2rem 0.55rem;
		border: 1px solid #e2e8f0;
		border-radius: 999px;
		background: #f8fafc;
		font-size: 0.7rem;
		color: #64748b;
	}
	.lead {
		margin: 0;
		font-size: 0.82rem;
		line-height: 1.7;
		color: #475569;
	}

	/* 四张大图：竖着排，每张自带白底卡片，滚到底刚好接上对照表 */
	.flows {
		display: flex;
		flex-direction: column;
		gap: 1rem;
		padding: 1rem 1.1rem 1.15rem;
		background: #f8fafc;
		border: 1px solid #e2e8f0;
		border-radius: 0.75rem;
	}
	.flows-head h2,
	.cmp-head h2 {
		margin: 0;
		font-size: 0.98rem;
		font-weight: 700;
		color: #0f172a;
	}
	.flows-head p {
		margin: 0.25rem 0 0.15rem;
		font-size: 0.8rem;
		line-height: 1.6;
		color: #64748b;
	}

	/* 最后一屏：三列对照，行是同一件事 */
	.cmp {
		display: flex;
		flex-direction: column;
		gap: 0.6rem;
		padding: 1rem 1.1rem 1.15rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.75rem;
	}
	.cmp-head p {
		margin: 0.25rem 0 0;
		font-size: 0.78rem;
		color: #64748b;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.78rem;
	}
	thead th {
		padding: 0.4rem 0.55rem;
		text-align: left;
		font-weight: 600;
		color: #475569;
		border-bottom: 1px solid #e2e8f0;
		white-space: nowrap;
	}
	tbody th {
		padding: 0.45rem 0.55rem;
		text-align: left;
		font-weight: 600;
		color: #64748b;
		border-bottom: 1px solid #f1f5f9;
		white-space: nowrap;
	}
	tbody td {
		padding: 0.45rem 0.55rem;
		color: #334155;
		line-height: 1.55;
		border-bottom: 1px solid #f1f5f9;
	}
	tbody tr:last-child th,
	tbody tr:last-child td {
		border-bottom: 0;
	}
	.k {
		display: inline-grid;
		place-items: center;
		width: 1.05rem;
		height: 1.05rem;
		margin-right: 0.3rem;
		border-radius: 0.25rem;
		font-size: 0.66rem;
		font-weight: 700;
		color: #ffffff;
	}
	.k.a {
		background: #6d94cc;
	}
	.k.b {
		background: #e09a3e;
	}
	.k.c {
		background: #d28c97;
	}
</style>
