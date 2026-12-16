<script lang="ts">
	/**
	 * KDA · Kernel Design Agents 的一页流程说明。
	 *
	 * 这页回答：KDA 仓库真正写下来的工作循环是什么？
	 * （九步 Minimal Loop + 任务契约 + 证据与晋升 + 可选导出 + 知识来源）
	 * wishlist 只是社区需求入口，不是 KDA 优化流程的一部分，页面只留一句说明。
	 *
	 * 口径来自 NVlabs/kda 仓库的 main / pages / wishlist 分支：
	 * 每一处结论都能指回 main 的 docs/agent-flow.md、prompts/basic-flow.md、
	 * docs/huggingface-export.md，wishlist 入口只指回 pages 与 wishlist 的说明；
	 * 文档没写的失败模式就不编。
	 */
	import TopNav from '$lib/components/common/TopNav.svelte';
	import AgentSwitch from '$lib/components/common/AgentSwitch.svelte';
	import Poster from '$lib/components/common/Poster.svelte';
	import { KDA_POSTER } from '$lib/arch/posters/kda';
	import FigKdaFlow from '$lib/kda/figs/FigKdaFlow.svelte';
	import FigKdaContract from '$lib/kda/figs/FigKdaContract.svelte';
	import FigKdaProof from '$lib/kda/figs/FigKdaProof.svelte';
	import FigKdaExport from '$lib/kda/figs/FigKdaExport.svelte';
	import FigKdaKnowledge from '$lib/kda/figs/FigKdaKnowledge.svelte';
	import { fly } from 'svelte/transition';
	import { tick } from 'svelte';

	/** 总图上被点开的那一步；为空时下面的分步骤不占版面（点击才展示） */
	let part = $state<string | null>(null);

	/** 五节分步骤：编号、按钮文字、节标题与一句话说明；id 与总图 drill 一一对应 */
	const SECTIONS = [
		{
			id: 'kda-flow',
			num: '①',
			label: '九步循环',
			title: '九步循环（Minimal Loop）：仓库文档和提示词两份流程并排',
			desc: 'docs/agent-flow.md 的最小循环（Minimal Loop）九步，和 prompts/basic-flow.md 里的工作流程与任务契约放在一起看：草稿、计划、候选、校验、指标、证据都不能省。'
		},
		{
			id: 'kda-contract',
			num: '②',
			label: '任务契约',
			title: '任务契约（Task Contract）：仓库列 7 项，提示词模板 8 行',
			desc: '两份清单不是一一对应：仓库有「输入与输出」，提示词模板有「任务名」；其余字段逐项对照两边清单与措辞差别。'
		},
		{
			id: 'kda-proof',
			num: '③',
			label: '记录与晋升',
			title: '证据与晋升：六个文件、三种决定、一条晋升规则',
			desc: '证据记录（Evidence Records）的六个文件；最小循环第 8 步的保留（keep）、再改（revise）、拒绝（reject）；晋升规则（Promotion Rule），以及「拒绝也要写明原因」。'
		},
		{
			id: 'kda-export',
			num: '④',
			label: '导出内核',
			title: '导出内核（HF kernel）：通过校验之后的可选出口',
			desc: 'docs/huggingface-export.md：只导出通过校验命令（validation command）的 CuTe-DSL 候选；导出（export）和发布（publish / upload）是两件事，中间必须先做本地验证。'
		},
		{
			id: 'kda-knowledge',
			num: '⑤',
			label: '知识从哪来',
			title: '知识从哪来：四类来源、固定版本和证据边界',
			desc: 'KDA 用到的知识分四类：自己仓库的文档与提示词、KernelWiki、ncu-report-skill、任务本地材料。外部技能用固定版本（pin）装进 skills/；知识只做参考，能不能晋升仍看任务契约和本任务留下的证据记录。'
		}
	];
	const cur = $derived(SECTIONS.find((s) => s.id === part) ?? null);

	/** 点开 / 收起：同一节再点一次收起；不点开时该节不展示 */
	async function pick(key: string) {
		part = part === key ? null : key;
		await tick();
		if (part === key) {
			document.getElementById(key)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
		}
	}
</script>

<svelte:head>
	<title>KDA · 九步循环与验证过的内核</title>
	<meta
		name="description"
		content="KDA（Kernel Design Agents）的流程说明：九步最小循环、任务契约两份清单、证据记录与晋升规则、可选的内核导出，以及仓库文档、KernelWiki、ncu-report-skill 与任务本地材料四类知识来源。社区在 wishlist 上提交 kernel 需求，KDA 从中选任务后进入优化循环。"
	/>
</svelte:head>

<div class="page">
	<TopNav active="kda" />
	<AgentSwitch active="kda" />

	<header class="header">
		<h1>KDA</h1>
		<p class="lead">
			KDA（Kernel Design Agents）是 NVIDIA 的<strong>CUDA 自动设计与优化流程</strong>（agentic CUDA system，能自己规划、写代码、验证和测性能的系统）：
			研究、实现、验证并迭代性能敏感的<strong>内核</strong>（kernel，GPU 上运行的并行计算函数）；每个请求交给它的是一份<strong>可测的任务说明</strong>（任务契约，task contract），而不是一个想法。
			社区在 wishlist 上提交 kernel 需求、看哪些 kernel 需要优化；KDA 从中选任务，然后按仓库写下的九步循环优化。
			本页把「循环怎么跑 → 什么算晋升 → 怎么导出 → 知识从哪来」用直白的话摆出来，下面五张图。
		</p>
	</header>

	<section class="card poster-card">
		<Poster
			spec={KDA_POSTER}
			active={part}
			pinned={false}
			caption="点带 ▶ 的框，在下面展开对应的图；虚线回边表示：一批候选被要求再改（revise）时，带着证据回到「写候选」那一步（必要时回到 ③ 改草稿）。"
			onpick={pick}
		/>
	</section>

	<nav class="jump" aria-label="分步骤">
		<span class="jump-label">下面有五张图（点开看）：</span>
		{#each SECTIONS as sc (sc.id)}
			<button
				class="j"
				class:on={part === sc.id}
				aria-pressed={part === sc.id}
				onclick={() => pick(sc.id)}
			>
				<span class="no">{sc.num}</span>{sc.label}
			</button>
		{/each}
		{#if part}
			<button class="j close" onclick={() => (part = null)}>收起</button>
		{/if}
	</nav>

	{#if cur}
		<section class="card sec" id={cur.id} in:fly={{ y: 10, duration: 220 }}>
			<div class="sec-head">
				<span class="num">{cur.num}</span>
				<div>
					<h2>{cur.title}</h2>
					<p>{cur.desc}</p>
				</div>
			</div>
			{#if cur.id === 'kda-flow'}
				<FigKdaFlow />
			{:else if cur.id === 'kda-contract'}
				<FigKdaContract />
			{:else if cur.id === 'kda-proof'}
				<FigKdaProof />
			{:else if cur.id === 'kda-export'}
				<FigKdaExport />
			{:else if cur.id === 'kda-knowledge'}
				<FigKdaKnowledge />
			{/if}
		</section>
	{:else}
		<p class="hint-empty">
			点图上带 <span class="dot">▶</span> 的框，或上面任一按钮，展开对应的图；不点开就不占版面。
		</p>
	{/if}

	<footer class="foot">
		<p>
			口径：流程来自 NVlabs/kda 仓库 main 的 docs/agent-flow.md（最小循环 / 任务契约 / 证据记录 /
			晋升规则）、prompts/basic-flow.md（任务契约模板 / 工作流程）与 docs/huggingface-export.md；
			wishlist 入口说明来自 pages 分支的项目页面与 wishlist 分支 README.md，不展开成流程。
		</p>
		<p>
			仓库说明自己是早期研究原型，还在活跃开发中。本页按文档原意改写成中文，不复述 benchmark 数字，
			也不替文档补「判错会怎样」这类它没写的失败模式。
		</p>
		<p>
			知识来源来自 NVlabs/kda 仓库的 README / CLAUDE.md / THIRD_PARTY_NOTICES.md、KernelWiki 的 README / SKILL
			与 ncu-report-skill 的 SKILL；2,179 个 PR、48 个 wiki 页与 2026-04-27 截止日期是 KDA main acdd793
			所钉版本的快照，会随上游刷新变化。
		</p>
	</footer>
</div>

<style>
	.page {
		max-width: 1240px;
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
		max-width: 68rem;
		font-size: 0.82rem;
		line-height: 1.75;
		color: #475569;
	}
	.lead strong {
		color: #1e293b;
	}
	.card {
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.9rem 1rem 1rem;
	}
	.poster-card {
		padding-bottom: 0.6rem;
	}
	.jump {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.45rem;
		margin: 0.9rem 0 0.2rem;
	}
	.jump-label {
		font-size: 0.68rem;
		color: #94a3b8;
		letter-spacing: 0.05em;
	}
	.j {
		display: inline-flex;
		align-items: center;
		gap: 0.32rem;
		font: inherit;
		font-size: 0.76rem;
		color: #334155;
		background: #fff;
		border: 1px solid #cbd5e1;
		border-radius: 0.45rem;
		padding: 0.3rem 0.7rem;
		cursor: pointer;
	}
	.j:hover {
		background: #eef2ff;
		border-color: #a5b4fc;
		color: #3730a3;
	}
	.j.on {
		background: #eef2ff;
		border-color: #818cf8;
		color: #3730a3;
		font-weight: 600;
		box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
	}
	.j .no {
		font-size: 0.7rem;
		font-weight: 700;
		color: #6366f1;
	}
	.j.close {
		border-style: solid;
		color: #94a3b8;
		background: #f8fafc;
	}
	.sec {
		margin-top: 1.1rem;
		scroll-margin-top: 0.6rem;
	}
	.hint-empty {
		margin: 1.1rem 0 0;
		font-size: 0.8rem;
		color: #64748b;
	}
	.dot {
		color: #6366f1;
		font-size: 0.66rem;
	}
	.sec-head {
		display: flex;
		gap: 0.7rem;
		align-items: flex-start;
		margin-bottom: 0.9rem;
	}
	.num {
		flex: none;
		width: 1.5rem;
		height: 1.5rem;
		display: grid;
		place-items: center;
		border-radius: 0.4rem;
		background: #eef2ff;
		color: #4338ca;
		font-size: 0.78rem;
		font-weight: 700;
	}
	h2 {
		margin: 0 0 0.3rem;
		font-size: 1rem;
		letter-spacing: -0.005em;
	}
	.sec-head p {
		margin: 0;
		max-width: 64rem;
		font-size: 0.76rem;
		line-height: 1.75;
		color: #64748b;
	}
	.foot {
		margin-top: 2.2rem;
		padding-top: 0.9rem;
		border-top: 1px solid #e2e8f0;
		font-size: 0.68rem;
		line-height: 1.8;
		color: #94a3b8;
	}
	.foot p {
		margin: 0 0 0.35rem;
	}
</style>
