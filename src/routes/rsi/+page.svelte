<script lang="ts">
	/**
	 * InferRSI（自进化循环） · 一页看完整条优化流程。
	 *
	 * 这页只回答一个问题：**一个 agent 怎么把一个项目一轮一轮改到「确实更好」**。
	 * 总图给骨架，下面六节各管一段，每节一张可步进的图：
	 *   流程骨架 → 一轮内部 → 判通过与收敛 → 留下什么 → 参照为什么会旧 → 知识从哪来。
	 *
	 * 口径：前五节是对一类「有评测、有预算、有冻结参照」的自动化优化系统的结构抽象，
	 * 不绑定具体实现；第六节回答「知识从哪来 / 每轮候选从哪选」，照 InferRSI 的
	 * 参考实现（skill_library / knowledge_find / ranking_policy）画，数量是它的当前快照。
	 */
	import TopNav from '$lib/components/common/TopNav.svelte';
	import AgentSwitch from '$lib/components/common/AgentSwitch.svelte';
	import Poster from '$lib/components/common/Poster.svelte';
	import { RSI_POSTER } from '$lib/arch/posters/rsi';
	import FigPipeline from '$lib/rsi/figs/FigPipeline.svelte';
	import FigRound from '$lib/rsi/figs/FigRound.svelte';
	import FigJudge from '$lib/rsi/figs/FigJudge.svelte';
	import FigLedger from '$lib/rsi/figs/FigLedger.svelte';
	import FigDrift from '$lib/rsi/figs/FigDrift.svelte';
	import FigKnowledge from '$lib/rsi/figs/FigKnowledge.svelte';
	import { fly } from 'svelte/transition';
	import { tick } from 'svelte';

	/** 总图上被点开的那一段；为空时下面的分步骤不占版面（点击才展示） */
	let part = $state<string | null>(null);

	/** 六节分步骤：编号、按钮文字、节标题与一句话说明 */
	const SECTIONS = [
		{
			id: 'pipeline',
			num: '①',
			label: '流程骨架',
			title: '流程骨架：七段，一次循环',
			desc: '前四段先弄清要改什么、把测量标准立起来；中间一段才是真正在试不同改法；最后两段负责证明新版本确实更好。整条流程是走一步看一步的贪心搜索：每轮只根据当前证据挑一处改，不保证全局最优。'
		},
		{
			id: 'round',
			num: '②',
			label: '一轮内部',
			title: '一轮内部：六步，任何一步不过就不往下走',
			desc: '进一轮前先核对说明有没有填齐；进来后先存下当前版本，再做静态检查，然后只跑候选这一边，最后判定并记录。'
		},
		{
			id: 'judge',
			num: '③',
			label: '怎么判通过',
			title: '怎么判通过：四道检查决定这轮算不算数',
			desc: '四道检查全过才算通过；时间和轮次上限决定还能不能继续试——到点就停，不凭感觉。'
		},
		{
			id: 'ledger',
			num: '④',
			label: '留下什么',
			title: '留下什么：一轮一个目录，一份记录写五栏',
			desc: '「当前最佳」是一条指向某个版本的记录，只有通过且更好才更新；交付是独立复测后的报告，不是最后一轮的现场读数。'
		},
		{
			id: 'drift',
			num: '⑤',
			label: '基准会变',
			title: '基准会变：同一条命令，隔几天数就变了',
			desc: '基线、对照版本（上一版，又称父本）、锚点（固定参照点）都是「某个时刻的机器状态」。基准要能重测；重测后的读数单独记一版，不能和旧版混着比。'
		},
		{
			id: 'knowledge',
			num: '⑥',
			label: '知识从哪来',
			title: '知识从哪来：条条有出处，候选靠搜索',
			desc: '知识库不是聊天记录：先有能追出处的来源和只读语料库，每轮知识候选由 find（搜索命令）按固定规则搜出；待测的优化候选由 agent 自己写。'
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

	function toCmp() {
		document.getElementById('cmp')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
	}

	/** 对照表：常见调优做法 vs 这条流程，差在哪一步 */
	const COMPARE = [
		{
			k: '问什么',
			naive: '「让它更快」，越笼统越省事',
			ours: '把目标拆成可测的量：指标、验收标准、不能碰的东西',
			why: '优化不可测，就等于让 agent 自由发挥'
		},
		{
			k: '比较基准',
			naive: '随手记住上次的数字',
			ours: '基线固定 + 对照版本（上一版，又称父本）随每次修改一起更新 + 基准能重测并记版本',
			why: '没有稳定分母，改没改好全靠感觉'
		},
		{
			k: '动谁',
			naive: '一次改一堆，一把梭',
			ours: '轮次上限 + 限定能改哪些地方 + 存下候选版本',
			why: '一次改多处的读数，归因不到任何一处'
		},
		{
			k: '怎么判',
			naive: '跑一遍，数字更好就算赢',
			ours: '先做静态预检（不跑代码，只扫编译/导入/启动）→ 只跑候选这一边 → 复测，三道检查都过才算通过',
			why: '一次噪声就能骗过「更好」'
		},
		{
			k: '什么时候停',
			naive: '改到不想改为止',
			ours: '轮次上限、时间上限、两种停轮方式，先到先停',
			why: '不设上限，改进会变成无限扩张'
		},
		{
			k: '留下什么',
			naive: '一句「改了哪」',
			ours: '每轮的目录、记录、当前最佳版本、独立复测后的报告',
			why: '没留下证据，结论就无法被复核'
		},
		{
			k: '知识从哪来',
			naive: '把历史经验 / 文档全塞进上下文',
			ours: '来源有固定版本 + 只读语料库；用 find（搜索命令）按固定规则检索排序，读的是固定版本（revision，版本号）',
			why: '有出处才可复现；搜到只是字词匹配，不等于适用'
		}
	];
</script>

<svelte:head>
	<title>InferRSI · 一个 agent 怎么把项目越改越好</title>
	<meta
		name="description"
		content="InferRSI 自动优化流程的结构图：访谈与冻结、基线与诊断、带预算的搜索轮次、四道检查、留下什么、基准会变和知识从哪来。"
	/>
</svelte:head>

<div class="page">
	<TopNav active="rsi" />
	<AgentSwitch active="rsi" />

	<header class="header">
		<h1>InferRSI</h1>
		<p class="lead">
			InferRSI 的流程里，同一个 agent（智能体）一边<strong>提假设</strong>、一边<strong>动手改</strong>、一边<strong>用测量证伪</strong>——
			直到预算用完，或者再也找不到更好的候选。整条流程只有七段，循环的部分只有中间那一段。
		</p>
	</header>

	<section class="card poster-card">
		<Poster
			spec={RSI_POSTER}
			active={part}
			pinned={false}
			caption="点带 ▶ 的框，在下面展开那一节；虚线回边 = 「还能更好」时带着证据回到诊断。"
			onpick={pick}
		/>
	</section>

	<nav class="jump" aria-label="分步骤">
		<span class="jump-label">下面的分步骤（点开看）：</span>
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
		<button class="j x" onclick={toCmp}>对照表</button>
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
			{#if cur.id === 'pipeline'}
				<FigPipeline />
			{:else if cur.id === 'round'}
				<FigRound />
			{:else if cur.id === 'judge'}
				<FigJudge />
			{:else if cur.id === 'ledger'}
				<FigLedger />
			{:else if cur.id === 'drift'}
				<FigDrift />
			{:else}
				<FigKnowledge />
			{/if}
		</section>
	{:else}
		<p class="hint-empty">
			点图上带 <span class="dot">▶</span> 的框，或上面任一按钮，展开对应的一步；不点开就不占版面。
		</p>
	{/if}

	<!-- 对照表 -->
	<section class="sec table-sec" id="cmp">
		<div class="sec-head">
			<span class="num">≡</span>
			<div>
				<h2>对照：常见调优 vs 这条流程</h2>
				<p>差别不在「用不用 agent」，在于每一步有没有把「凭什么相信」写进去。</p>
			</div>
		</div>
		<div class="table-wrap">
			<table>
				<thead>
					<tr>
						<th>环节</th>
						<th>常见调优</th>
						<th>这条流程</th>
						<th>差在哪</th>
					</tr>
				</thead>
				<tbody>
					{#each COMPARE as r (r.k)}
						<tr>
							<th scope="row">{r.k}</th>
							<td class="muted">{r.naive}</td>
							<td>{r.ours}</td>
							<td class="why">{r.why}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	</section>

	<footer class="foot">
		<p>
			口径：这张页讲的是结构，不是某一份实现。七段流程、三道检查、四道判据、两种停轮方式都是「形状」；
			具体的指标名、阈值、预算大小随项目而变。
		</p>
		<p>循环只发生在「诊断 → 搜索」之间：每轮结束要么拿到更优的候选，要么拿到一条能被下一轮诊断用的证据。</p>
		<p>
			第六节「知识从哪来」照 InferRSI 参考实现的代码画（技能库 skill_library / 知识检索 knowledge_find / 排序规则 ranking_policy），
			里面的 93 个 skill、48 条 record 等数量是该仓库当前快照，不是通用不变量。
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
		max-width: 66rem;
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
	.j.x {
		border-style: dashed;
	}
	.sec {
		margin-top: 1.1rem;
		scroll-margin-top: 0.6rem;
	}
	.table-sec {
		margin-top: 2.1rem;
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
		max-width: 62rem;
		font-size: 0.76rem;
		line-height: 1.75;
		color: #64748b;
	}
	.table-wrap {
		overflow-x: auto;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		background: #fff;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.74rem;
		line-height: 1.65;
	}
	th,
	td {
		text-align: left;
		vertical-align: top;
		padding: 0.55rem 0.7rem;
		border-bottom: 1px solid #eef2f6;
	}
	thead th {
		font-size: 0.68rem;
		font-weight: 600;
		color: #64748b;
		background: #f8fafc;
		white-space: nowrap;
	}
	tbody th {
		font-weight: 600;
		color: #1e293b;
		white-space: nowrap;
		width: 5.6rem;
	}
	tbody tr:last-child td,
	tbody tr:last-child th {
		border-bottom: none;
	}
	td {
		color: #334155;
	}
	td.muted {
		color: #94a3b8;
	}
	td.why {
		color: #6b7280;
		font-size: 0.7rem;
	}
	.foot {
		margin-top: 2.2rem;		padding-top: 0.9rem;
		border-top: 1px solid #e2e8f0;
		font-size: 0.68rem;
		line-height: 1.8;
		color: #94a3b8;
	}
	.foot p {
		margin: 0 0 0.35rem;
	}
	@media (max-width: 720px) {
		thead th:nth-child(2),
		td.muted {
			display: none;
		}
	}
</style>
