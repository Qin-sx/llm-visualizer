<script lang="ts">
	/**
	 * 引擎对比板块：总图当目录，下面按「族」展开，C 族再分出两张分图。
	 *
	 * 阅读顺序是三层：
	 *   总图（三张卡，A/B/C 各是什么）
	 *     → 三族各走一遍流程（A、B 各一张；C 是总图 + 两张可点开的分图）
	 *       → 跨引擎对齐（三条时间线同轴）+ 对照表
	 *
	 * C 族为什么要点开：它的流程比 A、B 长得多，全部平铺会把"它到底怎么转"
	 * 淹没在细节里。所以 C 只常驻一张总图，两张分图按需展开——点开才占版面。
	 */
	import { tick } from 'svelte';
	import { fly } from 'svelte/transition';
	import TopNav from '$lib/components/common/TopNav.svelte';
	import Poster from '$lib/components/common/Poster.svelte';
	import { ENGINES_POSTER } from '$lib/arch/posters/engines';
	import { ENGINE_COMPARE } from '$lib/engines/registry';
	import FigCore from '$lib/engines/figs/FigCore.svelte';
	import FigKvMap from '$lib/engines/figs/FigKvMap.svelte';
	import FigKvTree from '$lib/engines/figs/FigKvTree.svelte';
	import FigHiCache from '$lib/engines/figs/FigHiCache.svelte';
	import FigHiCacheExtra from '$lib/engines/figs/FigHiCacheExtra.svelte';
	import FigHisparse from '$lib/engines/figs/FigHisparse.svelte';
	import FigDiffStep from '$lib/engines/figs/FigDiffStep.svelte';
	import FigDiff from '$lib/engines/figs/FigDiff.svelte';
	import FigOmni from '$lib/engines/figs/FigOmni.svelte';
	import FigTimeline from '$lib/engines/figs/FigTimeline.svelte';
	import FigModes from '$lib/engines/figs/FigModes.svelte';
	import FigDetail from '$lib/engines/figs/FigDetail.svelte';
	import FigMilesIntro from '$lib/engines/figs/FigMilesIntro.svelte';
	import FigMilesLoop from '$lib/engines/figs/FigMilesLoop.svelte';
	import FigMilesTopo from '$lib/engines/figs/FigMilesTopo.svelte';
	import FigMilesRollout from '$lib/engines/figs/FigMilesRollout.svelte';
	import FigMilesGpu from '$lib/engines/figs/FigMilesGpu.svelte';
	import FigMilesFault from '$lib/engines/figs/FigMilesFault.svelte';

	const poster = ENGINES_POSTER;

	type Sub = 'modes' | 'detail';

	const SUBS: { id: Sub; no: string; name: string; desc: string }[] = [
		{ id: 'modes', no: 'C-1', name: '同一批 stage 有几种装法', desc: '声音转文字 / 文字转声音 / 声音对话 / 边听边说' },
		{ id: 'detail', no: 'C-2', name: '同一段对话，两种装法', desc: '谁先开口、被打断后谁要先跨过一个轮次边界' },
	];

	let sub = $state<Sub | null>(null);
	let subEl = $state<HTMLElement | null>(null);
	let cur = $derived(SUBS.find((s) => s.id === sub) ?? null);

	type MSub = 'loop' | 'topo' | 'rollout' | 'gpu' | 'fault';

	/** A 族的分图：主链路之外，只有「KV 存在哪」这一件值得单独画 */
	const ASUBS: { id: 'kv' | 'tree' | 'hicache' | 'hisparse'; no: string; name: string; desc: string }[] = [
		{ id: 'kv', no: 'A-1', name: 'KV 内存的一生', desc: '开池 → 发号 → 写表 → 释放 → 复用，八步走完' },
		{ id: 'tree', no: 'A-2', name: '前缀树：命中与按页驱逐', desc: '整页命中就借，不够用整页还' },
		{ id: 'hicache', no: 'A-3', name: 'HiCache：三级缓存与回填', desc: '复用够两次才备份 · 备份到齐即写盘' },
		{ id: 'hisparse', no: 'A-4', name: 'HiSparse：设备只留 top-k', desc: '主机放全量，换出不写回' }
	];

	let asub = $state<'kv' | 'tree' | 'hicache' | 'hisparse' | null>(null);
	let asubEl = $state<HTMLElement | null>(null);

	async function openA(next: 'kv' | 'tree' | 'hicache' | 'hisparse') {
		const same = asub === next;
		asub = same ? null : next;
		if (!same) {
			await tick();
			asubEl?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
		}
	}

	/** B 族的分图：主链路之外的「阶梯」和「一步内部」 */
	const BSUBS: { id: 'step'; no: string; name: string; desc: string }[] = [
		{ id: 'step', no: 'B-1', name: '噪声阶梯 + 每一步改什么', desc: 'T 档往下走，每档只挪一小步' }
	];

	let bsub = $state<'step' | null>(null);
	let bsubEl = $state<HTMLElement | null>(null);

	async function openB(next: 'step') {
		const same = bsub === next;
		bsub = same ? null : next;
		if (!same) {
			await tick();
			bsubEl?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
		}
	}

	const MSUBS: { id: MSub; no: string; name: string; desc: string }[] = [
		{ id: 'loop', no: 'M-1', name: '一轮里，时间是怎么排的', desc: '串行 / 单步预取 / 完全异步三种 driver' },
		{ id: 'topo', no: 'M-2', name: '谁在哪、占多少卡', desc: '三列拓扑 + 启动顺序 + 8+8 张卡的算例' },
		{ id: 'gpu', no: 'M-3', name: '卡怎么分、权重怎么搬', desc: '8 / 16 两个算例，一轮里三条轨道走两趟' },
		{ id: 'fault', no: 'M-4', name: '一个引擎挂了怎么办', desc: '摘路由 → 重启成新身份 → 等权重 → 接回' },
		{ id: 'rollout', no: 'M-5', name: '采样段内部怎么并行', desc: '按组提交、按空槽补位、打分与生成串行' },
	];

	let msub = $state<MSub | null>(null);
	let msubEl = $state<HTMLElement | null>(null);
	let mcur = $derived(MSUBS.find((s) => s.id === msub) ?? null);

	async function openM(next: MSub) {
		const same = msub === next;
		msub = same ? null : next;
		if (!same) {
			await tick();
			msubEl?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
		}
	}

	function go(id: string) {
		document.getElementById(id)?.scrollIntoView({ block: 'start', behavior: 'smooth' });
	}

	async function open(next: Sub) {
		const same = sub === next;
		sub = same ? null : next;
		if (!same) {
			await tick();
			subEl?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
		}
	}
</script>

<main>
	<header>
		<div class="brand">
			<h1>引擎对比<span>Visualizer</span></h1>
			<p>三个引擎各是什么，各自又怎么走一遍</p>
		</div>
		<div class="hdr-right">
			<TopNav active="engines" />
			<div class="badge">教学缩放版 · 随机权重</div>
		</div>
	</header>

	<p class="lead">
		三种引擎不是三个并列框架，而是三层：<strong>A</strong> 和 <strong>B</strong> 是单模型引擎（一个进程跑一个模型），<strong
			>C</strong
		> 是把它们当 stage 串起来的编排层。总图给出三者的位置，下面每一族走一遍。
	</p>

	<Poster spec={poster} pinned={false} badge={false} caption="虚线框 = 同一结构重复多次；虚线引线 = 放大到右侧看细节。" />

	<!-- 目录：总图上的三张卡，点一下就跳到对应那一族 -->
	<nav class="jump" aria-label="跳到某一族">
		<span class="jump-label">跳到哪里：</span>
		<button class="j" onclick={() => go('fam-a')}><span class="bb a">A</span>逐 token</button>
		<button class="j" onclick={() => go('fam-b')}><span class="bb b">B</span>逐去噪步</button>
		<button class="j" onclick={() => go('fam-c')}><span class="bb c">C</span>多进程编排</button>
		<button class="j x" onclick={() => go('sec-align')}>三条时间线对齐</button>
		<button class="j x" onclick={() => go('sec-cmp')}>对照表</button>
		<button class="j x" onclick={() => go('sec-mile')}>训练侧（延伸）</button>
	</nav>

	<!-- 第一层：三族，各自走一遍 -->
	<section class="flows">
		<div class="flows-head">
			<h2>分族看：每一族各自走一遍</h2>
			<p>A 一张主流程，另有四张「KV 内存的一生」「前缀树：命中与按页驱逐」「HiCache」「HiSparse」点开看；B 一张主流程 + 一张「噪声阶梯」点开看；C 的流程长得多，所以只常驻一张总图，两张分图点开再看。</p>
		</div>

		<!-- A 族 -->
		<div class="fam a" id="fam-a">
			<div class="fam-head">
				<span class="letter a">A</span>
				<div>
					<h3>一个模型 · 逐 token</h3>
					<p>一条主链路绕回来 N 次，每次只多出 1 个 token。</p>
				</div>
			</div>
			<FigCore />

			<div class="tabs a" role="group" aria-label="A 族的分图">
				{#each ASUBS as s (s.id)}
					<button class:on={asub === s.id} aria-pressed={asub === s.id} onclick={() => openA(s.id)}>
						<span class="no">{s.no}</span>{s.name}
					</button>
				{/each}
				{#if asub}
					<button class="close" onclick={() => (asub = null)}>收起</button>
				{/if}
			</div>

			<div bind:this={asubEl}>
				{#key asub}
					{#if asub}
						<div class="sub a" in:fly={{ y: 10, duration: 220 }}>
							<p class="sub-tag">
								<span class="chip a">{ASUBS.find((s) => s.id === asub)?.no}</span>{ASUBS.find(
									(s) => s.id === asub
								)?.name}<span class="dot">·</span>{ASUBS.find((s) => s.id === asub)?.desc}
							</p>
							{#if asub === 'kv'}
								<FigKvMap />
							{:else if asub === 'tree'}
								<FigKvTree />
							{:else if asub === 'hicache'}
								<FigHiCache />
								<FigHiCacheExtra />
							{:else}
								<FigHisparse />
							{/if}
						</div>
					{/if}
				{/key}
			</div>
		</div>

		<!-- B 族 -->
		<div class="fam b" id="fam-b">
			<div class="fam-head">
				<span class="letter b">B</span>
				<div>
					<h3>一个模型 · 逐去噪步</h3>
					<p>一条主链路绕回来 T 次，每次都把整张 latent 改重一点。</p>
				</div>
			</div>
			<FigDiff />

			<div class="tabs b" role="group" aria-label="B 族的分图">
				{#each BSUBS as s (s.id)}
					<button class:on={bsub === s.id} aria-pressed={bsub === s.id} onclick={() => openB(s.id)}>
						<span class="no">{s.no}</span>{s.name}
					</button>
				{/each}
				{#if bsub}
					<button class="close" onclick={() => (bsub = null)}>收起</button>
				{/if}
			</div>

			<div bind:this={bsubEl}>
				{#key bsub}
					{#if bsub}
						<div class="sub b" in:fly={{ y: 10, duration: 220 }}>
							<p class="sub-tag">
								<span class="chip b">B-1</span>噪声阶梯 + 每一步改什么<span class="dot">·</span>{BSUBS[0].desc}
							</p>
							<FigDiffStep />
						</div>
					{/if}
				{/key}
			</div>
		</div>

		<!-- C 族：总 + 分 -->
		<div class="fam c" id="fam-c">
			<div class="fam-head">
				<span class="letter c">C</span>
				<div>
					<h3>多模型 · 多进程（编排层）</h3>
					<p>一个请求跨几个进程；stage 之间只搬张量。总图是「一轮语音对话」，两张分图是它最容易混的两件事。</p>
				</div>
			</div>

			<FigOmni />

			<div class="tabs" role="group" aria-label="C 族的分图">
				{#each SUBS as s (s.id)}
					<button
						class:on={sub === s.id}
						aria-pressed={sub === s.id}
						onclick={() => open(s.id)}
					>
						<span class="no">{s.no}</span>{s.name}
					</button>
				{/each}
				{#if sub}
					<button class="close" onclick={() => (sub = null)}>收起</button>
				{/if}
			</div>

			<div bind:this={subEl}>
				{#key sub}
					{#if cur}
						<div class="sub" in:fly={{ y: 10, duration: 220 }}>
							<p class="sub-tag">
								<span class="chip c">{cur.no}</span>{cur.name}<span class="dot">·</span>{cur.desc}
							</p>
							{#if cur.id === 'modes'}
								<FigModes />
							{:else}
								<FigDetail />
							{/if}
						</div>
					{/if}
				{/key}
			</div>
		</div>
	</section>

	<!-- 第二层：跨引擎对齐，不属于任何一族 -->
	<section class="flows" id="sec-align">
		<div class="flows-head">
			<h2>跨引擎看：三条时间线放到一根轴上</h2>
			<p>上面三族各画各的；这一张把它们放进同一段时间，比的是「第一个结果多久出来」。</p>
		</div>
		<FigTimeline />
	</section>

	<!-- 最后一层：同一件事，三种答案 -->
	<section class="cmp" id="sec-cmp">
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

	<!-- 延伸：训练侧。三个引擎在真实系统里是被一个训练循环推着跑的 -->
	<section class="fam m" id="sec-mile">
		<div class="fam-head">
			<span class="letter m">M</span>
			<div>
				<h3>延伸 · 训练侧：强化学习怎么用 A</h3>
				<p>
					上面三个都是推理引擎，但强化学习后训练只用到其中一个：<strong>rollout 采样走 SGLang（A）</strong>，
					训练走 Megatron / FSDP 这类训练后端。B（扩散）和 C（多进程编排）都不在这条链上——
					这一节是 A 在真实系统里的用法，不是第四个引擎。
				</p>
			</div>
		</div>
		<FigMilesIntro />

		<div class="tabs m" role="group" aria-label="训练侧的分图">
			{#each MSUBS as s (s.id)}
				<button class:on={msub === s.id} aria-pressed={msub === s.id} onclick={() => openM(s.id)}>
					<span class="no">{s.no}</span>{s.name}
				</button>
			{/each}
			{#if msub}
				<button class="close" onclick={() => (msub = null)}>收起</button>
			{/if}
		</div>

		<div bind:this={msubEl}>
			{#key msub}
				{#if mcur}
					<div class="sub m" in:fly={{ y: 10, duration: 220 }}>
						<p class="sub-tag">
							<span class="chip m">{mcur.no}</span>{mcur.name}<span class="dot">·</span>{mcur.desc}
						</p>
						{#if mcur.id === 'loop'}
							<FigMilesLoop />
						{:else if mcur.id === 'topo'}
							<FigMilesTopo />
						{:else if mcur.id === 'rollout'}
							<FigMilesRollout />
						{:else if mcur.id === 'gpu'}
							<FigMilesGpu />
						{:else}
							<FigMilesFault />
						{/if}
					</div>
				{/if}
			{/key}
		</div>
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

	/* 目录：总图下面一排，点一下平滑滚到那一族 */
	.jump {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.45rem;
		margin-top: -0.2rem;
	}
	.jump-label {
		font-size: 0.76rem;
		color: #94a3b8;
	}
	.jump button.j {
		flex: none;
		white-space: nowrap;
		display: inline-flex;
		align-items: center;
		gap: 0.35rem;
		padding: 0.26rem 0.66rem;
		border: 1px solid #e2e8f0;
		border-radius: 999px;
		background: #ffffff;
		font-size: 0.78rem;
		color: #475569;
		cursor: pointer;
	}
	.jump button.j:hover {
		border-color: #94a3b8;
		color: #0f172a;
	}
	.jump .bb {
		display: inline-grid;
		place-items: center;
		width: 1.05rem;
		height: 1.05rem;
		border-radius: 0.25rem;
		font-size: 0.66rem;
		font-weight: 800;
		color: #ffffff;
	}
	.jump .bb.a {
		background: #6d94cc;
	}
	.jump .bb.b {
		background: #e09a3e;
	}
	.jump .bb.c {
		background: #d28c97;
	}
	.jump button.j.x {
		color: #94a3b8;
	}

	.flows {
		display: flex;
		flex-direction: column;
		gap: 0.9rem;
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

	/* 一族 = 一个白底块，左边一条色条，颜色与总图上的字母一致 */
	.fam {
		position: relative;
		display: flex;
		flex-direction: column;
		gap: 0.7rem;
		padding: 0.85rem 0.95rem 0.95rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.75rem;
	}
	.fam::before {
		content: '';
		position: absolute;
		left: 0;
		top: 0.85rem;
		bottom: 0.95rem;
		width: 3px;
		border-radius: 0 3px 3px 0;
	}
	.fam.a::before {
		background: #6d94cc;
	}
	.fam.b::before {
		background: #e09a3e;
	}
	.fam.c::before {
		background: #d28c97;
	}
	.fam.m::before {
		background: #79b565;
	}
	.fam.m {
		margin-top: 0.6rem;
	}
	.fam-head {
		display: flex;
		align-items: flex-start;
		gap: 0.6rem;
	}
	.fam-head h3 {
		margin: 0;
		font-size: 0.92rem;
		font-weight: 700;
		color: #0f172a;
	}
	.fam-head p {
		margin: 0.18rem 0 0;
		font-size: 0.78rem;
		line-height: 1.6;
		color: #64748b;
	}
	.letter {
		flex: none;
		display: grid;
		place-items: center;
		width: 1.5rem;
		height: 1.5rem;
		border-radius: 0.45rem;
		font-size: 0.78rem;
		font-weight: 800;
		color: #ffffff;
	}
	.letter.a {
		background: #6d94cc;
	}
	.letter.b {
		background: #e09a3e;
	}
	.letter.c {
		background: #d28c97;
	}
	.letter.m {
		background: #79b565;
	}

	/* C 族的分图入口：默认收起，点开才占版面 */
	.tabs {
		display: flex;
		flex-wrap: wrap;
		gap: 0.45rem;
		padding-top: 0.1rem;
	}
	.tabs button {
		display: inline-flex;
		align-items: center;
		gap: 0.4rem;
		padding: 0.28rem 0.7rem;
		border: 1px dashed #cbd5e1;
		border-radius: 999px;
		background: #f8fafc;
		font-size: 0.78rem;
		color: #475569;
		cursor: pointer;
	}
	.tabs button:hover {
		border-color: #94a3b8;
		color: #0f172a;
	}
	.tabs button.on {
		border-style: solid;
		border-color: #d28c97;
		background: #fff;
		color: #0f172a;
		box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
	}
	.tabs button.close {
		border-style: solid;
		border-color: #e2e8f0;
		background: #fff;
		color: #94a3b8;
	}
	.tabs .no {
		font-size: 0.68rem;
		font-weight: 700;
		color: #d28c97;
	}

	/* 展开的分图：左侧一条 C 色竖线，明确"这是 C 的一部分" */
	.sub {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
		padding-left: 0.75rem;
		border-left: 2px solid #f0c8ce;
	}
	.sub-tag {
		margin: 0;
		display: flex;
		align-items: center;
		flex-wrap: wrap;
		gap: 0.35rem;
		font-size: 0.78rem;
		color: #475569;
	}
	.sub-tag .dot {
		color: #cbd5e1;
	}
	.tabs.m button.on {
		border-color: #79b565;
	}
	.tabs.m .no {
		color: #5e9426;
	}
	.tabs.a button.on {
		border-color: #6d94cc;
	}
	.tabs.a .no {
		color: #4f7bb5;
	}
	.sub.a {
		border-left-color: #c3d5ee;
	}
	.tabs.b button.on {
		border-color: #e09a3e;
	}
	.tabs.b .no {
		color: #b8761f;
	}
	.sub.b {
		border-left-color: #f0d3ad;
	}
	.chip.b {
		background: #e09a3e;
	}
	.chip.a {
		background: #6d94cc;
	}
	.sub.m {
		border-left-color: #c9e0bd;
	}
	.chip {
		display: inline-grid;
		place-items: center;
		padding: 0.05rem 0.32rem;
		border-radius: 0.28rem;
		font-size: 0.68rem;
		font-weight: 700;
		color: #ffffff;
		background: #d28c97;
	}
	.chip.m {
		background: #79b565;
	}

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
