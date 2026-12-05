<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import { createMtpPlayer, cursorAt, type MtpCursor, type MtpPhase, type MtpPlayer, type MtpProgram } from '$lib/mtp/program';
	import TopNav from '$lib/components/common/TopNav.svelte';
	import Emph from '$lib/components/common/Emph.svelte';
	import PlayerBar from '$lib/components/common/Player.svelte';
	import InferDraft from '$lib/components/speculative/InferDraft.svelte';
	import InferVerify from '$lib/components/speculative/InferVerify.svelte';
	import StationDemo from '$lib/components/speculative/StationDemo.svelte';
	import StationDraft from '$lib/components/speculative/StationDraft.svelte';
	import TreeStage from '$lib/components/speculative/TreeStage.svelte';
	import LladaStage from '$lib/components/speculative/LladaStage.svelte';
	import DflashStage from '$lib/components/speculative/DflashStage.svelte';
	import DsparkStage from '$lib/components/speculative/DsparkStage.svelte';
	import CompareStage from '$lib/components/speculative/CompareStage.svelte';
	import {
		RUNGS,
		RUNGS_BY_ID,
		SEGS,
		REAL,
		buildLineageProgram,
		buildCompareProgram,
		type RungId
	} from '$lib/mtp/lineage';

	/**
	 * 投机解码的七站谱系 —— 从 EAGLE（2024.01）到 DSpark（2026.02）。
	 *
	 * 七站共用一副骨架（输入 → drafter → γ 个槽 → 验证 → 落地 → 账），真正变的只有
	 * 中间那段「起草形态」：串行链 / 草稿树 / 块并行 / 整块扩散。
	 *
	 * 这一页只有两件事：上面一行是「这一步在干嘛」，下面是图。
	 */
	let rungId = $state<RungId>('eagle');
	const rung = $derived(RUNGS_BY_ID[rungId]);
	const lineageProgram = $derived(buildLineageProgram(rung));

	/** compare：七站同屏（时间轨 + 注意力矩阵）；detail：单站展开 */
	const compareProgram = buildCompareProgram();
	let lineageMode = $state<'compare' | 'detail'>('compare');

	const ENTRY = 0;

	// svelte-ignore state_referenced_locally
	let cursor = $state<MtpCursor>(cursorAt(compareProgram.phases, ENTRY));
	let playing = $state(false);
	let speed = $state(1);
	let player: MtpPlayer | null = null;

	const activeProgram = $derived<MtpProgram>(
		lineageMode === 'compare' ? compareProgram : lineageProgram
	);

	$effect(() => {
		const prog = activeProgram;
		const pl = createMtpPlayer(
			prog,
			(c) => {
				cursor = c;
			},
			(ok) => {
				playing = ok;
			}
		);
		player = pl;
		pl.setSpeed(untrack(() => speed));
		pl.seekRatio(ENTRY / prog.totalMs);
		return () => {
			pl.destroy();
			player = null;
		};
	});

	const phases = $derived(activeProgram.phases);
	/** 换站时 cursor 可能还指着上一个程序的阶段号，这里夹一下再取 */
	const phaseIndex = $derived(Math.min(cursor.phaseIndex, phases.length - 1));
	const phase = $derived(phases[phaseIndex]);
	/** MTP 站那两张图复用现成的起草 / verify 组件，得把 phase id 映射回去 */
	const MTP_PHASE_MAP: Record<string, string> = {
		in: 'prefix',
		draft: 'fwd1',
		verify: 'verify',
		gain: 'speedup'
	};
	const mtpPhase = $derived<MtpPhase>({ ...phase, id: MTP_PHASE_MAP[phase.id] ?? phase.id });
	/**
	 * 这一步跟别的投机解码方式差在哪。
	 * 只写「和谁比、差在哪」——同一个问题七站给出的不同答案。
	 */
	const cmpNote = $derived(
		lineageMode === 'compare'
			? ''
			: rung.id === 'eagle'
				? '和 **EAGLE-2 / MTP** 比：这里 γ 个草稿要跑 γ 次前向，但每次都是**同一个头、同一份 KV**（只往右追加）；MTP 的草稿是严格的一条链（同一个模块连跑，第 k 个词必须等第 k−1 个算完），EAGLE-2 则把草稿铺成树、一次验多路。'
				: rung.id === 'eagle2'
					? '和 **EAGLE** 比：草稿从一条链变成一棵树 —— 扩展时一支变多支，再用 target 打分把没把握的剪掉；验证时整棵树一次前向就够（tree attention）。和 **MTP** 比：同样是同一组权重连跑多次，但草稿铺成一棵树，不是一条链。'
					: rung.id === 'mtp'
						? '和 **EAGLE 系列**比，差在三处：\n① **从哪来** —— MTP 的模块**跟着预训练一起长出来**（DeepSeek-V3 只训了一个 nextn 模块，`num_nextn_predict_layers = 1`）；EAGLE / EAGLE-2 / EAGLE-3 是事后**另训一个起草头**。\n② **吃什么** —— 上一深度的 `h` 与下一个词的 `Emb` 各自 RMSNorm 后拼接，再经 `2d → d` 的融合投影压回 `d`；EAGLE 的输入是 `[h, Emb(t)]`，形状同构，但这里喂的是**自己上一深度**的 `h`。\n③ **一个还是多个** —— 推理时同一个模块连跑 γ 次、每步只追加一格；只有 checkpoint 训了多层 nextn，才会每步换一个模块、各带一份 KV。'
						: rung.id === 'eagle3'
							? '用的是**和 EAGLE-2 同一棵草稿树**，差别全在「② 头里怎么算」：输入从「主干最后一层 h⁰」换成「浅 8 / 中 16 / 深 32 三层融合」，训练目标从「猜下一步的特征」换成「直接预测 token」。头更准 → 接受率更高 → 树也敢更深（评测里 6 → 8），这是它把上限抬到 6.5× 的来源。'
							: rung.id === 'llada'
								? '和其余六站根本不同：它**没有草稿、也没有那一次验证** —— 整块位置在 T 步里去噪，边填边改；快慢靠阈值（S / Q 两个模式）调，不靠接受率。'
								: rung.id === 'dflash'
									? '和 **EAGLE-3** 比：EAGLE-3 把 target 特征拼在输入端，层一深就被稀释；DFlash 把 context 特征**注入每一层的 K/V**，所以敢用 5 层、一次前向出整块。和 **DSpark** 比：DFlash 块内双向、硬出整块；DSpark 多一道 Markov 修正与 confidence 截断。'
									: '和 **DFlash** 比：同样一次前向铺满整块，但 DSpark 多两件东西 —— **Markov 头**按前一格定下的词修正分布、**confidence** 逐格自评，低于阈值的不送验（5 个位置只验 4 个）。和 **MTP** 比：MTP 是严格链式、一个模块一次押一个词；这里是独立的 3 层 drafter，一次铺满整块。'
	);

	const progress = $derived(cursor.progress);
	const overall = $derived((phase.startMs + progress * phase.durationMs) / activeProgram.totalMs);

	const stepLabel = $derived(
		`第 ${phaseIndex + 1} / ${phases.length} 步 · ${phase.title.replace(/^[①-④]\s*/, '')}`
	);

	function seekTo(p: MtpPhase) {
		player?.seekRatio(p.startMs / activeProgram.totalMs);
	}

	// 深链：/speculative?rung=eagle3 直接站到那一站（把某一段发给别人看）
	onMount(() => {
		const q = new URLSearchParams(location.search).get('rung');
		if (q && RUNGS.some((r) => r.id === q)) {
			rungId = q as RungId;
			lineageMode = 'detail';
		}
	});

	/** 沿谱系条换一站：停播，从这一站的第 0 步重走 */
	function pickRung(id: RungId) {
		player?.pause();
		playing = false;
		rungId = id;
		lineageMode = 'detail';
	}

	function pickMode(m: 'compare' | 'detail') {
		if (m === lineageMode) return;
		player?.pause();
		playing = false;
		lineageMode = m;
	}

	/** 图上手拖 / 站内开关 → 跳到当前这条时间轴上的对应位置 */
	function seekPhase(id: string, r: number) {
		const prog = activeProgram;
		const p = prog.phases.find((x) => x.id === id);
		if (!p) return;
		player?.pause();
		playing = false;
		player?.seekRatio((p.startMs + r * p.durationMs) / prog.totalMs);
	}
</script>

<svelte:head>
	<title>投机解码 · 从 EAGLE 到 DSpark 的七站谱系 — LLM Visualizer</title>
	<meta
		name="description"
		content="把 EAGLE、EAGLE-2、MTP、EAGLE-3、LLaDA2.1、DFlash、DSpark 按演变顺序排成一条谱系：串行草稿链 → 草稿树 → 块并行 → 整块扩散，七站共用一副骨架，含各篇论文链接。"
	/>
</svelte:head>

<main>
	<header>
		<div class="brand">
			<h1>LLM<span>Visualizer</span></h1>
			<p>投机解码 · 从 EAGLE 到 DSpark 的七站谱系</p>
		</div>
		<div class="hdr-right">
			<TopNav active="speculative" />
			<div class="badge">示意版 · 随机权重</div>
		</div>
	</header>

	<section class="lead">
		<p>
			七个方案排成一条线 ——
			<a class="paper-inline" href="https://arxiv.org/abs/2401.15077" target="_blank" rel="noreferrer">EAGLE</a>（2024.01）→
			<a class="paper-inline" href="https://arxiv.org/abs/2406.16858" target="_blank" rel="noreferrer">EAGLE-2</a>（2024.06）→
			MTP（2024.12）→
			<a class="paper-inline" href="https://arxiv.org/abs/2503.01840" target="_blank" rel="noreferrer">EAGLE-3</a>（2025.03）→
			<a class="paper-inline" href="https://arxiv.org/abs/2602.08676" target="_blank" rel="noreferrer">LLaDA2.1</a>（2026.02）→
			<a class="paper-inline" href="https://arxiv.org/abs/2602.06036" target="_blank" rel="noreferrer">DFlash</a>（2026.02）→ DSpark（2026.02）。
			这七个方案其实在答同一个问题：一次前向怎么多给出几个 token。
			EAGLE 先把草稿做准，从猜特征改成直接猜 token，这条路 EAGLE-3 走到了头；
			EAGLE-2 在旁边开了另一条，草稿从一条链长成一棵树，一次押多个分支。
			MTP 把多 token 预测写进预训练目标，每个深度多挂一个头，代价是每层各有自己的参数和 KV。
			DFlash、DSpark 换到做快这条线，不再一个词一个词地起草，一次前向铺满一整块。
			LLaDA2.1 最彻底，它不要草稿：整块扩散，边填边改。
		</p>
		<p class="dim">
			上面一行是<b>这一步在干嘛</b>，下面一行点<b>站名</b>就展开那一站的完整过程（输入 → 起草 → 验证 → 账），
			点图上的「看这一站 →」也一样；图上的进度条可以拖着走，也可以按 ▶ 让它自己播。
		</p>
	</section>

	<section class="stage">
		<div class="nowbar">
			<span class="now-no">{phaseIndex + 1}</span>
			<b class="now-t">{phase.title.replace(/^[①-④]\s*/, '')}</b>
			<span class="now-h">{phase.hint}</span>
		</div>

		<nav class="rail" aria-label="谱系">
			{#each RUNGS as r (r.id)}
				<button
					class="rung"
					class:on={r.id === rungId}
					aria-current={r.id === rungId}
					onclick={() => pickRung(r.id)}
					title={r.name}
				>
					<span class="ry">{r.year}</span>
					<span class="rn">{r.short}</span>
				</button>
			{/each}
		</nav>

		{#if lineageMode === 'compare'}
			<CompareStage {progress} phaseId={phase.id} onpick={pickRung} onSeekPhase={seekPhase} />
			<div class="shapes">
				<span class="shape-note">
					七站同屏 · 上排看「要等几段」，下排看「谁能看见谁」，点站名或「看这一站 →」进单站
				</span>
				<span class="real-note">
					矩阵里左边 4 列是「已落地的前缀」，真实是整段提示（几百到几千个 token）；右边 4 列才是这一轮要起草的 4 个位置。
				</span>
			</div>
		{:else}
			<div class="figs">
				<section class="fig" class:on={phase.id === 'draft'}>
					<header class="fig-hd">
						<span class="fig-no">①</span>
						<div>
							<h3>
								{#if rung.id === 'mtp'}
									起草：<b class="em">γ 个草稿 = γ 次前向</b>，每次换一套权重与 KV
								{:else if rung.mode === 'tree'}
									起草：一棵<b class="em">动态草稿树</b> —— 扩展、剪枝，整棵一次验
								{:else if rung.id === 'eagle3'}
									起草：<b class="em">同一棵动态草稿树</b>（EAGLE-2 同款），换的是头里怎么算
								{:else if rung.mode === 'diffusion'}
									去噪：一块 <b class="em">γ 个位置</b>，T 步里挨个定下来、还能回头改
								{:else if rung.mode === 'block'}
									起草：<b class="em">一次前向</b>，整块 γ 个位置一起出
								{:else}
									起草：<b class="em">γ 个草稿 = γ 次轻量前向</b>，同一个头连跑，KV 一路追加
								{/if}
							</h3>
							<p>{rung.draftSub}</p>
						</div>
					</header>
					{#if rung.id === 'mtp'}
						<InferDraft phase={mtpPhase} {progress} starts={[1, 6]} />
					{:else if rung.mode === 'tree'}
						<TreeStage {rung} {phase} {progress} />
					{:else if rung.id === 'eagle3'}
						<TreeStage variant="eagle3" {rung} {phase} {progress} />
					{:else if rung.id === 'llada'}
						<LladaStage {rung} {phase} {progress} onseek={seekPhase} />
					{:else if rung.id === 'dflash'}
						<DflashStage {rung} {phase} {progress} />
					{:else if rung.id === 'dspark'}
						<DsparkStage {rung} {phase} {progress} />
					{:else}
						<StationDraft {rung} {phase} {progress} />
					{/if}
				</section>

				<section class="fig" class:on={phase.id === 'verify'}>
					<header class="fig-hd">
						<span class="fig-no">②</span>
						<div>
							<h3>
								verify：
								{#if rung.mode === 'diffusion'}
									没有这一步
								{:else if rung.mode === 'block'}
									1 个 batch，整块一次验完
								{:else if rung.mode === 'tree'}
									<b class="em">{SEGS[rung.id].b} 层</b>，每层递交一次，整棵树一次算完
								{:else}
									<b class="em">{SEGS[rung.id].b} 个 batch</b>，第 k 个比第 k−1 个多一个 token
								{/if}
							</h3>
							<p>{rung.verifySub}</p>
						</div>
					</header>
					{#if rung.id === 'mtp'}
						<InferVerify phase={mtpPhase} {progress} />
					{:else}
						<StationDemo {rung} {phase} {progress} which="verify" />
					{/if}
				</section>
			</div>
			<div class="shapes">
				<span class="shape-note">{rung.name} · {rung.tagline}</span>
				<button class="backlink" onclick={() => pickMode('compare')}>← 回到七站对照</button>
			</div>
			<p class="real-note">{REAL[rung.id]}</p>
		{/if}

		<section class="explain" class:solo={!cmpNote} aria-label="这一步的说明">
			<div class="ex-main">
				<p class="ex-k">这一步在做什么</p>
				<h3 class="ex-t">{phase.title}</h3>
				<p class="ex-h">{phase.hint}</p>
				<ul class="ex-list">
					{#each phase.detail as d (d)}
						<li><Emph text={d} /></li>
					{/each}
				</ul>
			</div>

			{#if cmpNote}
				<div class="ex-side">
					<p class="ex-k ex-k-alt">和其他投机解码方式比</p>
					<p class="ex-cmp"><Emph text={cmpNote} /></p>
					<div class="ex-gain">
						<span class="eg-k">加速</span>
						<b class="eg-v">{rung.gain}</b>
						<span class="eg-s">{rung.gainSub}</span>
					</div>
				</div>
			{/if}
		</section>
	</section>

	<footer>
		<PlayerBar
			{playing}
			progress={overall}
			stepIndex={cursor.phaseIndex}
			stepCount={phases.length}
			{stepLabel}
			{speed}
			hint={`按阶段跳转 · 当前站在 ${rung.short}`}
			onToggle={() => player?.toggle()}
			onPrev={() => player?.prevPhase()}
			onNext={() => player?.nextPhase()}
			onRestart={() => player?.restart()}
			onSeek={(r) => player?.seekRatio(r)}
			onSpeed={(v) => {
				speed = v;
				player?.setSpeed(v);
			}}
		/>
	</footer>
</main>

<style>
	main {
		max-width: 1240px;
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
	h1 {
		margin: 0;
		font-size: 1.6rem;
		font-weight: 800;
		letter-spacing: -0.02em;
		color: #1e293b;
	}
	h1 span {
		color: #4f46e5;
		margin-left: 0.25rem;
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
		font-size: 0.68rem;
		padding: 0.25rem 0.6rem;
		border-radius: 999px;
		background: #eef2ff;
		color: #4338ca;
		border: 1px solid #c7d2fe;
		white-space: nowrap;
	}
	.lead {
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		padding: 0.8rem 1rem;
	}
	.lead :global(a.paper-inline) {
		color: #4338ca;
		text-decoration: none;
		border-bottom: 1px solid #c7d2fe;
	}
	.lead :global(a.paper-inline:hover) {
		border-bottom-color: #4338ca;
	}
	.lead p {
		margin: 0;
		font-size: 0.82rem;
		line-height: 1.75;
		color: #475569;
	}
	.lead p + p {
		margin-top: 0.45rem;
	}
	.lead b {
		color: #1e293b;
	}
	.dim {
		color: #94a3b8;
	}
	.stage {
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		padding: 0.5rem 0.6rem 0.6rem;
	}
	.shapes {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.4rem 0.9rem;
		padding: 0.5rem 0.4rem 0;
		border-top: 1px dashed #e2e8f0;
		margin-top: 0.2rem;
	}
	/* 示意值与真实值的对照 */
	.real-note {
		margin: 0.45rem 0 0;
		padding: 0.4rem 0.6rem;
		border-left: 2px solid #c7d2fe;
		background: #f8faff;
		border-radius: 0 0.35rem 0.35rem 0;
		font-size: 0.72rem;
		line-height: 1.65;
		color: #64748b;
	}

	/* 这一步在做什么 / 和其他方式比 —— 图下面那块说明 */
	.explain {
		display: grid;
		grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr);
		gap: 0.7rem;
		margin-top: 0.55rem;
	}
	.explain.solo {
		grid-template-columns: minmax(0, 1fr);
	}
	.ex-main,
	.ex-side {
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		padding: 0.55rem 0.75rem 0.6rem;
		background: #ffffff;
		min-width: 0;
	}
	.ex-side {
		background: #fafbff;
		border-color: #dbe3f5;
	}
	.ex-k {
		margin: 0 0 0.2rem;
		font-size: 0.66rem;
		font-weight: 700;
		letter-spacing: 0.04em;
		color: #64748b;
	}
	.ex-k-alt {
		color: #4338ca;
	}
	.ex-t {
		margin: 0;
		font-size: 0.86rem;
		font-weight: 700;
		color: #1e293b;
	}
	.ex-h {
		margin: 0.15rem 0 0;
		font-size: 0.74rem;
		color: #64748b;
	}
	.ex-list {
		margin: 0.45rem 0 0;
		padding: 0;
		list-style: none;
		display: flex;
		flex-direction: column;
		gap: 0.28rem;
	}
	.ex-list li {
		position: relative;
		padding-left: 0.75rem;
		font-size: 0.76rem;
		line-height: 1.65;
		color: #475569;
	}
	.ex-list li::before {
		content: '';
		position: absolute;
		left: 0.12rem;
		top: 0.62em;
		width: 4px;
		height: 4px;
		border-radius: 50%;
		background: #c7d2fe;
	}
	.ex-list :global(b) {
		color: #1e293b;
	}
	.ex-cmp {
		margin: 0;
		font-size: 0.76rem;
		line-height: 1.7;
		white-space: pre-line;
		color: #475569;
	}
	.ex-cmp :global(b) {
		color: #3730a3;
	}
	.ex-gain {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 0.35rem;
		margin-top: 0.5rem;
		padding-top: 0.45rem;
		border-top: 1px dashed #e2e8f0;
	}
	.eg-k {
		font-size: 0.66rem;
		color: #64748b;
	}
	.eg-v {
		font-size: 0.92rem;
		color: #4338ca;
		font-variant-numeric: tabular-nums;
	}
	.eg-s {
		font-size: 0.7rem;
		color: #94a3b8;
	}

	/* 单站详情：起草与 verify 两张图，各带自己的边框 */
	.figs {
		display: flex;
		flex-direction: column;
		gap: 0.7rem;
	}

	.fig {
		border: 1px solid #eef2f7;
		border-radius: 0.7rem;
		padding: 0.5rem 0.6rem 0.4rem;
		background: #ffffff;
		transition: border-color 0.18s ease, box-shadow 0.18s ease;
	}
	.fig-hd {
		display: flex;
		gap: 0.5rem;
		align-items: flex-start;
		padding: 0 0.15rem 0.25rem;
	}
	.fig-no {
		flex: none;
		width: 1.35rem;
		height: 1.35rem;
		border-radius: 50%;
		background: #eef2ff;
		color: #4338ca;
		font-size: 0.72rem;
		font-weight: 700;
		display: grid;
		place-items: center;
		margin-top: 0.1rem;
	}
	.fig-hd > div {
		flex: 1 1 auto;
		min-width: 0;
		text-align: left;
	}
	.fig-hd h3 {
		margin: 0;
		font-size: 0.82rem;
		font-weight: 700;
		color: #1e293b;
		line-height: 1.45;
	}
	.fig-hd .em {
		color: #4338ca;
	}
	.fig-hd p {
		margin: 0.15rem 0 0;
		font-size: 0.7rem;
		line-height: 1.6;
		color: #64748b;
	}
	.shape-note {
		margin-left: auto;
		font-size: 0.66rem;
		color: #94a3b8;
	}
	@media (max-width: 900px) {
	}
	footer {
		position: sticky;
		bottom: 0;
		z-index: 20;
		margin: 0 -1.25rem -6rem;
		padding: 0.5rem 1.25rem 0.75rem;
		background: linear-gradient(to top, #f1f5f9 55%, rgb(241 245 249 / 0));
	}
	.nowbar {
		position: sticky;
		top: 0;
		z-index: 6;
		display: flex;
		align-items: baseline;
		gap: 0.55rem;
		padding: 0.5rem 0.85rem;
		border: 1px solid #e2e8f0;
		border-left: 3px solid #4f46e5;
		border-radius: 0 10px 10px 0;
		background: linear-gradient(90deg, #f7f8ff, #ffffff);
	}
	.now-no {
		flex: none;
		width: 1.2rem;
		height: 1.2rem;
		display: grid;
		place-items: center;
		border-radius: 50%;
		background: #4f46e5;
		color: #fff;
		font-size: 0.68rem;
		font-weight: 700;
	}
	.now-t {
		flex: none;
		font-size: 0.86rem;
		color: #1e293b;
	}
	.now-h {
		flex: 1 1 auto;
		min-width: 0;
		font-size: 0.78rem;
		color: #64748b;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}

	.backlink {
		margin-left: 0.9rem;
		font-size: 0.7rem;
		color: #4f46e5;
		background: none;
		border: 0;
		cursor: pointer;
		padding: 0;
		font-family: inherit;
	}
	.backlink:hover {
		text-decoration: underline;
	}

	/* ── 谱系：七站条 + 单站图 ─────────────────────── */
	.rail {
		display: flex;
		margin: 0.35rem 0 0.5rem;
		padding-top: 0.65rem;
	}
	.rung {
		flex: 1 1 0;
		position: relative;
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.05rem;
		padding: 0.12rem 0.2rem 0.18rem;
		background: none;
		border: 0;
		border-radius: 0.4rem;
		cursor: pointer;
		font-family: inherit;
	}
	.rung::before {
		content: '';
		position: absolute;
		top: -0.22rem;
		left: 0;
		width: 100%;
		height: 1px;
		background: #dde5ee;
	}
	.rung::after {
		content: '';
		position: absolute;
		top: -0.47rem;
		left: 50%;
		width: 8px;
		height: 8px;
		margin-left: -4px;
		border-radius: 50%;
		background: #ffffff;
		border: 1.5px solid #cbd5e1;
		transition: border-color 140ms ease, background 140ms ease;
	}
	.rung.on::after {
		background: #4f46e5;
		border-color: #4f46e5;
		box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.14);
	}
	.rung:hover::after {
		border-color: #a5b4fc;
	}
	.rung:hover {
		background: #f8fafc;
	}
	.ry {
		font-size: 0.58rem;
		color: #94a3b8;
		letter-spacing: 0.03em;
	}
	.rn {
		font-size: 0.76rem;
		font-weight: 700;
		color: #64748b;
	}
	.rung.on .ry {
		color: #6366f1;
	}
	.rung.on .rn {
		color: #3730a3;
	}


</style>
