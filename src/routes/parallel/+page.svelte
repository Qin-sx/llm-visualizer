<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import TopNav from '$lib/components/common/TopNav.svelte';
	import PlayerBar from '$lib/components/common/Player.svelte';
	import Poster from '$lib/components/common/Poster.svelte';
	import { allNodes } from '$lib/arch/layout';
	import { buildParallelPoster } from '$lib/arch/posters/parallel';
	import MoeFlowCanvas from '$lib/components/parallel/MoeFlowCanvas.svelte';
	import AttentionFlowCanvas from '$lib/components/parallel/AttentionFlowCanvas.svelte';
	import { PARALLEL_CFG, TP_CHOICES, type TpSize } from '$lib/parallel/config';
	import { buildAttentionTp } from '$lib/parallel/attention-tp';
	import { buildMoeTp } from '$lib/parallel/moe-tp';
	import {
		buildParallelProgram,
		cursorAt,
		type AttentionPhaseId,
		type MoePhaseId,
		type ParallelCursor,
		type ParallelKind,
		type ParallelPhaseId
	} from '$lib/parallel/program';
	import { createParallelPlayer, type ParallelPlayer } from '$lib/parallel/player';

	/**
	 * 并行机制：Attention / MoE 的 TP 切分。
	 *
	 * 上面一张**总图**，按 Megatron-LM 的画法：左边虚框是列并行（切权重，
	 * 每卡算一份），右边虚框是行并行（部分和相加）。图上每个框都挂着播放器的阶段 id，
	 * 播到哪一步，两张卡上对应的框就一起亮——图是"跟着讲"的，不是第二个入口。
	 *
	 * 下面才是**画布**：所有步骤都画在同一页里，底部播放条按阶段推进，画布只改变
	 * 各矩阵的揭示进度；宽度不够时横向滚动，不换行。
	 */
	const cfg = PARALLEL_CFG;

	let kind = $state<ParallelKind>('attention');
	let tp = $state<TpSize>(2);
	let speed = $state(1);
	let playing = $state(false);

	const attn = $derived(buildAttentionTp(cfg, tp));
	const moe = $derived(buildMoeTp(cfg, tp));
	const program = $derived(buildParallelProgram(kind, tp, cfg, attn, moe));

	// svelte-ignore state_referenced_locally
	let cursor = $state<ParallelCursor>(cursorAt(program.phases, 0));
	let player: ParallelPlayer | null = null;
	let pendingPhase = $state<string | null>(null);
	let pendingAt = $state<number | null>(null);

	onMount(() => {
		const q = new URLSearchParams(location.search);
		const k = q.get('kind');
		if (k === 'attention' || k === 'moe') kind = k;
		const t = Number(q.get('tp'));
		if ((TP_CHOICES as readonly number[]).includes(t)) tp = t as TpSize;
		pendingPhase = q.get('phase');
		const at = Number(q.get('at'));
		if (Number.isFinite(at) && at >= 0 && at <= 1) pendingAt = at;
	});

	// 切 TP / 板块时重建播放器，尽量停在同名阶段
	$effect(() => {
		const p = program;
		const keep = untrack(() => pendingPhase ?? cursor.phase.id);
		const pl = createParallelPlayer(
			p,
			(c) => {
				cursor = c;
			},
			(v) => {
				playing = v;
			}
		);
		player = pl;
		pl.setSpeed(untrack(() => speed));
		const target = p.phases.find((x) => x.id === keep) ?? p.phases[0];
		pl.seekPhase(target.id);
		const at = untrack(() => pendingAt);
		if (at !== null) {
			pl.seekRatio((target.startMs + at * target.durationMs) / Math.max(1, p.totalMs));
			pendingAt = null;
		}
		if (untrack(() => pendingPhase) !== null) pendingPhase = null;
		return () => pl.destroy();
	});

	$effect(() => {
		player?.setSpeed(speed);
	});

	const phase = $derived(cursor.phase);
	const p = $derived(cursor.progress);
	const overall = $derived(
		program.totalMs > 0 ? (phase.startMs + p * phase.durationMs) / program.totalMs : 0
	);
	const kindLabel = $derived(kind === 'attention' ? 'Attention TP' : 'MoE TP');
	const phaseHint = $derived(
		tp === 1 && (phase.id === 'all-reduce' || phase.id === 'moe-all-reduce')
			? 'TP=1：没有通信'
			: phase.hint
	);

	// ── 总图（arch poster）＋ 动画联动 ───────────────────────────
	/** 图跟着 kind / tp 重建：TP 度变了，lane 数就变了 */
	const poster = $derived(buildParallelPoster({ kind, tp, cfg }));

	/** 当前阶段代表的框：同一阶段在所有 lane 上的框会**一起**亮 */
	const litIds = $derived(
		allNodes(poster)
			.filter((n) => n.picks?.includes(phase.id))
			.map((n) => n.id)
	);

	/** 动画卡：点图上的框之后，把它滚进视野（图在上、动画在下，一屏放不下） */
	let stageEl = $state<HTMLElement>();
	let chartEl = $state<HTMLElement>();
	let flash = $state(false);
	let flashTimer: ReturnType<typeof setTimeout> | undefined;

	/**
	 * 图 → 动画：点流程图上的任一框，播放器跳到那一段并继续往下播。
	 * 图自己在上半屏、动画在下半屏，所以顺手把动画滚进来；已经在视野里就不动。
	 */
	function pickPhase(id: string) {
		const target = program.phases.find((x) => x.id === id);
		if (!target) return;
		player?.seekPhase(target.id);
		player?.play();
		flash = true;
		clearTimeout(flashTimer);
		flashTimer = setTimeout(() => (flash = false), 900);
		const el = stageEl;
		if (!el) return;
		const r = el.getBoundingClientRect();
		if (r.top < 0 || r.bottom > window.innerHeight - 96) {
			el.scrollIntoView({ behavior: 'smooth', block: 'start' });
		}
	}

	const posterCaption = $derived(
		'左边虚框 = 列并行：每张卡只拿到自己那一列权重，算出一个部分结果；右边虚框 = 行并行：' +
			'各卡再乘自己的行块，最后 g = all-reduce 把部分和加起来。' +
			`点任意框 → 下面的动画跳到那一步并继续播；反过来播放到哪一步，对应的框就亮。${
				tp === 1 ? 'TP=1 时没有通信，g 只是个恒等。' : '所以结果与单卡逐位相同。'
			}`
	);
</script>

<svelte:head>
	<meta
		name="description"
		content="sglang 风格的张量并行：Attention 的列并行/行并行与 MoE 专家内的 TP 切分，一页画完整条流程。"
	/>
</svelte:head>

<main>
	<header>
		<div class="brand">
			<h1>LLM<span>Visualizer</span></h1>
			<p>并行机制 · 同一层数学切到多张卡上：切在哪、通信什么、为什么结果一样</p>
		</div>
		<div class="hdr-right">
			<TopNav active="parallel" />
			<div class="badge">教学缩放版 · 随机权重</div>
		</div>
	</header>

	<section class="lead">
		<p>
			张量并行（TP）不是"把模型复制几份"，而是<b>把矩阵切开</b>：QKV 按头<b>列切</b>、
			O 投影按头拼接维<b>行切</b>，中间只需一次 all-reduce；MoE 则把<b>每个专家的中间维</b>切开，
			专家本身仍完整地留在每张卡上。两种机制各自<b>一页画完</b>，宽度不够时向右延伸。
		</p>
	</section>

	<section class="controls">
		<div class="seg">
			<button class:on={kind === 'attention'} onclick={() => (kind = 'attention')}>Attention TP</button>
			<button class:on={kind === 'moe'} onclick={() => (kind = 'moe')}>MoE TP</button>
		</div>

		<label>
			<span class="ctl">TP 度</span>
			<select bind:value={tp}>
				{#each TP_CHOICES as n (n)}
					<option value={n}>TP = {n}</option>
				{/each}
			</select>
		</label>

		<div class="field">
			<span class="ctl">语义</span>
			<span class="ro">MHA</span>
		</div>
		<div class="field" title="MLA 的 TP 规则不同，安排在 P2">
			<span class="ctl">MLA</span>
			<span class="ro muted">P2</span>
		</div>

		<div class="spacer"></div>
		<button class="ghost" onclick={() => player?.restart()}>↺ 从头开始</button>
	</section>

	<!--
		总图：每个框挂着 `ParallelPhase.id`，
		播放到那一步图上就亮；点框则反过来把播放器跳到那一步——图是索引，动画是正文。
	-->
	<section class="chart" bind:this={chartEl}>
		<Poster spec={poster} lit={litIds} onpick={pickPhase} badge={false} caption={posterCaption} />
	</section>

	<section class="card stage" class:flash bind:this={stageEl}>
		<div class="card-head">
			<h2>动画 · {kind === 'moe' ? 'MoE TP' : 'Attention TP'}</h2>
			<span class="sub">{phase.title} · {phaseHint}</span>
			<span class="spacer"></span>
			<button
				class="ghost replay"
				onclick={() => chartEl?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
				>↑ 回到总图</button
			>
			<button class="ghost replay" onclick={() => player?.restart()}>↺ 重播全流程</button>
		</div>
		<div class="progress"><div class="fill" style={`width:${p * 100}%`}></div></div>

		{#if kind === 'moe'}
			<MoeFlowCanvas trace={moe} {tp} stage={phase.id as MoePhaseId} progress={p} />
		{:else}
			<AttentionFlowCanvas trace={attn} {tp} stage={phase.id as AttentionPhaseId} progress={p} />
		{/if}
	</section>

	<footer class="hint">
		<span>
			尺寸：
			{#if kind === 'attention'}
				S = {cfg.seq_len} · d = {cfg.d_model} · H = {cfg.num_heads} · d_h = {cfg.head_dim}
			{:else}
				S = {cfg.seq_len} · d = {cfg.d_model} · E = {cfg.num_routed_experts} · top-k = {cfg.top_k}
				· mi = {cfg.moe_intermediate}
			{/if}
		</span>
		{#if kind === 'attention'}
			<span>规则对照 sglang：QKV 列并行 / O 行并行</span>
		{/if}
	</footer>

	<footer class="playbar">
		<PlayerBar
			{playing}
			progress={overall}
			stepIndex={cursor.phaseIndex}
			stepCount={program.phases.length}
			stepLabel={`第 ${cursor.phaseIndex + 1} / ${program.phases.length} 步 · ${phase.title}`}
			{speed}
			onToggle={() => player?.toggle()}
			onPrev={() => player?.prevPhase()}
			onNext={() => player?.nextPhase()}
			onRestart={() => player?.restart()}
			onSeek={(r) => player?.seekRatio(r)}
			onSpeed={(v) => (speed = v)}
			hint="所有步骤在同一页 · 从头/重播用右上角"
		/>
	</footer>
</main>

<style>
	main {
		max-width: 1240px;
		min-height: 100vh;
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
		flex-wrap: wrap;
		justify-content: flex-end;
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
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.7rem 0.9rem;
	}
	.lead p {
		margin: 0;
		font-size: 0.78rem;
		line-height: 1.65;
		color: #475569;
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.7rem;
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.55rem 0.75rem;
	}
	.controls label,
	.field {
		display: flex;
		align-items: center;
		gap: 0.35rem;
	}
	.ctl {
		font-size: 0.66rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.ro {
		font-size: 0.68rem;
		color: #334155;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.ro.muted {
		color: #cbd5e1;
	}
	select {
		font-size: 0.68rem;
		padding: 0.16rem 0.3rem;
		border: 1px solid #cbd5e1;
		border-radius: 0.35rem;
		background: #fff;
		color: #334155;
	}
	.seg {
		display: inline-flex;
		padding: 2px;
		border: 1px solid #e2e8f0;
		border-radius: 999px;
		background: #f8fafc;
	}
	.seg button {
		padding: 0.22rem 0.65rem;
		border: 0;
		border-radius: 999px;
		background: transparent;
		font-size: 0.7rem;
		color: #64748b;
		cursor: pointer;
	}
	.seg button.on {
		background: #fff;
		color: #3730a3;
		font-weight: 600;
		box-shadow: 0 1px 2px rgb(15 23 42 / 0.08);
	}
	.ghost {
		padding: 0.22rem 0.5rem;
		border: 1px solid #e2e8f0;
		border-radius: 0.35rem;
		background: #fff;
		font-size: 0.66rem;
		color: #475569;
		cursor: pointer;
		white-space: nowrap;
	}
	.ghost:hover {
		border-color: #a5b4fc;
		color: #4338ca;
	}
	.spacer {
		flex: 1;
	}
	/* 总图：与模型页同一套盒子（白底 + 边框），poster 自己再画一层画布 */
	.chart {
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.75rem 0.85rem 0.5rem;
	}
	.card {
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.85rem 0.95rem;
	}
	/* 点图跳过来时卡片自己闪一下，免得"跳了但没注意" */
	.stage {
		scroll-margin-top: 0.75rem;
	}
	.stage.flash {
		animation: landed 0.9s ease-out;
	}
	@keyframes landed {
		0% {
			box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.35);
			border-color: #818cf8;
		}
		100% {
			box-shadow: 0 0 0 0 rgba(79, 70, 229, 0);
		}
	}
	.card-head {
		display: flex;
		align-items: baseline;
		gap: 0.6rem;
		flex-wrap: wrap;
	}
	.card-head h2 {
		margin: 0;
		font-size: 0.98rem;
		color: #1e293b;
	}
	.sub {
		font-size: 0.66rem;
		color: #94a3b8;
	}
	.replay {
		margin-left: auto;
	}
	.progress {
		margin: 0.5rem 0 0.65rem;
		height: 3px;
		border-radius: 999px;
		background: #eef2ff;
		overflow: hidden;
	}
	.progress .fill {
		height: 100%;
		background: #4f46e5;
	}
	.hint {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		gap: 0.5rem;
		font-size: 0.62rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.playbar {
		position: fixed;
		left: 50%;
		transform: translateX(-50%);
		bottom: 1rem;
		width: min(1240px, calc(100vw - 2.5rem));
		z-index: 10;
	}
</style>
