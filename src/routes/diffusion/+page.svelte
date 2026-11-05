<script lang="ts">
	/**
	 * 扩散模型板块：**总图当索引，点开看动画**。
	 *
	 * 页面只有两块：
	 *   ① 一张 poster（SD1.5 全流程）。它是索引，不是动画——先让人看清"整个模型有几段"。
	 *   ② 点带 ▶ 的框 → 下方展开那一段的动画（Step[] + 页级 ▶ + 底部总播放器）。
	 *
	 * 为什么不做成"一条从上滚到底的长流程"：那样读者一进来就掉进第 4 步的细节里，
	 * 不知道自己在整张图的哪个位置；而 poster 常驻在顶部，下钻时高亮对应的框，
	 * 位置感一直都在。
	 */
	import { onMount } from 'svelte';
	import TopNav from '$lib/components/TopNav.svelte';
	import Poster from '$lib/components/Poster.svelte';
	import StepPanel from '$lib/components/StepPanel.svelte';
	import PlayerBar from '$lib/components/Player.svelte';
	import type { PosterCap } from '$lib/arch/types';
	import { allNodes } from '$lib/arch/layout';
	import { DEFAULT_MODEL, DIFFUSION_MODELS, getDiffusionModel } from '$lib/diffusion';
	import { createPlayer, type Player } from '$lib/core/timeline';

	/** 当前模型（SD1.5 / FLUX.1）：换模型换的就是「一张图 + 一张下钻表」这一对 */
	let modelId = $state(DEFAULT_MODEL);
	const model = $derived(getDiffusionModel(modelId));
	const poster = $derived(model.poster);

	/** 当前展开的下钻（null = 只看总图） */
	let part = $state<string | null>(null);

	const drills = $derived(model.drills);
	const drill = $derived(part ? (drills[part] ?? null) : null);
	const steps = $derived(drill?.steps ?? []);

	let stepIndex = $state(0);
	let progress = $state(0);
	let stepProgress = $state(0);
	let playing = $state(false);
	let speed = $state(1);
	let player: Player | null = null;

	/**
	 * 跨下钻跳步的交接位：点"面板里属于另一段动画的卡片"时，先切段、再跳步。
	 * 故意用**普通变量**而不是 `$state`——它是"一次性缴费凭证"，
	 * 若做成响应式，`attachPlayer` 写它就会让 `$effect` 重跑，形成依赖环。
	 */
	let pendingSeek: string | null = null;

	/**
	 * 图的取景框档位。档位不是"占视口百分之几"，而是"给下面的动画留多少"：
	 * 图再大也不许把矩阵动画挤没。
	 */
	let cap = $state<PosterCap>('m');
	const LEAVE: Record<PosterCap, number> = { s: 620, m: 480, l: 380 };

	let vh = $state(0);
	/** 图块实际高度（由 Poster 报上来：只有它知道自己的取景框和说明行有多高） */
	let mapH = $state(0);

	/**
	 * 图块（取景框 + 说明行）之外还要让出的固定开销：说明行 ~44 + 上下留白 32。
	 * 不扣掉这 76 的话，`LEAVE` 承诺给动画的高度会被说明行悄悄吃掉——
	 * 说的"留 480"实际只剩 404。
	 */
	const CHROME = 76;

	/** 取景框的像素上限 = 视口 − 动画底线 − 开销 */
	const capPx = $derived(vh ? Math.max(200, vh - LEAVE[cap] - CHROME) : null);

	/**
	 * 下钻区高度 = 视口 − 图块 − 上下留白（gap 16 + padding 16）。
	 * 定死这个高度、内部自己滚动，动画就永远在图的**下面**，不可能被图盖住。
	 */
	const paneH = $derived(vh && mapH ? Math.max(280, vh - mapH - 32) : null);

	/** 换下钻内容 → 重建时间轴（先销毁旧的，否则旧 tween 还在跑） */
	function attachPlayer(s: typeof steps) {
		player?.destroy();
		player = null;
		stepIndex = 0;
		progress = 0;
		stepProgress = 0;
		playing = false;
		if (!s.length) return;
		player = createPlayer(
			s,
			(p) => {
				stepIndex = p.stepIndex;
				progress = p.time / p.duration;
				stepProgress = p.stepProgress;
			},
			(v) => (playing = v)
		);
		// 自动播：StepPanel 按 progress 逐格揭示，停在 0 只是一片淡影
		player.play();
		// 从别的段跳过来：定位到指定步骤（顺带把"接棒"清掉）
		if (pendingSeek) {
			const i = s.findIndex((st) => st.id === pendingSeek);
			if (i >= 0) player.seekStep(i);
			pendingSeek = null;
		}
	}

	$effect(() => {
		const s = steps;
		attachPlayer(s);
	});

	const currentStep = $derived(steps[stepIndex] ?? null);

	/**
	 * 当前步骤点亮图上的哪些框：对 `picks` 求交集。
	 * 一个框可以挂多步（`softmax(qkᵀ/√d)` 同时代表算分数和 softmax 两步），
	 * 所以这里是"这些框"而不是"这个框"。
	 */
	const litIds = $derived(
		currentStep
			? allNodes(poster)
					.filter((n) => n.picks?.includes(currentStep.id))
					.map((n) => n.id)
			: []
	);

	/** 图上一个可点的框被点了：是"换一段"还是"挪到某一步" */
	function pick(key: string) {
		if (drills[key]) {
			open(key);
			return;
		}
		const owner = Object.values(drills).find((d) => d.steps.some((st) => st.id === key));
		if (!owner) return;
		if (owner.id !== part) {
			pendingSeek = key;
			open(owner.id);
			return;
		}
		const i = steps.findIndex((st) => st.id === key);
		if (i >= 0) player?.seekStep(i);
	}

	function open(id: string) {
		part = id;
		// 用 history 而不是 goto：只是"同一页里展开哪一段"，不该触发导航与滚动复位
		if (typeof window === 'undefined') return;
		window.history.replaceState(null, '', urlFor(modelId, id));
		scrollToDrill();
	}

	/**
	 * 滚到页面底部 = 把动画区顶到图的正下方。
	 *
	 * 下钻区的高度是按"视口 − 图块 − 留白"算死的，所以滚到底时图正好吸在顶端、
	 * 动画区正好铺满余下的全部高度，中间没有第三块能塞进来——这就是"图不盖住动画"。
	 * 放到下一帧：本轮才把 `pane` 的高度写上，当帧的 documentHeight 还是旧值。
	 */
	function scrollToDrill() {
		requestAnimationFrame(() => {
			window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'smooth' });
		});
	}

	/** 换模型：先收起当前下钻（旧步骤对新图没有意义），再换图 */
	function setModel(id: string) {
		if (id === modelId) return;
		modelId = id;
		part = null;
		attachPlayer([]);
		if (typeof window === 'undefined') return;
		window.history.replaceState(null, '', urlFor(id, null));
		window.scrollTo({ top: 0, behavior: 'smooth' });
	}

	function urlFor(mid: string, pid: string | null): string {
		const q = new URLSearchParams();
		if (mid !== DEFAULT_MODEL) q.set('model', mid);
		if (pid) q.set('part', pid);
		const qs = q.toString();
		return qs ? `?${qs}` : window.location.pathname;
	}

	function close() {
		part = null;
		attachPlayer([]);
		if (typeof window !== 'undefined') {
			window.history.replaceState(null, '', urlFor(modelId, null));
			window.scrollTo({ top: 0, behavior: 'smooth' });
		}
	}

	/** 视口高度：档位换算与下钻区高度都要它 */
	function trackViewport(): () => void {
		const update = () => (vh = window.innerHeight);
		update();
		window.addEventListener('resize', update);
		return () => window.removeEventListener('resize', update);
	}

	/**
	 * 换档位、转窗口之后重新贴底。
	 * 两块是"图 + 余下全部"拼起来的，锚点永远在**底边**：不重贴的话，
	 * 换成小图（动画区变高）会把播放条挤到屏幕外。
	 *
	 * 必须等 `mapH`/`paneH` 落地再滚：图一换挡就变矮 140px，浏览器的 scroll anchoring
	 * 会立刻把 scrollY 也减 140 去"保持视觉稳定"，比我们这帧的滚动还晚——
	 * 只按 `cap` 触发的话，滚到底又被它拽回来 140px（实测 y=21 而不是 161）。
	 */
	$effect(() => {
		void cap;
		void vh;
		void mapH; // 图换完高度、layout 定下来之后才有资格算"底"在哪
		void paneH;
		if (part && vh) scrollToDrill();
	});

	// 深链：/diffusion/?part=unet 直接展开那一段
	onMount(() => {
		const stop = trackViewport();
		const q = new URLSearchParams(window.location.search);
		const m = q.get('model');
		if (m && DIFFUSION_MODELS.some((x) => x.id === m)) modelId = m;
		const p = q.get('part');
		if (p && drills[p]) {
			part = p;
			// 首屏也是"图在上、动画在下"：等布局算完再滚一次
			setTimeout(scrollToDrill, 120);
		}
		return stop;
	});

	function handleSpeed(v: number) {
		speed = v;
		player?.setSpeed(v);
	}
</script>

<main class:drilled={!!drill}>
	<header>
		<div class="brand">
			<h1>扩散模型<span>Visualizer</span></h1>
			<p>先看清整张图，再点开每一段看它怎么算</p>
		</div>
		<div class="hdr-right">
			<TopNav active="diffusion" />
			<div class="badge">教学缩放版 · 随机权重</div>
		</div>
	</header>

	<div class="models">
		{#each DIFFUSION_MODELS as m (m.id)}
			<button class="mbtn" class:on={m.id === modelId} onclick={() => setModel(m.id)}>
				<span class="mn">{m.name}</span>
				<span class="mb">{m.blurb}</span>
			</button>
		{/each}
	</div>

	<p class="lead">
		{model.desc} 带 <span class="dot">▶</span> 的框点开，是那一段自己的动画；虚线框表示同一种结构重复多次，虚线引线指到右侧的放大面板。
	</p>

	<Poster
		spec={poster}
		active={part}
		lit={litIds}
		onpick={pick}
		bind:cap
		{capPx}
		onheight={(h) => (mapH = h)}
	/>

	{#if drill}
		<!-- 图在上、动画在下，两块**互不重叠**：这个容器的高度按"视口 − 图块"算死，内部自己滚 -->
		<div class="pane" class:tight={paneH !== null && paneH < 430} style={paneH ? `height:${paneH}px` : ''}>
		<section class="detail" id="drill">
			<div class="d-head">
				<div>
					<h2>{drill.title}</h2>
					<p>{drill.desc}</p>
				</div>
				<button class="close" onclick={close}>收起 ✕</button>
			</div>

			<div class="stepsbar">
				{#each steps as s, i (s.id)}
					<button
						class="chip"
						class:on={i === stepIndex}
						title={`${s.label}${s.formula ? ' · ' + s.formula : ''}`}
						onclick={() => player?.seekStep(i)}
					>
						<span class="n">{i + 1}</span>
						<span class="t">{drill.shorts[s.id] ?? s.label}</span>
					</button>
				{/each}
			</div>

			<section class="stage">
				{#if currentStep}
					<StepPanel
						step={currentStep}
						progress={stepProgress}
						onTakeOver={() => player?.pause()}
						onHandBack={(r) => player?.seekStepRatio(stepIndex, r)}
					/>
				{/if}
			</section>
		</section>

		<footer class="bar">
			<PlayerBar
				{playing}
				{progress}
				{stepIndex}
				stepCount={steps.length}
				{speed}
				onToggle={() => player?.toggle()}
				onPrev={() => player?.prev()}
				onNext={() => player?.next()}
				onRestart={() => player?.restart()}
				onSeek={(r) => player?.seekRatio(r)}
				onSpeed={handleSpeed}
				hint={currentStep
					? `${stepIndex + 1}/${steps.length} · ${drill.shorts[currentStep.id] ?? currentStep.label}`
					: '先点开一段'}
			/>
		</footer>
		</div>
	{:else}
		<p class="hint-empty">
			点图上任意 <span class="dot">▶</span> 开始：
			{#each Object.values(drills) as d, i (d.id)}<button class="inline" onclick={() => open(d.id)}>{d.title}</button>{i <
			Object.values(drills).length - 1
				? '、'
				: '。'}{/each}
		</p>
	{/if}

</main>

<style>
	main {
		/* 这一页自己管滚动（图 + 动画两块拼死），不要浏览器的 scroll anchoring 插手 */
		overflow-anchor: none;
		/* 比主线宽一档：这一页的主角是那张图，容器越宽、整体缩放比越大、字越清楚 */
		max-width: 1400px;
		margin: 0 auto;
		padding: 1.5rem 1.25rem 6rem;
		display: flex;
		flex-direction: column;
		gap: 1rem;
	}
	/* 展开下钻时底部不再留 6rem：那一段空白会变成"可以继续往下滚"的余量，
	   一滚动画区就滑到图后面去了 */
	main.drilled {
		padding-bottom: 1rem;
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
	/* 模型切换：两张并排的"菜单卡"，选中的那张用靛蓝描边 */
	.models {
		display: flex;
		gap: 0.6rem;
		flex-wrap: wrap;
	}
	.mbtn {
		display: flex;
		flex-direction: column;
		gap: 0.15rem;
		align-items: flex-start;
		padding: 0.5rem 0.85rem;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		background: #ffffff;
		cursor: pointer;
		transition: border-color 0.15s, background 0.15s;
	}
	.mbtn .mn {
		font-size: 0.84rem;
		font-weight: 700;
		color: #0f172a;
	}
	.mbtn .mb {
		font-size: 0.68rem;
		color: #94a3b8;
	}
	.mbtn:hover {
		border-color: #c7d2fe;
	}
	.mbtn.on {
		border-color: #6366f1;
		background: #eef2ff;
	}
	.mbtn.on .mn {
		color: #3730a3;
	}
	.mbtn.on .mb {
		color: #6366f1;
	}

	.lead {
		margin: 0;
		font-size: 0.82rem;
		line-height: 1.7;
		color: #475569;
	}
	.dot {
		color: #4f46e5;
		font-weight: 700;
	}

	.detail {
		display: flex;
		flex-direction: column;
		gap: 0.7rem;
		padding-top: 0.4rem;
		scroll-margin-top: 1rem;
	}
	.d-head {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: 1rem;
		padding: 0.9rem 1rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
	}
	.d-head h2 {
		margin: 0;
		font-size: 1.02rem;
		font-weight: 700;
		color: #0f172a;
	}
	.d-head p {
		margin: 0.3rem 0 0;
		font-size: 0.8rem;
		line-height: 1.65;
		color: #64748b;
	}
	.close {
		flex: none;
		padding: 0.25rem 0.6rem;
		border: 1px solid #e2e8f0;
		border-radius: 999px;
		background: #f8fafc;
		color: #64748b;
		font-size: 0.72rem;
		cursor: pointer;
	}
	.close:hover {
		color: #4338ca;
	}

	.stepsbar {
		display: flex;
		flex-wrap: wrap;
		gap: 0.35rem;
	}
	.chip {
		display: inline-flex;
		align-items: center;
		gap: 0.3rem;
		padding: 0.2rem 0.55rem 0.2rem 0.3rem;
		border: 1px solid #e2e8f0;
		border-radius: 999px;
		background: #ffffff;
		font-size: 0.7rem;
		color: #475569;
		cursor: pointer;
	}
	.chip .t {
		max-width: 8.5rem;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.chip .n {
		display: grid;
		place-items: center;
		width: 1.05rem;
		height: 1.05rem;
		border-radius: 999px;
		background: #f1f5f9;
		font-size: 0.62rem;
		color: #64748b;
	}
	.chip.on {
		border-color: #c7d2fe;
		background: #eef2ff;
		color: #3730a3;
		font-weight: 600;
	}
	.chip.on .n {
		background: #4f46e5;
		color: #ffffff;
	}

	.stage {
		padding: 0.9rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.75rem;
	}

	.hint-empty {
		margin: 0;
		font-size: 0.8rem;
		color: #64748b;
	}
	.inline {
		border: 0;
		border-bottom: 1px dashed #a5b4fc;
		background: none;
		padding: 0 1px;
		font: inherit;
		color: #4338ca;
		cursor: pointer;
	}

	/* 下钻区：高度由页面算死（视口 − 图块），内部滚动 → 动画永远在图下面 */
	.pane {
		display: flex;
		flex-direction: column;
		gap: 0.6rem;
		min-height: 0;
	}
	.detail {
		flex: 1 1 auto;
		min-height: 0;
		overflow-y: auto;
		overflow-x: hidden;
		scrollbar-gutter: stable;
	}
	footer.bar {
		flex: none;
	}
	/* 大图档动画区只剩 ~380px：把"定向用"的两块（段落说明、步骤条）收起来，
	   让矩阵本身露出来。步骤条的功能播放条上有（上一页 / 下一页 / 4/15）。 */
	.pane.tight .d-head p {
		display: none;
	}
	.pane.tight .stepsbar {
		display: none;
	}
	.pane.tight .d-head {
		padding: 0.55rem 0.9rem;
	}
</style>
