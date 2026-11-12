<script lang="ts">
	import '$lib/slots'; // 副作用：注册全部算子插件
	import '$lib/flows'; // 副作用：注册全部流程
	import { onMount, untrack } from 'svelte';
	import { base } from '$app/paths';
	import { getFlow, getSemantics, listImplementationsFor } from '$lib/core/registry';
	import { getModel, layerKind, MODELS, type ModelSpec } from '$lib/model/config';
	import { buildLlmFlow, LLM_STAGE_TOGGLES, type LlmFlowResult } from '$lib/flows/llm';
	import { createPlayer, type Player } from '$lib/core/timeline';
	import { animateHandoffs, resetHandoffs } from '$lib/core/handoff';
	import { buildLlmPoster } from '$lib/arch/posters/llm';
	import { allNodes } from '$lib/arch/layout';
	import type { PosterCap } from '$lib/arch/types';
	import Poster from '$lib/components/common/Poster.svelte';
	import StepPanel from '$lib/components/common/StepPanel.svelte';
	import PlayerBar from '$lib/components/common/Player.svelte';
	import TopNav from '$lib/components/common/TopNav.svelte';

	/**
	 * **代表模型**：注意力与 FFN 都按层定下来，所以 UI 上不是"自由组合插件"，
	 * 而是"选一个代表模型 + 选一层"。非法组合（如 MLA 配 V4）因此根本不存在。
	 */
	let modelId = $state('v4.1-flash');
	const model = $derived(getModel(modelId));
	const layerList = $derived(Array.from({ length: model.cfg.num_layers }, (_, i) => i));
	/**
	 * 可开关的阶段（由流程声明，见 FlowSpec.stageToggles）。
	 *
	 * **Residual 只在有残差阶段的模型（R1 普通残差 / V4 mHC）显示**，
	 * 没有残差的模型给一个点了没反应的开关只会误导。
	 * **Engram 只在 cfg.engram_layer_ids 非空的模型（V4.1）显示**，同样道理。
	 */
	const togglesFor = (m: ModelSpec) =>
		(getFlow('llm').stageToggles ?? LLM_STAGE_TOGGLES).filter(
			(t) =>
				(t.id !== 'residual' || m.residual !== 'none') &&
				(t.id !== 'engram' || (m.cfg.engram_layer_ids?.length ?? 0) > 0)
		);
	const stageToggles = $derived(togglesFor(model));

	/** 模型内可挑的注意力（R1 有 MHA / MLA）；空 = 逐层固定（V4） */
	let attnId = $state('');
	let layer = $state(0);

	/** 当前层有没有 engram（V4.1 只挂第 2 层）——Engram 开关据此禁用并提示 */
	const layerHasEngram = $derived(model.cfg.engram_layer_ids?.includes(layer) ?? false);
	/** 挂 engram 的那层的 UI 层号（1 开头；demo = 2） */
	const engramLayerLabel = $derived((model.cfg.engram_layer_ids?.[0] ?? 0) + 1);

	/**
	 * 换模型时把不适用的选择清掉：R1 选的 MLA 不能带进 V4，层号也要落在范围内。
	 */
	$effect(() => {
		const m = getModel(modelId);
		if (!m.attnChoices.includes(attnId)) attnId = m.attnChoices[0] ?? '';
		if (layer >= m.cfg.num_layers) layer = 0;
	});

	/**
	 * **换模型那一帧**取一个合法的语义 id。
	 *
	 * `attnId` 是用户状态，上面那个 effect 要等渲染之后才把它改成新模型的可选项；
	 * 而渲染本身会拿 `attnId` 去查插件名（`attnNameOf`），空串会 `getSemantics('')` 抛错，
	 * 整个更新就此中断——表现是"下拉选了 R1，图还停在 Qwen"。所以读的地方一律走这个兜底。
	 */
	const attnIdSafe = $derived(model.attnChoices.includes(attnId) ? attnId : (model.attnChoices[0] ?? attnId));

	/**
	 * 关掉的阶段：默认按流程声明的 `defaultOn` 来（现在六个都默认开，所以初始为空）。
	 * 关掉的阶段**根本不进流程**——步骤、流程图节点、总览都跟着消失，
	 * 而不是渲染出来再藏起来。
	 * 只按**初始模型**初始化一次（换模型后的差异由 `togglesFor` 的派生过滤处理）。
	 */
	// svelte-ignore state_referenced_locally
	let offStages = $state<string[]>(
		togglesFor(getModel(modelId))
			.filter((t) => !t.defaultOn)
			.map((t) => t.id)
	);
	const toggleStage = (id: string) =>
		(offStages = offStages.includes(id) ? offStages.filter((x) => x !== id) : [...offStages, id]);

	/**
	 * 注意力的**执行方式**（"怎么算"）。
	 *
	 * 只有当前语义确实有实现可选时才显示这个下拉——所以选到 MLA 才会出现
	 * "矩阵吸收合并"。这是 `ImplementationSpec` 那一层在 UI 上的样子：
	 * 语义（算什么）与实现（怎么算）正交，组合不合法时根本不出现在列表里。
	 */
	const attnImpls = $derived(listImplementationsFor(attnId));
	let attnImplId = $state<string>('');
	// 换语义时清掉上一个语义的实现选择（否则会带着不支持的实现去 build）
	$effect(() => {
		const impls = listImplementationsFor(attnId);
		if (attnImplId && !impls.some((i) => i.id === attnImplId)) attnImplId = '';
	});

	// 初始化时**同步**算一次：这样预渲染出的 HTML 里就带着第一步的内容，
	// 不依赖客户端 JS 也能看到东西（也便于构建后直接验证渲染结果）。
	// 只取初始值；后续变化由下面的 $effect 负责。
	// svelte-ignore state_referenced_locally
	let demo = $state<LlmFlowResult>(
		buildLlmFlow({ modelId, attnId, attnImplId, ffnId: 'auto', layer, off: offStages })
	);
	let stepIndex = $state(0);
	/** 整条时间轴的进度（底部播放条用） */
	let progress = $state(0);
	/** 当前步内进度（页面动画用） */
	let stepProgress = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	let player: Player | null = null;

	function attachPlayer(result: LlmFlowResult) {
		player?.destroy();
		player = createPlayer(
			result.steps,
			(p) => {
				stepIndex = p.stepIndex;
				progress = p.duration ? p.time / p.duration : 0;
				stepProgress = p.stepProgress;
			},
			(v) => {
				playing = v;
			}
		);
		// 变速偏好跨重建保留；用 untrack 避免把 speed 变成 effect 依赖
		player.setSpeed(untrack(() => speed));
		stepIndex = 0;
		progress = 0;
		stepProgress = 0;
		playing = false;
	}

	// 步骤切换后，把跨步骤复用的矩阵（如 `attn-q` 算出的 Q）飞向它在新步骤里的位置
	let lastHandoffStep = -1;

	// 换模型 / 换插件 / 换层 → 重算数据并重建时间轴
	$effect(() => {
		const result = buildLlmFlow({ modelId, attnId: attnIdSafe, attnImplId, ffnId: 'auto', layer, off: offStages });
		resetHandoffs();
		lastHandoffStep = -1; // 让下面的 effect 重新采集位置基线
		demo = result;
		attachPlayer(result);
		// 海报上点了"当前阶段没打开"的框：阶段刚被打开，流程重建完接着跳过去
		if (pendingSeek) {
			const idx = result.steps.findIndex((s) => s.id === pendingSeek);
			pendingSeek = null; // 找不到就作废：留着会在下一次无关重建时莫名其妙跳一步
			if (idx >= 0) {
				player?.playStep(idx);
				following = true;
			}
		}
	});

	$effect(() => {
		const idx = stepIndex;
		if (idx === lastHandoffStep) return;
		lastHandoffStep = idx;
		requestAnimationFrame(animateHandoffs);
	});

	// ── 架构海报（顶部流程图） ────────────────────
	const currentStepId = $derived(demo.steps[stepIndex]?.id ?? '');

	/** 这一层落在哪个分段（V4.1 的编码器 / 解码器），没有分段就 undefined */
	function segmentOf(m: ModelSpec, l: number): string | undefined {
		let cur: { label: string; from: number } | undefined;
		for (const s of m.layerSegments ?? []) if (s.from <= l) cur = s;
		return cur?.label;
	}

	/**
	 * 海报的入参**全部取自 `demo`**，不混用页面的 `layer` / `model`：
	 * 换模型那一帧 `demo` 还是旧模型的流程，混着读会让图和数据对不上。
	 */
	const poster = $derived(
		buildLlmPoster({
			modelName: demo.model.name,
			layer: demo.layer,
			layerCount: demo.model.cfg.num_layers,
			layerLabel: demo.model.layerLabels[demo.layer] ?? '',
			layerSegment: segmentOf(demo.model, demo.layer),
			attnName: demo.attn.name,
			attnId: demo.attn.semantics.id,
			ffnName: demo.ffnSpec.name,
			ffnId: demo.ffnSpec.id,
			residual: demo.model.residual,
			cfg: demo.model.cfg,
			real: demo.model.real,
			steps: demo.steps.map((s) => s.id),
			on: new Set(demo.stages.map((s) => s.id))
		})
	);

	/**
	 * 海报下方那行说明。
	 *
	 * 图上的尺寸标的是**真实模型**（与下方动画的「真实 [8 × 20480]」同一套），
	 * 只有序列长度和层数沿用演示值——所以这里点名真实层数，免得读者以为整模型就 8 层。
	 */
	const posterCaption = $derived(
		`← 左列纵向主干是这一层的真实数据通路（从下往上：token → 词向量 → 每层 → 下一个 token），` +
			`右侧虚线面板是对应模块的放大；框上的尺寸都是真实模型的（真实 ${demo.model.real.num_layers} 层，` +
			`序列长度与层数沿用演示值）。点任意可点的框，海报吸顶成取景框、下方动画跳到那一步开始播；` +
			`播放时当前步骤代表的框会亮。`
	);

	/** 当前步骤代表的框（一个步骤可能同时命中主干框和面板卡片），播放时它们会亮 */
	const litIds = $derived(
		allNodes(poster)
			.filter((n) => n.picks?.includes(currentStepId))
			.map((n) => n.id)
	);

	let stageEl = $state<HTMLElement>();

	// ── 取景框（吸顶的海报）─────────────────────────────────────
	/**
	 * 跟扩散页搬过来的一套：点开一个框就进"取景框模式"——海报吸顶、只留一条
	 * 定高的窗口，动画塞进它下面那块定高的区域里自己滚，两块永远同屏。
	 *
	 * 模型页没有下钻层级，所以这里的"展开"不是哪一段，而是"你在看动画"：
	 * 点任意可点的框就进，点「退出 ✕」回整张图。
	 */
	let following = $state(false);
	/** 取景框档位：不是"占视口百分之几"，而是"给下面的动画留多少" */
	let cap = $state<PosterCap>('m');
	const LEAVE: Record<PosterCap, number> = { s: 620, m: 480, l: 380 };
	let vh = $state(0);
	/** 图块实际高度（由 Poster 报上来） */
	let mapH = $state(0);
	/** 说明行 ~44 + 上下留白 32：不扣掉的话 LEAVE 承诺的高度会被说明行吃掉 */
	const CHROME = 76;
	const capPx = $derived(vh ? Math.max(200, vh - LEAVE[cap] - CHROME) : null);
	/** 动画区高度 = 视口 − 图块 − 留白；定死它、内部滚动，动画就不会被图盖住 */
	const paneH = $derived(vh && mapH ? Math.max(280, vh - mapH - 32) : null);

	/**
	 * 当前步骤落在哪块面板里（没有就 null，取景框滚回顶部）。
	 *
	 * 不能简单地 `find` 第一块命中的面板：mHC 面板里那张「注意力」卡片为了能跳进
	 * 子层动画，把**所有**注意力步骤都列进了 picks，于是任何注意力步骤都同时"属于"
	 * mHC 面板，而 mHC 排在前面。
	 * 改成挑**最具体**的那块：命中的卡片 picks 越窄越优先，同样窄时看它排在第几位
	 * （子层面板的第一张卡通常就精确指这一步）。
	 */
	const activePanel = $derived.by(() => {
		let best: { id: string; score: number } | null = null;
		for (const p of poster.panels) {
			for (const c of p.cards) {
				const k = c.picks?.indexOf(currentStepId) ?? -1;
				if (k < 0) continue;
				const score = (c.picks?.length ?? 0) * 1000 + k;
				if (!best || score < best.score) best = { id: p.id, score };
			}
		}
		return best?.id ?? null;
	});

	/**
	 * 步骤 id → 它属于哪个「展示阶段」，用作兜底。
	 *
	 * 正常路径下用不到：关掉的阶段连面板和主干框都不画（`llm.ts` 里按 `on` 上屏），
	 * 海报上根本没有指向"没在流程里"的步骤的框。留着是防止将来某块面板跨阶段引用。
	 */
	const STAGE_OF: [RegExp, string][] = [
		[/^(mhc|residual)-/, 'residual'],
		[/^engram-/, 'engram'],
		[/^embed-lookup$/, 'embedding-lookup'],
		[/^lm-head-project$/, 'lm-head']
	];

	/** 打开阶段后要跳的那一步（阶段重建是异步的，先记下来，重建完再 seek） */
	let pendingSeek: string | null = null;

	/** 点海报上的框 → 跳到它代表的那一步，并把下方动画滚进视野 */
	function pickOnPoster(stepId: string) {
		const i = demo.steps.findIndex((s) => s.id === stepId);
		if (i < 0) {
			/*
			 * 兜底：这一步所在的阶段被关掉了，先把阶段打开，等流程重建完再跳
			 * （重建在 $effect 里，见 pendingSeek）。
			 */
			const stage = STAGE_OF.find(([re]) => re.test(stepId))?.[1];
			if (stage && offStages.includes(stage)) {
				pendingSeek = stepId;
				offStages = offStages.filter((x) => x !== stage);
			}
			return;
		}
		/*
		 * seekStep 内部会先 pause，只把播放头挪到这一步的第 0 帧——单步内容是按进度
		 * 逐渐显形的，停在第 0 帧就是一片空白。所以紧接着 play：点一下框 = "从这一步
		 * 放给我看"（和扩散模型页点开分段后自动播的做法一致）。
		 */
		player?.playStep(i);
		// 点框 = "我要看这一步"：进/留在取景框模式，海报吸顶、动画在下面定高区里播
		following = true;
	}

	const steps = $derived(demo.steps);
	const currentStep = $derived(steps[stepIndex] ?? null);

	/**
	 * 某一层用的注意力插件名（逐层固定时给 UI 显示用）。
	 *
	 * 必须读 `model`（跟着 `modelId` 同步更新）而不是 `demo.model`：换模型时 `demo`
	 * 还是旧模型的流程（重建它的 `$effect` 在渲染之后才跑），新模型的 layerList 先渲染、
	 * 旧模型的 attnByLayer 只有 4 项——层号超出时 `?? attnId` 落到空串，`getSemantics('')`
	 */
	const attnNameOf = (l: number) => getSemantics(model.attnByLayer[l] ?? attnIdSafe).name;

	/** 视口高度：档位换算和动画区高度都要它 */
	function trackViewport(): () => void {
		const update = () => (vh = window.innerHeight);
		update();
		window.addEventListener('resize', update);
		return () => window.removeEventListener('resize', update);
	}

	/**
	 * 进取景框后把页面贴到底：海报吸顶、动画区整块露出来（扩散页同款做法）。
	 * 必须等 `mapH` / `paneH` 落地再滚——图一换档就变矮，浏览器的 scroll anchoring
	 * 会晚一帧把 scrollY 又拽回去。
	 */
	$effect(() => {
		void following;
		void cap;
		void vh;
		void mapH;
		void paneH;
		if (!following || !vh) return;
		const id = requestAnimationFrame(() => {
			window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'smooth' });
		});
		return () => cancelAnimationFrame(id);
	});

	onMount(() => trackViewport());

	/** 退出取景框：回整张图，同时回到页面顶部（否则会停在"底部"那种错觉里） */
	function exitViewfinder() {
		following = false;
		window.scrollTo({ top: 0, behavior: 'smooth' });
	}

	function handleSpeed(v: number) {
		speed = v;
		player?.setSpeed(v);
	}
</script>

<main class:following>
	<header>
		<div class="brand">
			<h1>LLM<span>Visualizer</span></h1>
			<p>可插拔地拆解大模型的注意力与 MoE 内部机制</p>
		</div>
		<div class="hdr-right">
			<TopNav active="model" />
			<div class="badge">教学缩放版 · 随机权重</div>
		</div>
	</header>

	<section class="controls">
		<label>
			<span class="ctl-label">代表模型</span>
			<select bind:value={modelId}>
				{#each MODELS as m (m.id)}
					<option value={m.id}>{m.name}</option>
				{/each}
			</select>
		</label>

		{#if model.attnChoices.length > 1}
			<label>
				<span class="ctl-label">Attention 插件</span>
				<select bind:value={attnId}>
					{#each model.attnChoices as id (id)}
						<option value={id}>{getSemantics(id).name}</option>
					{/each}
				</select>
			</label>
		{/if}

		{#if attnImpls.length > 0}
			<label>
				<span class="ctl-label">Attention 实现</span>
				<select bind:value={attnImplId}>
					<option value="">朴素（逐头上投影）</option>
					{#each attnImpls as im (im.id)}
						<option value={im.id}>{im.name}</option>
					{/each}
				</select>
			</label>
		{/if}

		<div class="layers">
			<span class="ctl-label">检视层</span>
			<div class="layer-row">
				{#each layerList as l (l)}
					{#if model.layerSegments?.some((s) => s.from === l)}
						<span class="layer-seg">
							{model.layerSegments.find((s) => s.from === l)!.label}
						</span>
					{/if}
					<button
						class={`layer-chip${model.layerTones?.[l] ? ` tone-${model.layerTones[l]}` : ''}`}
						class:active={layer === l}
						class:moe={layerKind(model.cfg, l) === 'moe'}
						title={`第 ${l + 1} 层：${attnNameOf(l)}`}
						onclick={() => (layer = l)}
					>
						<span class="num">{l + 1}</span>
						<span class="tag">{model.layerLabels[l]}</span>
						<!-- 逐层固定的模型：tag 是注意力类型，FFN 类型（dense / MoE）另起一行 -->
						{#if model.attnChoices.length === 0}
							<span class="kind">{layerKind(model.cfg, l) === 'moe' ? 'MoE' : 'dense'}</span>
						{/if}
					</button>
				{/each}
				<!-- 重复结构：只列一个周期，后面的用 ×N 省略（层与层不一样的模型不标，逐层全列） -->
				{#if model.layerRepeat}
					<span class="layer-repeat" title={model.layerRepeat.note ?? ''}>
						{#if model.layerRepeat.unit === '周期'}
							× {model.layerRepeat.times} 周期{model.layerRepeat.tail ?? ''}
						{:else}
							真实 {model.layerRepeat.times} 层
						{/if}
					</span>
				{/if}
			</div>
			<!-- 注意力逐层固定的模型（V4）没有"选插件"的下拉，标签本身就是"这一层用什么" -->
			<span class="legend">
				{model.attnChoices.length > 1
					? '标签 = 这一层的 FFN 类型'
					: '上 = 这一层的注意力类型，下 = FFN 类型（dense / MoE）'}
				{#if model.layerRepeat?.unit === '周期'}
					；× N 周期 = 后面同一结构重复，已省略
				{:else if model.layerRepeat}
					；这里是节选，真实层数见右
				{/if}
			</span>
			{#if model.layerRepeat?.note}
				<span class="legend note">{model.layerRepeat.note}</span>
			{/if}
		</div>

		<div class="layers">
			<span class="ctl-label">展示阶段（关掉的整段从流程里去掉）</span>
			<div class="layer-row">
				{#each stageToggles as t (t.id)}
					{@const engramAway = t.id === 'engram' && !layerHasEngram}
					<button
						class="stage-chip"
						class:active={!offStages.includes(t.id) && !engramAway}
						class:unavailable={engramAway}
						title={
							engramAway
								? `只有第 ${engramLayerLabel} 层有 Engram（当前第 ${layer + 1} 层没有）`
								: offStages.includes(t.id)
									? `打开 ${t.title}`
									: `关掉 ${t.title}`
						}
						disabled={engramAway}
						onclick={() => toggleStage(t.id)}
					>
						{t.title}
					</button>
				{/each}
			</div>
		</div>
	</section>

	<!--
		顶部从"两条阶段的流水线 + 一格一算子的总览"换成一张整体架构海报：
		左边纵向主干是这一层真实的数据通路（自下而上），右边三块虚线面板是放大——
		注意力、FFN/专家、残差。每块框都挂着它代表的步骤 id，播放时自己亮，
		点一下就把下方动画跳到那一步。设计范式与 /diffusion 的总图一致。
	-->
	<section class="chart">
		<Poster
			spec={poster}
			lit={litIds}
			onpick={pickOnPoster}
			pinned={following}
			active={following ? activePanel : null}
			bind:cap
			{capPx}
			onheight={(h) => (mapH = h)}
			onexit={exitViewfinder}
			caption={posterCaption}
		/>
	</section>

	<!-- 图在上、动画在下：进取景框后这个容器高度按"视口 − 图块"算死，内部自己滚，两块互不遮挡 -->
	<div class="vf" class:capped={following && !!paneH} style={following && paneH ? `height:${paneH}px` : ''}>
	<div class="vf-scroll">
	<section class="stage" bind:this={stageEl}>
		{#if currentStep}
			<!-- 页级 ▶ 是"接管"：先把底部总播放器停下，否则它下一帧就把控制权抢回去、画面跳一下；
			     交还时把总播放器挪到"本页播到的位置"，交还的一瞬间也不会跳 -->
			<StepPanel
				step={currentStep}
				progress={stepProgress}
				onTakeOver={() => player?.pause()}
				onHandBack={(r) => player?.seekStepRatio(stepIndex, r)}
			/>
		{:else if steps.length === 0}
			<p class="loading">
				所有阶段都关掉了。至少打开一个（见上方「展示阶段」），才有动画可看。
			</p>
		{:else}
			<p class="loading">加载中…</p>
		{/if}
	</section>

	<aside class="desc">
		<div class="desc-title">{demo.model.name} · {demo.attn.name} + {demo.ffnSpec.name}</div>
		<p>{demo.model.desc}</p>
		<p>{demo.attn.desc}</p>
		<p>{demo.ffnSpec.desc}</p>
		<div class="caveat">
			维度按 {demo.model.name} 的结构等比缩小；权重为固定 seed
			的随机值——本页讲的是<b>机制</b>，不是知识。
		</div>
		<p class="lic"><a href={base + '/kernel/'}>内核机制：FlashAttention 怎么分块执行 →</a></p>
		<p class="lic"><a href={base + '/licenses/'}>第三方许可 →</a></p>
	</aside>
	</div>

	{#if steps.length > 0}
		<footer>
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
			/>
		</footer>
	{/if}
	</div>
</main>

<style>
	main {
		max-width: 1360px;
		margin: 0 auto;
		padding: 1.5rem 0.75rem 6rem;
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
	.controls {
		display: flex;
		flex-wrap: wrap;
		gap: 1.25rem;
		align-items: flex-end;
		padding: 0.75rem 0.9rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
	}
	.controls label {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
	}
	.ctl-label {
		font-size: 0.68rem;
		color: #64748b;
	}
	select {
		font-size: 0.8rem;
		padding: 0.3rem 0.5rem;
		border-radius: 0.375rem;
		border: 1px solid #e2e8f0;
		background: #f8fafc;
		color: #1e293b;
		min-width: 14rem;
	}
	.layers {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
	}
	.layer-row {
		display: flex;
		gap: 0.25rem;
	}
	.layer-chip {
		display: flex;
		flex-direction: column;
		align-items: center;
		line-height: 1.1;
		min-width: 2.4rem;
		padding: 0.25rem 0.4rem;
		border-radius: 0.375rem;
		border: 1px solid #e2e8f0;
		background: #ffffff;
		color: #64748b;
		font-size: 0.75rem;
		cursor: pointer;
	}
	.layer-chip .tag {
		font-size: 0.56rem;
		letter-spacing: 0.02em;
		opacity: 0.8;
	}
	.layer-chip.moe {
		background: #fdf4ff;
		border-color: #f5d0fe;
		color: #a21caf;
	}
	/* 检视层层 chip 的注意力类型色调（`ModelSpec.layerTones`，如 Qwen3.8 的 GDN 蓝 / GAttn 紫） */
	.layer-chip.tone-blue {
		background: #eff6ff;
		border-color: #bfdbfe;
		color: #1d4ed8;
	}
	.layer-chip.tone-purple {
		background: #fdf4ff;
		border-color: #f5d0fe;
		color: #a21caf;
	}
	.layer-chip.active {
		outline: 2px solid #4f46e5;
		outline-offset: 1px;
		font-weight: 700;
	}
	.layer-chip .kind {
		font-size: 0.5rem;
		font-weight: 600;
		letter-spacing: 0.02em;
		opacity: 0.62;
	}
	/* 重复结构标注：跟在最后一个 chip 后面，`× 11 周期` */
	.legend.note {
		color: #0f766e;
	}
	.layer-repeat {
		display: flex;
		align-items: center;
		font-size: 0.62rem;
		font-weight: 700;
		color: #0f766e;
		letter-spacing: 0.02em;
		padding: 0 0.35rem;
		border-left: 2px dashed #5eead4;
		margin-left: 0.2rem;
		white-space: nowrap;
	}
	/* 层分段标注（V4.1 的编码器 / 解码器）：细竖线 + 小字，插在 chip 之间 */
	.layer-seg {
		display: flex;
		align-items: center;
		font-size: 0.6rem;
		font-weight: 600;
		color: #f97316;
		letter-spacing: 0.06em;
		padding: 0 0.35rem;
		border-left: 2px solid #fdba74;
		margin-left: 0.2rem;
		align-self: stretch;
	}
	.layer-seg::before {
		content: '';
		flex: 0 0 1px;
	}
	.layer-row .layer-seg:first-child {
		border-left: none;
		padding-left: 0;
		margin-left: 0;
	}
	/* 阶段开关：开着的用靛蓝实底，关掉的灰掉并加删除线——一眼看出"这段不在流程里" */
	.stage-chip {
		padding: 0.28rem 0.6rem;
		border-radius: 0.375rem;
		border: 1px solid #e2e8f0;
		background: #f8fafc;
		color: #94a3b8;
		font-size: 0.72rem;
		cursor: pointer;
		text-decoration: line-through;
	}
	.stage-chip.active {
		background: #eef2ff;
		border-color: #a5b4fc;
		color: #3730a3;
		font-weight: 600;
		text-decoration: none;
	}
	/* 该阶段只在特定层有（如 V4.1 的 Engram 只在第 2 层）：切到其他层时灰化 + 悬停提示 */
	.stage-chip.unavailable {
		opacity: 0.45;
		cursor: not-allowed;
	}
	.stage-chip.unavailable.active {
		background: #f8fafc;
		border-color: #e2e8f0;
		color: #cbd5e1;
		font-weight: 400;
		text-decoration: line-through;
	}
	.legend {
		display: flex;
		align-items: center;
		gap: 0.3rem;
		font-size: 0.62rem;
		color: #94a3b8;
	}
	/* 架构海报：和下方动画卡片同样的边框圆角，内边距小一点（Poster 自己排版） */
	.chart {
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.75rem;
		padding: 0.9rem 1rem 0.7rem;
	}
	.stage {
		min-height: 24rem;
		padding: 1.1rem;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.75rem;
	}
	.loading {
		color: #94a3b8;
		font-size: 0.85rem;
	}
	.desc {
		padding: 0.8rem 0.95rem;
		background: #f8fafc;
		border: 1px dashed #e2e8f0;
		border-radius: 0.6rem;
	}
	.desc-title {
		font-size: 0.8rem;
		font-weight: 600;
		color: #334155;
		margin-bottom: 0.35rem;
	}
	.desc p {
		margin: 0.25rem 0;
		font-size: 0.78rem;
		color: #64748b;
		line-height: 1.5;
	}
	.caveat {
		margin-top: 0.5rem;
		padding-top: 0.5rem;
		border-top: 1px solid #e2e8f0;
		font-size: 0.7rem;
		color: #94a3b8;
	}
	.lic {
		margin-top: 0.5rem !important;
	}
	.lic a {
		color: #4338ca;
		text-decoration: none;
	}
	.lic a:hover {
		text-decoration: underline;
	}
	footer {
		position: sticky;
		bottom: 1rem;
	}
	/* 取景框模式下图贴住视口顶，页面自己贴底：底部不再留大空白 */
	main.following {
		padding-bottom: 0.75rem;
		overflow-anchor: none;
	}
	.vf {
		display: flex;
		flex-direction: column;
		gap: 0.6rem;
		min-height: 0;
	}
	.vf-scroll {
		display: flex;
		flex-direction: column;
		gap: 1rem;
		min-height: 0;
	}
	/*
	 * 取景框模式给 .vf 定了高，flex 子项默认 flex-shrink:1 会被**挤扁**到 min-height：
	 * 外层看着"装下了"，里面的矩阵却溢出自己的盒子、和下面的内容叠在一起。
	 * 动画区必须保持自然高度，超出的部分交给 .vf-scroll 自己滚。
	 */
	.vf-scroll > * {
		flex: 0 0 auto;
	}
	/* 只有取景框模式才定高 + 内部滚动。类名不能叫 .fixed：Tailwind 的 .fixed 是 position:fixed */
	.vf.capped .vf-scroll {
		flex: 1 1 auto;
		overflow-y: auto;
		overflow-x: hidden;
		scrollbar-gutter: stable;
		padding-right: 0.35rem;
	}
	.vf.capped footer {
		position: static;
	}
</style>
