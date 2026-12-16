<script lang="ts">
	/**
	 * 总体架构图渲染器——**一个组件画所有模型的图**（SD1.5 / 以后的 LLM / 其他）。
	 *
	 * 分工：
	 *   - 框、分组、面板用 HTML（排版、换行、字号交给浏览器，比 SVG 省心）
	 *   - 连线用**一层 SVG**（正交折线 + 箭头标记），叠在框下面
	 *   - 整张图按容器宽度整体 `scale`，坐标始终是设计稿的逻辑坐标
	 *
	 * 为什么不用 `foreignObject` 把 HTML 塞进 SVG：那会把"文字排版"和"坐标系"绑死，
	 * 缩放时字体渲染在各浏览器上有差异；分成两层后，SVG 只管线，浏览器只管字。
	 */
	import { onMount } from 'svelte';
	import type { PosterCap, PosterNode, PosterSpec } from '$lib/arch/types';
	import { dimAnchor, edgePoints, nodeIndex } from '$lib/arch/layout';
	import { DIM, LINE, TONES } from '$lib/arch/theme';

	/** 取景框档位：图占多大由「给动画留多少」决定，所以是一个离散档位而不是一个任意高度 */

	let {
		spec,
		active = null,
		lit = [],
		onpick,
		cap = $bindable('m'),
		capPx = null,
		onheight,
		caption,
		pinned = null,
		onexit = null,
		badge = true
	}: {
		spec: PosterSpec;
		/** 取景框档位（`s` | `m` | `l`）。页面用它反推动画区还剩多少高度 */
		cap?: PosterCap;
		/**
		 * 取景框的**像素**上限，由页面算出（页面才知道视口高度和"动画至少要多高"）。
		 * 组件不自己换算：档位真正的含义是"给动画留多少"，只有页面知道底线。
		 */
		capPx?: number | null;
		/** 图块（含说明行）的**实际**像素高度：页面要用它算下面动画区还剩多少 */
		onheight?: (h: number) => void;
		/** 当前展开的下钻 id（对应的框与面板会加重描边） */
		active?: string | null;
		/** 当前正在讲的步骤点亮了哪些框（`PosterNode.id`），由页面对 `picks` 求交集得到 */
		lit?: string[];
		/** 点了某个可点的框：`drill` 或该框 `picks` 的第一个步骤 id */
		onpick?: (key: string) => void;
		/** 图下方的操作说明：各页的交互不同（下钻 / 只跳步），文案由页面给 */
		caption?: string;
		/**
		 * 是否吸顶成取景框。不传 = 跟着 `active` 走（扩散页：展开下钻才吸顶）。
		 * 模型页没有下钻层级，它自己决定"什么时候进取景框"，所以单开一个开关：
		 * `active` 只负责"看哪一块"，`pinned` 负责"要不要吸顶封顶"。
		 */
		pinned?: boolean | null;
		/** 给了就在说明行右侧多一个"退出取景框"，收起时回到整张图 */
		onexit?: (() => void) | null;
		/**
		 * 可点的框是否在右上角挂 ▶。
		 * 默认挂（扩散页/模型页那种"点开还有一层"的图需要指示）；并行页只有一个动画流程，
		 * ▶ 会被误读成"播放按钮"，所以那边关掉，改成悬停描边。
		 */
		badge?: boolean;
	} = $props();

	/** 吸顶 + 封顶的总开关 */
	const showCap = $derived(pinned ?? !!active);

	/**
	 * 索引与连线几何：写成 `$derived` 而不是 `const`。
	 * 图是纯函数 `spec → 几何`，派生即可；这样换 spec（将来切 SDXL / LLM 的图）
	 * 不用重建组件，也不会被"只捕获初始值"的警告盯上。
	 */
	const byId = $derived(nodeIndex(spec));
	/** 点亮的框：Set 查表比每次 includes 快，且不会被"数组每次重建"触发多余更新 */
	const litSet = $derived(new Set(lit));
	const edges = $derived(spec.edges.map((e) => ({ e, pts: edgePoints(e, byId) })));

	/**
	 * 取景框档位：小 / 中 / 大。
	 *
	 * 注意档位**不是**视口高度的百分比——那样「大」在小屏上会把动画压没。
	 * 档位真实的含义是「给下面的动画留多少」：页面按 `视口 − 动画底线` 换算成像素，
	 * 所以任何一档、任何屏幕上，图都不可能盖住动画区。
	 */
	const CAPS: { k: PosterCap; label: string; leave: number }[] = [
		{ k: 's', label: '小', leave: 620 },
		{ k: 'm', label: '中', leave: 480 },
		{ k: 'l', label: '大', leave: 380 }
	];

	/** 面板底部说明的纵向起点：面板内最低的框 + 26（同列排下来的自然位置） */
	function notesY(cards: PosterNode[], panel: { y: number; h: number }): number {
		const bottom = cards.reduce((m, c) => Math.max(m, c.y + c.h), panel.y + 60);
		return bottom + 26;
	}

	/** 面板描边色：有下钻的用语义色，没有的用灰 */
	function panelStroke(idTone: string | undefined): string {
		return TONES[(idTone ?? 'white') as keyof typeof TONES]?.stroke ?? '#94a3b8';
	}

	function lineColor(tone?: string): string {
		if (tone === 'loop') return LINE.loop;
		if (tone === 'leader') return LINE.leader;
		return LINE.flow;
	}

	// ── 缩放到容器宽度 ────────────────────────────────────────
	let host = $state<HTMLDivElement>();
	let scale = $state(1);

	/**
	 * 展开下钻时，图变成"吸顶的取景框"：高度封顶（档位可调）、内部可滚，
	 * 并自动把当前这一段对应的面板滚到框里。
	 *
	 * 为什么非要这样：下钻内容在图的下方，图又有一千多像素高，
	 * 一旦往下滚看动画，图就整块跑出屏幕——"边播边亮"就白做了。
	 * 封顶 + 吸顶之后，图和动画可以同屏，图上的亮块始终在视野里。
	 */

	/** 图块本身（不是里面的画布）：它的高度 = 取景框 + 说明行，页面按它排版 */
	let wrapEl: HTMLElement | null = $state(null);

	// 图块高度变化（换档位、窗口缩放、图重新缩放）都要告诉页面：动画区的高度是"剩下多少"
	$effect(() => {
		if (!wrapEl || !onheight) return;
		const el = wrapEl;
		const report = () => onheight(Math.round(el.getBoundingClientRect().height));
		const ro = new ResizeObserver(report);
		ro.observe(el);
		report();
		return () => ro.disconnect();
	});

	onMount(() => {
		if (!host) return;
		const el = host;
		// 量**父容器**（.wrap）的宽度而不是滚动容器自己的 clientWidth：
		// 滚动条在 .poster 内部，出现/消失只会改变 .poster 的 clientWidth，不会改变 .wrap 的宽度。
		// 这样哪怕 .poster 将来冒出滚动条，也不会反过来改变 scale（反馈环）。
		const box = el.parentElement ?? el;
		let lastW = -1;
		const measure = () => {
			// 用带小数的真实宽度再向下取整：保证「画布宽 × scale」严格 ≤ 容器可用宽。
			// 直接 host.clientWidth（四舍五入成整数）在 1167.6 这种宽度下会得到 1168，
			// 算出来的画布比容器多 0.4px → 可能触发横向滚动条 → 容器变窄 → 再缩放 → 滚动条消失……
			// 在某些浏览器里就是「总图一直在放大缩小」。宽度没变就不写 scale，彻底断掉反馈环。
			const w = Math.floor(box.getBoundingClientRect().width);
			if (w === lastW) return;
			lastW = w;
			// 小于 0.55 就不再缩了：再小字就看不清，宁可让容器横向滚动
			scale = Math.min(1, Math.max(0.55, w / spec.width));
		};
		measure();
		const ro = new ResizeObserver(measure);
		ro.observe(box);
		window.addEventListener('resize', measure);
		return () => {
			ro.disconnect();
			window.removeEventListener('resize', measure);
		};
	});

	/**
	 * 一个框可点 = 页面给了 `onpick`，且这个框能换一段（drill）或能跳到某一步（picks）。
	 * 页面不给 `onpick` 时（比如并行页：整页只有一个动画流程，图只负责"跟着亮"），
	 * 框就画成普通盒子——不出现 ▶，也不会让人以为点得动。
	 */
	function clickable(n: PosterNode): boolean {
		return !!onpick && (!!n.drill || !!n.picks?.length);
	}

	// 展开某一段时，把这一段对应的面板滚进取景框（面板不在图上就滚到顶部）。
	// 放到下一帧再滚：`capped` 的 max-height 是本轮渲染才加的，当帧容器还没得可滚，
	// `scrollTo` 会被钳到 0（于是永远停在图的顶端）。
	$effect(() => {
		if (!host) return;
		const el = host;
		// 收起下钻 → 图恢复全尺寸，取景框回到顶端（否则下次点开还停在上一段的位置）
		if (!active) {
			const rid = requestAnimationFrame(() => {
				el.scrollTop = 0;
			});
			return () => cancelAnimationFrame(rid);
		}
		const panel =
			spec.panels.find((p) => p.drill === active) ?? spec.panels.find((p) => p.id === active);
		const top = panel ? Math.max(0, panel.y * scale - 16) : 0;
		const id = requestAnimationFrame(() => {
			el.scrollTop = top;
		});
		return () => cancelAnimationFrame(id);
	});

	function pick(n: PosterNode) {
		const key = n.drill ?? n.picks?.[0];
		if (key) onpick?.(key);
	}
</script>

<div class="wrap" class:pinned={showCap} bind:this={wrapEl}>
	<div
		class="poster"
		class:capped={showCap}
		bind:this={host}
		style={`height:${spec.height * scale}px;${showCap && capPx ? `max-height:${capPx}px` : ''}`}
	>
		<!--
			`framed` = 缩放后的**实际占位**：canvas 的布局宽高永远是设计稿尺寸（1700×1520），
			只有 transform 变了。不给这层的话，滚动容器按 1700 的布局宽度算，
			图明明只有 1345 宽也会冒出一条横向滚动条。
		-->
		<div class="framed" style={`width:${spec.width * scale}px;height:${spec.height * scale}px`}>
			<div
				class="canvas"
				style={`width:${spec.width}px;height:${spec.height}px;transform:scale(${scale})`}
			>
			<div class="ttl">
				<h3>{spec.title}</h3>
				{#if spec.subtitle}<p>{spec.subtitle}</p>{/if}
			</div>

			<!-- ① 面板底板（画在最下面） -->
			{#each spec.panels as p (p.id)}
				<div
					class="panel"
					class:on={(active === p.drill && !!p.drill) || active === p.id}
					class:live={p.cards.some((c) => litSet.has(c.id))}
					style={`left:${p.x}px;top:${p.y}px;width:${p.w}px;height:${p.h}px;border-color:${panelStroke(p.tone)}`}
				>
					<div class="p-title" style={`color:${panelStroke(p.tone)}`}>
						{#if p.drill || p.soon}
							<button
								class="p-link"
								class:soon={p.soon}
								disabled={!p.drill}
								onclick={() => p.drill && onpick?.(p.drill)}
							>
								{p.title}{#if p.soon}<span class="soon-tag">待补</span>{/if}
							</button>
						{:else}
							{p.title}
						{/if}
					</div>
				</div>
			{/each}

			<!-- ①.5 面板内的行标签（分区标题） -->
			{#each spec.panels as p (p.id)}
				{#each p.labels ?? [] as l (l.text)}
					<span class="p-label" style={`left:${l.x}px;top:${l.y}px;font-size:${l.fs ?? 9.5}px`}
						>{l.text}</span
					>
				{/each}
			{/each}

			<!-- ② 虚线分组框 -->
			{#each spec.groups as g (g.id)}
				<div
					class="group"
					style={`left:${g.x}px;top:${g.y}px;width:${g.w}px;height:${g.h}px`}
				>
					{#if g.label}<span>{g.label}</span>{/if}
					{#if g.heading}<div class="g-head">{g.heading}</div>{/if}
					{#if g.caption}<div class="g-cap">{g.caption}</div>{/if}
				</div>
			{/each}

			<!-- ③ 连线（一层 SVG） -->
			<svg class="lines" width={spec.width} height={spec.height} viewBox={`0 0 ${spec.width} ${spec.height}`}>
				<defs>
					<marker
						id={`ah-${spec.id}`}
						viewBox="0 0 10 10"
						refX="9"
						refY="5"
						markerWidth="6"
						markerHeight="6"
						orient="auto-start-reverse"
					>
						<path d="M 0 0 L 10 5 L 0 10 z" fill="#475569" />
					</marker>
				</defs>
				{#each edges as { e, pts }, i (i)}
					{#if pts.length > 1}
						<polyline
							points={pts.map((p) => `${p[0]},${p[1]}`).join(' ')}
							fill="none"
							stroke={lineColor(e.tone)}
							stroke-width={e.tone === 'leader' ? 1.6 : 1.5}
							stroke-dasharray={e.dashed ? '6 5' : undefined}
							marker-end={e.arrow === false ? undefined : `url(#ah-${spec.id})`}
						/>
						{#if e.dim}
							{@const a = dimAnchor(pts)}
							{@const dx = e.dimSide === 'l' ? -8 : 8}
							<text
								class="dim"
								x={a.horizontal ? a.p[0] + dx : a.p[0] + dx}
								y={a.horizontal ? a.p[1] - 6 : a.p[1] + 4}
								text-anchor={e.dimSide === 'l' ? 'end' : 'start'}
								fill={DIM}>{e.dim}</text
							>
						{/if}
					{/if}
				{/each}
			</svg>

			<!-- ④ 主干节点 -->
			{#each spec.nodes as n (n.id)}
				{@const t = TONES[n.tone ?? 'white']}
				{@const boxStyle = `left:${n.x}px;top:${n.y}px;width:${n.w}px;height:${n.h}px;background:${t.fill};border-color:${t.stroke};color:${t.fg};font-size:${n.fontSize ?? 15.5}px`}
				{#if clickable(n)}
					<button
						class="node"
						class:clickable
						class:on={!!n.drill && active === n.drill}
						class:lit={litSet.has(n.id)}
						style={boxStyle}
						onclick={() => pick(n)}
					>
						<span class="n-title">{n.title}</span>
						{#if n.sub}<span class="n-sub">{n.sub}</span>{/if}
						{#if badge && (n.drill || n.soon || n.picks?.length)}
							<span class="badge" class:soon={n.soon && !n.drill}>▶</span>
						{/if}
					</button>
				{:else}
					<!-- 没有对应步骤的框只是图示：不画成按钮，也就不会出现"点不动的灰框" -->
					<div
						class="node static"
						class:deco={!n.picks?.length && !n.drill}
						class:lit={litSet.has(n.id)}
						style={boxStyle}
					>
						<span class="n-title">{n.title}</span>
						{#if n.sub}<span class="n-sub">{n.sub}</span>{/if}
					</div>
				{/if}
			{/each}

			<!-- ⑤ 面板里的卡片 -->
			{#each spec.panels as p (p.id)}
				{#each p.cards as c (c.id)}
					{@const t = TONES[c.tone ?? 'white']}
					{@const boxStyle = `left:${c.x}px;top:${c.y}px;width:${c.w}px;height:${c.h}px;background:${t.fill};border-color:${t.stroke};color:${t.fg};font-size:${c.fontSize ?? 10.5}px`}
					{#if clickable(c)}
						<button
							class="node card"
							class:clickable
							class:on={!!c.drill && active === c.drill}
							class:lit={litSet.has(c.id)}
							style={boxStyle}
							onclick={() => pick(c)}
						>
							<span class="c-title">{c.title}</span>
							{#if c.sub}<span class="c-sub">{c.sub}</span>{/if}
						</button>
					{:else}
						<div
							class="node card static"
							class:deco={!c.picks?.length && !c.drill}
							class:lit={litSet.has(c.id)}
							style={boxStyle}
						>
							<span class="c-title">{c.title}</span>
							{#if c.sub}<span class="c-sub">{c.sub}</span>{/if}
						</div>
					{/if}
				{/each}

				<!-- ⑥ 面板说明 -->
				{#if p.notes?.length}
					<div
						class="notes"
						style={`left:${p.x + 16}px;top:${notesY(p.cards, p)}px;width:${p.w - 32}px`}
					>
						{#each p.notes as line (line)}
							<p>{line}</p>
						{/each}
					</div>
				{/if}
			{/each}

			<!-- ⑦ 图例 -->
			{#if spec.legend?.length}
				<div
					class="legend"
					style={`left:${spec.legendAt?.x ?? spec.width - 610}px;top:${spec.legendAt?.y ?? spec.height - 270}px`}
				>
					{#each spec.legend as l (l.label)}
						<span class="lg">
							<i style={`background:${TONES[l.tone].fill};border-color:${TONES[l.tone].stroke}`}
							></i>{l.label}
						</span>
					{/each}
				</div>
			{/if}
			</div>
		</div>
	</div>

	<div class="cap-row">
		<p class="cap">
			{#if caption}
				{caption}
			{:else}
				<span class="cap-dot">▶</span> = 点开看该部分的动画；面板里的小框可点，点了跳到它代表的那一步（播放时会自己亮起来）。
				虚线框 = 同一个结构重复多次，虚线引线 = 放大到右侧看细节。
			{/if}
		</p>
		{#if showCap}
			<div class="zoom">
				<span>取景框</span>
				{#each CAPS as c (c.k)}
					<button
						class:on={cap === c.k}
						title={`图尽量大，动画区至少留 ${c.leave}px`}
						onclick={() => (cap = c.k)}>{c.label}</button
					>
				{/each}
				{#if onexit}
					<button class="exit" title="收起取景框，回到整张图" onclick={onexit}>退出 ✕</button>
				{/if}
			</div>
		{/if}
	</div>
</div>

<style>
	.wrap {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
	}
	/* 展开下钻：图吸顶，动画在它下面滚 —— 两者同屏 */
	.wrap.pinned {
		position: sticky;
		top: 0;
		z-index: 6;
		background: #f8fafc;
		padding: 0.5rem 0 0.35rem;
		box-shadow: 0 10px 18px -14px rgb(15 23 42 / 0.45);
	}
	.poster {
		position: relative;
		width: 100%;
		overflow-x: auto;
		/* 非取景框模式不需要纵向滚动：显式 hidden，避免高度刚好时冒出纵向滚动条 */
		overflow-y: hidden;
	}
	.poster.capped {
		overflow-y: auto;
		/* 预留滚动条宽度，否则滚动条一出现 clientWidth 变小，图会被重新缩放并溢出 */
		scrollbar-gutter: stable;
		border-radius: 0.75rem;
	}
	.framed {
		position: relative;
		overflow: hidden;
		/* 画布比容器窄时居中（LLM 图的宽度跟着内容走，不一定是满宽） */
		margin: 0 auto;
	}
	.canvas {
		position: relative;
		transform-origin: top left;
		background: #ffffff;
		border: 1px solid #e2e8f0;
		border-radius: 0.75rem;
	}
	.ttl {
		position: absolute;
		left: 0;
		right: 0;
		top: 14px;
		text-align: center;
	}
	.ttl h3 {
		margin: 0;
		font-size: 30px;
		font-weight: 700;
		letter-spacing: -0.02em;
		color: #0f172a;
	}
	.ttl p {
		margin: 6px 0 0;
		font-size: 13.5px;
		color: #64748b;
	}

	.panel {
		position: absolute;
		border: 1.8px dashed #94a3b8;
		border-radius: 14px;
		background: #ffffff;
	}
	.panel.on {
		border-style: solid;
		box-shadow: 0 0 0 3px rgb(79 70 229 / 0.12);
	}
	/* 面板里正有卡片被点亮：面板自己轻微发亮，提示"看这里" */
	.panel.live {
		border-style: solid;
		box-shadow: 0 0 0 3px rgb(79 70 229 / 0.18), 0 0 22px rgb(79 70 229 / 0.16);
	}
	.p-title {
		position: absolute;
		left: 18px;
		top: 10px;
		font-size: 14.5px;
		font-weight: 700;
	}
	.p-link {
		background: none;
		border: 0;
		padding: 0;
		font: inherit;
		color: inherit;
		cursor: pointer;
	}
	.p-link:hover {
		text-decoration: underline;
	}
	.p-link.soon,
	.p-link:disabled {
		cursor: default;
		pointer-events: none;
	}
	.soon-tag {
		margin-left: 6px;
		padding: 1px 5px;
		border-radius: 999px;
		background: #f1f5f9;
		color: #94a3b8;
		font-size: 9.5px;
		font-weight: 500;
	}

	.group {
		position: absolute;
		border: 1.6px dashed #94a3b8;
		border-radius: 12px;
		pointer-events: none;
	}
	.group span {
		position: absolute;
		left: 18px;
		top: -11px;
		padding: 0 8px;
		background: #ffffff;
		font-size: 12.5px;
		font-weight: 700;
		color: #334155;
	}
	/* 框内居中的公式 / 注：论文插图那种写法（Y = GeLU(XA) / A = [A₁, A₂]） */
	.g-head {
		position: absolute;
		left: 0;
		right: 0;
		top: 7px;
		text-align: center;
		font-size: 15px;
		font-style: italic;
		color: #1e293b;
	}
	.g-cap {
		position: absolute;
		left: 0;
		right: 0;
		bottom: 6px;
		text-align: center;
		font-size: 13.5px;
		font-style: italic;
		color: #334155;
	}

	.lines {
		position: absolute;
		left: 0;
		top: 0;
		pointer-events: none;
	}
	.dim {
		font-size: 10.5px;
		font-style: italic;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}

	.node {
		position: absolute;
		display: flex;
		flex-direction: column;
		justify-content: center;
		gap: 3px;
		padding: 0 12px;
		border: 1.6px solid #94a3b8;
		border-radius: 8px;
		text-align: left;
		font-family: inherit;
		cursor: default;
	}
	.node.clickable {
		cursor: pointer;
	}
	/*
	 * 纯图示的框（本层不做这件事 / 没有单独一步）：虚线边、淡一点，一眼看出不是按钮。
	 * 只有真的"没有对应步骤"才算图示；有 picks 但页面没给 onpick 的框是正常盒子。
	 */
	.node.deco {
		border-style: dashed;
		opacity: 0.78;
	}
	.node.clickable:hover {
		filter: brightness(0.97);
		box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.18);
	}
	.node.on {
		outline: 2.5px solid #4f46e5;
		outline-offset: 2px;
	}
	/*
	 * 当前步骤点亮的框：靛蓝实描边 + 外发光。
	 * 与 `.on`（"你点开了这一段"）用同一主色但强度更高，因为它是**动态**的、
	 * 每秒都在跳，必须比静态高亮更抓眼；`transition` 让跳步时不是硬切。
	 */
	.node.lit {
		outline: 2px solid #4f46e5;
		outline-offset: 1px;
		box-shadow: 0 0 0 4px rgb(79 70 229 / 0.13), 0 2px 10px rgb(79 70 229 / 0.28);
		z-index: 4;
		transition:
			outline-color 0.16s ease,
			box-shadow 0.16s ease;
	}
	.n-title {
		font-weight: 700;
		line-height: 1.2;
	}
	.n-sub {
		font-size: 11px;
		font-weight: 400;
		color: #475569;
		line-height: 1.25;
	}

	.card {
		align-items: center;
		text-align: center;
		border-radius: 6px;
		padding: 0 6px;
		gap: 1px;
	}
	.c-title {
		font-weight: 600;
		line-height: 1.2;
		white-space: nowrap;
	}
	.c-sub {
		font-size: 9.5px;
		white-space: nowrap;
		color: #475569;
		line-height: 1.2;
	}

	.badge {
		position: absolute;
		right: 6px;
		top: 6px;
		width: 18px;
		height: 18px;
		display: grid;
		place-items: center;
		border-radius: 999px;
		background: #4f46e5;
		color: #ffffff;
		font-size: 9px;
		line-height: 1;
	}
	.badge.soon {
		background: #cbd5e1;
	}

	/* 面板内的分区标题：不占框、不可点，只负责"这一行是什么" */
	.p-label {
		position: absolute;
		color: #475569;
		letter-spacing: 0.01em;
		white-space: nowrap;
		pointer-events: none;
	}
	.notes {
		position: absolute;
		font-size: 11px;
		line-height: 1.55;
		color: #475569;
	}
	.notes p {
		margin: 0;
	}

	.legend {
		position: absolute;
		display: flex;
		gap: 22px;
		font-size: 11px;
		color: #334155;
	}
	.lg {
		display: inline-flex;
		align-items: center;
		gap: 6px;
	}
	.lg i {
		width: 14px;
		height: 14px;
		border-radius: 3px;
		border: 1.4px solid #94a3b8;
	}

	.cap-row {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 1rem;
	}
	.cap {
		margin: 0;
		font-size: 0.72rem;
		color: #94a3b8;
	}
	/* 取景框高度的三段开关：只在展开下钻时出现（收起时图是整张，没有"框"可言） */
	.zoom {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		flex: none;
		font-size: 0.72rem;
		color: #94a3b8;
	}
	.zoom button {
		font: inherit;
		font-size: 0.72rem;
		padding: 2px 9px;
		border-radius: 999px;
		border: 1px solid #e2e8f0;
		background: #fff;
		color: #475569;
		cursor: pointer;
	}
	.zoom button.on {
		background: #4f46e5;
		border-color: #4f46e5;
		color: #fff;
	}
	/* 退出取景框：和档位按钮同排，但用淡色区分"这是操作、那是档位" */
	.zoom button.exit {
		margin-left: 4px;
		color: #64748b;
		background: #f8fafc;
	}
	.zoom button.exit:hover {
		color: #1e293b;
		background: #eef2ff;
	}
	.cap-dot {
		color: #4f46e5;
		font-weight: 700;
	}
</style>
