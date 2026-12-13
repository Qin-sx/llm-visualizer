<script lang="ts">
	/**
	 * A · 逐 token：**一个模型、一条主链路，绕回来 N 次**。
	 *
	 * 图里三个东西必须同时在：主链路（每一步做什么）、红色回边（哪一步被重复）、
	 * 车道与 KV 池（重复的代价落在哪里）。少了后两个，读者会以为"逐 token"只是慢一点。
	 */
	import FigBox from './FigBox.svelte';
	import { FIG, FLOW, LOOP, DIM, PANEL, PANEL_EDGE } from './palette';

	const W = 1080;
	const H = 500;

	const bw = 150;
	const bh = 54;
	const by = 44;
	const bx = 45;
	const gap = 18;
	const X = (i: number) => bx + i * (bw + gap);
	const CX = (i: number) => X(i) + bw / 2;

	const chain: { title: string; sub: string; tone: 'io' | 'state' | 'in' | 'white' }[] = [
		{ title: '请求 + 切词', sub: 'token id', tone: 'io' },
		{ title: 'prefill', sub: '整段一次过', tone: 'io' },
		{ title: 'decode 一步', sub: '只推进 1 个 token', tone: 'state' },
		{ title: '写回 KV', sub: 'K / V 各追加一行', tone: 'state' },
		{ title: '采样', sub: '从分布里取一个', tone: 'in' },
		{ title: '是否结束', sub: '是就停，否则回上一步', tone: 'white' }
	];

	/** batch 车道：每行一个请求，每格一个 token step */
	const COLS = 8;
	const colX = (i: number) => 120 + i * 60;
	const laneY = (i: number) => 224 + i * 26;
	const lanes = [
		{ label: '请求 A', from: 0, to: 4 },
		{ label: '请求 B', from: 1, to: 7 },
		{ label: '请求 C', from: 3, to: 7 },
		{ label: '请求 D', from: 5, to: 7 }
	];

	/** paged KV：12 个固定大小的块，#2 #3 是两个请求共用的前缀 */
	const blocks = Array.from({ length: 12 }, (_, i) => i);
	const bkX = (i: number) => 672 + (i % 6) * 60;
	const bkY = (i: number) => 268 + Math.floor(i / 6) * 38;
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="A · 逐 token 的完整流程：主链路、红色回边、batch 车道与 paged KV 池">
		<defs>
			<marker
				id="core-flow"
				viewBox="0 0 10 10"
				refX="9"
				refY="5"
				markerWidth="5.5"
				markerHeight="5.5"
				orient="auto-start-reverse"
			>
				<path d="M 0 0 L 10 5 L 0 10 z" fill={FLOW} />
			</marker>
			<marker
				id="core-loop"
				viewBox="0 0 10 10"
				refX="9"
				refY="5"
				markerWidth="5.5"
				markerHeight="5.5"
				orient="auto-start-reverse"
			>
				<path d="M 0 0 L 10 5 L 0 10 z" fill={LOOP} />
			</marker>
		</defs>

		<!-- ① 主链路 -->
		{#each chain as c, i (c.title)}
			<FigBox x={X(i)} y={by} w={bw} h={bh} title={c.title} sub={c.sub} tone={c.tone} />
			{#if i < chain.length - 1}
				<line
					x1={X(i) + bw + 2}
					y1={by + bh / 2}
					x2={X(i + 1) - 3}
					y2={by + bh / 2}
					stroke={FLOW}
					stroke-width="1.6"
					marker-end="url(#core-flow)"
				/>
			{/if}
		{/each}

		<!-- ② 回边：判完没结束，就把刚采出的 token 接回输入 -->
		<path
			d={`M ${CX(5)} ${by + bh} V ${by + bh + 22} H ${CX(2)} V ${by + bh + 3}`}
			fill="none"
			stroke={LOOP}
			stroke-width="1.6"
			stroke-dasharray="6 4"
			marker-end="url(#core-loop)"
		/>
		<text x={(CX(2) + CX(5)) / 2} y={by + bh + 38} text-anchor="middle" font-size="11" fill={LOOP}>
			×N 次：把刚采出的 token 接在输入末尾再算一步，直到 EOS 或到上限
		</text>

		<!-- ③ batch 车道 -->
		<rect x="24" y="160" width="600" height="250" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="40" y="184" dominant-baseline="middle" font-size="12.5" font-weight="700">同一时刻，谁在算</text>
		{#each Array.from({ length: COLS }, (_, i) => i) as c (c)}
			<text x={colX(c) + 26} y="206" text-anchor="middle" dominant-baseline="middle" font-size="9.5" fill={DIM}
				>{c + 1}</text
			>
		{/each}
		{#each lanes as l, li (l.label)}
			<text x="40" y={laneY(li) + 9} dominant-baseline="middle" font-size="11" fill="#334155">{l.label}</text>
			{#each Array.from({ length: COLS }, (_, i) => i) as c (c)}
				{@const on = c >= l.from && c <= l.to}
				{@const first = c === l.from}
				<rect
					x={colX(c)}
					y={laneY(li)}
					width="52"
					height="18"
					rx="4"
					fill={on ? (first ? FIG.io.fill : FIG.state.fill) : 'transparent'}
					stroke={on ? (first ? FIG.io.stroke : FIG.state.stroke) : '#e2e8f0'}
					stroke-width={on ? 1 : 1}
				/>
				{#if on && first}
					<text
						x={colX(c) + 26}
						y={laneY(li) + 9.5}
						text-anchor="middle"
						dominant-baseline="middle"
						font-size="8.5"
						fill={FIG.io.fg}>p</text
					>
				{/if}
			{/each}
		{/each}
		<text x="40" y="336" font-size="10.5" fill={DIM}>每格 = 一个 token step；蓝格是 prefill（整段一次），红格是 decode（一次 1 个 token）。</text>
		<text x="40" y="356" font-size="10.5" fill={DIM}>A 在第 5 步做完先下车，D 立刻补进空槽；同一列亮三个格 = 那一步的 batch 里有三个请求。</text>

		<!-- ④ paged KV 池 -->
		<rect x="648" y="160" width="408" height="250" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="664" y="184" dominant-baseline="middle" font-size="12.5" font-weight="700"
			>paged KV：块按需分配，前缀可共享</text
		>

		<!-- ④b 发号的人：分配器 -->
		<rect x="664" y="196" width="376" height="52" rx="8" fill="#f8fafc" stroke="#e2e8f0" />
		<text x="676" y="212" font-size="9.6" font-weight="700" fill="#334155"
			>TokenToKVPoolAllocator</text
		>
		<text x="676" y="227" font-size="8.2" fill={DIM}>不持显存，只维护 free_pages：alloc(n) 切一段，发块号</text>
		<text x="676" y="241" font-size="8.2" fill={DIM}>请求结束 free(整段) 还回；0 号永远不发（写 padding）</text>
		<line x1="852" y1="250" x2="852" y2="264" stroke={FLOW} stroke-width="1.5" marker-end="url(#core-flow)" />
		{#each blocks as b (b)}
			{@const shared = b === 2 || b === 3}
			{@const used = b >= 2 && b <= 9}
			<rect
				x={bkX(b)}
				y={bkY(b)}
				width="52"
				height="30"
				rx="6"
				fill={shared ? FIG.attn.fill : used ? FIG.io.fill : '#f8fafc'}
				stroke={shared ? FIG.attn.stroke : used ? FIG.io.stroke : '#e2e8f0'}
				stroke-width="1.2"
				stroke-dasharray={used ? undefined : '4 3'}
			/>
			<text
				x={bkX(b) + 26}
				y={bkY(b) + 16}
				text-anchor="middle"
				dominant-baseline="middle"
				font-size="9.5"
				fill={DIM}>#{b}</text
			>
		{/each}
		<text x="664" y="352" font-size="10.5" fill={DIM}>橙色两块 = 两个请求共用的前缀，命中就不用重算。</text>
		<text x="664" y="370" font-size="10.5" fill="#334155">请求 A → #2 #3 #4 #5</text>
		<text x="664" y="386" font-size="10.5" fill="#334155">请求 B → #2 #3 #6 #7</text>

		<!-- ⑤ 三句结论 -->
		<text x="24" y="436" font-size="11.5" fill={LOOP}>延迟 = 首 token 时间 + N × 每 token 时间。N 由生成长度决定，不由模型结构决定。</text>
		<text x="24" y="458" font-size="11.5" fill="#334155">请求内状态只有 KV，随 token 线性长；所以并发量卡在 KV 池上，跟参数量没直接关系。</text>
		<text x="24" y="480" font-size="11.5" fill="#334155">扩展的两条路：把 batch 摊厚（吞吐），或把模型切开（单条更快）。模型本身不换。</text>
	</svg>
	<figcaption>
		<b>A · 逐 token。</b>一个模型、一条链路，把最后几步绕回来 N 次；每绕一次状态就长一点，
		所以「快」靠 batch 摊薄、「长」靠 KV 池撑住。
	</figcaption>
</figure>

<style>
	.fig {
		margin: 0;
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 12px;
		padding: 0.9rem 1rem 0.7rem;
	}
	svg {
		display: block;
	}
	figcaption {
		margin-top: 0.35rem;
		font-size: 0.78rem;
		line-height: 1.55;
		color: #64748b;
	}
	figcaption b {
		color: #334155;
	}
</style>
