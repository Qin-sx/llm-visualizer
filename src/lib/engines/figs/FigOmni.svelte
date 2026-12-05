<script lang="ts">
	/**
	 * C · 逐 stage：控制面 + 三条进程轨 + 进程边界。
	 *
	 * 这张图想让人一眼看出：**同一份时间轴上，几个模型在几个进程里交替干活**，
	 * 而 stage 之间只搬张量——它们并不是一个更大的模型。
	 */
	import FigBox from './FigBox.svelte';
	import { FIG, FLOW, LOOP, LEAD, DIM, PANEL, PANEL_EDGE } from './palette';

	const W = 1080;
	const H = 540;

	const rails = [
		{ y: 104, label: '进程 1 · 预处理 / 编码' },
		{ y: 180, label: '进程 2 · 语言阶段（文本 + 语音两路）' },
		{ y: 256, label: '进程 3 · 声码' }
	];
	// 三条轨左右错开：编码在前、token 次之、声码块最后——因果顺序要看得出来
	const tokenX = (i: number) => 500 + i * 74;
	const chunkX = (i: number) => 560 + i * 104;

	const sched = [
		{ name: '逐 token', tone: 'io' as const },
		{ name: '最简：来一个算一个', tone: 'white' as const },
		{ name: '会话', tone: 'tensor' as const },
		{ name: '交替阶段', tone: 'ffn' as const },
		{ name: '流式声码', tone: 'op' as const }
	];

	// 到达一块占 56 宽；播放必须等它到齐（+8）才能开始
	const arrive = [602, 666, 730];
	const play = [666, 730, 794];
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="C · 逐 stage 的完整流程：控制面、三条进程轨、进程边界与流式时间线">
		<defs>
			<marker id="omni-flow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
				<path d="M 0 0 L 10 5 L 0 10 z" fill={FLOW} />
			</marker>
			<marker id="omni-loop" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
				<path d="M 0 0 L 10 5 L 0 10 z" fill={LOOP} />
			</marker>
		</defs>

		<!-- 控制面 -->
		<rect x="24" y="26" width="1032" height="44" rx="10" fill={FIG.op.fill} stroke={FIG.op.stroke} />
		<text x="540" y="48" text-anchor="middle" dominant-baseline="middle" font-size="12.5" font-weight="700"
			>控制面：只决定"谁接谁"，从头到尾不看张量内容
		</text>

		<!-- 控制总线：虚线垂直下来，每个进程挂一根 -->
		<path d="M 36 70 V 285" fill="none" stroke={LEAD} stroke-width="1.4" stroke-dasharray="5 4" />
		{#each rails as r (r.label)}
			<path d={`M 36 ${r.y + 27} H 46`} fill="none" stroke={LEAD} stroke-width="1.4" stroke-dasharray="5 4" />

			<!-- 进程轨 -->
			<rect x="48" y={r.y} width="1008" height="54" rx="10" fill="#f8fafc" stroke="#dbe3ec" />
			<text x="64" y={r.y + 27} dominant-baseline="middle" font-size="11" font-weight="650" fill="#334155">{r.label}</text>
		{/each}

		<!-- 进程 1：轮次闸门 + 编码 -->
		<FigBox x={210} y={113} w={96} h={36} title="轮次闸门" sub="用户说完才开算" tone="white" fs={10} />
		<path d="M 308 131 H 316" fill="none" stroke={FLOW} stroke-width="1.3" marker-end="url(#omni-flow)" />
		<FigBox x={320} y={113} w={160} h={36} title="编码一次" sub="" tone="ffn" fs={11} />

		<!-- 进程 2：token 流 → 文本（另一路出口） -->
		{#each Array.from({ length: 6 }, (_, i) => i) as i (i)}
			<FigBox x={tokenX(i)} y={191} w={64} h={32} title={`t${i + 1}`} tone="io" fs={11} />
		{/each}
		<path d="M 936 207 H 946" fill="none" stroke={FLOW} stroke-width="1.3" stroke-dasharray="4 3" marker-end="url(#omni-flow)" />
		<FigBox x={948} y={191} w={96} h={32} title="文本" sub="" tone="ffn" fs={9.8} />

		<!-- 进程 3：声码按块推进 -->
		{#each Array.from({ length: 3 }, (_, i) => i) as i (i)}
			<FigBox x={chunkX(i)} y={267} w={92} h={32} title={`块 ${i + 1}`} tone="op" fs={11} />
		{/each}
		<text x={chunkX(3)} y={283} dominant-baseline="middle" font-size="10" fill={DIM}>每块都立刻能播</text>

		<!-- 进程边界 -->
		{#each [169, 245] as y, i (y)}
			<line x1="48" y1={y} x2="1056" y2={y} stroke={LOOP} stroke-width="1.3" stroke-dasharray="7 5" opacity="0.75" />
			<text x="1052" y={y - 6} text-anchor="end" font-size="9.2" fill={LOOP}>进程边界 · 只能搬张量</text>
		{/each}

		<!-- 谁在调度 -->
		<rect x="24" y="330" width="520" height="140" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="40" y="352" dominant-baseline="middle" font-size="12" font-weight="700">谁在调度</text>
		{#each sched as s, i (s.name)}
			<rect
				x={40 + i * 96}
				y="366"
				width="90"
				height="30"
				rx="7"
				fill={FIG[s.tone].fill}
				stroke={FIG[s.tone].stroke}
				stroke-width="1.2"
			/>
			<text x={85 + i * 96} y="381" text-anchor="middle" dominant-baseline="middle" font-size="9.5" fill={FIG[s.tone].fg}
				>{s.name}</text
			>
		{/each}
		<text x="40" y="416" font-size="10.5" fill={DIM}>每个 stage 各挂一个调度器；有 KV 的复用逐 token 那套，没有 KV 的来一个算一个。</text>
		<text x="40" y="436" font-size="10.5" fill={DIM}>多轮对话用会话调度，看图/说话交替的场景用交替阶段，声码用流式。</text>
		<text x="40" y="456" font-size="10.5" fill="#475569">stage 本身是空壳：只做收包、转发、拼流——不判断里面是哪种调度器。</text>

		<!-- 流式时间线 -->
		<rect x="560" y="330" width="496" height="140" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="576" y="352" dominant-baseline="middle" font-size="12" font-weight="700">先交出去，再继续算</text>
		<text x="576" y="381" dominant-baseline="middle" font-size="10" fill="#334155">到达</text>
		<text x="576" y="411" dominant-baseline="middle" font-size="10" fill="#334155">播放</text>
		{#each arrive as x, i (x)}
			<rect
				x={x}
				y="370"
				width="56"
				height="20"
				rx="5"
				fill={FIG.io.fill}
				stroke={i === 0 ? LOOP : FIG.io.stroke}
				stroke-width={i === 0 ? 1.6 : 1.1}
			/>
			<text x={x + 28} y="380" text-anchor="middle" dominant-baseline="middle" font-size="9" fill={FIG.io.fg}>包 {i + 1}</text>
			<rect x={play[i]} y="400" width="56" height="20" rx="5" fill={FIG.out.fill} stroke={FIG.out.stroke} stroke-width="1.1" />
			<text x={play[i] + 28} y="410" text-anchor="middle" dominant-baseline="middle" font-size="9" fill={FIG.out.fg}>播 {i + 1}</text>
		{/each}
		<text x="576" y="440" font-size="10.5" fill={DIM}>每块到齐就立刻播，所以能边算边播；一旦抖动，播放就会空在那里。</text>
		<text x="576" y="458" font-size="10.5" fill={LOOP}>包 1 到齐 = 首包时间（TTFA）：第一个能播出去的块。</text>

		<text x="24" y="502" font-size="11.5" fill={LOOP}>一次请求跨几个进程：看起来像一个模型，实际是几段流水线接力。</text>
		<text x="24" y="524" font-size="11.5" fill="#334155">A 和 B 各自还是发动机；C 是变速箱——不改变缸内怎么烧，只决定动力怎么传。</text>
	</svg>
	<figcaption>
		<b>C · 逐 stage：一轮语音对话。</b>轮次闸门放行后，编码、语言、声码三条进程轨各跑各的调度器，
		轨与轨之间只传张量，文本和音频两路同时流出——所以「快」的瓶颈从单卡算力挪到了进程间搬运和首包延迟上。
		（三个进程是默认拆法；也可以把相邻 stage 合进同一个进程，省掉一次搬运。）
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
