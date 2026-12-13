<script lang="ts">
	/**
	 * A-3 附 · HiCache 的三条工程配套：预取流水线 / 三道闸 / 留痕。
	 *
	 * 主图（FigHiCache）只讲「页怎么在设备、主机、硬盘之间流动」。这三件事是围着
	 * 那条线的工程配套，不是主流程的一步，所以单独一个播放器：
	 * ① 预取 —— 指令先走，数据在路上（三线程 + ack）；
	 * ② 先算账 —— 长度闸 / 并发闸 / 等待闸，三闸全过才发；
	 * ③ 留痕 —— 页搬走，节点留着每页的 hash 与状态位，写回前查存在表。
	 */
	import AnimBar from '$lib/components/common/AnimBar.svelte';
	import { DIM, PANEL_EDGE } from './palette';

	const W = 1080;
	const H = 612;

	type Step = { tag: string; cap: string };

	const steps: Step[] = [
		{
			tag: '① 预取：指令先走',
			cap: '盘上的命中不该让调度干等：先发预取指令，数据在 IO 线程上搬的时候，调度继续排后面的请求——指令和数据是两条流水线，重叠起来才划算。'
		},
		{
			tag: '② 先算账：三道闸',
			cap: '每次预取先过三道闸：span 短于 256 个 token 直接不查；在飞的预取到了上限就退回去，下个 step 再试；配了 timeout 的，等 1.0s 加每页 0.25s 还不来就放弃等。'
		},
		{
			tag: '③ 搬走数据，留下身份',
			cap: '页搬走，只是数据换了个地方：树节点还留着每页的 hash 和这一页的状态位，回填时按 hash 找回同一份；写回前先查「存储里已经有什么」，重复的直接跳过。'
		}
	];

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const cur = $derived(steps[step]);
	const active = $derived(step);

	$effect(() => {
		if (!playing) return;
		const id = setInterval(() => {
			if (step >= steps.length - 1) {
				playing = false;
				return;
			}
			step += 1;
		}, 2600 / speed);
		return () => clearInterval(id);
	});
</script>

<figure class="extra">
	<svg
		viewBox={`0 0 ${W} ${H}`}
		width="100%"
		role="img"
		aria-label="A-3 附图：预取流水线（调度线程先发指令、预取线程登记、IO 线程搬数据，靠 ack 串起来）、三道闸（长度 256 token、在飞上限限流、1.0s 加每页 0.25s 的等待预算）、留痕（节点留着每页 hash 与状态位，写回前查存在表）"
	>
		<defs>
			<marker id="a3x-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
				<path d="M0 0 L10 5 L0 10 z" fill="#8fa3c8" />
			</marker>
		</defs>
		<text x="16" y="22" font-size="10.6" font-weight="700">围着那条搬运线：预取、算账、留痕</text>

		{#snippet box(i: number, title: string, sub: string, f1: string, f2: string)}
			<rect x="16" y={36 + i * 188} width="1048" height="176" rx="10"
				fill={active === i ? '#fbfdff' : '#f9fbfd'}
				stroke={active === i ? '#9db4cc' : PANEL_EDGE} stroke-width={active === i ? 1.4 : 1} />
			<text x="32" y={36 + i * 188 + 26} font-size="10.4" font-weight="700" fill={active === i ? '#0f2740' : '#64748b'}>{title}</text>
			<text x="32" y={36 + i * 188 + 46} font-size="8.4" fill={active === i ? '#475467' : '#8a97a6'}>{sub}</text>
			<text x="32" y={36 + i * 188 + 70} font-size="7.8" fill={active === i ? '#5b6b7e' : '#9aa6b4'}>{f1}</text>
			<text x="32" y={36 + i * 188 + 85} font-size="7.8" fill={active === i ? '#5b6b7e' : '#9aa6b4'}>{f2}</text>
		{/snippet}

		{@render box(0, '① 预取：指令先走，数据在路上', '盘上命中不阻塞调度：先发指令，搬的时候继续排别的请求。', '三条线程各管一条队列：', '调度 / 预取 / IO，靠 ack 串起来。')}
		{@render box(1, '② 先算账：三道闸', '三个闸口全过才发；每次尝试都记一笔结果。', '阈值默认 256 token，按页对齐后算；', '停等策略默认 best_effort，不等。')}
		{@render box(2, '③ 搬走数据，留下身份', '页走了，树节点还留着每页的 hash 和状态位。', '回填按 hash 找回同一份；', '写回前先查存在表，重复就跳过。')}

		<!-- ④ 预取流水线 -->
		<g opacity={active === 0 ? 1 : 0.45}>
			<text x="316" y="75" font-size="8.2" font-weight="700" fill="#334155">调度线程</text>
			<text x="316" y="115" font-size="8.2" font-weight="700" fill="#334155">预取线程</text>
			<text x="316" y="155" font-size="8.2" font-weight="700" fill="#334155">IO 线程</text>
			{#each [['请求到达', '#eef2f7', '#b9c6d6'], ['查 hash：盘上命中', '#eaf1f9', '#8fb0d4'], ['继续排下一个请求', '#eef2f7', '#b9c6d6'], ['数据到了 → 插队上设备', '#ecfdf5', '#6bbf8a']] as [t, bg, st], k (t)}
				<rect x={404 + k * 126} y="62" width="120" height="26" rx="5" fill={bg} stroke={st} />
				<text x={404 + k * 126 + 60} y="79" text-anchor="middle" font-size="7.8">{t}</text>
			{/each}
			{#each [['选块 / pin 主机页', '#f8fafc', '#cfd9e3'], ['发预取 · 登记', '#fdf3e4', '#d8a86a']] as [t, bg, st], k (t)}
				<rect x={404 + k * 126} y="102" width="120" height="26" rx="5" fill={bg} stroke={st} />
				<text x={404 + k * 126 + 60} y="119" text-anchor="middle" font-size="7.8">{t}</text>
			{/each}
			<rect x="656" y="102" width="120" height="26" rx="5" fill="#fff" stroke={PANEL_EDGE} stroke-dasharray="4 3" />
			<text x="716" y="119" text-anchor="middle" font-size="7.8" fill={DIM}>等 ack</text>
			{#each [['读盘 · 多页并行', '#fdf3e4', '#d8a86a'], ['写主机 · 完成 ack', '#ecfdf5', '#6bbf8a']] as [t, bg, st], k (t)}
				<rect x={404 + k * 126} y="142" width="120" height="26" rx="5" fill={bg} stroke={st} />
				<text x={404 + k * 126 + 60} y="159" text-anchor="middle" font-size="7.8">{t}</text>
			{/each}
			<path d="M527 56 V186" stroke="#c3cedb" stroke-width="1" stroke-dasharray="3 3" />
			<text x="527" y="50" text-anchor="middle" font-size="7.2" fill="#7a8794">指令发出</text>
			<text x="404" y="186" font-size="7.6" fill="#5b6b7e">上面两行同时在跑：搬数据的时间里，调度线程继续排后面的请求，等数据到了再插队。</text>
		</g>

		<!-- ⑤ 三道闸 -->
		<g opacity={active === 1 ? 1 : 0.45}>
			{#each [['① 长度闸', 'span < 256 token', '太短：不查，也不排队'], ['② 并发闸', '在飞的预取到上限', '限流：退回，下个 step 再试'], ['③ 等待闸', '1.0s + 0.25s / 页', '超时就放弃等，先算手头有的']] as [h, b1, b2], k (h)}
				<rect x={316 + k * 240} y="272" width="228" height="84" rx="7" fill="#fbfdff" stroke={PANEL_EDGE} />
				<text x={328 + k * 240} y="292" font-size="8.8" font-weight="700" fill="#334155">{h}</text>
				<text x={328 + k * 240} y="312" font-size="8" fill="#3d4b5c">{b1}</text>
				<text x={328 + k * 240} y="330" font-size="7.6" fill={DIM}>{b2}</text>
			{/each}
			<path d="M544 314 H556" stroke="#b9c6d6" stroke-width="1.2" />
			<path d="M784 314 H796" stroke="#b9c6d6" stroke-width="1.2" />
			<text x="316" y="376" font-size="8" fill="#475467">拒绝原因 6 种：太短 / 限流 / 锚点丢 / 设备已覆盖 / 主机放不下 / 前缀不可服务。</text>
			<text x="316" y="392" font-size="7.8" fill={DIM}>成交数、尝试数分别计数，从指标里能看出预取到底赚不赚。</text>
		</g>

		<!-- ⑥ 留痕 -->
		<g opacity={active === 2 ? 1 : 0.45}>
			<rect x="316" y="468" width="272" height="104" rx="7" fill="#fbfdff" stroke={PANEL_EDGE} />
			<text x="328" y="486" font-size="8.4" font-weight="700" fill="#334155">树上的节 · token 1–4</text>
			{#each ['h0', 'h1', 'h2', 'h3'] as h, k (h)}
				<rect x={328 + k * 60} y="492" width="54" height="18" rx="3" fill="#eef2f7" stroke="#b9c6d6" />
				<text x={328 + k * 60 + 27} y="505" text-anchor="middle" font-size="7.4">{h}</text>
			{/each}
			<text x="328" y="524" font-size="7.2" fill={DIM}>每页一个 hash，分裂时跟着拆</text>
			{#each [['已备份', '#dcfce7', '#15803d'], ['引用 1', '#e0eaf6', '#2f5d8a'], ['设备页 5', '#eef2f7', '#64748b']] as [t, bg, fg], k (t)}
				<rect x={328 + k * 86} y="532" width="76" height="18" rx="9" fill={bg} stroke={fg} stroke-width="0.8" />
				<text x={328 + k * 86 + 38} y="544" text-anchor="middle" font-size="7.2" font-weight="700" fill={fg}>{t}</text>
			{/each}
			<path d="M596 520 H654" stroke="#8fa3c8" stroke-width="1.2" marker-end="url(#a3x-arrow)" />
			<text x="625" y="512" text-anchor="middle" font-size="7.4" fill={DIM}>数据搬走</text>
			<rect x="676" y="468" width="368" height="104" rx="7" fill="#fbfdff" stroke={PANEL_EDGE} />
			<text x="688" y="486" font-size="8.4" font-weight="700" fill="#334155">存在表：存储里已经有什么</text>
			<rect x="688" y="492" width="344" height="22" rx="3" fill="#ecfdf5" stroke="#a7d9b9" />
			<text x="700" y="507" font-size="7.6">前缀 a · 8 页 → 有（写回跳过）</text>
			<rect x="688" y="518" width="344" height="22" rx="3" fill="#fef7ec" stroke="#e6c79a" />
			<text x="700" y="533" font-size="7.6">前缀 b · 2 页 → 没有（照写）</text>
			<text x="688" y="558" font-size="7.4" fill={DIM}>只是 belief：不确定就不写，写错顶多多搬一次。</text>
		</g>
	</svg>
	<figcaption>
		<p class="cap">
			<strong>{cur.tag}。</strong>{cur.cap}
		</p>
		<AnimBar
			{step}
			count={steps.length}
			titles={steps.map((s) => s.tag)}
			{playing}
			{speed}
			onToggle={() => (playing = !playing)}
			onRestart={() => {
				step = 0;
				playing = true;
			}}
			onPrev={() => (step = Math.max(0, step - 1))}
			onNext={() => (step = Math.min(steps.length - 1, step + 1))}
			onSeek={(i: number) => (step = Math.round(i * (steps.length - 1)))}
			onSpeed={(s: number) => (speed = s)}
		/>
	</figcaption>
</figure>

<style>
	.extra {
		margin-top: 14px;
	}
	.extra svg {
		display: block;
		width: 100%;
		height: auto;
	}
	.cap {
		margin: 8px 0 4px;
		font-size: 13px;
		line-height: 1.7;
		color: #334155;
	}
	.cap strong {
		color: #0f2740;
	}
</style>
