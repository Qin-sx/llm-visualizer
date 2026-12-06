<script lang="ts">
	/**
	 * 训练侧 · 一轮训练到底转的是什么。
	 *
	 * 强化学习后训练只用得到 A：rollout 采样走 SGLang 引擎，训练走训练后端，一圈「采样 → 打分 → 训练 → 换权重」。
	 * 三种 driver 的区别只有一处：采样和训练能不能同时占着 GPU。
	 *
	 * 单步预取：train_async.py 在训练 R 之前就发起 R+1 的采样（eager_create_task），
	 * 所以采样 R+1 与训练 R 重叠、且完全排在训练 R+1 之前——它产出的正是训练 R+1 要吃的数据。
	 * 采样用权重 R、训练 R+1 用权重 R+1，数据比模型旧一步。共置下这条路被 train_async.py 的
	 * assert 直接拒掉（"Colocation is only supported for async training with --fully-async"）。
	 *
	 * 全异步：后台 worker 常驻生成 → 完成的组进缓冲 → 训练每步取 1 batch；
	 * 每 update_weights_interval 步暂停生成、同步权重、再继续（共置时训练窗口里整段停）。
	 */
	import FigBox from './FigBox.svelte';
	import { FIG, DIM, LOOP, LEAD, FLOW } from './palette';

	const W = 1080;
	const H = 444;

	const X0 = 176;
	const X1 = 1056;
	const T = 12;
	const px = (t: number) => X0 + (t * (X1 - X0)) / T;

	type Bar = { a: number; b: number; text: string; tone: keyof typeof FIG; dashed?: boolean };

	const sync: Bar[] = [
		{ a: 0, b: 3, text: '采样 R', tone: 'io' },
		{ a: 3, b: 5.4, text: '训练 R', tone: 'attn' },
		{ a: 5.4, b: 6.1, text: '权重', tone: 'out' },
		{ a: 6.1, b: 9.1, text: '采样 R+1', tone: 'io' },
		{ a: 9.1, b: 11.5, text: '训练 R+1', tone: 'attn' }
	];

	/* 单步预取：训练 R 一开跑就把 R+1 的采样发出去；同步要等这份预取结算完才做 */
	const prefetchTrain: Bar[] = [
		{ a: 3, b: 5.4, text: '训练 R', tone: 'attn' },
		{ a: 5.4, b: 6.2, text: '等数据', tone: 'white', dashed: true },
		{ a: 6.2, b: 6.9, text: '权重', tone: 'out' },
		{ a: 6.9, b: 9.3, text: '训练 R+1 · 吃 R+1 数据', tone: 'attn' },
		{ a: 9.3, b: 9.9, text: '等数据', tone: 'white', dashed: true }
	];

	const prefetchGen: Bar[] = [
		{ a: 0, b: 3, text: '采样 R', tone: 'io' },
		{ a: 3, b: 6.2, text: '采样 R+1 · 用权重 R', tone: 'io', dashed: true },
		{ a: 6.9, b: 9.9, text: '采样 R+2 · 用权重 R+1', tone: 'io', dashed: true }
	];

	/* 全异步：引擎常驻，只在「每 N 步一次」的权重同步处停一下（这里画 N = 4 的稀疏情形） */
	const faGen = [
		{ a: 0.2, b: 8.9, text: '持续生成 · N 步之间不停' },
		{ a: 9.7, b: 11.6, text: '持续生成' }
	];
	const faPause = { a: 8.9, b: 9.7 };

	const faTrain: Bar[] = [
		{ a: 0.3, b: 2.3, text: '训练 · 取 1 batch', tone: 'attn' },
		{ a: 2.5, b: 4.5, text: '训练 · 取 1 batch', tone: 'attn' },
		{ a: 4.7, b: 6.7, text: '训练 · 取 1 batch', tone: 'attn' },
		{ a: 6.9, b: 8.9, text: '训练 · 取 1 batch', tone: 'attn' },
		{ a: 8.9, b: 9.7, text: '权重', tone: 'out' },
		{ a: 9.7, b: 11.3, text: '接着 N 步', tone: 'attn' }
	];

	const ticks = [0, 3, 6, 9, 12];
</script>

<figure class="fig">
	<svg
		viewBox={`0 0 ${W} ${H}`}
		role="img"
		aria-label="一轮训练的四步闭环，以及同步、单步预取、全异步三种 driver 的时间线"
	>
		<defs>
			<marker
				id="ml-flow"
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
				id="ml-loop"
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

		<!-- ① 四步闭环 -->
		<FigBox x={24} y={20} w={200} h={52} title="① 采样（A）" sub="SGLang 引擎 · 走 HTTP" tone="io" />
		<FigBox x={248} y={20} w={200} h={52} title="② 打分 + 过滤" sub="同一协程里串行" tone="ffn" />
		<FigBox x={472} y={20} w={200} h={52} title="③ 训练一步" sub="前向 · 反向 · 优化器" tone="attn" />
		<FigBox
			x={696}
			y={20}
			w={360}
			h={52}
			title="④ 换权重"
			sub="分桶 → 传输 → 引擎侧会话帧"
			tone="out"
		/>

		<line x1="226" y1="46" x2="246" y2="46" stroke={FLOW} stroke-width="1.4" marker-end="url(#ml-flow)" />
		<line x1="450" y1="46" x2="470" y2="46" stroke={FLOW} stroke-width="1.4" marker-end="url(#ml-flow)" />
		<line x1="674" y1="46" x2="694" y2="46" stroke={FLOW} stroke-width="1.4" marker-end="url(#ml-flow)" />

		<!-- 回边：换完权重回去采样 -->
		<polyline
			points="1056,72 1056,108 124,108 124,74"
			fill="none"
			stroke={LOOP}
			stroke-width="1.3"
			stroke-dasharray="5 3"
			marker-end="url(#ml-loop)"
		/>
		<text x="600" y="86" text-anchor="middle" font-size="9.5" fill={LOOP}>
			下一轮用新权重再采样：num_rollout 轮就是把这个环走 num_rollout 次
		</text>

		<!-- ② 三条时间线 -->
		<text x="24" y="130" font-size="11" font-weight="650" fill="#0f172a">
			三种 driver 的差别只有一处：采样和训练能不能同时占着 GPU。
		</text>

		<!-- 同步 -->
		<text x="164" y="166" text-anchor="end" font-size="10.5" fill="#334155">同步</text>
		<text x="164" y="180" text-anchor="end" font-size="8.5" fill={DIM}>train.py</text>
		{#each sync as b (b.text)}
			<rect
				x={px(b.a)}
				y="152"
				width={px(b.b) - px(b.a)}
				height="28"
				rx="5"
				fill={FIG[b.tone].fill}
				stroke={FIG[b.tone].stroke}
			/>
			<text
				x={(px(b.a) + px(b.b)) / 2}
				y="166"
				text-anchor="middle"
				dominant-baseline="middle"
				font-size="9"
				fill="#334155">{b.text}</text
			>
		{/each}

		<!-- 单步预取 -->
		<text x="164" y="208" text-anchor="end" font-size="10.5" fill="#334155">单步预取</text>
		<text x="164" y="222" text-anchor="end" font-size="8.5" fill={DIM}>train_async.py</text>
		{#each prefetchTrain as b (b.a)}
			<rect
				x={px(b.a)}
				y="194"
				width={px(b.b) - px(b.a)}
				height="22"
				rx="5"
				fill={FIG[b.tone].fill}
				stroke={b.dashed ? LEAD : FIG[b.tone].stroke}
				stroke-dasharray={b.dashed ? '4 3' : undefined}
			/>
			<text
				x={(px(b.a) + px(b.b)) / 2}
				y="206"
				text-anchor="middle"
				dominant-baseline="middle"
				font-size="8.5"
				fill="#334155">{b.text}</text
			>
		{/each}
		{#each prefetchGen as b (b.a)}
			<rect
				x={px(b.a)}
				y="220"
				width={px(b.b) - px(b.a)}
				height="18"
				rx="4"
				fill={FIG[b.tone].fill}
				stroke={FIG[b.tone].stroke}
				stroke-dasharray={b.dashed ? '4 3' : undefined}
			/>
			<text
				x={(px(b.a) + px(b.b)) / 2}
				y="230"
				text-anchor="middle"
				dominant-baseline="middle"
				font-size="8.2"
				fill="#334155">{b.text}</text
			>
		{/each}
		<!-- 全异步 -->
		<text x="164" y="286" text-anchor="end" font-size="10.5" fill="#334155">全异步</text>
		<text x="164" y="300" text-anchor="end" font-size="8.5" fill={DIM}>--fully-async · 分离布局</text>

		<!-- 引擎：常驻，只在同步处停一下 -->
		{#each faGen as g (g.a)}
			<rect
				x={px(g.a)}
				y="262"
				width={px(g.b) - px(g.a)}
				height="16"
				rx="4"
				fill={FIG.io.fill}
				stroke={FIG.io.stroke}
			/>
			<text
				x={(px(g.a) + px(g.b)) / 2}
				y="271"
				text-anchor="middle"
				dominant-baseline="middle"
				font-size="7.8"
				fill="#2f4f7a">{g.text}</text
			>
		{/each}
		<rect
			x={px(faPause.a)}
			y="262"
			width={px(faPause.b) - px(faPause.a)}
			height="16"
			rx="3"
			fill="#fff"
			stroke={LOOP}
			stroke-dasharray="3 2"
		/>
		<text x={px(faPause.b) + 3} y="256" font-size="7.2" fill={LOOP}>
			暂停 · 同步权重（每 N 步一次）
		</text>

		<!-- 缓冲 -->
		<rect x={px(0)} y="286" width={px(11.6) - px(0)} height="12" rx="4" fill="#f1f5f9" stroke={LEAD} />
		<text x={px(0) + 6} y="295" font-size="7.6" fill="#475569">
			完成的组进缓冲（容量 = --async-data-buffer-capacity-factor × batch，默认 2.0；满了挡住生产）
		</text>

		<!-- 训练：每步取一个 batch -->
		{#each faTrain as b (b.a)}
			<rect
				x={px(b.a)}
				y="306"
				width={px(b.b) - px(b.a)}
				height="18"
				rx="4"
				fill={FIG[b.tone].fill}
				stroke={FIG[b.tone].stroke}
			/>
			<text
				x={(px(b.a) + px(b.b)) / 2}
				y="316"
				text-anchor="middle"
				dominant-baseline="middle"
				font-size="7.8"
				fill="#334155">{b.text}</text
			>
		{/each}
		{#each faTrain.slice(0, 4) as b, i (i)}
			<line
				x1={px(b.a) + 4}
				y1="299"
				x2={px(b.a) + 4}
				y2="304"
				stroke={FLOW}
				stroke-width="1"
				marker-end="url(#ml-flow)"
			/>
		{/each}

		<!-- 时间轴 -->
		<line x1={X0} y1="338" x2={X1} y2="338" stroke={LEAD} stroke-width="1" />
		{#each ticks as t (t)}
			<line x1={px(t)} y1="338" x2={px(t)} y2="343" stroke={LEAD} stroke-width="1" />
			<text x={px(t)} y="354" text-anchor="middle" font-size="8.5" fill={DIM}>{t}</text>
		{/each}
		<text x={X1} y="333" text-anchor="end" font-size="7.6" fill={DIM}>
			时间（示意，单位只表示先后）
		</text>

		<!-- ③ 四条注释 -->
		<text x="24" y="376" font-size="10.2" fill="#334155">
			同步：采样与训练严格串行；共置下一轮还要把 KV 和权重各卸一次——只有一批卡时只能这样。
		</text>
		<text x="24" y="394" font-size="10.2" fill="#334155">
			单步预取：训练 R 一开跑就把 R+1 的采样发出去，训练 R+1 吃的正是这份数据；采样用权重 R、训练用权重 R+1，
			数据比模型旧一步。
		</text>
		<text x="24" y="412" font-size="10.2" fill="#334155">
			全异步：worker 常驻把完成的组塞进缓冲，训练每步取 1 个 batch、取不到就等；权重每 N 步才同步一次
			（--update-weights-interval，默认 1；N &gt; 1 时版本号不再等于步数，--max-weight-staleness 要求 N = 1）。
		</text>
		<text x="24" y="430" font-size="10.2" fill={LOOP}>
			只有 --fully-async 能在共置下跑（单步预取被 assert 拒掉），而且共置时训练窗口里生成整段停，仍是轮流。
		</text>
	</svg>
	<figcaption>
		<b>M-1 · 训练侧：一轮怎么转。</b>这条环里只有 <b>A</b>：采样由 SGLang 引擎承担，训练走训练后端，
		每一轮结束把新权重搬回引擎，下一轮采样才用得上新策略。扩散（B）和编排（C）都不在这条链上。
		训练进程拿到的从来不是样本本身，而是一个引用（分片下标 + 对象存储里的地址）。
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
