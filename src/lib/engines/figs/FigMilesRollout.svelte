<script lang="ts">
	/**
	 * 训练侧 · 一轮里的采样段：get 的四段 + 生成段的两层调度。
	 *
	 * 训练侧拿到的不是样本本身，是一个引用；真正跑 HTTP 的地方在 ② 里被放大。
	 */
	import { FIG, DIM, FLOW, LEAD, LOOP } from './palette';

	const W = 1080;
	const H = 530;

	const stages = [
		['① 快照重放', 'resume 时把上次的产物原样放回去'],
		['② 生成（下面放大）', '排队 → 一次 HTTP → 引擎 → 回填打分'],
		['③ 转训练格式', 'loss_mask / logprob / 路由记录'],
		['④ 切 DP + 落盘', '按 DP 切好，写进对象存储']
	];

	const chain = ['组调度', '一组 n 条', '信号量', 'HTTP /generate', 'router', 'SGLang 引擎'];
	const chainNote = [
		'按组提交，满一批就等',
		'n 条样本并发一波',
		'512 × 引擎数',
		'POST，超时重试',
		'挑在手最少的',
		'就是 A'
	];

	const filters = [
		['① 组级', '全程全错、全截断的组，在回填后直接丢掉'],
		['② batch 级', '超长、奖励异常、全错样本不进这一步'],
		['③ 训练侧', '截断补齐、奖励缩放、token 级掩码']
	];
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="rollout 通路：get 的四段、生成段的双层调度、三级过滤">
		<defs>
			<marker
				id="mr-flow"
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
				id="mr-loop"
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

		<!-- 四段 -->
		{#each stages as [title, note], i (title)}
			<rect x={24 + i * 256} y="24" width="240" height="52" rx="8" fill={FIG.white.fill} stroke={LEAD} />
			<text x={36 + i * 256} y="44" font-size="10.5" font-weight="650" fill="#0f172a">{title}</text>
			<text x={36 + i * 256} y="62" font-size="8.5" fill={DIM}>{note}</text>
		{/each}
		{#each [0, 1, 2] as i (i)}
			<line
				x1={264 + i * 256}
				y1="50"
				x2={280 + i * 256}
				y2="50"
				stroke={FLOW}
				stroke-width="1.3"
				marker-end="url(#mr-flow)"
			/>
		{/each}
		<text x="24" y="96" font-size="9" fill={DIM}>
			返回 RolloutDataPack(sample_indices, data_ref)：训练侧拿到的只是一个引用，不是样本本身
		</text>

		<!-- 放大区 -->
		<rect x="24" y="110" width="1032" height="248" rx="10" fill="#f8fafc" stroke={LEAD} stroke-dasharray="4 4" />
		<text x="40" y="130" font-size="9.5" font-weight="650" fill="#334155">② 内部：两层调度 —— 前 3 格在 miles 里排队限流，后 3 格才碰引擎，回填与打分又回到 miles</text>

		{#each chain as title, i (title)}
			<rect x={40 + i * 170} y="142" width="160" height="42" rx="7" fill={FIG.io.fill} stroke={FIG.io.stroke} />
			<text x={52 + i * 170} y="160" font-size="9.5" font-weight="650" fill="#2f4f7a">{title}</text>
			<text x={52 + i * 170} y="176" font-size="7.8" fill="#334155">{chainNote[i]}</text>
		{/each}
		{#each [0, 1, 2, 3, 4] as i (i)}
			<line
				x1={200 + i * 170}
				y1="163"
				x2={216 + i * 170}
				y2="163"
				stroke={FLOW}
				stroke-width="1.2"
				marker-end="url(#mr-flow)"
			/>
		{/each}

		<!-- 回填与回环 -->
		<line x1="930" y1="184" x2="930" y2="204" stroke={FLOW} stroke-width="1.2" marker-end="url(#mr-flow)" />
		<rect x="736" y="206" width="320" height="38" rx="7" fill={FIG.ffn.fill} stroke={FIG.ffn.stroke} />
		<text x="748" y="223" font-size="9" font-weight="650" fill="#2f5a20">回填 sample + 打分（reward）</text>
		<text x="748" y="237" font-size="7.6" fill="#334155">tokens / logprob / 路由记录；同一个协程里串行算奖励</text>

		<line x1="736" y1="225" x2="530" y2="225" stroke={FIG.ffn.stroke} stroke-width="1.1" stroke-dasharray="3 3" marker-end="url(#mr-flow)" />
		<rect x="380" y="206" width="146" height="38" rx="7" fill={FIG.ffn.fill} stroke={FIG.ffn.stroke} />
		<text x="392" y="223" font-size="9" font-weight="650" fill="#2f5a20">这一组完成</text>
		<text x="392" y="237" font-size="7.6" fill="#334155">completed / failed</text>

		<!-- 回到组调度 -->
		<path
			d="M 380,225 L 200,225 L 200,196"
			fill="none"
			stroke={LOOP}
			stroke-width="1.2"
			stroke-dasharray="4 3"
			marker-end="url(#mr-loop)"
		/>
		<text x="60" y="262" font-size="8.8" fill={LOOP}>
			槽位一空就接下一组：组之间是真并行，组内 n 条也并行
		</text>

		<!-- 双 while -->
		<rect x="40" y="276" width="470" height="66" rx="7" fill="#fff" stroke={LEAD} />
		<text x="52" y="292" font-size="8" font-family="ui-monospace, monospace" fill="#334155">
			while not finished:
		</text>
		<text x="52" y="306" font-size="8" font-family="ui-monospace, monospace" fill="#334155">
			{"    "}while has_capacity(inflight, n_samples):
		</text>
		<text x="52" y="320" font-size="8" font-family="ui-monospace, monospace" fill="#334155">
			{"        "}submit(generate(group))
		</text>
		<text x="52" y="334" font-size="8" font-family="ui-monospace, monospace" fill="#334155">
			{"    "}await wait_for_progress()
		</text>
		<text x="522" y="292" font-size="8.5" fill={DIM}>外层按「还没跑完的组」转，</text>
		<text x="522" y="306" font-size="8.5" fill={DIM}>内层按「还有没有空槽」塞组。</text>
		<text x="522" y="326" font-size="8.5" fill={LOOP}>reward 与 generate 不重叠：</text>
		<text x="522" y="340" font-size="8.5" fill={LOOP}>打分发生在同一条协程里。</text>

		<!-- 三级过滤 -->
		{#each filters as [title, note], i (title)}
			<rect x={24 + i * 350} y="378" width="332" height="46" rx="8" fill={FIG.op.fill} stroke={FIG.op.stroke} />
			<text x={36 + i * 350} y="396" font-size="9.5" font-weight="650" fill="#7d3540">{title}</text>
			<text x={36 + i * 350} y="412" font-size="8" fill="#334155">{note}</text>
		{/each}

		<text x="24" y="452" font-size="9.5" fill={LOOP}>
			训练侧看到的永远是「已经过完三道过滤的样本」，所以某一组的 n 条可能因为被过滤而变少，甚至整组归零。
		</text>
		<text x="24" y="474" font-size="9.5" fill="#334155">
			这也解释了 n_samples_per_prompt 与 global_batch_size 的换算里为什么要留余量：丢样本是常态，不是异常。
		</text>
	</svg>
	<figcaption>
		<b>M-5 · 一轮里的采样段。</b>四段里只有 ② 真正碰引擎；② 内部是两层调度——外层按组、内层按空槽，
		组间与组内都并行，但 reward 与生成严格串行。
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
