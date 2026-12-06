<script lang="ts">
	/**
	 * 训练侧总图：强化学习后训练在干什么（不讲实现，只讲这一轮在做什么）。
	 *
	 * 顺序：出题 → 同一题答 n 遍 → 打分 → 更新参数 → 回到出题。
	 * 之所以要「答 n 遍」，是因为题没有标准答案：好坏只能靠同一题的多个答案互相比出来。
	 */
	import { FIG, DIM, FLOW, LEAD, LOOP } from './palette';

	const W = 1080;
	const H = 552;

	const steps = [
		['① 出题', '从题库抽一批 prompt', '数据集'],
		['② 同一题答 n 遍', '每题答 n 次（示例 8 次）', 'SGLang 引擎（A）'],
		['③ 打分', '对错由校验器判；也可模型判', 'reward 函数'],
		['④ 更新参数', '对的答案加权，错的降权', '训练后端']
	];

	// 8 条答案：3 条对（绿）、5 条错（灰）
	const answers = [1, 0, 1, 0, 1, 0, 0, 0];

	const cost = [
		['采样', 70, FIG.attn.fill],
		['训练', 20, FIG.io.fill],
		['换权重 + 同步', 10, FIG.op.fill]
	];
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="强化学习后训练的一轮：出题、同一题答 n 遍、打分、更新参数，再回到出题">
		<defs>
			<marker
				id="mi-flow"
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
				id="mi-loop"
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

		<text x="24" y="30" font-size="10" font-weight="650" fill="#334155">
			一句话：模型自己出答案，再用分数决定哪些答案值得学
		</text>

		<!-- 四步 -->
		{#each steps as [title, note, who], i (title)}
			<rect x={24 + i * 258} y="46" width="234" height="76" rx="8" fill={FIG.white.fill} stroke={LEAD} />
			<text x={38 + i * 258} y="68" font-size="11" font-weight="650" fill="#0f172a">{title}</text>
			<text x={38 + i * 258} y="88" font-size="8.6" fill="#334155">{note}</text>
			<text x={38 + i * 258} y="108" font-size="8" fill={DIM}>谁做：{who}</text>
		{/each}
		{#each [0, 1, 2] as i (i)}
			<line
				x1={258 + i * 258}
				y1="84"
				x2={274 + i * 258}
				y2="84"
				stroke={FLOW}
				stroke-width="1.3"
				marker-end="url(#mi-flow)"
			/>
		{/each}

		<!-- 回环 -->
		<path
			d="M 1026,122 L 1026,142 L 141,142 L 141,124"
			fill="none"
			stroke={LOOP}
			stroke-width="1.3"
			stroke-dasharray="5 4"
			marker-end="url(#mi-loop)"
		/>
		<text x="330" y="158" font-size="9" fill={LOOP}>
			转到下一轮：模型已经变了一点，所以同一批题会答得不一样——这就是"训练在进步"
		</text>

		<!-- 答 n 遍的示意 -->
		<rect x="24" y="176" width="1032" height="164" rx="10" fill="#f8fafc" stroke={LEAD} stroke-dasharray="4 4" />
		<text x="40" y="196" font-size="9.5" font-weight="650" fill="#334155">
			② 为什么非得答 n 遍：没有标准答案，好坏只能互相比出来
		</text>
		<text x="700" y="196" font-size="8.2" fill={DIM}>
			n 是组大小（GRPO）：常用 4–16，示例取 8
		</text>

		<rect x="44" y="212" width="132" height="44" rx="7" fill="#fff" stroke={LEAD} />
		<text x="56" y="232" font-size="9.5" fill="#334155">同一道题</text>
		<text x="56" y="246" font-size="8" fill={DIM}>prompt（题面）</text>

		{#each answers as ok, i (i)}
			<rect
				x={196 + (i % 4) * 96}
				y={i < 4 ? 208 : 262}
				width="88"
				height="34"
				rx="6"
				fill={ok ? FIG.out.fill : '#fff'}
				stroke={ok ? FIG.out.stroke : LEAD}
			/>
			<text x={208 + (i % 4) * 96} y={i < 4 ? 229 : 283} font-size="8.4" fill={ok ? '#2f5a20' : DIM}>
				答 {i + 1}{ok ? ' · 对' : ' · 错'}
			</text>
		{/each}

		<line x1="596" y1="234" x2="612" y2="234" stroke={FLOW} stroke-width="1.3" marker-end="url(#mi-flow)" />

		<rect x="620" y="208" width="180" height="44" rx="7" fill={FIG.out.fill} stroke={FIG.out.stroke} />
		<text x="632" y="228" font-size="9" fill="#2f5a20">对的 3 条：权重调高</text>
		<text x="632" y="242" font-size="8" fill="#334155">它们是"这次值得学"的样本</text>
		<rect x="620" y="262" width="180" height="40" rx="7" fill="#fff" stroke={LEAD} />
		<text x="632" y="280" font-size="9" fill="#334155">错的 5 条：权重调低</text>
		<text x="632" y="294" font-size="8" fill={DIM}>不是丢掉，是不照它学</text>

		<line x1="800" y1="234" x2="816" y2="234" stroke={FLOW} stroke-width="1.3" marker-end="url(#mi-flow)" />
		<rect x="824" y="208" width="216" height="94" rx="7" fill={FIG.io.fill} stroke={FIG.io.stroke} />
		<text x="836" y="228" font-size="9" fill="#2f4f7a">这一题的梯度</text>
		<text x="836" y="246" font-size="8.2" fill="#334155">n 条轨迹一起算：</text>
		<text x="836" y="262" font-size="8.2" fill="#334155">对多的那条路，概率往上推</text>
		<text x="836" y="278" font-size="8.2" fill="#334155">对少的，往下压</text>
		<text x="836" y="294" font-size="8" fill={DIM}>n 越大，比出来的信号越稳</text>

		<!-- 时间怎么看 -->
		<text x="24" y="366" font-size="9.5" font-weight="650" fill="#334155">
			一轮的时间不靠估：日志里是这三个数
		</text>
		<rect x="24" y="376" width="336" height="54" rx="7" fill="#fff" stroke={LOOP} />
		<text x="36" y="396" font-size="8.6" font-family="ui-monospace, monospace" fill={LOOP}>perf/rollout_time</text>
		<text x="36" y="412" font-size="8.2" fill="#334155">采样这一段：发请求到样本收齐</text>
		<text x="36" y="424" font-size="7.8" fill={DIM}>含排队与打分</text>

		<rect x="372" y="376" width="336" height="54" rx="7" fill="#fff" stroke={LEAD} />
		<text x="384" y="396" font-size="8.6" font-family="ui-monospace, monospace" fill="#334155">perf/train_wait_time</text>
		<text x="384" y="412" font-size="8.2" fill="#334155">训练侧干等着采样出数据</text>
		<text x="384" y="424" font-size="7.8" fill={DIM}>等得越久，采样越慢</text>

		<rect x="720" y="376" width="336" height="54" rx="7" fill="#fff" stroke={FIG.attn.stroke} />
		<text x="732" y="396" font-size="8.6" font-family="ui-monospace, monospace" fill="#7c4a10">perf/actor_train_time</text>
		<text x="732" y="412" font-size="8.2" fill="#334155">真正在算梯度的时间</text>
		<text x="732" y="424" font-size="7.8" fill={DIM}>不含等数据</text>

		<text x="24" y="448" font-size="9" fill="#334155">
			判据：采样与训练<tspan font-weight="650">大致相当</tspan>才健康；一边远大于另一边 = 卡分得不均。
		</text>
		<text x="24" y="466" font-size="9" fill={LOOP}>
			采样侧队列长期空着 = 采样是瓶颈、该加引擎；队列一直满 = 训练跟不上、该加训练卡。
		</text>
		<text x="24" y="484" font-size="7.8" fill={DIM}>
			注：上面这类数字是示意值（例：98.6 / 101.2 / 41.3），只能看相对关系，别当基准。
		</text>

		<!-- 结论 -->
		<text x="24" y="512" font-size="9.6" fill={LOOP}>
			所以这条链上只有两个角色：采样侧跑推理引擎（就是 A），训练侧跑训练后端，中间靠"换权重"接起来。
		</text>
		<text x="24" y="532" font-size="9.6" fill="#334155">
			下面五张分图回答同一件事的不同追问：一轮怎么排时间、谁在哪占多少卡、卡怎么分权重怎么搬、挂了怎么办、采样段内部怎么并行。
		</text>
	</svg>
	<figcaption>
		<b>M · 强化学习后训练在干什么。</b>没有标准答案也能学：同一题答 n 遍，用分数比出哪条路更好，
		再把参数往那条路上推一点。这条链的两端分别是采样引擎与训练后端。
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
