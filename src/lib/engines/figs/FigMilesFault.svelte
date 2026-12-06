<script lang="ts">
	/**
	 * 训练侧 · 一个引擎挂了会发生什么。
	 *
	 * 不修它，换一个新的：摘出路由 → 报给外部控制器 → 重启成新身份 → 等权重 → 再接回。
	 */
	import { FIG, DIM, FLOW, LEAD, LOOP } from './palette';

	const W = 1080;
	const H = 474;

	const steps = [
		['① 检测', 'health_generate 连续 3 次失败'],
		['② 退服', '先从 router 摘掉，再重试 120 s'],
		['③ 上报', 'GET / PATCH /api/v1/cells'],
		['④ 重启', '外部控制器起，身份变了'],
		['⑤ 等权重', 'PendingWeights，不进路由'],
		['⑥ 再接回', '下一轮权重更新后进 Serving']
	];

	const detail = [
		['失败是常态：', 'OOM、NCCL 卡死、段错误', '都按同一个流程走'],
		['摘得越快越好：', '重试期别的请求', '不会再打到它身上'],
		['head 上的 FT API', '内部控制器用 Ray 状态', '一起决定重启谁'],
		['generation + 1', 'pseudo-hash 变成新值', '上层视为陌生 cell'],
		['只加载权重', '不做初始化', '也不注册到路由'],
		['hash 对得上才放行', '否则一直空转', '宁可等，不带旧权重']
	];
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="容错的六段：检测、退服、上报、重启、等权重、再接回">
		<defs>
			<marker
				id="mf-flow"
				viewBox="0 0 10 10"
				refX="9"
				refY="5"
				markerWidth="5.5"
				markerHeight="5.5"
				orient="auto-start-reverse"
			>
				<path d="M 0 0 L 10 5 L 0 10 z" fill={FLOW} />
			</marker>
		</defs>

		<text x="24" y="24" font-size="9.5" fill="#334155">
			对象是一台 <tspan font-weight="700">SGLang 推理引擎</tspan>（inference cell = 2 张卡 + 1 个 launch_server 子进程 + 它的权重版本）——不是训练侧。
		</text>
		<text x="24" y="36" font-size="9" fill={DIM}>
			前提：这一轮的样本已经算完或可以丢掉，所以「让这一个格退出」比「抢救它」便宜。
		</text>

		{#each steps as [title, note], i (title)}
			<rect
				x={24 + i * 172}
				y="44"
				width="160"
				height="56"
				rx="8"
				fill={i === 3 ? FIG.attn.fill : FIG.white.fill}
				stroke={i === 3 ? FIG.attn.stroke : LEAD}
			/>
			<text x={36 + i * 172} y="64" font-size="10.5" font-weight="650" fill="#0f172a">{title}</text>
			<text x={36 + i * 172} y="82" font-size="8.2" fill={DIM}>{note}</text>
		{/each}
		{#each [0, 1, 2, 3, 4] as i (i)}
			<line
				x1={184 + i * 172}
				y1="72"
				x2={196 + i * 172}
				y2="72"
				stroke={FLOW}
				stroke-width="1.3"
				marker-end="url(#mf-flow)"
			/>
		{/each}

		<!-- 每段下方的注记 -->
		{#each detail as [lead, a, b], i (lead)}
			<text x={24 + i * 172} y="120" font-size="7.6" font-weight="650" fill="#334155">{lead}</text>
			<text x={24 + i * 172} y="132" font-size="7.6" fill={DIM}>{a}</text>
			<text x={24 + i * 172} y="144" font-size="7.6" fill={DIM}>{b}</text>
		{/each}

		<!-- 身份变化 -->
		<rect x="24" y="162" width="1032" height="66" rx="10" fill="#fef2f2" stroke={LOOP} stroke-dasharray="5 4" />
		<text x="40" y="182" font-size="9.8" font-weight="650" fill={LOOP}>
			只有「身份」变了：名字、槽位、cell_index 都不变，变的是 workers_hash
		</text>
		<text x="40" y="200" font-size="8.6" fill="#334155">
			同一份代码、同一张卡，重启前后是两个 cell。上层靠 hash 判断「这是我认识的那个吗」，认不出就等权重，不会拿旧权重顶上。
		</text>
		<text x="40" y="216" font-size="8.6" fill={DIM}>
			这也是为什么重启不能偷偷做：hash 一变，路由、权重版本、进行中的请求全部要重新对齐。
		</text>

		<!-- 两条主线 -->
		<text x="24" y="256" font-size="9.6" font-weight="650" fill="#334155">两条不能破的约定</text>
		<rect x="24" y="264" width="504" height="52" rx="8" fill="#fff" stroke={LEAD} />
		<text x="36" y="282" font-size="9" fill={LOOP}>绝不带旧权重服务</text>
		<text x="36" y="298" font-size="8.2" fill="#334155">
			PendingWeights 期间不注册路由；权重版本对不上就一直等，
		</text>
		<text x="36" y="310" font-size="8.2" fill="#334155">宁可这一格暂时不可用。</text>

		<rect x="552" y="264" width="504" height="52" rx="8" fill="#fff" stroke={LEAD} />
		<text x="564" y="282" font-size="9" fill={LOOP}>cell 是原子单位</text>
		<text x="564" y="298" font-size="8.2" fill="#334155">
			一个 cell 里任一 worker 没了，整个 cell 判死、一起拆；
		</text>
		<text x="564" y="310" font-size="8.2" fill="#334155">不会只重启其中一个 worker。</text>

		<!-- 旁注 -->
		<text x="24" y="342" font-size="9.6" font-weight="650" fill="#334155">谁来重启</text>
		<rect x="24" y="350" width="504" height="44" rx="8" fill="#f8fafc" stroke={LEAD} />
		<text x="36" y="368" font-size="8.6" fill="#334155">
			Ray 兜底：进程消失 → 状态机进 Errored → 整 cell 拆掉，只拆不重建
		</text>
		<text x="36" y="384" font-size="8.2" fill={DIM}>重建交给外面的控制器（mini_ft_controller）</text>

		<rect x="552" y="350" width="504" height="44" rx="8" fill="#f8fafc" stroke={LEAD} />
		<text x="564" y="368" font-size="8.6" fill="#334155">
			K8s 路径：resume 还没实现（NotImplementedError）
		</text>
		<text x="564" y="384" font-size="8.2" fill={DIM}>所以现在能真正「原地续跑」的是 Ray 这条</text>

		<text x="24" y="422" font-size="9.5" fill={LOOP}>
			容错的成本不在重启本身，而在「等权重」：这一段没有并行度，纯粹是恢复期的空转。
		</text>
		<text x="24" y="444" font-size="9.5" fill="#334155">
			所以真实的取舍是：坏一格就整轮作废（快、浪费已算的样本），还是等它接回来（省样本、整轮被拖慢）。
		</text>
	</svg>
	<figcaption>
		<b>M-4 · 一台推理引擎挂了。</b>这里说的引擎是 SGLang 推理侧的一个 cell，不是训练后端。不修它，换一个新的：摘路由 → 上报 → 重启成新身份 → 等权重 → 再接回。
		全程只有一段是空的——等权重。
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
