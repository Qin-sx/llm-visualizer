<script lang="ts">
	/**
	 * 训练侧 · 谁在哪、占多少卡。
	 *
	 * 头节点上一个普通进程拿着 Ray 句柄；真正干活的只有两类 cell：推理 cell 与训练 cell，
	 * 它们从同一个 placement group 的两段切片里拿卡。下半张「算一遍」把一张卡一条地算平。
	 */
	import { FIG, DIM, LOOP, LEAD, FLOW } from './palette';

	const W = 1080;
	const H = 566;

	const control = [
		['rollout-executor', '每轮发一次生成、收回转格式、落盘、记版本号'],
		['inference-controller', '每 5 s tick 一遍 cell：起停、判死、等权重'],
		['inference-router', '每模型 1 个，把请求转给活着的引擎'],
		['session-server', 'agentic 任务的多轮会话状态'],
		['registration-reporter', '外部引擎模式才有，负责报到']
	];

	/** 示例：--actor-num-nodes 1 --actor-num-gpus-per-node 8 --rollout-num-gpus 8 --rollout-num-gpus-per-engine 2 */
	const budget = [
		['控制面 actor', '5', '0', '0', '头节点上，谁都不要卡'],
		['trainer-controller', '1', '0', '0', '头节点上，只做 fan-out'],
		['trainer actor', '8', '0.4', '8', '每个 rank 一个，各拿 1 个 bundle'],
		['推理 worker actor', '4', '0.2', '0', '0.2 只是「别把我调度到没卡的节点」'],
		['引擎子进程', '4', '2', '8', 'tp = 2，一个 cell 一套'],
		['合计', '—', '—', '16', '= 8 训练 + 8 推理，正好是 PG 的 16 个 bundle']
	];
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="训练侧的进程拓扑与卡预算：驱动进程、placement group、控制面、推理 cell、训练 cell，以及 8+8 张卡的算例">
		<defs>
			<marker
				id="mt-flow"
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

		<!-- 驱动进程 -->
		<rect x="24" y="10" width="1032" height="56" rx="8" fill="#f8fafc" stroke={LEAD} />
		<text x="40" y="28" font-size="11" font-weight="650" fill="#0f172a">
			驱动进程 · 头节点上一条 python train.py（不是 Ray actor）
		</text>
		<text x="40" y="44" font-size="9" fill={DIM}>
			内嵌 FT API :18080（GET / PATCH /api/v1/cells）· mini_ft_controller 每 10 s 探一次，退避到 300 s
		</text>
		<text x="40" y="59" font-size="9" font-weight="600" fill="#334155">
			启动顺序：① 建 PG → ② 起控制面 → ③ 起推理 cell 与引擎 → ④ 起 trainer → ⑤ 进训练循环
		</text>

		<line x1="540" y1="66" x2="540" y2="76" stroke={FLOW} stroke-width="1.3" marker-end="url(#mt-flow)" />

		<!-- placement group -->
		<rect x="24" y="80" width="1032" height="44" rx="8" fill="#fffbeb" stroke="#d8b64a" />
		<text x="40" y="99" font-size="10.5" font-weight="650" fill="#7c5a00">
			唯一一个 placement group：N 个 {'{GPU:1, CPU:1}'} bundle，按角色切成两段
		</text>
		<text x="40" y="115" font-size="9" fill="#8a6a10">
			示例 N = 16：bundles[0:8] = 训练视图，bundles[8:16] = 推理视图；共置时 N = max(8, 8) = 8，两段完全重叠
		</text>

		<line x1="158" y1="124" x2="158" y2="140" stroke={LEAD} stroke-dasharray="3 3" />
		<line x1="494" y1="124" x2="494" y2="140" stroke={LEAD} stroke-dasharray="3 3" />
		<line x1="878" y1="124" x2="878" y2="140" stroke={LEAD} stroke-dasharray="3 3" />

		<!-- 三列标题 -->
		<text x="24" y="136" font-size="10.5" font-weight="650" fill="#334155">② 控制面 · 0 卡</text>
		<text x="308" y="136" font-size="10.5" font-weight="650" fill="#334155">③ 推理侧 · 8 卡 · 4 个引擎</text>
		<text x="700" y="136" font-size="10.5" font-weight="650" fill="#334155">④ 训练侧 · 8 卡 · 8 个 rank</text>

		<!-- 控制面 5 个池 -->
		{#each control as [name, note], i (name)}
			<rect x="24" y={146 + i * 36} width="268" height="30" rx="5" fill="#fff" stroke={LEAD} />
			<text x="34" y={160 + i * 36} font-size="8.8" font-weight="650" fill="#334155">{name}</text>
			<text x="34" y={171 + i * 36} font-size="7.6" fill={DIM}>{note}</text>
			<rect x="236" y={150 + i * 36} width="46" height="13" rx="3" fill="#f1f5f9" stroke={LEAD} />
			<text x="259" y={159.5 + i * 36} font-size="7" text-anchor="middle" fill={DIM}>0 卡</text>
		{/each}

		<!-- 推理侧 -->
		<rect x="308" y="146" width="372" height="56" rx="8" fill={FIG.io.fill} stroke={FIG.io.stroke} />
		<text x="320" y="162" font-size="9.6" font-weight="650" fill="#2f4f7a">cell（故障域）· 4 个</text>
		<rect x="616" y="150" width="56" height="13" rx="3" fill="#fff" stroke={FIG.io.stroke} />
		<text x="644" y="159.5" font-size="7" text-anchor="middle" fill="#2f4f7a">2 卡 / 个</text>
		<text x="320" y="178" font-size="8.2" fill="#334155">要么整体在、要么整体判死；重启 = 换 workers_hash</text>
		<text x="320" y="193" font-size="8.2" fill="#334155">Uninitialized → Initializing → PendingWeights → Serving ⇄ Errored</text>

		<line x1="494" y1="202" x2="494" y2="212" stroke={FLOW} stroke-width="1.2" marker-end="url(#mt-flow)" />

		<rect x="308" y="216" width="372" height="46" rx="8" fill="#fff" stroke={LEAD} />
		<text x="320" y="232" font-size="9.4" font-weight="650" fill="#334155">worker actor（每 cell 1 个）</text>
		<rect x="600" y="220" width="72" height="13" rx="3" fill="#f1f5f9" stroke={LEAD} />
		<text x="636" y="229.5" font-size="7" text-anchor="middle" fill={DIM}>0.2 卡占位</text>
		<text x="320" y="247" font-size="8.2" fill={DIM}>拿真卡号 = pg_reordered_gpu_ids[slot]</text>
		<text x="320" y="258" font-size="8.2" fill={DIM}>负责拉起并盯着下面的引擎进程</text>

		<line x1="494" y1="262" x2="494" y2="272" stroke={FLOW} stroke-width="1.2" marker-end="url(#mt-flow)" />

		<rect x="308" y="276" width="372" height="56" rx="8" fill={FIG.io.fill} stroke={FIG.io.stroke} />
		<text x="320" y="292" font-size="9.4" font-weight="650" fill="#2f4f7a">sglang.launch_server 子进程（就是 A）</text>
		<rect x="612" y="280" width="60" height="13" rx="3" fill="#fff" stroke={FIG.io.stroke} />
		<text x="642" y="289.5" font-size="7" text-anchor="middle" fill="#2f4f7a">实占 2 卡</text>
		<text x="320" y="309" font-size="8.2" fill="#334155">端口 8000 起；启动前被 launch gate 卡住，</text>
		<text x="320" y="322" font-size="8.2" fill="#334155">等到第一版权重才放行（Serving）</text>

		<!-- 训练侧 -->
		<rect x="700" y="146" width="356" height="42" rx="8" fill="#fff" stroke={LEAD} />
		<text x="712" y="162" font-size="9.4" font-weight="650" fill="#334155">trainer-controller</text>
		<rect x="982" y="150" width="60" height="13" rx="3" fill="#f1f5f9" stroke={LEAD} />
		<text x="1012" y="159.5" font-size="7" text-anchor="middle" fill={DIM}>0 卡 · 1 CPU</text>
		<text x="712" y="178" font-size="8.2" fill={DIM}>收一条训练命令，并发 fan-out 给下面 8 个 rank</text>

		<line x1="878" y1="188" x2="878" y2="198" stroke={FLOW} stroke-width="1.2" marker-end="url(#mt-flow)" />

		<rect x="700" y="202" width="356" height="50" rx="8" fill={FIG.attn.fill} stroke={FIG.attn.stroke} />
		<text x="712" y="218" font-size="9.4" font-weight="650" fill="#7c4a10">trainer cell · 1 个</text>
		<rect x="982" y="206" width="60" height="13" rx="3" fill="#fff" stroke={FIG.attn.stroke} />
		<text x="1012" y="215.5" font-size="7" text-anchor="middle" fill="#7c4a10">不带卡</text>
		<text x="712" y="234" font-size="8.2" fill="#334155">三态 + worker_handles 冻进状态，重启能接上</text>
		<text x="712" y="245" font-size="8.2" fill="#334155">心跳跑在独立并发组（否则训练卡住时误判）</text>

		<line x1="878" y1="252" x2="878" y2="262" stroke={FLOW} stroke-width="1.2" marker-end="url(#mt-flow)" />

		<rect x="700" y="266" width="356" height="66" rx="8" fill={FIG.attn.fill} stroke={FIG.attn.stroke} />
		<text x="712" y="282" font-size="9.4" font-weight="650" fill="#7c4a10">trainer actor × 8（Megatron / FSDP2 / torchtitan）</text>
		<rect x="982" y="270" width="60" height="13" rx="3" fill="#fff" stroke={FIG.attn.stroke} />
		<text x="1012" y="279.5" font-size="7" text-anchor="middle" fill="#7c4a10">各实占 1 卡</text>
		<text x="712" y="298" font-size="8.2" fill="#334155">每个 rank 一个 actor，声明 0.4 卡占位、拿 1 个 bundle</text>
		<text x="712" y="311" font-size="8.2" fill="#334155">--train-backend 决定是 Megatron、FSDP2 还是 torchtitan</text>
		<text x="712" y="324" font-size="8.2" fill={DIM}>训练卡上的模型分片由 TP / PP / DP 决定</text>

		<!-- 算一遍 -->
		<text x="24" y="356" font-size="10.5" font-weight="650" fill="#0f172a">
			算一遍：8 张卡训练 + 8 张卡推理
		</text>
		<text x="300" y="356" font-size="8.4" fill={DIM}>
			--actor-num-nodes 1 --actor-num-gpus-per-node 8 --rollout-num-gpus 8 --rollout-num-gpus-per-engine 2
		</text>

		<rect x="24" y="366" width="1032" height="126" rx="8" fill="#fcfdfe" stroke="#e2e8f0" />
		<text x="40" y="382" font-size="8" font-weight="650" fill="#64748b">谁</text>
		<text x="230" y="382" font-size="8" font-weight="650" fill="#64748b">几个</text>
		<text x="292" y="382" font-size="8" font-weight="650" fill="#64748b">每份声明（卡）</text>
		<text x="392" y="382" font-size="8" font-weight="650" fill="#64748b">真实占卡</text>
		<text x="492" y="382" font-size="8" font-weight="650" fill="#64748b">说明</text>

		{#each budget as [who, num, per, real, note], i (who)}
			<text x="40" y={400 + i * 18} font-size="8.4" font-weight="600" fill={i === 5 ? '#0f172a' : '#334155'}>{who}</text>
			<text x="230" y={400 + i * 18} font-size="8.4" fill="#334155">{num}</text>
			<text x="292" y={400 + i * 18} font-size="8.4" fill="#334155">{per}</text>
			<text x="392" y={400 + i * 18} font-size="8.4" font-weight="650" fill={i === 5 ? LOOP : '#0f172a'}>{real}</text>
			<text x="492" y={400 + i * 18} font-size="8.2" fill={DIM}>{note}</text>
		{/each}

		<text x="24" y="512" font-size="8.6" fill="#8a6a10">
			共置时这张表不变，只是推理视图和训练视图取同一段 bundle：8 张卡两边轮流用，谁上谁下由 offload 决定。
		</text>

		<text x="24" y="534" font-size="9.6" fill={LOOP}>
			只有两类东西真的占卡：引擎子进程（每引擎 2 卡）与 trainer actor（每 rank 1 卡）；其余全是不占卡的壳。
		</text>
		<text x="24" y="550" font-size="9.6" fill="#334155">
			扩容只有两个旋钮：引擎数（--rollout-num-gpus ÷ --rollout-num-gpus-per-engine）与 rank 数，二者共享同一个 PG。
		</text>
	</svg>
	<figcaption>
		<b>M-2 · 谁在哪、占多少卡。</b>上半是拓扑与启动顺序（每个框一行说明它在这一轮里干什么），下半把
		「8 + 8 张卡」一条条算平：哪些是真实占卡、哪些只是 Ray 的占位声明。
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
