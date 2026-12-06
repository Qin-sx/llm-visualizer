<script lang="ts">
	/**
	 * 训练侧 · 卡怎么分、显存怎么轮、权重怎么搬进去。
	 *
	 * 数字口径与 M-2 一致：8 张卡训练 + 8 张卡推理（--actor-num-nodes 1
	 * --actor-num-gpus-per-node 8 --rollout-num-gpus 8 --rollout-num-gpus-per-engine 2）。
	 * 下半是共置一轮的三条轨道：训练卡 HBM / host / 引擎卡 HBM，四个相位。
	 */
	import { FIG, DIM, LOOP, LEAD, FLOW } from './palette';

	const W = 1080;
	const H = 742;

	const tones = FIG;

	const chips = ['cuda_ipc', 'broadcast ★', 'broadcast_packed', 'p2p', 'disk-delta', 'ici'];

	/* 交接：三条轨道 × 四个相位 */
	const PX = [136, 366, 596, 826];
	const PW = 224;
	const PHASE = ['训练步末', '训练完让位', '同步权重', '采样'];

	const LANES = [
		{ y: 224, label: '训练卡 HBM' },
		{ y: 272, label: 'host（pinned）' },
		{ y: 320, label: '引擎卡 HBM' }
	];

	const FILL = {
		ok: { fill: FIG.ffn.fill, stroke: FIG.ffn.stroke, ink: '#3d6b2f' },
		gone: { fill: '#ffffff', stroke: LEAD, ink: '#64748b' },
		host: { fill: FIG.io.fill, stroke: FIG.io.stroke, ink: '#2f4f7a' },
		actor: { fill: FIG.attn.fill, stroke: FIG.attn.stroke, ink: '#7c4a10' }
	};

	type Cell = { t: string; k: keyof typeof FILL } | null;
	const GRID: Cell[][] = [
		[
			{ t: '参数在算', k: 'actor' },
			{ t: '让出 HBM', k: 'gone' },
			{ t: '上传后重排', k: 'actor' },
			{ t: '在 host', k: 'gone' }
		],
		[
			{ t: '上一步的备份', k: 'host' },
			{ t: '最新参数', k: 'host' },
			null,
			{ t: '备份留着', k: 'host' }
		],
		[
			{ t: '已释放', k: 'gone' },
			{ t: '已释放', k: 'gone' },
			{ t: '新权重就位', k: 'ok' },
			{ t: '在跑', k: 'ok' }
		]
	];

	/* 三跳 */
	const HOPS = [
		{ k: '每步末 · D2H', t: '训练卡 → host（2 B/参数）', tone: LOOP },
		{ k: '同步前 · H2D', t: 'host → 训练卡（2 B/参数）', tone: FIG.io.stroke },
		{ k: '然后 · CUDA IPC', t: '训练卡 → 引擎卡（不碰 host）', tone: FLOW }
	];

	/* 四种配置 */
	const CONFIGS = [
		{ name: '默认共置', a: 'D2H 每步 + H2D 每轮', b: '两次全参数，同步慢的根源' },
		{ name: '--no-offload-train', a: 'actor 常驻，同步仍读 host', b: '省的是让位，不省这两跳' },
		{ name: 'LoRA + base 留 host', a: '只推 adapter', b: '唯一接近零搬运的配置' },
		{ name: '分离（不同卡）', a: '读 live GPU 参数，只走网络', b: '这条路径才真不碰 host' }
	];
</script>

<figure class="fig">
	<svg
		viewBox={`0 0 ${W} ${H}`}
		role="img"
		aria-label="8+8 张卡的两种分法、共置一轮的三条轨道与四个相位，以及权重同步的三段式"
	>
		<defs>
			<marker
				id="mg-flow"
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

		<!-- ① 共置：同一批 8 张卡 -->
		<rect x="24" y="20" width="508" height="142" rx="8" fill="#f8fafc" stroke={LEAD} />
		<text x="40" y="40" font-size="11" font-weight="650" fill="#0f172a">共置：同一批 8 张卡，两个角色</text>
		<rect x="44" y="52" width="476" height="18" rx="4" fill={tones.attn.fill} stroke={tones.attn.stroke} />
		<text x="282" y="65" text-anchor="middle" font-size="8.4" fill="#7c4a10">
			训练 · 8 个 rank（每 rank 1 卡）
		</text>
		{#each Array(8) as _, i (i)}
			<rect x={44 + i * 60} y="76" width="56" height="22" rx="4" fill="#fff" stroke={LEAD} />
			<text x={72 + i * 60} y="90" text-anchor="middle" font-size="7.2" fill={DIM}>{i}</text>
		{/each}
		{#each Array(4) as _, k (k)}
			<rect x={44 + k * 120} y="104" width="116" height="20" rx="4" fill={tones.io.fill} stroke={tones.io.stroke} />
			<text x={102 + k * 120} y="117" text-anchor="middle" font-size="8" fill="#2f4f7a">
				引擎 {k + 1} · 2 卡
			</text>
		{/each}
		<text x="40" y="142" font-size="8.8" fill={DIM}>
			卡数 = max(8, 8) = 8：训练把 8 张切成 8 份，引擎切成 4 份 × 2 卡
		</text>
		<text x="40" y="155" font-size="8.8" fill="#8a6a10">同一批卡轮流用：训练时引擎让显存，采样时训练让显存</text>

		<!-- ② 分离：8 + 8 = 16 -->
		<rect x="548" y="20" width="508" height="142" rx="8" fill="#f8fafc" stroke={LEAD} />
		<text x="564" y="40" font-size="11" font-weight="650" fill="#0f172a">分离：训练 8 张 + 推理 8 张 = 16 张</text>
		<rect x="564" y="52" width="228" height="18" rx="4" fill={tones.attn.fill} stroke={tones.attn.stroke} />
		<text x="678" y="65" text-anchor="middle" font-size="8.4" fill="#7c4a10">训练 · 8 卡</text>
		<rect x="800" y="52" width="236" height="18" rx="4" fill={tones.io.fill} stroke={tones.io.stroke} />
		<text x="918" y="65" text-anchor="middle" font-size="8.4" fill="#2f4f7a">
			推理 · 8 卡（4 引擎 × 2）
		</text>
		{#each Array(16) as _, i (i)}
			<rect
				x={564 + i * 29.5}
				y="76"
				width="26"
				height="22"
				rx="4"
				fill={i < 8 ? tones.attn.fill : tones.io.fill}
				stroke={i < 8 ? tones.attn.stroke : tones.io.stroke}
			/>
		{/each}
		<text x="564" y="142" font-size="8.8" fill={DIM}>
			卡数 = 8 + 8 = 16，正好是 M-2 那张 PG 的 16 个 bundle
		</text>
		<text x="564" y="155" font-size="8.8" fill="#8a6a10">
			actor 视图 = bundles[0:8]，rollout 视图 = bundles[8:16]
		</text>

		<!-- ③ 一轮里谁在卡上 -->
		<text x="24" y="192" font-size="10.5" font-weight="650" fill="#0f172a">
			共置时一轮里谁在卡上：三条轨道，四个相位
		</text>

		{#each PHASE as p, i (i)}
			<text x={PX[i] + PW / 2} y="212" text-anchor="middle" font-size="8.4" fill="#334155">{p}</text>
		{/each}

		{#each LANES as lane, li (lane.label)}
			<rect
				x="24"
				y={lane.y}
				width="1032"
				height="34"
				fill={li % 2 === 0 ? '#ffffff' : '#f1f5f9'}
				stroke="#eef2f7"
			/>
			<text x="32" y={lane.y + 21} font-size="8.4" fill="#475569">{lane.label}</text>
		{/each}

		{#each GRID as row, li (li)}
			{#each row as c, i (i)}
				{#if c}
					{@const s = FILL[c.k]}
					<rect
						x={PX[i] + 2}
						y={LANES[li].y + 3}
						width={PW - 4}
						height="28"
						rx="5"
						fill={s.fill}
						stroke={s.stroke}
						stroke-dasharray={c.k === 'gone' ? '3 2.5' : undefined}
					/>
					<text
						x={PX[i] + PW / 2}
						y={LANES[li].y + 21}
						text-anchor="middle"
						font-size="8.4"
						fill={s.ink}>{c.t}</text
					>
				{/if}
			{/each}
		{/each}

		<!-- 三跳 -->
		{#each HOPS as h, i (h.k)}
			{@const x = 24 + i * 348}
			<rect x={x} y="364" width="332" height="30" rx="6" fill="#fff" stroke={LEAD} />
			<text x={x + 12} y="383" font-size="8.4" font-weight="650" fill={h.tone}>{h.k}</text>
			<text x={x + 122} y="383" font-size="8.2" fill="#334155">{h.t}</text>
		{/each}
		<text x="24" y="412" font-size="9.2" fill={LOOP}>
			所以共置下确实有 GPU→CPU→GPU：一次是训练步末的备份，一次是同步前的重装；中间还夹一次 HF 布局重排。
		</text>

		<!-- ④ 每轮结尾：新权重怎么进引擎 -->
		<text x="24" y="440" font-size="10.5" font-weight="650" fill="#0f172a">
			每轮结尾：把新权重搬进那 4 个引擎（同一个 PG 里的事）
		</text>

		<rect x="24" y="450" width="246" height="104" rx="8" fill="#fff" stroke={LEAD} />
		<text x="40" y="470" font-size="10" font-weight="650" fill="#334155">训练后端 · 分桶</text>
		<text x="40" y="492" font-size="9" fill={DIM}>HF 名字 → GPU 张量</text>
		<text x="40" y="510" font-size="9" fill={DIM}>512 MiB 一桶</text>
		<text x="40" y="528" font-size="9" fill={DIM}>同一份 HF 输入的张量同桶</text>

		<line x1="272" y1="502" x2="290" y2="502" stroke={FLOW} stroke-width="1.3" marker-end="url(#mg-flow)" />

		<rect x="292" y="450" width="326" height="104" rx="8" fill="#fff" stroke={LEAD} />
		<text x="308" y="470" font-size="10" font-weight="650" fill="#334155">
			传输 · 共置只有 cuda_ipc，分离默认 broadcast ★
		</text>
		{#each chips as c, i (c)}
			<rect
				x={i % 2 === 0 ? 304 : 464}
				y={480 + Math.floor(i / 2) * 21}
				width="150"
				height="18"
				rx="4"
				fill={c === 'cuda_ipc' ? tones.out.fill : c.startsWith('broadcast ') ? tones.attn.fill : '#f8fafc'}
				stroke={c === 'cuda_ipc' ? tones.out.stroke : c.startsWith('broadcast ') ? tones.attn.stroke : LEAD}
			/>
			<text
				x={(i % 2 === 0 ? 304 : 464) + 75}
				y={489.5 + Math.floor(i / 2) * 21}
				text-anchor="middle"
				dominant-baseline="middle"
				font-size="8.2"
				fill="#334155">{c}</text
			>
		{/each}

		<line x1="620" y1="502" x2="638" y2="502" stroke={FLOW} stroke-width="1.3" marker-end="url(#mg-flow)" />

		<rect x="640" y="450" width="416" height="104" rx="8" fill="#fff" stroke={LEAD} />
		<text x="656" y="470" font-size="10" font-weight="650" fill="#334155">引擎侧 · 会话帧</text>
		<text x="656" y="492" font-size="9" fill="#334155">pause → begin → 落地权重 → set version</text>
		<text x="656" y="510" font-size="9" fill="#334155">→ end → resume</text>
		<text x="656" y="532" font-size="8.6" fill={DIM}>落地三选一：按张量 / 分布式 / 从盘；4 个引擎逐个走</text>

		<text x="24" y="576" font-size="9.4" fill={LOOP}>
			实测：1T 级 53.3 s → 7.2 s（−86%），745B 级 58.3 s → 8.5 s。
		</text>
		<text x="24" y="592" font-size="9.2" fill={DIM}>
			快在：分桶、异步 NCCL、P2P 双缓冲、PP 解耦、只传增量；版本号是契约，跨度超过 max(3, 间隔+1) 不许混。
		</text>

		<!-- ⑤ 四种配置 -->
		{#each CONFIGS as c, i (c.name)}
			{@const x = 24 + i * 258}
			<rect x={x} y="606" width="246" height="54" rx="7" fill="#fff" stroke={LEAD} />
			<text x={x + 12} y="624" font-size="8.4" font-weight="650" fill="#334155">{c.name}</text>
			<text x={x + 12} y="639" font-size="7.8" fill="#0f172a">{c.a}</text>
			<text x={x + 12} y="652" font-size="7.2" fill={DIM}>{c.b}</text>
		{/each}

		<!-- ⑥ 底注 -->
		<text x="24" y="682" font-size="9" fill="#334155">
			共置时让出的是 weights / kv_cache / cuda_graph 三块，默认只卸 KV 和权重（cuda_graph 跟着 KV 走）；训练侧整份参数约 6× 权重，装不下就卸到 host（--offload-train-target cpu，或 disk）。
		</text>
		<text x="24" y="700" font-size="9" fill={LOOP}>
			所以每次 resume 前都得重新下发一遍权重（--update-weights-interval 只能是 1），或让权重常驻（--offload-rollout-level kv_cache）。
		</text>
		<text x="24" y="718" font-size="9" fill="#334155">
			要省掉这两跳只有两条路：让引擎侧常驻、只同步增量（LoRA），或者分离部署，让 actor 一直留在卡上。
		</text>
	</svg>
	<figcaption>
		<b>M-3 · 卡怎么分、显存怎么轮、权重怎么搬。</b>沿用 M-2 的算例：8 张卡训练 + 8 张卡推理。分离是 16 张两块地，
		共置是同一批 8 张切成 4 个引擎（每个 2 卡）与 8 个 rank（每个 1 卡）；卡上同一时刻只有一方，所以一轮里参数要经
		host 往返两次，重排成 HF 名之后才用 CUDA IPC 写进引擎。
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
