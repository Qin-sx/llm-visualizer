<script lang="ts">
	/**
	 * A-4 · HiSparse：主机放全量 KV，设备只留 top-k 个热槽（动画，8 步）。
	 *
	 * 和 A-3 不是一回事：A-3 按页、按 LRU 在设备/主机/盘之间倒腾，服务的是前缀复用；
	 * 这张按 token、按本步的 top-k 倒腾，服务的是稀疏注意力——模型本来就只读 top-k，
	 * 所以设备上只留 top-k 不算少算。
	 *
	 * 上：主机 pinned 里的全量 KV（权威副本），格子下面是这一步选中的 token。
	 * 左下：设备 6 个热槽（示意；真实是每请求 device_buffer_size 个），就在 HBM 上。
	 * 右下：这块缓冲的目录（token 号 → 槽号），跟着缓冲走，不是独立的一层。
	 *
	 * 代码依据：hisparse_coordinator.py:938 alloc_device_buffer 每请求一块
	 * device_buffer_size 的缓冲；swap_in(:490) 按 top-k 换入、output_locs(:526)
	 * 给 attention 用热槽位置；hisparse.py 的 load_cache_to_device_buffer_spec_mla
	 * 一个 kernel 做完「查表 + 命中跳过 + CLOCK 选要换出的槽 + 拷 miss」；
	 * hisparse_memory_pool.py:37 里 index_buf_size = size*host_to_device_ratio，
	 * 索引键全量在设备、主 KV 才分层；hisparse_spec.cuh:33 CLOCK_VICTIM_SAMPLES=6。
	 */
	import AnimBar from '$lib/components/common/AnimBar.svelte';
	import { DIM, PANEL, PANEL_EDGE } from './palette';

	const W = 1080;
	const H = 470;

	type Sel = { tok: number; state: 'hit' | 'miss'; slot: number };
	type Slot = { tok: number; state: 'hit' | 'new' | 'swap' | 'old' };
	type Step = {
		tag: string;
		cap: string;
		lines: [string, string];
		hostCount: number;
		sel: Sel[];
		slots: (Slot | null)[];
		read?: boolean;
	};

	const NSLOT = 6;
	const HOST0 = 16;

	const S = (tok: number, state: Slot['state']): Slot => ({ tok, state });

	const steps: Step[] = [
		{
			tag: '就位',
			cap: '长上下文请求到了：16 个 token 的 KV 全量落在主机，设备只留 6 个热槽。',
			lines: ['索引键只有 128 维，全量常驻设备——打分不用搬数据。', '要搬的只有主 KV：512 + 64 = 576 维。'],
			hostCount: 16,
			sel: [],
			slots: [null, null, null, null, null, null]
		},
		{
			tag: '第 1 步 · 全 miss',
			cap: 'indexer 选出 top-4 = {2, 5, 11, 14}，缓冲里一个都没有。',
			lines: ['kernel 把 4 个 token 的 KV 从主机拷进槽 0–3。', '目录记下：这几个号现在在哪个槽。'],
			hostCount: 16,
			sel: [
				{ tok: 2, state: 'miss', slot: 0 },
				{ tok: 5, state: 'miss', slot: 1 },
				{ tok: 11, state: 'miss', slot: 2 },
				{ tok: 14, state: 'miss', slot: 3 }
			],
			slots: [S(2, 'new'), S(5, 'new'), S(11, 'new'), S(14, 'new'), null, null]
		},
		{
			tag: '第 2 步 · 大部分命中',
			cap: '这一轮 {2, 5, 9, 11}：3 个已经在槽里，只有 9 要搬。',
			lines: ['命中的不动——相邻两步的 top-k 重叠很高，这是省流量的关键。', '一次只有 miss 的那几个 token 产生主机读。'],
			hostCount: 16,
			sel: [
				{ tok: 2, state: 'hit', slot: 0 },
				{ tok: 5, state: 'hit', slot: 1 },
				{ tok: 9, state: 'miss', slot: 4 },
				{ tok: 11, state: 'hit', slot: 2 }
			],
			slots: [S(2, 'hit'), S(5, 'hit'), S(11, 'hit'), S(14, 'old'), S(9, 'new'), null]
		},
		{
			tag: '第 3 步 · 槽满',
			cap: '再搬 15 进槽 5：6 个槽全满。',
			lines: ['满了以后不扩缓冲，而是换出。', '换出只改映射、不写回——主机本来就是全量。'],
			hostCount: 16,
			sel: [
				{ tok: 2, state: 'hit', slot: 0 },
				{ tok: 9, state: 'hit', slot: 4 },
				{ tok: 14, state: 'hit', slot: 3 },
				{ tok: 15, state: 'miss', slot: 5 }
			],
			slots: [S(2, 'hit'), S(5, 'old'), S(11, 'old'), S(14, 'hit'), S(9, 'hit'), S(15, 'new')]
		},
		{
			tag: '第 4 步 · CLOCK 换出',
			cap: '要 {5, 7, 9, 12}：5、9 命中，7、12 得挤进来。',
			lines: ['游标转一圈，被引用过的槽有第二次机会；2、11 没被引用，被覆盖。', '换出 = 槽里的号改成新 token，再从主机拷。'],
			hostCount: 16,
			sel: [
				{ tok: 5, state: 'hit', slot: 1 },
				{ tok: 7, state: 'miss', slot: 0 },
				{ tok: 9, state: 'hit', slot: 4 },
				{ tok: 12, state: 'miss', slot: 2 }
			],
			slots: [S(7, 'swap'), S(5, 'hit'), S(12, 'swap'), S(14, 'old'), S(9, 'hit'), S(15, 'old')]
		},
		{
			tag: '算这一步',
			cap: 'attention 只读这 4 个槽，其余 KV 对计算不可见。',
			lines: ['模型本来就只算 top-k，所以「只留 top-k」不丢精度。', '示意是 16 个 token 用 6 个槽；真实是几万 token 用 4096 个槽。'],
			hostCount: 16,
			sel: [
				{ tok: 5, state: 'hit', slot: 1 },
				{ tok: 7, state: 'hit', slot: 0 },
				{ tok: 9, state: 'hit', slot: 4 },
				{ tok: 12, state: 'hit', slot: 2 }
			],
			slots: [S(7, 'hit'), S(5, 'hit'), S(12, 'hit'), S(14, 'old'), S(9, 'hit'), S(15, 'old')],
			read: true
		},
		{
			tag: '备份回主机',
			cap: '本步算出的新 token（17）立刻异步备份回主机。',
			lines: ['主机永远是全量权威副本，所以槽被换出时不用写回。', '设备在这里只是一层缓存，它的容量就是并发度。'],
			hostCount: 17,
			sel: [
				{ tok: 5, state: 'hit', slot: 1 },
				{ tok: 7, state: 'hit', slot: 0 },
				{ tok: 9, state: 'hit', slot: 4 },
				{ tok: 12, state: 'hit', slot: 2 }
			],
			slots: [S(7, 'old'), S(5, 'old'), S(12, 'old'), S(14, 'old'), S(9, 'old'), S(15, 'old')]
		},
		{
			tag: '收口',
			cap: '三句话：主机放全量，设备只放 top-k，换出不写回。',
			lines: ['容量换并发：host_to_device_ratio 把主机内存变成能服务的上下文。', '共享索引模型还能预取：锚层记 miss 计划，后续层在旁路流上边算边搬。'],
			hostCount: 17,
			sel: [],
			slots: [S(7, 'old'), S(5, 'old'), S(12, 'old'), S(14, 'old'), S(9, 'old'), S(15, 'old')]
		}
	];

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);
	const cur = $derived(steps[step]);

	$effect(() => {
		if (!playing) return;
		const id = setInterval(() => {
			if (step >= steps.length - 1) {
				playing = false;
				return;
			}
			step += 1;
		}, 2400 / speed);
		return () => clearInterval(id);
	});

	// 主机格子
	const cellX = (i: number) => 32 + i * 60;

	// 热槽
	const slotX = (j: number) => 32 + j * 84;

	const table = $derived.by(() =>
		cur.slots
			.map((s, j) => (s ? { tok: s.tok, slot: j } : null))
			.filter((v): v is { tok: number; slot: number } => v !== null)
	);

	const SEL_FILL: Record<string, string> = { hit: '#ddf4e4', miss: '#fdeaea', old: '#f1f5f9' };
	const SEL_LINE: Record<string, string> = { hit: '#1f8a4c', miss: '#b42318', old: '#94a3b8' };

	function slotStroke(s: Slot): string {
		if (s.state === 'swap') return '#b42318';
		if (s.state === 'new') return '#1f8a4c';
		if (s.state === 'hit') return '#1f8a4c';
		return '#6d94cc';
	}

	function slotTag(s: Slot): string {
		if (s.state === 'swap') return '刚换入';
		if (s.state === 'new') return '新搬入';
		if (s.state === 'hit') return '本次命中';
		return '';
	}

</script>

<figure class="his">
	<svg
		viewBox={`0 0 ${W} ${H}`}
		width="100%"
		role="img"
		aria-label="HiSparse：主机放全量 KV，设备只留 top-k 热槽"
		style="max-width:1080px"
	>
		<!-- ① 主机全量 -->
		<rect x="16" y="36" width="1048" height="126" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="32" y="58" font-size="9.6" font-weight="600" fill="#1f2937">① 主机 pinned 内存 · 全量 KV 的权威副本</text>
		<text x="1048" y="58" text-anchor="end" font-size="8.2" fill={DIM}>示意 16 个 token</text>

		{#each Array.from({ length: HOST0 }) as _, i (i)}
			{@const x = cellX(i)}
			{@const tok = i + 1}
			{@const s = cur.sel.find((v) => v.tok === tok)}
			<rect
				x={x}
				y="74"
				width="56"
				height="32"
				rx="6"
				fill={s ? (s.state === 'miss' ? '#fdeaea' : '#f1f5f9') : '#f8fafc'}
				stroke={s ? (s.state === 'miss' ? '#b42318' : '#cbd5e1') : '#e2e8f0'}
				stroke-width={s ? 1.2 : 1}
			/>
			<text x={x + 28} y="94" text-anchor="middle" font-size="9" fill="#334155">#{tok}</text>
			{#if s}
				<rect
					x={x}
					y="112"
					width="56"
					height="24"
					rx="5"
					fill={s.state === 'miss' ? SEL_FILL.miss : '#ffffff'}
					stroke={SEL_LINE[s.state]}
					stroke-width="1.1"
				/>
				<text x={x + 28} y="128" text-anchor="middle" font-size="8" fill={SEL_LINE[s.state]}>
					{s.state === 'miss' ? `miss → 槽 ${s.slot}` : `命中槽 ${s.slot}`}
				</text>
			{/if}
		{/each}

		{#if cur.hostCount > HOST0}
			{@const x = cellX(HOST0)}
			<rect x={x} y="74" width="56" height="32" rx="6" fill="#eef6ff" stroke="#1f6fb2" stroke-width="1.2" />
			<text x={x + 28} y="94" text-anchor="middle" font-size="9" fill="#1f6fb2">#17</text>
			<text x={x + 28} y="118" text-anchor="middle" font-size="7.6" fill="#1f6fb2">刚备份回来</text>
		{/if}

		<!-- ② 热缓冲 -->
		<rect x="16" y="196" width="520" height="150" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="32" y="274" font-size="9.6" font-weight="600" fill="#1f2937">② 设备热缓冲 · 在 HBM 上，6 个槽（示意）</text>
		

		{#each Array.from({ length: NSLOT }) as _, j (j)}
			{@const x = slotX(j)}
			{@const s = cur.slots[j]}
			{@const readOn = cur.read && cur.sel.some((v) => v.slot === j)}
			<rect
				x={x}
				y="212"
				width="76"
				height="46"
				rx="7"
				fill={s ? (s.state === 'swap' ? '#fdeaea' : readOn ? '#e9f6ee' : '#f3f7fd') : '#fbfdff'}
				stroke={s ? slotStroke(s) : '#dbe4ef'}
				stroke-width={readOn ? 2.2 : 1.2}
				stroke-dasharray={s?.state === 'swap' ? '4 3' : undefined}
			/>
			<text x={x + 8} y="228" font-size="7.6" fill={DIM}>槽 {j}</text>
			{#if s}
				<text x={x + 38} y="242" text-anchor="middle" font-size="11" font-weight="600" fill="#1f3b57">#{s.tok}</text>
				<text x={x + 38} y="253" text-anchor="middle" font-size="7.4" fill={slotStroke(s)}>{slotTag(s)}</text>
			{:else}
				<text x={x + 38} y="240" text-anchor="middle" font-size="8" fill="#94a3b8">空</text>
			{/if}
		{/each}

		<text x="32" y="296" font-size="8.2" fill="#475467">
			就是显存里的 6 格：每请求一块，大小 = device_buffer_size + 一个 page（给新 token 落位）。
		</text>
		<text x="32" y="312" font-size="8.2" fill="#475467">
			换出 = 把这格让给别人，不写回主机（主机本来就有全量）；谁最老，记在旁边的目录和 CLOCK 游标里。
		</text>

		<!-- 目录：跟着这块缓冲走 -->
		<rect x="552" y="196" width="512" height="150" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="568" y="218" font-size="9.6" font-weight="600" fill="#1f2937">目录 · 跟着 ② 走，也在显存里 · token 号 → 热槽</text>

		{#each table as row, k (row.tok)}
			{@const cx = 568 + (k % 2) * 250}
			{@const cy = 246 + Math.floor(k / 2) * 30}
			<rect x={cx} y={cy - 16} width="228" height="24" rx="5" fill="#f8fafc" stroke="#e2e8f0" />
			<text x={cx + 10} y={cy} font-size="8.6" fill="#334155">#{row.tok}</text>
			<line x1={cx + 44} y1={cy - 4} x2={cx + 104} y2={cy - 4} stroke="#cbd5e1" stroke-dasharray="3 3" />
			<text x={cx + 150} y={cy} text-anchor="middle" font-size="8.6" fill="#1f6fb2">槽 {row.slot}</text>
		{/each}
		{#if table.length === 0}
			<text x="808" y="252" text-anchor="middle" font-size="8.6" fill="#94a3b8">空表：一个 token 都还没搬</text>
		{/if}

		<text x="568" y="326" font-size="8" fill={DIM}>不是第三层，是 ② 的索引：查它就知道这格有没有、在哪一格。</text>
		<text x="568" y="340" font-size="8" fill={DIM}>命中 = 表里有；miss = 表里没有，只能去主机搬。</text>

		<!-- miss 箭头：chip → 槽 -->
		{#each cur.sel.filter((v) => v.state === 'miss') as s, k (s.tok)}
			{@const x1 = cellX(s.tok - 1) + 28}
			{@const x2 = slotX(s.slot) + 38}
			{@const lane = 176 + k * 5}
			<path
				d={`M ${x1} 136 V ${lane} H ${x2} V 208`}
				fill="none"
				stroke="#b42318"
				stroke-width="1.1"
				stroke-dasharray="4 3"
				marker-end="url(#hs-ar)"
			/>
		{/each}
		<defs>
			<marker id="hs-ar" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto">
				<path d="M0 0 L8 4 L0 8 Z" fill="#b42318" />
			</marker>
		</defs>

		<!-- ④ 说明 -->
		<text x="32" y="370" font-size="9" fill="#334155">{cur.lines[0]}</text>
		<text x="32" y="386" font-size="9" fill="#334155">{cur.lines[1]}</text>

		<!-- ⑤ 口径 -->
		<rect x="16" y="402" width="1048" height="46" rx="8" fill="#f8fafc" stroke="#e2e8f0" />
		<text x="32" y="420" font-size="8.2" fill="#475467">
			真实参数：top_k 默认 2048，device_buffer_size 默认 2×top_k=4096（每请求），host_to_device_ratio 默认 2（主机 1 TB 配 5、2 TB 配 10）；CLOCK 每次换出采样 6 个候选。
		</text>
		<text x="32" y="434" font-size="8.2" fill="#475467">
			只在「本来就只读 top-k」的模型上成立：只留 top-k 不丢精度；decode 侧、需 PD 分离。
		</text>
	</svg>

	<figcaption>
		<p class="cap"><strong>{cur.tag}。</strong>{cur.cap}</p>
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
			onSeek={(r: number) => (step = Math.round(r * (steps.length - 1)))}
			onSpeed={(s: number) => (speed = s)}
		/>
	</figcaption>
</figure>

<style>
	.his {
		margin: 0;
	}
	.cap {
		margin: 6px 2px 0;
		font-size: 12.5px;
		line-height: 1.75;
		color: #475467;
	}
	.cap strong {
		color: #1f2937;
	}
</style>
