<script lang="ts">
	/**
	 * A-1 · KV 内存的一生（动画，按页发号口径）：开池 → 切页 → 发页 → 写表 → 释放 → 复用。
	 *
	 * 三个东西一起动：`PagedTokenToKVPoolAllocator`（还有哪些页空着）、`ReqToTokenPool`
	 * （位置 → 号）、`KV Pool`（号就是行号）。前两步讲「开辟」：一次性申请一整块显存，
	 * 再切页，同时把请求表开出来——分配器只认号。
	 *
	 * 为什么按页：page_size > 1 时分配器一次只发整页，一条请求的号 = 页号 × page_size
	 * + 页内偏移；中间 token 一定落满整页，只有尾页不满（`alloc_extend_naive` 的三段式）。
	 * page_size = 1 时页 = 1 个槽，退化成每 token 一个号——那是另一条路径。
	 *
	 * 为什么页 0（= 槽 0）谁都不发：CUDA graph 会把 batch 补到固定大小，补出来的假行
	 * `req_pool_indices` / `out_cache_loc` 都是 0，kernel 照常对它们读写；`req_to_token`
	 * 又用 zeros 初始化，没写过的位置也读 0。所以 0 必须是个随便踩的槽——真数据放进去
	 * 就会被假 token 的垃圾 K/V 覆盖（memory_pool.py 的注释写的正是这句）。
	 */
	import { FIG, DIM, PANEL, PANEL_EDGE, LOOP } from './palette';
	import AnimBar from '$lib/components/common/AnimBar.svelte';

	const W = 1080;
	const H = 406;

	const PAGE = 4;
	const PAGES = 6;

	type Owner = 'a' | 'b' | 'c' | 'ab';
	type Stage = 'none' | 'slab' | 'grid';
	type Step = {
		tag: string;
		cap: string;
		stage: Stage;
		occ: Record<number, Owner>;
		pown: Record<number, Owner>;
		a: number[];
		b: number[];
		c: number[];
		dimA: boolean;
		ringPool?: boolean;
		ringTable?: boolean;
	};

	/* 42 有 10 个 token → 3 页；43 命中前缀整页 1，自己 2 个 token → 1 页；44 要 6 个 → 2 页 */
	const A1 = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
	const A2 = [...A1, 14];
	const B1 = [4, 5, 6, 7, 16, 17];
	const C1 = [8, 9, 10, 11, 12, 13];

	const S1: Record<number, Owner> = {};
	for (const n of A1) S1[n] = 'a';
	const S2: Record<number, Owner> = { ...S1, 4: 'ab', 5: 'ab', 6: 'ab', 7: 'ab', 16: 'b', 17: 'b' };
	const S3: Record<number, Owner> = { ...S2, 14: 'a' };
	const S5: Record<number, Owner> = { 4: 'ab', 5: 'ab', 6: 'ab', 7: 'ab', 16: 'b', 17: 'b' };
	const S6: Record<number, Owner> = { ...S5 };
	for (const n of C1) S6[n] = 'c';

	const steps: Step[] = [
		{
			tag: '没开池',
			cap: '还没开池：显存没申请，表也没开。size 由启动时 profile 出来，按 page 的整数倍开——能放多少 token，就开多少格。',
			stage: 'none',
			occ: {},
			pown: {},
			a: [],
			b: [],
			c: [],
			dimA: false
		},
		{
			tag: '申请显存',
			cap: '申请显存：每层一对 k_buffer / v_buffer，各 torch.empty(size + page_size, 32, 128)。多出来的第一页（页 0）整页留给 padding。',
			stage: 'slab',
			occ: {},
			pown: {},
			a: [],
			b: [],
			c: [],
			dimA: false,
			ringPool: true
		},
		{
			tag: '切成页 + 建表',
			cap: '切成页 + 建表：页 = 连续的 4 行，页号 = 行号 // 4；free_pages = [1…5]（5 页 = 20 个可用槽），表一次开出 [max_reqs, max_seq_len] int32。',
			stage: 'grid',
			occ: {},
			pown: {},
			a: [],
			b: [],
			c: [],
			dimA: false,
			ringTable: true
		},
		{
			tag: '#42 进',
			cap: '请求 #42 有 10 个 token：按页向上取整要 3 页，分配器发页 1 2 3 → 槽 4…13；页 3 只用了前 2 格。',
			stage: 'grid',
			occ: S1,
			pown: { 1: 'a', 2: 'a', 3: 'a' },
			a: A1,
			b: [],
			c: [],
			dimA: false
		},
		{
			tag: '#43 进',
			cap: '请求 #43 有 6 个 token，前 4 个命中前缀：直接共享整页 1（号 4…7，引用 +1）；自己剩 2 个 token 再要 1 页 → 页 4，槽 16 17。',
			stage: 'grid',
			occ: S2,
			pown: { 1: 'ab', 2: 'a', 3: 'a', 4: 'b' },
			a: A1,
			b: B1,
			c: [],
			dimA: false
		},
		{
			tag: '#42 decode',
			cap: '#42 再 decode 一个 token：落进它尾页的空格 → 14，不用新页。中间页是满的，只有尾页不满——这就是按页发号的样子。',
			stage: 'grid',
			occ: S3,
			pown: { 1: 'ab', 2: 'a', 3: 'a', 4: 'b' },
			a: A2,
			b: B1,
			c: [],
			dimA: false
		},
		{
			tag: '#42 结束',
			cap: '#42 结束：按页还——页 2、3 整页回 free_pages；页 1 还被 #43 引用着，不能还。释放按引用算，不按请求算。',
			stage: 'grid',
			occ: S5,
			pown: { 1: 'ab', 4: 'b' },
			a: A2,
			b: B1,
			c: [],
			dimA: true
		},
		{
			tag: '#44 进',
			cap: '请求 #44 要 6 个 token = 2 页：从 free_pages 头拿回页 2、3 → 槽 8…13。页是复用单位，格子只是页里的一格。',
			stage: 'grid',
			occ: S6,
			pown: { 1: 'ab', 2: 'c', 3: 'c', 4: 'b' },
			a: A2,
			b: B1,
			c: C1,
			dimA: true
		}
	];

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const cur = $derived(steps[step]);
	const live = $derived(cur.stage === 'grid');

	$effect(() => {
		if (!playing) return;
		const id = setInterval(() => {
			if (step >= steps.length - 1) {
				playing = false;
				return;
			}
			step += 1;
		}, 1900 / speed);
		return () => clearInterval(id);
	});

	const pageX = (p: number) => 570 + (p % 3) * 164;
	const pageY = (p: number) => (p < 3 ? 84 : 150);
	const cellX = (p: number, k: number) => pageX(p) + k * 36;
	const CW = 34;

	const chipX = (p: number) => 32 + p * 76;
	const tableX = (i: number) => 96 + i * 33;
	const COLS = 12;

	const style = (o: Owner | undefined, empty: string) => {
		if (o === 'a') return { fill: FIG.io.fill, stroke: FIG.io.stroke, fg: '#1e293b', dash: undefined, op: 1 };
		if (o === 'b') return { fill: FIG.attn.fill, stroke: FIG.attn.stroke, fg: '#1e293b', dash: undefined, op: 1 };
		if (o === 'c') return { fill: FIG.tensor.fill, stroke: FIG.tensor.stroke, fg: '#1e293b', dash: undefined, op: 1 };
		if (o === 'ab') return { fill: FIG.io.fill, stroke: FIG.attn.stroke, fg: '#1e293b', dash: undefined, op: 1 };
		return { fill: empty, stroke: '#dde5ee', fg: '#8ba0b6', dash: '3 3', op: live ? 1 : 0.24 };
	};

	function slot(n: number) {
		if (n < PAGE)
			return { fill: '#e2e8f0', stroke: '#cbd5e1', fg: '#64748b', dash: undefined, op: 1 };
		return style(live ? cur.occ[n] : undefined, '#f8fafc');
	}

	function pageChip(p: number) {
		if (p === 0)
			return { fill: '#e2e8f0', stroke: '#cbd5e1', fg: '#64748b', dash: undefined, op: 1 };
		return style(live ? cur.pown[p] : undefined, '#f8fafc');
	}
</script>

<figure class="fig">
	<svg
		viewBox={`0 0 ${W} ${H}`}
		width="100%"
		role="img"
		aria-label="KV 内存的一生（按页发号）：先申请整块显存再切页，分配器按页发号、请求表记位置、池按号存 K/V"
	>
		<!-- ① 分配器 + 请求表 -->
		<rect x="16" y="10" width="512" height="386" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="30" y="36" font-size="9.4" fill={DIM}>①</text>
		<text x="48" y="36" font-size="11.4" font-weight="700">PagedTokenToKVPoolAllocator → ReqToTokenPool</text>
		<text x="30" y="56" font-size="9" fill={DIM}>分配器一次发一整页（4 个槽）；表把「位置 → 号」记下来，号就是池里的行号。</text>

		<text x="30" y="78" font-size="8.6" fill={DIM}>free_pages（页号）：白底虚线 = 还空着，上色 = 已发出去</text>

		{#each Array.from({ length: PAGES }, (_, p) => p) as p (p)}
			{@const cs = pageChip(p)}
			<rect
				x={chipX(p)}
				y="84"
				width="64"
				height="22"
				rx="4"
				fill={cs.fill}
				stroke={cs.stroke}
				stroke-width={cs.dash ? 1 : 1.4}
				stroke-dasharray={cs.dash}
				opacity={cs.op}
				class="cell"
			/>
			<text
				x={chipX(p) + 32}
				y="99"
				text-anchor="middle"
				font-size="8.4"
				fill={cs.op < 1 ? '#e2e8f0' : cs.fg}>页 {p}</text
			>
		{/each}

		{#if cur.ringTable}
			<rect
				x="26"
				y="112"
				width="486"
				height="122"
				rx="9"
				fill="none"
				stroke={FIG.io.stroke}
				stroke-width="1.5"
				stroke-dasharray="6 4"
			/>
		{/if}

		<g opacity={live ? 1 : 0.32}>
			<rect x="32" y="118" width="468" height="26" rx="5" fill="#f1f5f9" />
			<line x1="96" y1="118" x2="96" y2="226" stroke="#e2e8f0" stroke-width="1" />
			<text x="64" y="136" text-anchor="middle" font-size="9" font-weight="650" fill="#334155">请求</text>
			{#each Array.from({ length: COLS }, (_, i) => i) as i (i)}
				<text x={tableX(i) + 13} y="136" text-anchor="middle" font-size="8.2" fill={DIM}>{i}</text>
			{/each}

			{#each [{ id: 'a', label: '42', nums: cur.a, dim: cur.dimA }, { id: 'b', label: '43', nums: cur.b, dim: false }, { id: 'c', label: '44', nums: cur.c, dim: false }] as r, ri (r.id)}
				{@const ry = 144 + ri * 28}
				<text x="40" y={ry + 16} font-size="10.2" font-weight="650" fill={r.dim ? '#94a3b8' : '#1e293b'}
					>{r.dim ? `${r.label} 已还` : r.label}</text
				>
				{#each Array.from({ length: COLS }, (_, i) => i) as i (i)}
					{@const v = r.nums[i]}
					{@const filled = v !== undefined}
					{@const shared = r.id === 'b' && i < 4}
					{@const stroke = r.dim ? '#e2e8f0' : r.id === 'a' ? FIG.io.stroke : r.id === 'b' ? FIG.attn.stroke : FIG.tensor.stroke}
					<rect
						x={tableX(i)}
						y={ry + 1}
						width="28"
						height="24"
						rx="4"
						fill={filled ? (r.dim ? '#f8fafc' : shared ? FIG.io.fill : FIG.white.fill) : '#fafcff'}
						stroke={filled ? stroke : '#e2e8f0'}
						stroke-width={filled ? (shared ? 1.7 : 1.3) : 1}
						stroke-dasharray={filled ? undefined : '3 3'}
						opacity={r.dim ? 0.55 : 1}
						class="cell"
					/>
					{#if filled}
						<text
							x={tableX(i) + 14}
							y={ry + 17}
							text-anchor="middle"
							font-size="9"
							font-weight="600"
							fill={r.dim ? '#94a3b8' : '#1e293b'}
							opacity={r.dim ? 0.75 : 1}>{v}</text
						>
					{/if}
				{/each}
			{/each}
		</g>

		<text x="32" y="248" font-size="9" fill={DIM}>行 = 请求，列 = 该请求的第几个 token（从 0 数）。</text>
		<text x="32" y="266" font-size="9" fill={DIM}>发出去的是页号；格子里写的号 = 页号 × 4 + 页内偏移。</text>

		<rect x="32" y="280" width="480" height="104" rx="8" fill="#f8fafc" stroke="#e2e8f0" />
		<text x="44" y="300" font-size="9.6" font-weight="700" fill="#334155">分配器不发显存，只发号</text>
		<text x="44" y="317" font-size="8.6" fill={DIM}>alloc(need) 先按页向上取整，再从 free_pages 头切整页。</text>
		<text x="44" y="334" font-size="8.6" fill={DIM}>free 只能整页还；没人引用的页才回到 free_pages。</text>
		<text x="44" y="352" font-size="8.6" fill={LOOP}>页号是身份的锚：两条请求的表指向同一页，就是前缀共享。</text>

		<!-- ② KV Pool -->
		<rect x="544" y="10" width="520" height="386" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="558" y="36" font-size="9.4" fill={DIM}>②</text>
		<text x="576" y="36" font-size="13" font-weight="700">KV Pool</text>
		<text x="558" y="56" font-size="9" fill={DIM}>一整块连续显存：号 = 行号，页 = 连续 4 行</text>

		{#if cur.stage === 'none'}
			<rect
				x="566"
				y="80"
				width="476"
				height="98"
				rx="8"
				fill="none"
				stroke="#e2e8f0"
				stroke-width="1.2"
				stroke-dasharray="5 4"
			/>
			<text x="804" y="124" text-anchor="middle" font-size="9.4" fill="#94a3b8">还没有显存</text>
			<text x="804" y="142" text-anchor="middle" font-size="8.4" fill="#cbd5e1"
				>先按 profile 出来的 size 申请，再切页</text
			>
		{/if}

		<g opacity={cur.stage === 'slab' ? 1 : 0} class="cell">
			<rect x="566" y="80" width="476" height="98" rx="8" fill={FIG.io.fill} stroke={FIG.io.stroke} stroke-width="1.5" />
			<text x="580" y="106" font-size="10.2" font-weight="700" fill="#1e293b">k_buffer / v_buffer（每层一对）</text>
			<text x="580" y="122" font-size="8.6" fill="#334155">torch.empty(size + page_size, 32, 128, bf16)</text>
			<text x="580" y="140" font-size="8.6" fill="#475569">按 24 槽画：24 × 16 KB = 384 KB；真实 size 是几万级</text>
			<text x="580" y="158" font-size="8.4" fill={DIM}>多出来的页 0 留给 padding，永远不放真数据</text>
		</g>

		{#if cur.ringPool}
			<rect
				x="558"
				y="72"
				width="492"
				height="114"
				rx="10"
				fill="none"
				stroke={FIG.io.stroke}
				stroke-width="1.5"
				stroke-dasharray="6 4"
			/>
			<text x="566" y="68" font-size="8" fill={FIG.io.stroke}>一次 torch.empty，整块连续</text>
		{/if}

		<g opacity={live ? 1 : 0} class="cell">
			{#each Array.from({ length: PAGES }, (_, p) => p) as p (p)}
				<text x={pageX(p)} y={pageY(p) - 6} font-size="8" fill={DIM}>页 {p}</text>
				{#each Array.from({ length: PAGE }, (_, k) => p * PAGE + k) as n (n)}
					{@const st = slot(n)}
					<rect
						x={cellX(p, n % PAGE)}
						y={pageY(p)}
						width={CW}
						height="26"
						rx="4"
						fill={st.fill}
						stroke={st.stroke}
						stroke-width={st.dash ? 1 : 1.3}
						stroke-dasharray={st.dash}
						opacity={st.op}
						class="cell"
					/>
					<text
						x={cellX(p, n % PAGE) + CW / 2}
						y={pageY(p) + 17}
						text-anchor="middle"
						font-size="8.8"
						fill={st.fg}>{n}</text
					>
				{/each}
			{/each}
		</g>

		<g opacity={live ? 1 : 0.3} class="cell">
			<rect x="558" y="198" width="14" height="11" rx="3" fill="#f8fafc" stroke="#e2e8f0" stroke-dasharray="3 3" />
			<text x="578" y="207" font-size="8" fill={DIM}>空闲</text>
			<rect x="612" y="198" width="14" height="11" rx="3" fill={FIG.io.fill} stroke={FIG.io.stroke} />
			<text x="632" y="207" font-size="8" fill={DIM}>#42</text>
			<rect x="664" y="198" width="14" height="11" rx="3" fill={FIG.attn.fill} stroke={FIG.attn.stroke} />
			<text x="684" y="207" font-size="8" fill={DIM}>#43</text>
			<rect x="716" y="198" width="14" height="11" rx="3" fill={FIG.tensor.fill} stroke={FIG.tensor.stroke} />
			<text x="736" y="207" font-size="8" fill={DIM}>#44</text>
			<rect x="768" y="198" width="14" height="11" rx="3" fill={FIG.io.fill} stroke={FIG.attn.stroke} stroke-width="1.6" />
			<text x="788" y="207" font-size="8" fill={DIM}>共用页</text>
			<rect x="858" y="198" width="14" height="11" rx="3" fill="#e2e8f0" stroke="#cbd5e1" />
			<text x="878" y="207" font-size="8" fill={DIM}>页 0 保留</text>
		</g>

		<rect x="558" y="222" width="492" height="56" rx="8" fill="#f8fafc" stroke="#e2e8f0" />
		<text x="570" y="240" font-size="9.2" font-weight="650" fill="#334155">地址 = 池起点 + 号 × 每槽字节</text>
		<text x="570" y="255" font-size="8.4" fill={DIM}>每槽 = 2 × 32 头 × 128 维 × 2 B = 16 KB</text>
		<text x="570" y="270" font-size="8.4" fill={DIM}>号 12 → 页 3 第 0 格 → 起点 + 192 KB</text>

		<text x="558" y="294" font-size="8.8" fill={DIM}>页是发号单位：一次发一整页（4 槽），页号 = 号 // 4。</text>
		<text x="558" y="309" font-size="8.8" fill={DIM}>#42 的 10 个 token 占 12 格、只用 10 格：中间满页，尾页剩 2 格且不能借人。</text>
		<text x="558" y="324" font-size="8.8" fill={DIM}>为什么按页：attention 后端、KV 传输、落盘的最小粒度都是页（MLA 要 128 / 256）。</text>
		<text x="558" y="339" font-size="8.8" fill={DIM}>页 0 谁都不发：CUDA graph 补齐的假 token 全指 0，写进去不伤真数据。</text>
		<text x="558" y="354" font-size="8.8" fill={DIM}>表初值全 0，没写过的位置也读 0——所以 0 必须是个能随便踩的槽。</text>
		<text x="558" y="369" font-size="8.8" fill={LOOP}>释放按引用：#42 结束只还页 2、3；页 1 还被 #43 引用。</text>
	</svg>

	<AnimBar
		{playing}
		{step}
		count={steps.length}
		titles={steps.map((s) => s.tag)}
		{speed}
		onToggle={() => (playing = !playing)}
		onRestart={() => {
			playing = false;
			step = 0;
		}}
		onPrev={() => {
			playing = false;
			step = Math.max(0, step - 1);
		}}
		onNext={() => {
			playing = false;
			step = Math.min(steps.length - 1, step + 1);
		}}
		onSeek={(r) => {
			playing = false;
			step = Math.round(r * (steps.length - 1));
		}}
		onSpeed={(v) => (speed = v)}
	/>
	<p class="cap">{cur.cap}</p>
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
	.cell {
		transition:
			fill 0.35s ease,
			stroke 0.35s ease,
			opacity 0.4s ease;
	}
	.cap {
		margin: 0.5rem 0 0;
		font-size: 0.8rem;
		line-height: 1.6;
		color: #334155;
	}
</style>
