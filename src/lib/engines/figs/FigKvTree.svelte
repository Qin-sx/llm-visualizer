<script lang="ts">
	/**
	 * A-2 · 前缀树（radix cache）：匹配、分页、引用、按页驱逐（动画，8 步）。
	 *
	 * 树上一节 = 一整页 token（page_size = 4）：节点写「哪几个 token」，值就是那一页的
	 * 4 格槽号，和右边池子一一对应。请求进来从根往下逐页比：整页命中就借格子；
	 * 对不上就新建自己的页挂上去；全对上就只加引用。
	 *
	 * 这一版的顺序是「一个结束 → 新请求进来 → 另一个结束 → 新请求进来」：
	 * A 先跑完（页 2、3 变冷）→ C 进来要 2 页，当场驱逐 A 的叶子页 3、2 并直接
	 * 发给 C → 接着 B 也跑完（页 1、4、5 全冷）→ D 进来要 1 页，驱逐 B 的页 5
	 * （就地转给 D）、页 4 跟着成叶子、页 1 也一并还。
	 *
	 * 驱逐（evict）只碰**叶子**（radix_cache.py:564 `leaves = list(self.evictable_leaves)`，
	 * 按 eviction_strategy 的优先级，默认 LRU）：整页还 —— `:576`
	 * `free_segment(x.value, start_pos=0)`，一次还一整页；删完叶子后父节点没孩子了
	 * 才进堆。**只有新请求要页、空闲页不够时**才按顺序清，清到够用立刻发页。
	 * 删除只改索引，K/V 留在池子里。
	 */
	import { FIG, FLOW, LOOP, DIM, PANEL, PANEL_EDGE } from './palette';
	import AnimBar from '$lib/components/common/AnimBar.svelte';

	const W = 1080;
	const H = 520;

	const PAGE = 4;
	const PAGES = 6;

	type Owner = 'a' | 'b' | 'c' | 'd' | 'ab' | 'none' | 'res';
	type Tok = { ch: string; st: 'pending' | 'hit' | 'miss' | 'new' };
	type Node = { id: string; x: number; y: number; w: number; label: string; page: number; owner: Owner; ref: number };
	type Step = {
		tag: string;
		cap: string;
		toks: Tok[];
		dim: boolean;
		status: string;
		lines: string[];
		nodes: Node[];
		edges: string[];
		occ: Record<number, Owner>;
		evicting?: number[];
		evictLabel?: string;
	};

	/* A = 12 token → 页 1、2、3（槽 4–7 / 8–11 / 12–15，页 0 保留）
	   B = 前 4 个命中页 1，另 8 个 → 页 4、5（16–19 / 20–23）
	   C = 40–47，8 个 token → 2 页（页 2、页 3）
	   D = 60–63，4 个 token → 1 页（页 5） */
	function strip(from: number, to: number, st: Tok['st']): Tok[] {
		return Array.from({ length: to - from + 1 }, (_, i) => ({ ch: String(from + i), st }));
	}
	const A_PEND = strip(1, 12, 'pending');
	const A_HIT = strip(1, 12, 'hit');
	const B_NEW = strip(1, 4, 'hit').concat(strip(5, 12, 'new'));
	const C_TOK = strip(40, 47, 'new');
	const D_TOK = strip(60, 63, 'new');

	const OCC_A: Record<number, Owner> = { 0: 'res', 1: 'a', 2: 'a', 3: 'a' };
	const OCC_AB_HIT: Record<number, Owner> = { 0: 'res', 1: 'ab', 2: 'a', 3: 'a' };
	const OCC_AB: Record<number, Owner> = { 0: 'res', 1: 'ab', 2: 'a', 3: 'a', 4: 'b', 5: 'b' };
	const OCC_EVICT_A: Record<number, Owner> = { 0: 'res', 1: 'b', 4: 'b', 5: 'b' };
	const OCC_C: Record<number, Owner> = { 0: 'res', 1: 'b', 2: 'c', 3: 'c', 4: 'b', 5: 'b' };
	const OCC_D: Record<number, Owner> = { 0: 'res', 2: 'c', 3: 'c', 5: 'd' };
	const OCC_B_END: Record<number, Owner> = { 0: 'res', 1: 'b', 2: 'c', 3: 'c', 4: 'b', 5: 'b' };

	const N_ROOT: Node = { id: 'root', x: 86, y: 52, w: 44, label: '根', page: -1, owner: 'none', ref: 0 };
	const n14 = (ref: number): Node => ({ id: 'n14', x: 140, y: 96, w: 92, label: '1–4', page: 1, owner: 'a', ref });
	const n58 = (ref: number): Node => ({ id: 'n58', x: 140, y: 168, w: 92, label: '5–8', page: 2, owner: 'a', ref });
	const n912 = (ref: number): Node => ({ id: 'n912', x: 140, y: 240, w: 92, label: '9–12', page: 3, owner: 'a', ref });
	const n1619 = (ref: number): Node => ({ id: 'n1619', x: 260, y: 168, w: 92, label: '16–19', page: 4, owner: 'b', ref });
	const n2023 = (ref: number): Node => ({ id: 'n2023', x: 260, y: 240, w: 92, label: '20–23', page: 5, owner: 'b', ref });
	const n4043 = (ref: number): Node => ({ id: 'n4043', x: 22, y: 96, w: 92, label: '40–43', page: 2, owner: 'c', ref });
	const n4447 = (ref: number): Node => ({ id: 'n4447', x: 22, y: 168, w: 92, label: '44–47', page: 3, owner: 'c', ref });
	const n2023d = (ref: number): Node => ({ id: 'n2023d', x: 260, y: 96, w: 92, label: '20–23', page: 5, owner: 'd', ref });

	const E_ROOT_14 = 'M108 72 V82 H186 V96';
	const E_14_58 = 'M186 134 V168';
	const E_58_912 = 'M186 202 V240';
	const E_14_B = 'M186 134 V148 H306 V168';
	const E_B_2023 = 'M306 202 V240';
	const E_ROOT_C = 'M108 72 V82 H68 V96';
	const E_C_CHAIN = 'M68 134 V168';
	const E_ROOT_D = 'M108 72 V82 H306 V96';

	const steps: Step[] = [
		{
			tag: '建根',
			cap: '树的起点：只有根。请求进来，总是从根往下比。',
			toks: A_PEND,
			dim: true,
			status: '树是空的',
			lines: ['一节 = 一整页 token + 4 格槽号。', '比的是 token，借的是格子。'],
			nodes: [N_ROOT],
			edges: [],
			occ: { 0: 'res' }
		},
		{
			tag: 'A 写入',
			cap: '请求 A = 12 个 token = 3 页：1–4 记页 1、5–8 页 2、9–12 页 3，引用各 1。',
			toks: A_HIT,
			dim: false,
			status: 'A 正在跑：引用 1',
			lines: ['页 1 那 4 格是 4–7，页 2 是 8–11。', '树只记「token 段 → 槽号」。'],
			nodes: [N_ROOT, n14(1), n58(1), n912(1)],
			edges: [E_ROOT_14, E_14_58, E_58_912],
			occ: OCC_A
		},
		{
			tag: 'B 进来',
			cap: '请求 B 前 4 个 token 和 A 一样 → 整页命中页 1，借槽 4–7；第 5 个起对不上 → 给 B 新发页 4（16–19）、页 5（20–23）。',
			toks: B_NEW,
			dim: false,
			status: '命中 1 页，新建 2 页',
			lines: ['页 1 引用 1→2：A、B 都在读它。', 'B 的 8 个新 token 各占页 4、页 5。'],
			nodes: [N_ROOT, n14(2), n58(1), n912(1), n1619(1), n2023(1)],
			edges: [E_ROOT_14, E_14_58, E_58_912, E_14_B, E_B_2023],
			occ: OCC_AB
		},
		{
			tag: 'A 结束',
			cap: 'A 先跑完：A 的 3 页引用各 −1 —— 页 2、3 归 0，页 1 还剩 B 那 1 份。冷页转虚线框，但树和池都还留着。',
			toks: B_NEW,
			dim: true,
			status: 'A 结束：页 2、3 引用 0',
			lines: ['结束只减引用，不一定删。', '页 1 还有 B 在借（引用 1）。'],
			nodes: [N_ROOT, n14(1), n58(0), n912(0), n1619(1), n2023(1)],
			edges: [E_ROOT_14, E_14_58, E_58_912, E_14_B, E_B_2023],
			occ: OCC_AB
		},
		{
			tag: 'C 进来',
			cap: 'C（40–47）要 2 页、空闲不够 → 当场驱逐 A 的叶子页 3、页 2，还出来的正好发给 C；页 1 是 B 的前缀，不能动。',
			toks: C_TOK,
			dim: false,
			status: 'C 要 2 页：清 A 的叶子',
			lines: ['只从叶子往上删：页 3 先，页 2 跟着。', '清到够用立刻发页，不多清。'],
			nodes: [N_ROOT, n14(1), n1619(1), n2023(1), n4043(1), n4447(1)],
			edges: [E_ROOT_14, E_14_B, E_B_2023, E_ROOT_C, E_C_CHAIN],
			occ: OCC_C,
			evicting: [3, 2],
			evictLabel: '先还页 3，页 2 跟着成叶子也还'
		},
		{
			tag: 'B 结束',
			cap: 'B 也跑完：引用 −1 → 页 1、4、5 全冷；C 的两页还热着（引用 1）。冷页数据还在池里，没人读。',
			toks: C_TOK,
			dim: true,
			status: 'B 结束：页 1、4、5 转冷',
			lines: ['没人读 ≠ 马上删。', '页 1 是共享过的前缀，现在也空了。'],
			nodes: [N_ROOT, n14(0), n1619(0), n2023(0), n4043(1), n4447(1)],
			edges: [E_ROOT_14, E_14_B, E_B_2023, E_ROOT_C, E_C_CHAIN],
			occ: OCC_B_END
		},
		{
			tag: 'D 进来',
			cap: 'D（60–63）要 1 页，空闲又没了 → 驱逐 B：页 5（20–23）就地转给 D，页 4 跟着成叶子、页 1 没了孩子一并还。',
			toks: D_TOK,
			dim: false,
			status: 'D 要 1 页：清 B 的 3 页',
			lines: ['B 的页 5、页 4、页 1 依次成叶子。', '页 5 转给 D，另外两页还池子。'],
			nodes: [N_ROOT, n4043(1), n4447(1), n2023d(1)],
			edges: [E_ROOT_C, E_C_CHAIN, E_ROOT_D],
			occ: OCC_D,
			evicting: [4, 1],
			evictLabel: '页 5 就地转给 D；页 4、页 1 还回池子'
		},
		{
			tag: '收口',
			cap: '两次驱逐都是同一条规矩：叶子按最久没访问排，清到够用就发页；删的只是索引，等谁再要再按原样写。',
			toks: D_TOK,
			dim: true,
			status: '增删都只是记账',
			lines: ['树说哪段 token 在哪个槽，K/V 一直在池里。', '被清那页的数据，要等下次写才真的变。'],
			nodes: [N_ROOT, n4043(1), n4447(1), n2023d(1)],
			edges: [E_ROOT_C, E_C_CHAIN, E_ROOT_D],
			occ: OCC_D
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
		}, 1900 / speed);
		return () => clearInterval(id);
	});

	function pageX(p: number): number {
		return 430 + (p % 3) * 200;
	}
	function pageY(p: number): number {
		return p < 3 ? 64 : 134;
	}
	function cellX(p: number, k: number): number {
		return pageX(p) + k * 35;
	}

	function pageOwner(p: number): Owner {
		return cur.occ[p] ?? 'none';
	}
	function pageRef(p: number): number {
		const hit = cur.nodes.find((n) => n.page === p);
		return hit ? hit.ref : 0;
	}
	function owned(p: number): boolean {
		const o = pageOwner(p);
		return o === 'a' || o === 'b' || o === 'c' || o === 'd' || o === 'ab';
	}
	function cold(p: number): boolean {
		return owned(p) && pageRef(p) === 0;
	}
	function shared(p: number): boolean {
		return pageOwner(p) === 'ab' && pageRef(p) >= 2;
	}

	function ownFill(o: Owner): string {
		if (o === 'a' || o === 'ab') return FIG.io.fill;
		if (o === 'b') return '#fffbeb';
		if (o === 'c') return '#f5f3ff';
		if (o === 'd') return '#f0fdfa';
		if (o === 'res') return '#f1f5f9';
		return FIG.white.fill;
	}
	function ownStroke(o: Owner): string {
		if (o === 'a' || o === 'ab') return FIG.io.stroke;
		if (o === 'b') return '#fbbf24';
		if (o === 'c') return '#a78bfa';
		if (o === 'd') return '#5eead4';
		return PANEL_EDGE;
	}
	function cellFill(p: number): string {
		if (cold(p)) return '#f8fafc';
		return ownFill(pageOwner(p));
	}
	function cellStroke(p: number): string {
		return cold(p) ? PANEL_EDGE : ownStroke(pageOwner(p));
	}

	function nodeFill(n: Node): string {
		if (n.id === 'root') return '#eef2ff';
		if (n.ref === 0) return '#f8fafc';
		return ownFill(n.owner);
	}
	function nodeStroke(n: Node): string {
		if (n.id === 'root') return '#c7d2fe';
		if (n.ref === 0) return PANEL_EDGE;
		return ownStroke(n.owner);
	}

	function tokFill(st: Tok['st']): string {
		if (st === 'hit') return FIG.io.fill;
		if (st === 'miss') return '#fffbeb';
		if (st === 'new') return '#f0fdf4';
		return FIG.white.fill;
	}
	function tokStroke(st: Tok['st']): string {
		if (st === 'hit') return FIG.io.stroke;
		if (st === 'miss') return LOOP;
		if (st === 'new') return '#86efac';
		return PANEL_EDGE;
	}
</script>

<figure class="fig">
	<svg
		viewBox={`0 0 ${W} ${H}`}
		width="100%"
		role="img"
		aria-label="A-2 · 前缀树动画：请求按页匹配前缀；请求结束后页留在树上；空闲页不够时先按最久未用从叶子整页驱逐，新请求拿还回来的页，再驱逐另一个旧请求"
	>
		<defs>
			<marker
				id="tr-flow"
				viewBox="0 0 10 10"
				refX="9"
				refY="5"
				markerWidth="5"
				markerHeight="5"
				orient="auto-start-reverse"
			>
				<path d="M 0 0 L 10 5 L 0 10 z" fill={FLOW} />
			</marker>
			<marker
				id="tr-loop"
				viewBox="0 0 10 10"
				refX="9"
				refY="5"
				markerWidth="5"
				markerHeight="5"
				orient="auto-start-reverse"
			>
				<path d="M 0 0 L 10 5 L 0 10 z" fill={LOOP} />
			</marker>
		</defs>

		<!-- ① 树 -->
		<rect x="16" y="14" width="372" height="306" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="30" y="38" font-size="11.4" font-weight="700">① 树：一节 = 一整页 token</text>

		{#each cur.edges as d, i (i)}
			<path {d} fill="none" stroke={FLOW} stroke-width="1.2" />
		{/each}

		{#each cur.nodes as n (n.id)}
			<g class="node">
				<rect
					x={n.x}
					y={n.y}
					width={n.w}
					height={n.id === 'root' ? 20 : 38}
					rx="7"
					fill={nodeFill(n)}
					stroke={nodeStroke(n)}
					stroke-width="1.1"
					stroke-dasharray={n.id !== 'root' && n.ref === 0 ? '4 3' : 'none'}
				/>
				<text
					x={n.x + n.w / 2}
					y={n.id === 'root' ? n.y + 13.5 : n.y + 15}
					text-anchor="middle"
					font-size={n.id === 'root' ? 9.4 : 9.8}>{n.label}</text
				>
				{#if n.page >= 0}
					<text x={n.x + n.w / 2} y={n.y + 29} text-anchor="middle" font-size="8.6" fill={DIM}
						>{`页 ${n.page}`}</text
					>
					<circle
						cx={n.x + n.w + 12}
						cy={n.y + 10}
						r="8"
						fill={n.ref > 0 ? LOOP : '#fff'}
						stroke={n.ref > 0 ? 'none' : DIM}
						stroke-width="1.2"
					/>
					<text
						x={n.x + n.w + 12}
						y={n.y + 13.4}
						text-anchor="middle"
						font-size="8.4"
						fill={n.ref > 0 ? '#fff' : DIM}>{n.ref}</text
					>
				{/if}
			</g>
		{/each}

		<text x="30" y="302" font-size="8.6" fill={DIM}>● 引用 &gt; 0：还有请求在读　　○ 引用 0：没人读了</text>

		<!-- ② K/V 池 -->
		<rect x="400" y="14" width="664" height="306" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="414" y="38" font-size="11.4" font-weight="700">② K/V 池：一页 = 连续 4 格，节点借的就是整页</text>

		{#each Array.from({ length: PAGES }, (_, i) => i) as p (p)}
			<text x={pageX(p) + 68} y={pageY(p) - 6} text-anchor="middle" font-size="8.6" fill={DIM}
				>{`页 ${p}`}</text
			>
			{#each Array.from({ length: PAGE }, (_, k) => k) as k (k)}
				<rect
					x={cellX(p, k)}
					y={pageY(p)}
					width="32"
					height="24"
					rx="4"
					class="cell"
					fill={cellFill(p)}
					stroke={cellStroke(p)}
					stroke-width="1.1"
					stroke-dasharray={cold(p) ? '4 3' : 'none'}
				/>
				<text
					x={cellX(p, k) + 16}
					y={pageY(p) + 15.5}
					text-anchor="middle"
					font-size="8.4"
					fill={pageOwner(p) === 'res' || cold(p) ? DIM : '#0f172a'}>{p * PAGE + k}</text
				>
			{/each}
			{#if shared(p)}
				<rect
					x={cellX(p, 0) - 4}
					y={pageY(p) - 4}
					width={PAGE * 35 + 8}
					height="32"
					rx="6"
					fill="none"
					stroke={LOOP}
					stroke-width="1.7"
				/>
			{/if}
		{/each}

		<!-- 驱逐标记：红虚线框圈出正在被还的页 -->
		{#if cur.evicting}
			{#each cur.evicting as p (p)}
				<rect
					x={cellX(p, 0) - 4}
					y={pageY(p) - 4}
					width={PAGE * 35 + 8}
					height="32"
					rx="6"
					fill="none"
					stroke={LOOP}
					stroke-width="1.6"
					stroke-dasharray="4 3"
				/>
			{/each}
			{#if cur.evictLabel}
				<text x="414" y="296" font-size="8.6" fill={LOOP}>{cur.evictLabel}</text>
			{/if}
		{/if}

		<!-- 图例 -->
		<rect x="414" y="174" width="10" height="10" rx="2" fill={FIG.io.fill} stroke={FIG.io.stroke} stroke-width="1.1" />
		<text x="428" y="183" font-size="8.6">A 在用</text>
		<rect x="484" y="174" width="10" height="10" rx="2" fill="#fffbeb" stroke="#fbbf24" stroke-width="1.1" />
		<text x="498" y="183" font-size="8.6">B 在用</text>
		<rect x="554" y="174" width="10" height="10" rx="2" fill="#f5f3ff" stroke="#a78bfa" stroke-width="1.1" />
		<text x="568" y="183" font-size="8.6">C 在用</text>
		<rect x="624" y="174" width="10" height="10" rx="2" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.1" />
		<text x="638" y="183" font-size="8.6">D 在用</text>
		<rect x="706" y="174" width="10" height="10" rx="2" fill={FIG.io.fill} stroke={LOOP} stroke-width="1.8" />
		<text x="720" y="183" font-size="8.6">两边共享（红框）</text>
		<rect
			x="820"
			y="174"
			width="10"
			height="10"
			rx="2"
			fill="#f8fafc"
			stroke={PANEL_EDGE}
			stroke-width="1.1"
			stroke-dasharray="3 2"
		/>
		<text x="834" y="183" font-size="8.6">引用 0：还占着</text>
		<rect x="930" y="174" width="10" height="10" rx="2" fill={FIG.white.fill} stroke={PANEL_EDGE} stroke-width="1.1" />
		<text x="944" y="183" font-size="8.6">空着</text>

		<text x="414" y="204" font-size="8.6" fill={DIM}>页 0 永远留给 padding（cuda graph 补的假 token 全指 0）。</text>
		<text x="414" y="222" font-size="8.8">驱逐只碰引用 0 的「叶子」；树删节点与池还 4 格是同一刻，不分两步。</text>
		<text x="414" y="240" font-size="8.8">只能从叶子往上删：清掉的是索引，那 4 格 K/V 原样留着。</text>
		<text x="414" y="266" font-size="8.8" fill={FLOW}
			>树上的「页 N」就是池子里的第 N 页：树说这段前缀在页 3，表里那几格就填 12、13、14、15。</text
		>

		<!-- ③ 这一次请求 -->
		<rect x="16" y="332" width="1048" height="92" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="32" y="354" font-size="11.4" font-weight="700">③ 这一次请求：命中整页就整页借，对不上就新建页</text>
		{#each cur.toks as t, i (i)}
			<rect
				x={32 + i * 29}
				y="362"
				width="26"
				height="22"
				rx="5"
				class="cell"
				fill={tokFill(t.st)}
				stroke={tokStroke(t.st)}
				stroke-width="1.1"
				opacity={cur.dim ? 0.45 : 1}
			/>
			<text
				x={45 + i * 29}
				y="377"
				text-anchor="middle"
				font-size="8.6"
				opacity={cur.dim ? 0.5 : 1}>{t.ch}</text
			>
		{/each}
		<text x="404" y="371" font-size="9.2" fill={DIM}>{cur.status}</text>
		{#each cur.lines as l, i (i)}
			<text x="404" y={390 + i * 17} font-size="9.2">{l}</text>
		{/each}

		<!-- 三个时机 -->
		<rect x="16" y="436" width="1048" height="56" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="32" y="458" font-size="9.6"
			>三个时机：新请求进来 → 先按页匹配；空闲页不够 → 才驱逐（叶子按最久没访问排，清到够用就发页）；请求结束 → 引用 −1，还能复用的页继续挂在树上。</text
		>
		<text x="32" y="478" font-size="9.4" fill={DIM}
			>匹配和驱逐改的都是这棵树上的记账，K/V 始终待在池子里，按 A-1 的映射去取。</text
		>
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
	.cell,
	.node {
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
