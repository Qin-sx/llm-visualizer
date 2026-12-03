<script lang="ts">
	import type { Snippet } from 'svelte';
	import { BOX_H, BOX_TOP, ICX, IK, IW, IX, R, feedPathI, hLinkI } from '$lib/mtp/cols';

	/**
	 * 所有投机解码方式共用的两/多列骨架。
	 *
	 * 第 0 列固定是「① 主模型（深度 0）」：tok → Emb → 主干 → h → OutHead → 采样。
	 * 第 1 列起是起草模块：tok → Emb →（和 h 各自 RMSNorm）→ 拼接 → **本站自己的模块** →
	 * OutHead（共享、冻结）→ 采样出草稿。
	 *
	 * 站与站的差别只落在「模块」那一格里——调用方用 `moduleBody` 片段往里画自己的东西，
	 * 其余骨架保持一样，这样七站并排看时，一眼能看出「哪一格不一样」。
	 */
	type MCol = {
		title: string;
		sub: string;
		/** 这一列的输入词（上一列采出来的词） */
		inWord: string;
		/** 左边那路归一化的标签，比如 h⁰ · d / 多层特征 */
		hFrom: string;
		/** 这一列采出来的词 */
		outWord: string;
		outLabel?: string;
		/** 不给 moduleBody 时，模块格里显示的说明 */
		moduleLabel?: string;
		moduleSub?: string;
	};

	let {
		mainTitle = '① 主模型（深度 0）',
		mainSub = '',
		mainIn = '大模型',
		mainWord = '更快',
		mainOutLabel = 'P⁰ → 采样',
		mainTrunk = ['主干网络', '一次前向', '整条序列并行，每个位置一份 h'],
		cols = [],
		moduleBody,
		/** 每列的显现程度（0..1）：由调用方按阶段给，列与列之间才有了「从左往右建」的顺序 */
		op = () => 1,
		/** 是否画「上一列采出的词喂回下一列」那根琥珀线（块扩散这类一次出整块的方式没有这个回灌） */
		feed = true,
		/** concat：h 与词各自归一化后拼接（MTP / EAGLE 系列）；direct：只有词进来，h 走 K/V 注入 */
		join = 'concat' as 'concat' | 'direct',
		/** 是否画「主模型 → 起草模块」那根蓝色 h 线 */
		hlink = true
	}: {
		mainTitle?: string;
		mainSub?: string;
		mainIn?: string;
		mainWord?: string;
		mainOutLabel?: string;
		mainTrunk?: string[];
		cols?: MCol[];
		moduleBody?: Snippet<[number, number, number, number, number]>;
		op?: (col: number) => number;
		feed?: boolean;
		join?: 'concat' | 'direct';
		hlink?: boolean;
	} = $props();

	/** 模块格：盖住 M_k + TRM_k 那两行 */
	const MY0 = R.trm.y;
	const MY1 = R.mk.y + R.mk.h;
</script>

<g role="img" aria-label="主模型与起草模块的共用骨架">
	<defs>
		<marker id="bcAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
	</defs>

	<!-- ===================== 列容器 ===================== -->
	{#each [0, ...cols.map((_, i) => i + 1)] as ci (ci)}
		{@const x = IX[ci]}
		<rect
			x={x}
			y={BOX_TOP}
			width={IW}
			height={BOX_H}
			rx="16"
			fill={IK[ci]}
			fill-opacity="0.035"
			stroke={IK[ci]}
			stroke-opacity="0.26"
			stroke-width="1.2"
		/>
		<text x={ICX[ci]} y={30} class="col-h" fill={IK[ci]}>
			{ci === 0 ? mainTitle : cols[ci - 1].title}
		</text>
		<text x={ICX[ci]} y={47} class="col-s">{ci === 0 ? mainSub : cols[ci - 1].sub}</text>
	{/each}

	<!-- ===================== ① 主模型 ===================== -->
	<rect x={ICX[0] - R.tok.w / 2} y={R.tok.y} width={R.tok.w} height={R.tok.h} rx="8" class="chip-in" />
	<text x={ICX[0]} y={R.tok.y + 21} class="tok-t">{mainIn}</text>
	<path d={`M${ICX[0]},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#bcAr)" />
	<rect x={ICX[0] - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
	<text x={ICX[0]} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
	<text x={ICX[0]} y={R.emb.y + 29} class="bx-s">token → d</text>
	<path d={`M${ICX[0]},${R.emb.y} V${R.trunk.y + R.trunk.h}`} class="link" marker-end="url(#bcAr)" />
	<rect x={ICX[0] - R.trunk.w / 2} y={R.trunk.y} width={R.trunk.w} height={R.trunk.h} rx="10" class="box-trunk" />
	<text x={ICX[0]} y={R.trunk.y + 34} class="bx-t">{mainTrunk[0]}</text>
	<text x={ICX[0]} y={R.trunk.y + 56} class="bx-s">{mainTrunk[1]}</text>
	<text x={ICX[0]} y={R.trunk.y + 78} class="bx-s dim">{mainTrunk[2]}</text>
	<path d={`M${ICX[0]},${R.trunk.y} V${R.hpill.y + R.hpill.h}`} class="link" marker-end="url(#bcAr)" />
	<rect x={ICX[0] - R.hpill.w / 2} y={R.hpill.y} width={R.hpill.w} height={R.hpill.h} rx="8" class="box-h" />
	<text x={ICX[0]} y={R.hpill.y + 20} class="bx-t sm">h⁰ · d</text>
	<path d={`M${ICX[0]},${R.hpill.y} V${R.head.y + R.head.h}`} class="link" marker-end="url(#bcAr)" />
	<rect x={ICX[0] - R.head.w / 2} y={R.head.y} width={R.head.w} height={R.head.h} rx="9" class="box-shared" />
	<text x={ICX[0]} y={R.head.y + 16} class="bx-t sm">OutHead（共享）</text>
	<text x={ICX[0]} y={R.head.y + 31} class="bx-s">d → |V|</text>
	<path d={`M${ICX[0]},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#bcAr)" />
	<rect x={ICX[0] - R.chip.w / 2} y={R.chip.y} width={R.chip.w} height={R.chip.h} rx="9" class="chip-out i" />
	<text x={ICX[0]} y={R.chip.y + 15} class="mini">{mainOutLabel}</text>
	<text x={ICX[0]} y={R.chip.y + 30} class="chip-strong i">{mainWord}</text>

	<!-- ===================== 起草模块列 ===================== -->
	{#each cols as c, k (c.title)}
		{@const col = k + 1}
		{@const cx = ICX[col]}
		{@const rxL = cx - (R.rms.w + R.rms.gap) / 2}
		{@const rxR = cx + (R.rms.w + R.rms.gap) / 2}
		{@const srcX = col === 1 ? ICX[0] + R.hpill.w / 2 : ICX[col - 1] + R.trm.w / 2}
		{@const srcY = col === 1 ? R.hpill.y + R.hpill.h / 2 : MY0 + (MY1 - MY0) / 2}
		<g style="opacity:{op(col)}">
		<!-- 两个输入各有一条线：蓝 = 上一列给的 h，琥珀 = 上一列采出的词 -->
		{#if hlink}
			<path d={hLinkI(srcX, srcY, col).d} class="hx" marker-end="url(#bcAr)" />
		{/if}
		{#if feed}
			<path d={feedPathI(ICX[col - 1], col, 486).d} class="fx" marker-end="url(#bcAr)" />
		{/if}

		<!-- 输出 -->
		<path d={`M${cx},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#bcAr)" />
		<rect x={cx - R.chip.w / 2} y={R.chip.y} width={R.chip.w} height={R.chip.h} rx="9" class="chip-out a" />
		<text x={cx} y={R.chip.y + 15} class="mini">{c.outLabel ?? `P${col} → 采样`}</text>
		<text x={cx} y={R.chip.y + 30} class="chip-strong a">{c.outWord}</text>

		<rect x={cx - R.head.w / 2} y={R.head.y} width={R.head.w} height={R.head.h} rx="9" class="box-shared" />
		<text x={cx} y={R.head.y + 16} class="bx-t sm">OutHead（共享）</text>
		<text x={cx} y={R.head.y + 31} class="bx-s">d → |V|</text>

		<!-- 模块格 -->
		<path d={`M${cx},${MY0} V${R.head.y + R.head.h}`} class="link" marker-end="url(#bcAr)" />
		<path d={`M${cx},${R.cat.y} V${MY1}`} class="link" marker-end="url(#bcAr)" />
		{#if moduleBody}
			{@render moduleBody(cx, MY0, MY1, R.trm.w, col)}
		{:else}
			<rect x={cx - R.trm.w / 2} y={MY0} width={R.trm.w} height={MY1 - MY0} rx="9" class="box-own" />
			<text x={cx} y={MY0 + 36} class="bx-t am">{c.moduleLabel ?? '起草模块'}</text>
			<text x={cx} y={MY0 + 58} class="bx-s">（这一站的差异就在这里）</text>
		{/if}

		{#if join === 'concat'}
			<!-- 拼接 -->
			<rect x={cx - R.cat.w / 2} y={R.cat.y} width={R.cat.w} height={R.cat.h} rx="9" class="cat" />
			<text x={cx} y={R.cat.y + 13} class="cat-t">两路归一化后拼接 → 2d</text>

			<!-- 两路 RMSNorm -->
			<path d={`M${rxL},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#bcAr)" />
			<path d={`M${rxR},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#bcAr)" />
			<rect x={rxL - R.rms.w / 2} y={R.rms.y} width={R.rms.w} height={R.rms.h} rx="8" class="box-rms" />
			<text x={rxL} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
			<rect x={rxR - R.rms.w / 2} y={R.rms.y} width={R.rms.w} height={R.rms.h} rx="8" class="box-rms" />
			<text x={rxR} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
			<text x={rxL} y={R.rms.y + R.rms.h + 13} class="mini">{c.hFrom}</text>
			<text x={rxR} y={R.rms.y + R.rms.h + 13} class="mini">Emb({c.inWord})</text>

			<!-- 输入词 → Emb -->
			<path d={`M${rxR},${R.emb.y} V${R.rms.y + R.rms.h}`} class="link" marker-end="url(#bcAr)" />
		{:else}
			<!-- 只有词进来：h 不在这里拼，而是作为 K/V 注入到每一层（见调用方画的注入线） -->
			<path d={`M${cx},${R.emb.y} V${MY1}`} class="link" marker-end="url(#bcAr)" />
			<rect x={cx - 88} y={(R.emb.y + MY1) / 2 - 14} width="176" height="26" rx="7" class="direct-bg" />
			<text x={cx} y={(R.emb.y + MY1) / 2 + 2} class="direct-lbl">
				块内 5 个词直接进 drafter，h 走 K/V
			</text>
		{/if}
		<rect x={cx - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
		<text x={cx} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
		<text x={cx} y={R.emb.y + 29} class="bx-s">token → d</text>
		<path d={`M${cx},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#bcAr)" />
		<rect x={cx - R.tok.w / 2} y={R.tok.y} width={R.tok.w} height={R.tok.h} rx="8" class="chip-in draft" />
		<text x={cx} y={R.tok.y + 21} class="tok-t">{c.inWord}</text>
		</g>
	{/each}
</g>

<style>
	text {
		font-family: inherit;
	}
	.col-h {
		font-size: 11px;
		font-weight: 700;
		text-anchor: middle;
	}
	.col-s {
		font-size: 8.5px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.link {
		stroke: #cbd5e1;
		stroke-width: 1.3;
		fill: none;
	}
	.chip-in {
		fill: #f1f5f9;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.chip-in.draft {
		fill: #f8fafc;
		stroke: #bfdbfe;
	}
	.chip-out {
		stroke-width: 1.4;
	}
	.chip-out.i {
		fill: #eef2ff;
		stroke: #a5b4fc;
	}
	.chip-out.a {
		fill: #fffbeb;
		stroke: #fcd34d;
	}
	.chip-strong {
		font-size: 13px;
		font-weight: 700;
		text-anchor: middle;
	}
	.chip-strong.i {
		fill: #3730a3;
	}
	.chip-strong.a {
		fill: #b45309;
	}
	.tok-t {
		font-size: 11.5px;
		font-weight: 600;
		fill: #334155;
		text-anchor: middle;
	}
	.mini {
		font-size: 8.5px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.box-shared {
		fill: #ffffff;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.box-trunk {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.box-h {
		fill: #f5f3ff;
		stroke: #c4b5fd;
		stroke-width: 1.2;
	}
	.box-own {
		fill: #fff7ed;
		stroke: #f59e0b;
		stroke-width: 1.3;
	}
	.box-rms {
		fill: #f8fafc;
		stroke: #dbe3ee;
		stroke-width: 1.1;
	}
	.bx-t {
		font-size: 11px;
		font-weight: 700;
		fill: #334155;
		text-anchor: middle;
	}
	.bx-t.sm {
		font-size: 10px;
	}
	.bx-t.am {
		fill: #b45309;
	}
	.bx-s {
		font-size: 8.5px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.bx-s.dim {
		fill: #c2ccda;
	}
	.direct-bg {
		fill: #ffffff;
		fill-opacity: 0.94;
	}
	.direct-lbl {
		font-size: 8.5px;
		font-weight: 600;
		fill: #b45309;
		text-anchor: middle;
	}
	.cat {
		fill: #eef2ff;
		stroke: #c7d2fe;
		stroke-width: 1.1;
	}
	.cat-t {
		font-size: 8.5px;
		fill: #4f46e5;
		text-anchor: middle;
	}
	.hx {
		fill: none;
		stroke: #2563eb;
		stroke-width: 1.4;
		stroke-linejoin: round;
	}
	.fx {
		fill: none;
		stroke: #d97706;
		stroke-width: 1.3;
	}
</style>
