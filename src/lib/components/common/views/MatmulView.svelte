<script lang="ts">
	/**
	 * "两个矩阵 → 一个矩阵"的 2×2 过程视图，管两种运算：
	 *
	 *   - `matmul`：`C[i][j] = Σ_p A[i][p]·B[p][j]`（取行 × 取列 × 逐项相加）
	 *   - `ewise`：`out[i][j] = a[i][j] ⊙ b[i][j]`（两个**同位置**的格子相乘，没有 Σ）
	 *
	 * 两者的排布与动画**完全一样**，所以共用一个组件：
	 *   (0,0) = 进度信息        (0,1) = B / b（右上）
	 *   (1,0) = A / a（左下）   (1,1) = C / out（右下）
	 * 读法：横向左操作数 → 结果，纵向上操作数 → 结果。
	 *
	 * 差别只在三处：格子边长的算法、高亮（矩阵乘是"一行 × 一列"，逐元素是**同一个格子**）、
	 * 以及算式框（矩阵乘是 `Σ_p`，逐元素只有一项）。
	 *
	 * 动画**匀速 + 本地可控**：每个步骤自带 ▶ 播放 / 暂停、速度选择、重置，
	 * 用户不碰本地控制时，仍然跟随总播放器的进度。
	 */
	import type { EwiseView, MatRef, MatmulView } from '$lib/core/types';
	import { refKey } from '$lib/core/overview';
	import { matmulCellSize, MIN_PHASE_MS, MS_PER_CELL, phaseCells } from '$lib/core/steps';
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';
	import { realLabel } from '$lib/components/common/realShape';
	import Emph from '$lib/components/common/Emph.svelte';
	import Formula from '$lib/components/common/Formula.svelte';

	let {
		view,
		progress = 0,
		compact = false,
		cellSize: cellSizeProp
	}: {
		view: MatmulView | EwiseView;
		progress?: number;
		compact?: boolean;
		cellSize?: number;
	} = $props();

	/** 逐元素模式（`ewise`）：`out[i][j] = a[i][j] ⊙ b[i][j]`，没有 Σ */
	const ewise = $derived(view.kind === 'ewise');
	const opSym = $derived(view.kind === 'ewise' ? (view.op ?? '⊙') : '@');
	/**
	 * 逐格揭示的顺序。
	 *
	 * 逐元素视图可以要求**按列**（`revealOrder: 'col'`）：一整列算完再走下一列，
	 * 用在"结果要按列归约"的场合——右边那个 `v̄` 就是按列出数的（见 `StepPanel`/`RowView`）。
	 */
	/** 逐格揭示的顺序：`colFirst`（按列）之上再按**组**切——见下面 `cells` 的说明 */
	const colFirst = $derived(view.kind === 'ewise' && view.revealOrder === 'col');
	/** 逐组揭示：一组几行（0 = 不分组，沿用原来的"一整列"顺序） */
	const groupRows = $derived(view.kind === 'ewise' ? (view.groupRows ?? 0) : 0);

	const aData = $derived(view.a.data ?? []);
	const bData = $derived(view.b.data ?? []);
	const outData = $derived(view.out.data ?? []);

	// ── `bPre`（B 的前置链，如衰减 S_{t−1} →×α→ S̃）：动画拆两段 ──
	// 先按 `phaseCells` 的格数比例揭示 B（衰减段），再揭示 C（主 matmul 段）。
	const [decayCells, mmCells] = $derived(
		view.kind === 'matmul' && view.bPre ? phaseCells(view) : [0, 0]
	);
	const mmProgress = $derived(
		decayCells > 0
			? Math.min(1, Math.max(0, (progress * (decayCells + mmCells) - decayCells) / mmCells))
			: progress
	);
	const decayProgress = $derived(
		decayCells > 0 ? Math.min(1, (progress * (decayCells + mmCells)) / decayCells) : 0
	);
	/** B 的前置链里 `b` 的逐格揭示（像 transform 的 output：每格 = input × op 后出现） */
	const bDisplay = $derived.by(() => {
		if (!decayCells) return bData;
		const bCols = bData[0]?.length ?? 1;
		const d: (number | null)[][] = bData.map((row) => row.map(() => null));
		const n = Math.min(decayCells, Math.round(decayProgress * decayCells));
		for (let m = 0; m < n; m++) {
			d[Math.floor(m / bCols)][m % bCols] = bData[Math.floor(m / bCols)][m % bCols];
		}
		return d;
	});
	/** B 格链里的 `b` 块（S̃）——量它的位置，把 C（p_t）也推到它正下方 */
	let bslotEl = $state<HTMLElement | undefined>();
	let sOff = $state(0);
	$effect(() => {
		if (bslotEl) sOff = bslotEl.offsetLeft;
	});
	/** A 格（k_tᵀ）相对 B 格起点（S_{t−1}）的水平差——把 A 也推到 S_{t−1} 正下方 */
	let aOff = $state(0);
	$effect(() => {
		if (cellWEl && cellXEl) aOff = cellWEl.offsetLeft - cellXEl.offsetLeft;
	});

	const rows = $derived(outData.length);
	const cols = $derived(outData[0]?.length ?? 0);
	const k = $derived(aData[0]?.length ?? 0);
	const bCols = $derived(bData[0]?.length ?? 0);
	/** a 的列下标：a 只有 1 列时**广播**到 b / out 的每一列（如 gate [16×1] ⊙ v [16×8]） */
	const aJ = (j: number) => (k <= 1 ? 0 : j);

	/**
	 * 输出格子的揭示序列。
	 *
	 * - 默认行优先；
	 * - `colFirst`（按列）：一整列算完再走下一列——"按列归约"的场合用；
	 * - 再叠上 `groupRows`（**逐组**）：一组一组算，组内仍按列。
	 *   8 个 token、一组 4 个 → 先算前 4 个（得到第 1 条）、再算后 4 个（第 2 条）。
	 */
	const cells = $derived.by(() => {
		const list: [number, number][] = [];
		if (colFirst) {
			if (groupRows > 0) {
				for (let g0 = 0; g0 < rows; g0 += groupRows)
					for (let j = 0; j < cols; j++)
						for (let i = g0; i < Math.min(g0 + groupRows, rows); i++) list.push([i, j]);
			} else {
				for (let j = 0; j < cols; j++) for (let i = 0; i < rows; i++) list.push([i, j]);
			}
		} else {
			for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) list.push([i, j]);
		}
		return list;
	});

	// ── 第二段（`then` 逐元素相加，如 gate·v + x → x'）──
	const hasThen = $derived(ewise && !!(view as EwiseView).then);
	const thenTerm = $derived(hasThen ? (view as EwiseView).then!.term : undefined);
	const thenResult = $derived(hasThen ? (view as EwiseView).then!.result : undefined);
	const thenData = $derived(thenResult?.data ?? []);
	/** 两段时间边界（与页级时长共用 phaseCells 的计算）：先算完 out、再逐行加 term → result */
	const segMs = $derived(phaseCells(view).map((c) => Math.max(MIN_PHASE_MS, c * MS_PER_CELL)));
	const totalMs = $derived(Math.max(1, segMs.reduce((a, b) => a + b, 0)));
	const end1 = $derived(segMs[0] / totalMs);
	/** 第一段（乘积）进度；无 then 时就是整页进度 */
	const p1 = $derived(hasThen ? Math.min(1, progress / end1) : progress);
	/** 第二段（加回）进度 */
	const p2 = $derived(hasThen ? Math.min(1, Math.max(0, (progress - end1) / (1 - end1))) : 1);
	/** 第二段已加完的行：result 逐行揭示，out / term 逐行加框 */
	const doneRows2 = $derived(Math.min(rows, Math.round(p2 * rows)));
	const currentRow2 = $derived(Math.min(Math.max(0, rows - 1), doneRows2));

	// ── 由进度推出"算到哪一格"（匀速） ────────────
	// 逐组揭示时**整组的一列一起出**（一次跳 `groupRows` 个格子）：`w ⊙ v` 那一步
	// 一组 4 个 token 的同一列是"一起算、加起来得到那一条"的，一格一格点会把整段播放
	// 拖得很慢也看不出组的概念。结果 `v̄` 的 `groupRows` 换算式
	// 正好是每 4 格出 1 格，和这里的整列 chunk 严格同步。
	// 有 `then` 时用**第一段进度** `p1`（第二段是加回，out 已全揭示）；
	// 有 `bPre` 时用衰减段的 `mmProgress`（B 链先逐格揭示）。
	const effP = $derived(hasThen ? p1 : mmProgress);
	const revealed = $derived(
		groupRows > 0
			? Math.min(cells.length, Math.round((effP * cells.length) / groupRows) * groupRows)
			: Math.min(cells.length, Math.round(effP * cells.length))
	);
	const currentIdx = $derived(Math.min(cells.length - 1, revealed));
	const current = $derived(cells[currentIdx] ?? [0, 0]);
	const ci = $derived(current[0]);
	const cj = $derived(current[1]);
	const showTerms = $derived(progress > 0.01);
	/**
	 * 普通逐元素视图（`groupRows <= 0`，如 gdn-err 的 `v_t − p_t`）的单格结果：
	 * `out[i][j] = a[i][j] op b[i][j]`。池化视图（`groupRows > 0`）另有整组累加，不走这里。
	 */
	const opVal = $derived.by(() => {
		if (view.kind !== 'ewise') return null;
		const a = aData[ci]?.[aJ(cj)];
		const b = bData[ci]?.[cj];
		if (a == null || b == null) return null;
		switch (view.op) {
			case '−':
				return a - b;
			case '+':
				return a + b;
			default:
				return a * b; // '⊙' 与未声明 op 的逐元素默认
		}
	});

	/**
	 * 逐组揭示时"**正在算的那一组**"的行区间——框跟着动画走（第 1 组算完就挪到第 2 组），
	 * 不能写死在某一组上。全算完（或没分组）时返回 `null`（那时没有"正在算"的东西，不框）。
	 */
	const activeGroupRows = $derived.by<[number, number] | null>(() => {
		if (groupRows <= 0 || revealed >= cells.length) return null;
		const g = Math.floor(ci / groupRows);
		return [g * groupRows, Math.min(rows - 1, g * groupRows + groupRows - 1)];
	});

	const outDisplay = $derived.by(() => {
		const d: (number | null)[][] = outData.map((row) => row.map(() => null));
		for (let n = 0; n < revealed && n < cells.length; n++) {
			const [i, j] = cells[n];
			d[i][j] = outData[i][j];
		}
		return d;
	});

	/** 第二段 result 的逐行揭示 */
	const thenDisplay = $derived.by(() => {
		const d: (number | null)[][] = thenData.map((row) => row.map(() => null));
		for (let i = 0; i < doneRows2; i++) d[i] = thenData[i];
		return d;
	});

	const aRow = $derived(aData[ci] ?? []);
	const bCol = $derived(bData.map((r) => r[cj]));
	/**
	 * 算式框里的项。
	 *
	 * 矩阵乘：`A[i][p] × B[p][j]`，p 跑遍收缩维；
	 * 逐元素：**只有一项** `a[i][j] × b[i][j]`（两个同位置的格子）。
	 */
	const products = $derived(
		ewise
			? [{ a: aRow[aJ(cj)], b: bData[ci]?.[cj], prod: (aRow[aJ(cj)] ?? 0) * (bData[ci]?.[cj] ?? 0) }]
			: aRow.map((v, p) => ({ a: v, b: bCol[p], prod: v * (bCol[p] ?? 0) }))
	);
	const sum = $derived(products.reduce((s, t) => s + t.prod, 0));

	// ── 逐元素的"当前乘式"明细 ──────────────────────────────
	/**
	 * 当前正在算的那一组一列的全部格子——明细框**跟着动画走**：计算到哪几个格子，
	 * 就显示哪几个格子。一次出 `groupRows` 个（`w ⊙ v` 里一组 4 个 token 的同一列是一起算的）。
	 * 全算完（`activeGroupRows` 为 null）时显示最后一组最后一列，明细框不空着。
	 */
	const activeChunkCells = $derived.by<[number, number][]>(() => {
		if (groupRows <= 0) {
			// 不分组（普通逐元素）：只看当前那一个格子（a 单列时广播）
			return [[ci, cj]];
		}
		const grp = activeGroupRows;
		const g0 = grp ? grp[0] : rows - (rows % groupRows || groupRows);
		const g1 = grp ? grp[1] : Math.min(rows - 1, g0 + groupRows - 1);
		const j = grp ? cj : cols - 1;
		const list: [number, number][] = [];
		for (let i = g0; i <= g1; i++) list.push([i, j]);
		return list;
	});
	/** 不分组时没有"按列加起来"（每格独立 a×b），只显示当前乘式 */
	const groupedSum = $derived(groupRows > 0);
	/** 这一组的 4 个乘式**按列加起来** = 结果 `v̄` 的那一格（"算出 v̄ 的过程"就在这） */
	const chunkSum = $derived(
		groupedSum ? activeChunkCells.reduce((s, [i, j]) => s + aData[i][aJ(j)] * bData[i][j], 0) : 0
	);
	/** 正在算的这一组在结果 `v̄` 里的行号（组序） */
	const chunkGroup = $derived(groupRows > 0 ? (activeGroupRows ? activeGroupRows[0] / groupRows : rows / groupRows - 1) : 0);

	// 横向并排时（compact）把格子缩小，让 Q·Kᵀ → mask → P·V 能排进一行。
	// 公式与 verify 共用（`core/steps.ts`）——"能不能逐格显示数字"只有一份判定。
	//
	// 矩阵乘传的是 A/B/C 三块的**总列数**：它们左右排着，决定整行宽度的就是这三块之和。
	// 逐元素没有收缩维，2×2 的宽度 = `a` 的列数 + `max(b, out)` 的列数（B 在 C 上方）。
	//
	// `cellSizeProp`：`StepPanel` 给标了 `fillWidth` 的行量出"占满可用宽度"的边长之后传下来，
	// 优先用它；`view.cellSize`：视图自己要求放大（如 c128 的 4-5-6-7 步）；
	// 都没有（SSR / 首帧 / 别的行）就退回静态兜底。
	const cellSize = $derived(
		cellSizeProp ??
			view.cellSize ??
			(ewise
				? matmulCellSize(k + Math.max(bCols, cols), compact)
				: matmulCellSize(k + bCols + cols, compact))
	);

	/**
	 * 列的宽度上限：**矩阵宽 + 1/4**（用户原则 ④："增加现在左边矩阵的 1/4 的宽度"）。
	 *
	 * 这是**纯数据**（列数 × 格子边长），不看渲染结果——`max-content` 和 `1fr` 都由浏览器算，
	 * 所以不会出现"量 → 改 → 再量"的自激循环。
	 *
	 * 逐元素用**本视图最宽的矩阵**（`max(k, bCols, cols)`）而不是 a 的列数：a 只有 1 列
	 * （如 gate [16×1] ⊙ v [16×8]）时，按 1 列算的 cap（≈30px）会把注解挤成窄条——矩阵窄，
	 * 但旁边那串来源注解要地方展开。
	 */
	const cap = $derived(((ewise ? Math.max(k, bCols, cols) : k) * cellSize * 5) / 4);

	const fmt = (v: number | null | undefined) =>
		v === null || v === undefined ? '—' : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2);

	// ── 下方算式框的宽度上限 ─────────────────────────────
	// 算式 / 乘积累加项（.terms）的 max-content 宽能到 600px+，会把整行撑宽、
	// 把同行并排的另一个矩阵挤出可视区（`moe-experts` 的 E2 就被挤走过）。
	// 这里**量出** 2×2 网格的真实宽度（列宽受矩阵、名字、"真实尺寸"标签共同影响，
	// 静态算不准），把算式框限制在这个宽度内，长式子换行、与上方网格左右对齐。
	let cellXEl: HTMLElement | undefined = $state();
	let cellWEl: HTMLElement | undefined = $state();
	let gridW = $state(0);
	/** 逐元素时明细框要占满的整行宽度（从最近的 `.hrow` 量） */
	let rowW = $state(0);

	$effect(() => {
		if (!compact || !cellXEl || !cellWEl) return;
		// 列是 auto 尺寸、不随外层拉伸，所以"col1 左边界 → col2 右边界"就是网格宽度
		const measure = () => {
			gridW = cellWEl!.getBoundingClientRect().right - cellXEl!.getBoundingClientRect().left;
			// 逐元素：明细框占满这一整行（右侧空着，右侧已经没有其他的东西了，这个框的范围可以放大）
			const row = cellXEl!.closest('.hrow');
			if (row) rowW = row.getBoundingClientRect().width;
		};
		measure();
		const ro = new ResizeObserver(measure);
		ro.observe(cellXEl);
		ro.observe(cellWEl);
		return () => ro.disconnect();
	});

	const ratio = (f: number) => (f >= 10 ? String(Math.round(f)) : f.toFixed(1));
</script>

{#snippet matBlock(o: {
	ref: MatRef;
	data: (number | null)[][];
	accent?: boolean;
	hlRow?: number;
	hlCol?: number;
	hlCell?: [number, number] | null;
	/** 框出这几列（只有结果块用：如 `[v | s]` 里"打分那几列"） */
	hlCols?: number[];
	/** 框出这几行（只有结果块用：如"这条压缩条目看的窗口那几行"） */
	hlRows?: [number, number];
	/** 正在累加的那一列（整列加淡底）——逐元素视图按列揭示时用 */
	busyCol?: number;
	/** 淡底只盖这几行（逐组揭示时"正在算的那一组"） */
	busyRows?: [number, number];
})}
	<!-- data-handoff 让 core/handoff.ts 在步骤切换时把这个矩阵"飞"到下一步 -->
	<div
		class="mblock"
		data-handoff={o.ref.handoffId}
		data-handoff-name={o.ref.name}
	>
		<!--
			名字 → 注解（真实尺寸 / 来源）→ **矩阵**。注解放在矩阵**上面**、紧挨着名字：
			放下面时它离名字很远、又和下方的"图注 + 算式框"挤在一起，读不出是哪一块的。
			行数不同会把矩阵顶边顶歪——`StepPanel` 会给这一页的 `.head` / `.real` / `.src`
			**统一高度**（取全页最大那份），所以矩阵顶边照样对齐。
		-->
		<div class="head">
			<span class="mname" class:accent={o.accent}>{o.ref.name}</span>
			<span class="msize">[{o.ref.shape.join(' × ')}]</span>
		</div>
		<!-- 两行注解**恒定占位**：并排的块结构一致，矩阵顶边才对齐 -->
		<div class="real">{realLabel(o.ref) ?? '\u00a0'}</div>
		<div class="src"><Emph text={o.ref.label ?? '\u00a0'} /></div>
		<MatrixGrid
			data={o.data}
			{cellSize}
			highlightRow={o.hlRow}
			highlightCol={o.hlCol}
			highlightCell={o.hlCell}
			highlightCols={o.hlCols}
			highlightRows={o.hlRows}
			bands={o.ref.bands}
			busyCol={o.busyCol}
			busyRows={o.busyRows}
		/>
	</div>
{/snippet}

<div class="mm" class:fit={view.fillWidth}>
	<!-- 2×2 乘法表式布局：B / b 右上、A / a 左下、C / out 右下 -->
	<!--
		`compact`（和别的列并排，宽度由 `.hcol` 决定）时**不设变量**——`var(…, auto)` 兜底
		就是原来的 `auto auto`，一格都不变。只有独占整行（`!compact`）时才真的摊剩余宽度：
		并排时如果也摊，会把这一格的 max-content 撑大（并排的"内容宽度"正是它决定的）→
		顶出整行；`fillWidth` 那两页还靠内容宽度反推格子，撑大后格子会缩到下限。
	-->
	<div class="matrices" class:then={hasThen} style={compact ? null : `--cap:${cap}px;--last:1fr`}>
	<div class="cell-info">
		<div class="counter">
			{#if hasThen && p2 > 0 && p2 < 1}
				已加 <b>{doneRows2}</b> / {rows} 行
			{:else if compact}
				<b>{revealed}</b>/{cells.length} 格
			{:else}
				已算出 <b>{revealed}</b> / {cells.length} 个元素
			{/if}
		</div>
		<div class="now">
			正在算 <b>{view.out.name}[{ci}][{cj}]</b>
		</div>
		{#if !compact}
			<div class="legend">
				{#if ewise}
					<!-- 逐元素：两个操作数取的是**同一个格子**（a 只有 1 列时广播到 b 的列）；
					     池化（按列归约）沿用 ×，普通逐元素用视图自己声明的 op（如 −） -->
					<i class="sw row"></i>{view.a.name}[{ci}][{aJ(cj)}] {groupRows > 0 ? '×' : opSym} {view.b.name}[{ci}][{cj}]
				{:else}
					<i class="sw row"></i>A 的第 {ci} 行
					<i class="sw col"></i>B 的第 {cj} 列
				{/if}
			</div>
		{/if}
	</div>

		<div class="cell-w" bind:this={cellWEl}>
			{#if view.kind === 'matmul' && view.bPre}
				<!-- `bPre`：B 格显示前置链（S_{t−1} →×α→ S̃）；S̃ 在链右端，
				     量它的位置把 C（p_t）也推到 S̃ 正下方（见 cell-q 的 margin-left） -->
				<div class="bchain">
					{@render matBlock({ ref: view.bPre.input, data: view.bPre.input.data ?? [] })}
					{#if view.bPre.op || view.bPre.opFormula}
						<div class="bop">
							{#if view.bPre.opFormula}
								<Formula tex={view.bPre.opFormula} />
							{:else}
								{view.bPre.op}
							{/if}
						</div>
					{/if}
					<div class="bslot" bind:this={bslotEl}>
						{@render matBlock({ ref: view.b, data: bDisplay, hlCol: cj })}
					</div>
				</div>
			{:else if view.kind === 'matmul' && view.hideB}
				<!-- `hideB`：B 的数据由同一页其他视图显示（如衰减 transform 的输出 S̃），
				     这里只留一个"引用"标签（名字 + 形状 + 来源），不重画矩阵 -->
				<div
					class="mblock ref"
					data-handoff={view.b.handoffId}
					data-handoff-name={view.b.name}
				>
					<div class="head">
						<span class="mname">{view.b.name}</span>
						<span class="msize">[{view.b.shape.join(' × ')}]</span>
					</div>
					<div class="real">{realLabel(view.b) ?? '\u00a0'}</div>
					<div class="src"><Emph text={view.b.label ?? '\u00a0'} /></div>
					<div class="bref">← 同一份（见左侧 / 上一块）</div>
				</div>
			{:else}
				{@render matBlock(
					ewise
						? { ref: view.b, data: bData, hlCell: current, hlRows: activeGroupRows ?? undefined }
						: { ref: view.b, data: bData, hlCol: cj }
				)}
			{/if}
		</div>

		<div class="cell-x" bind:this={cellXEl}>
			<!-- `bPre` 时把 A（k_tᵀ）平移对齐 B 链的 S_{t−1}（transform 不影响布局宽，不会自激） -->
			<div style={view.kind === 'matmul' && view.bPre && aOff ? `transform:translateX(${aOff}px)` : null}>
				{@render matBlock(
					ewise
						? { ref: view.a, data: aData, hlCell: k <= 1 ? [ci, 0] : current, hlRows: activeGroupRows ?? undefined }
						: { ref: view.a, data: aData, hlRow: ci }
				)}
			</div>
		</div>

		<div class="cell-q">
			<!-- `bPre` 时把 C（p_t）推到 B 链里 S̃ 的正下方（margin-left = S̃ 相对 B 格的偏移） -->
			<div style={view.kind === 'matmul' && view.bPre ? `margin-left:${sOff}px` : null}>
				{@render matBlock({
					ref: view.out,
					data: outDisplay,
					accent: true,
					// 第二段（加回）时 out 已全揭示，改成逐行加框（和 term / result 同步）
					hlRow: hasThen && p2 > 0 ? currentRow2 : undefined,
					hlCell: hasThen && p2 > 0 ? null : current,
					hlCols: view.highlightCols,
					// 逐组揭示时框**正在算的那一组**（不写死）；别的场合沿用视图自己的 `highlightRows`
					hlRows: activeGroupRows ?? (view.kind === 'ewise' ? view.highlightRows : undefined),
					busyCol: colFirst ? cj : undefined,
					// 淡底只盖"正在算的那一组"——不然另外几组也跟着变黄，像在加它们
					busyRows: activeGroupRows ?? undefined
				})}
			</div>
		</div>

		{#if hasThen && thenTerm && thenResult}
			<div class="cell-then-mid">
				<div class="op">{(view as EwiseView).then?.op ?? '+'}</div>
				<div class="ar">──▶</div>
				<div class="hint">逐行相加</div>
			</div>
			<div class="cell-then-term">
				{@render matBlock({
					ref: thenTerm,
					data: thenTerm.data ?? [],
					hlRow: p2 > 0 ? currentRow2 : undefined
				})}
			</div>
			<div class="cell-then-result">
				{@render matBlock({
					ref: thenResult,
					data: thenDisplay,
					accent: true,
					hlRow: p2 > 0 ? currentRow2 : undefined
				})}
			</div>
		{/if}
	</div>

	<!--
		等式放在矩阵**下面**（图注惯例）——放上面会把整块往下推，和并排的另一个视图错开。
	-->
	<div class="bar">
		<div class="caption">
			<b>{view.out.name}</b> = <b>{view.a.name}</b> {opSym} <b>{view.b.name}</b>
			{#if view.kind === 'matmul' && view.scaleNote}<span class="scale"
					>（再 × {view.scaleNote}）</span
				>{/if}
		</div>
	</div>

	<!--
		计算明细。
		逐元素（`ewise`）：显示**当前正在算的那一组一列**的乘式——一次 4 个、跟着动画走。
		宽不钳到矩阵网格：这一行右侧本来就是空的，明细框占满整行。
		矩阵乘：仍是当前元素 `Σ_p A[i][p]·B[p][j]` 的逐项明细（那是它的教学点，一格一格走）。
	-->
	{#if !(view.kind === 'ewise' && view.hideCalc)}
	<div class="calc" style={!ewise && compact && gridW ? `max-width:${gridW}px` : ewise && rowW ? `width:${Math.min(rowW, 340)}px` : null}>
		{#if ewise && groupRows > 0}
			<!-- 池化逐元素（`w ⊙ v → v̄` 的"按列归约"）：4 个乘式排 2×2（一格一列
			     `repeat(4, 1fr)` 时每列只有 ~120px，乘式 nowrap 会溢出轨道压到邻居） -->
			<div
				class="bulk"
				style={`grid-template-columns:repeat(${Math.min(2, Math.max(1, activeChunkCells.length))}, minmax(0, 1fr))`}
			>
				{#each activeChunkCells as c (c[0] * cols + c[1])}
					{@const bi = c[0]}
					{@const bj = c[1]}
					<div class="pair">
						<span class="pv">{view.a.name}[{bi}][{aJ(bj)}]</span>
						<span class="tx">×</span>
						<span class="pv">{view.b.name}[{bi}][{bj}]</span>
						<span class="eqop">=</span>
						<b class="psum">{fmt(aData[bi][aJ(bj)] * bData[bi][bj])}</b>
					</div>
				{/each}
			</div>
			<!-- 这一组的 4 个乘式**按列加起来** = 右边结果 v̄ 的那一格——"算出 v̄"的过程就展示在这里
			     （不分组、逐元素每格独立时不显示） -->
			{#if groupedSum}
				<div class="bulk-sum">
					<span class="sumcap">按列加起来</span>
					<span class="eqop">=</span>
					<b class="psum">{fmt(chunkSum)}</b>
					<span class="eqop">→</span>
					<b class="vbar">v̄[{chunkGroup}][{cj}]</b>
				</div>
			{/if}
		{:else if ewise}
			<!-- 普通逐元素（如 `v_t − p_t → e_t`）：单格算式，跟着动画走（没有按列归约，
			     明细就是"正在算的这一格"本身的表达式；a 只有 1 列时广播） -->
			<div class="eq">
				<b>{view.out.name}[{ci}][{cj}]</b>
				<span class="eqop">=</span>
				{view.a.name}[{ci}][{aJ(cj)}]
				<span class="eqop">{opSym}</span>
				{view.b.name}[{ci}][{cj}]
			</div>
			{#if showTerms}
				<div class="terms">
					<span class="term">
						<span class="tv">{fmt(aData[ci]?.[aJ(cj)])}</span>
						<span class="tx">{opSym}</span>
						<span class="tv">{fmt(bData[ci]?.[cj])}</span>
					</span>
					<span class="eqop">=</span>
					<b class="sum">{fmt(opVal)}</b>
				</div>
			{:else}
				<div class="hint">点上面的 ▶ 播放，逐格看每个数是怎么算出来的</div>
			{/if}
		{:else}
			<div class="eq">
				<b>{view.out.name}[{ci}][{cj}]</b>
				<span class="eqop">=</span>
				<span class="sigma">Σ<sub>p=0…{k - 1}</sub></span>
				{view.a.name}[{ci}][p]
				<span class="eqop">·</span>
				{view.b.name}[p][{cj}]
			</div>
			{#if showTerms}
				<div class="terms">
					{#each products as t, p (p)}
						<span class="term">
							<span class="tv">{fmt(t.a)}</span>
							<span class="tx">×</span>
							<span class="tv">{fmt(t.b)}</span>
						</span>
						{#if p < products.length - 1}<span class="plus">+</span>{/if}
					{/each}
					<span class="eqop">=</span>
					<b class="sum">{fmt(sum)}</b>
				</div>
			{:else}
				<div class="hint">点上面的 ▶ 播放，逐格看每个数是怎么算出来的</div>
			{/if}
		{/if}
	</div>
	{/if}
</div>

<style>
	.mm {
		display: flex;
		flex-direction: column;
		gap: 0.8rem;
		/* 统一 cell-w / cell-x 的 offsetParent（量"列1 宽 + gap"给 A 对齐 S_{t−1} 用） */
		position: relative;
	}
	.bar {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 1rem;
		flex-wrap: wrap;
	}
	.caption {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.85rem;
		color: #334155;
	}
	.caption b {
		color: #3730a3;
	}
	.caption .scale {
		color: #a21caf;
		font-size: 0.72rem;
	}

	/*
		2×2 坐标布局（乘法表式）：
		  (0,0) 进度信息     (0,1) B 权重（右上）
		  (1,0) A 输入（左下）(1,1) C 输出（右下）
		读法：横向 X → Q，纵向 W → Q。
	*/
	.matrices {
		display: grid;
		grid-template-columns: auto auto;
		gap: 0.9rem 1.4rem;
		justify-content: start;
		align-items: start;
		overflow-x: auto;
		padding-bottom: 0.2rem;
	}
	/*
	 * 把这一行**剩下的横向宽度**摊给两列（"每个矩阵一个方框宽度"）。
	 *
	 *   左列 `minmax(auto, --cap)`：装得下内容之后还能长到"矩阵宽 + 1/4"——
	 *     矩阵之间的间距因此变大、注解跟着变宽（原则 ④）；没有富余就停在内容宽。
	 *   右列 `minmax(auto, 1fr)`：把剩下的全吃掉，注解一直延伸到这一行右边界，
	 *     而且天然不会超出容器（原则 ⑤："注释可以往右侧延伸，但是不要超过屏幕"）。
	 *
	 * 分配是**浏览器**算的（`max-content` / `fr`），JS 只给一个纯数据的上限——
	 * 没有"量 → 改 → 再量"，所以不会自激。
	 *
	 * 下限用 `auto`（= min-content）而不是 `max-content`：这两列**必须能被压缩**，
	 * 否则并排（`compact`）时整行顶出去；而这个视图的列内容就是矩阵本身
	 * （`.calc` / `.bar` 是 `width: 0; min-width: 100%`，不参与列宽），
	 * 所以 `auto` 不会比 `max-content` 窄——`--cap` 也就只限制"长多宽"，压不窄内容。
	 * > `ConcatView` / `SumView` / `LookupView` 不一样：那边列里还有 nowrap 的说明文字
	 * > （如"已拼 8 / 8 列 · 拼接完成"）会比矩阵宽，所以它们的下限必须是 `max-content`。
	 */
	.matrices {
		grid-template-columns: minmax(auto, var(--cap, auto)) minmax(auto, var(--last, auto));
	}
	.cell-info {
		grid-area: 1 / 1;
		align-self: center;
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.68rem;
		color: #64748b;
		max-width: 8rem;
	}
	.cell-w {
		grid-area: 1 / 2;
		/* `bPre` 时量 S̃ 相对本格的偏移（offsetLeft）需要定位祖先 */
		position: relative;
	}
	.cell-x {
		grid-area: 2 / 1;
	}
	.cell-q {
		grid-area: 2 / 2;
	}
	/*
	 * 第二段（`then` 逐元素相加，如 engram 的 gate·v + x → x'）：4 列 3 行——
	 * term 画在 out（gate·v）的**正下方**（同 x 坐标）、result 画在最右列、
	 * **垂直居中**在 out 与 term 之间（`grid-row: 2 / 4` + `align-self: center`）。
	 */
	.matrices.then {
		grid-template-columns:
			minmax(auto, var(--cap, auto)) minmax(auto, var(--cap, auto))
			auto minmax(auto, var(--last, auto));
	}
	.cell-then-term {
		grid-area: 3 / 2;
	}
	.cell-then-result {
		grid-area: 2 / 4;
		grid-row: 2 / 4;
		align-self: center;
	}
	.cell-then-mid {
		grid-area: 2 / 3;
		grid-row: 2 / 4;
		align-self: center;
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.1rem;
	}
	.counter b {
		color: #3730a3;
		font-size: 0.82rem;
	}
	.now b {
		color: #0f172a;
	}
	.legend {
		display: flex;
		align-items: center;
		gap: 0.3rem;
		flex-wrap: wrap;
		color: #94a3b8;
		font-size: 0.62rem;
	}
	.sw {
		display: inline-block;
		width: 0.6rem;
		height: 0.6rem;
		border-radius: 2px;
		margin-left: 0.3rem;
	}
	.sw.row {
		background: #f59e0b;
	}
	.sw.col {
		background: #0ea5e9;
	}
	.head {
		display: flex;
		align-items: baseline;
		gap: 0.35rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.mname {
		font-size: 0.82rem;
		font-weight: 700;
		color: #334155;
	}
	.mname.accent {
		color: #3730a3;
	}
	.msize {
		font-size: 0.68rem;
		color: #4f46e5;
	}
	.mblock {
		display: flex;
		flex-direction: column;
		/* 和 `TransformView` 的 `.side` 一样的内边距——差 3px 并排时顶边就不齐 */
		padding: 0.2rem 0.3rem;
	}
	/* 来源标签行：固定高度，保证同一行的三个矩阵网格起点一致 */
	/* 来源注解：和 `TransformView` 的 `.src` 同款（绿字），这样并排时两边结构一致 */
	.src {
		font-size: 0.6rem;
		color: #059669;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		margin-top: 0.15rem;
	}
	/* `hideB` 的引用块：B 的数据由同一页其他视图显示，这里只标名字/形状/来源（不重画矩阵） */
	.bref {
		font-size: 0.58rem;
		color: #64748b;
		margin-top: 0.15rem;
		white-space: nowrap;
	}
	/* `bPre` 的 B 前置链：input →op→ b 横排在 B 格（S̃ 在链右端，cell-q 的 p_t 按它对齐） */
	.bchain {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	.bop {
		font-size: 0.7rem;
		color: #4338ca;
		white-space: nowrap;
		display: flex;
		align-items: center;
		gap: 0.1rem;
	}
	.bop::after {
		content: '──▶';
		color: #94a3b8;
	}
	.real {
		font-size: 0.6rem;
		color: #94a3b8;
		margin-bottom: 0.2rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}

	.calc {
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
		padding: 0.6rem 0.7rem;
		border-radius: 0.4rem;
		background: #fbfdff;
		border: 1px dashed #cbd5e1;
	}
	/* 逐元素的"当前乘式"明细：显示正在算的那一组一列（一次 4 个），
	   每个占一个 `1fr` 列、内容居中——明细框占满整行（右侧空着），4 个乘式均匀铺开 */
	.bulk {
		display: grid;
		gap: 0.4rem 0.7rem;
		align-items: center;
		width: 100%;
	}
	.pair {
		display: flex;
		align-items: baseline;
		justify-content: center;
		gap: 0.28rem;
		padding: 0.2rem 0.4rem;
		border-radius: 0.3rem;
		background: #eef2ff;
		border: 1px solid #a5b4fc;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.6rem;
		color: #475569;
		white-space: nowrap;
	}
	.pv {
		color: #64748b;
	}
	.tx {
		color: #94a3b8;
	}
	.psum {
		color: #3730a3;
		font-weight: 700;
	}
	.bulk-sum {
		display: flex;
		align-items: baseline;
		gap: 0.35rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.7rem;
		color: #475569;
		padding-top: 0.15rem;
		border-top: 1px dashed #e2e8f0;
	}
	.sumcap {
		color: #64748b;
	}
	.vbar {
		color: #3730a3;
		font-weight: 700;
		background: #eef2ff;
		padding: 0.05rem 0.35rem;
		border-radius: 0.25rem;
	}
	.eq {
		display: flex;
		align-items: baseline;
		gap: 0.3rem;
		flex-wrap: wrap;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.74rem;
		color: #475569;
	}
	.eq b {
		color: #3730a3;
	}
	.eqop {
		color: #94a3b8;
	}
	.sigma {
		color: #7c3aed;
	}
	.sigma sub {
		font-size: 0.6em;
	}
	.terms {
		display: flex;
		align-items: center;
		gap: 0.2rem;
		flex-wrap: wrap;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.68rem;
	}
	.term {
		display: inline-flex;
		align-items: center;
		gap: 0.15rem;
		padding: 0.1rem 0.3rem;
		border-radius: 0.2rem;
		background: #eef2ff;
		border: 1px solid #c7d2fe;
		color: #3730a3;
	}
	.tx {
		color: #94a3b8;
	}
	.plus {
		color: #cbd5e1;
	}
	.sum {
		color: #0f172a;
		font-size: 0.8rem;
	}
	.hint {
		font-size: 0.7rem;
		color: #94a3b8;
	}
</style>
