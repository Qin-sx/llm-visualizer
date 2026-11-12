<script lang="ts">
	/**
	 * 矩阵网格：每个格子写真实数字，支持行列高亮与"未揭示"格子。
	 *
	 * 这是矩阵乘过程动画的基本单元——A 的当前行、B 的当前列会被高亮，
	 * C 里还没算出来的格子显示为空白。
	 */
	import { cellColor, cellTextColor, fmtCell, maxAbsOf } from '$lib/components/common/color';
	import type { MatrixBand } from '$lib/core/types';

	let {
		data,
		cellSize = 28,
		showValues = true,
		highlightRow,
		highlightCol,
		highlightCell,
		highlightCols,
		highlightRows,
		bands,
		reveal,
		revealOrder = 'row',
		revealGroup = 0,
		groupRows = 0,
		highlightBlockSize,
		highlightBlockProgress,
		highlightBlockRatio,
		pickRows,
		highlightColGroups,
		highlightColGroupsSolo,
		highlightColGroupRow,
		highlightColProgress,
		highlightColRatio,
		highlightColSteps,
		highlightRowGroups,
		highlightRowProgress,
		rowGroupMode = 'ceil',
		busyCol: busyColProp,
		busyRows,
		scanRows,
		rowLabels,
		colLabels,
		rowLabelParts,
		rowLabelPartHighlight,
		highlightBox,
		onCellClick
	}: {
		/** null 表示该格尚未算出 */
		data: (number | null)[][];
		cellSize?: number;
		showValues?: boolean;
		/** 每行的左侧标签（如 engram 规范化页的 token 单词）；长度 = 行数，没有则不渲染 */
		rowLabels?: string[];
		/**
		 * 每列上方的标签（如短卷积页的 `k_t` / `k_{t−1}` …）——长度 = 列数，没有则不渲染。
		 * 画在矩阵正上方、按列居中；整张图向上扩展 `topH`，格子坐标不动。
		 */
		colLabels?: string[];
		/**
		 * 每行的左侧标签**分段**（如 engram 查表页 e 左侧的 k₃ / k₄ 两个 id）——
		 * 给了它优先于 `rowLabels`；段与段之间空一格、整行右对齐到矩阵左缘。
		 */
		rowLabelParts?: string[][];
		/**
		 * 正在高亮的标签段 `[行, 段号]`（如查表页正在取的那个 id）——琥珀加粗；
		 * `null` / 不传 = 不高亮。
		 */
		rowLabelPartHighlight?: [number, number] | null;
		highlightRow?: number;
		highlightCol?: number;
		highlightCell?: [number, number] | null;
		/** 框出这几列（如"输出里被逆 RoPE 转的那几维"），整列加一层底色 + 外框 */
		highlightCols?: number[];
		/**
		 * 框出这一**段行** `[起始, 结束]`（闭区间）——整段加底色 + 外框。
		 *
		 * 用在"整块矩阵都画出来，但只有其中几行参与这一步"的场合：
		 * 如压缩器里"8 个 token 全画出来，框出的这 4 行才是这一条压缩条目看的窗口"。
		 */
		highlightRows?: [number, number];
		/**
		 * 分组框（见 `MatRef.bands`）：把某一段行 / 列用**浅色虚线**圈起来，每段一个颜色。
		 *
		 * 和 `highlightRows` / `highlightCols` 的区别：那两个是"这一段参与这一步"的琥珀色实框，
		 * 全局只有一种颜色；`bands` 是"同一个矩阵里的两类东西"，**多段、多色**——
		 * 如 K / V 里"滑窗的精确 token"（蓝）与"压缩条目"（琥珀）。
		 */
		bands?: MatrixBand[];
		/**
		 * 0..1：逐格揭示；不传则全部显示。
		 * 顺序由 `revealOrder` 决定（默认行优先）。
		 */
		reveal?: number;
		/**
		 * 逐格揭示的顺序：`'row'`（默认）一行一行扫；`'col'` 一列一列扫。
		 *
		 * `'col'` 用在"结果要按列归约"的场合（组内加权平均）：一整列算完，
		 * 右边的 `v̄` 就出对应的那个数；正在累加的那一列会整列加淡底。
		 */
		revealOrder?: 'row' | 'col';
		/**
		 * 逐列揭示时**每多少个"揭示单位"算完一整列**（= 上游那个矩阵的行数）。
		 *
		 * 给了它就**整列一起出现**（不是一格格长出来）：这一列在上游算完了才轮到它，
		 * 换算式 `done = ⌊round(reveal × 列数 × group) / group⌋ × 行数`——
		 * 与上游的 `round(reveal × 上游行数 × 列数)` 恰好同步（见 `ValueRow.revealGroup`）。
		 */
		revealGroup?: number;
		/**
		 * **逐组揭示**（和上游那个视图写同一个"一组几行"）：上游每算完"一组的一列"
		 * 才出**一格**——`done = ⌊round(reveal × 行 × 列 × groupRows) / groupRows⌋`。
		 *
		 * 与 `revealGroup` 的区别：`revealGroup` 是"一整列一起出现"（结果按列长），
		 * `groupRows` 是"一格一格出现、按自己的行序"（结果按行长——先出完第 1 条，再第 2 条）。
		 * 这里的 `行 × 列 × groupRows` 就是**上游的总格数**（上游行数 = 组数 × groupRows、
		 * 上游列数 = 本矩阵列数、组数 = 本矩阵行数）。
		 */
		groupRows?: number;
		/**
		 * 琥珀框随动画逐块推进：每块覆盖 `highlightBlockSize` 个连续**列**，当前块 =
		 * `⌊highlightBlockProgress × 块数⌋`；在该块的列范围里，**每列**取该列跨 query
		 * 的最大分那一格、各用一个琥珀细框框出（与块级最大分"每列取 max"严格一致）。
		 *
		 * 与 `reveal` 无关（数据全量显示时也照常工作）——用于候选池页的来源矩阵
		 * （打分矩阵 I），配合 `noReveal` 全量显示、框随块级最大分同步移动。
		 */
		highlightBlockSize?: number;
		/**
		 * 0..1：`highlightBlockSize` 的推进进度（通常 = 同一动画单元的共享进度）。
		 */
		highlightBlockProgress?: number;
		/**
		 * 0..1：`highlightBlockSize` 的框动画占本视图单元进度的比例——框在
		 * `[0, ratio)` 内逐块推进、`[ratio, 1]` 静止（让位给后面的阶段，如选块标记）。
		 * 缺省 = 1（整个进度都在动）。
		 */
		highlightBlockRatio?: number;
		/**
		 * 揭示完成后的**行标记阶段**：按 `rowOrder`（行下标顺序，块分数降序）逐行
		 * 标记——前 `selected` 行琥珀"选中"、其余行灰化"落选"。
		 *
		 * 有它时本视图动画分两段：`[0, ratio)` 逐格揭示、`[ratio, 1]` 行标记，
		 * `ratio = 格数 / (格数 + rowOrder.length)`。
		 */
		pickRows?: { rowOrder: number[]; selected: number };
		/**
		 * 高亮列**逐组出现**：列下标组的有序列表，随 `highlightColProgress` 一组一组
		 * 框出（每组 = 一个选中块的条目列）。缺省 `highlightColProgress` 时一次性全框。
		 */
		highlightColGroups?: number[][];
		/** 0..1：`highlightColGroups` 的推进进度（通常 = 本视图的动画单元进度）。 */
		highlightColProgress?: number;
		/**
		 * 只框**当前那一组**（`solo`），而不是累积保留已框出的组。
		 *
		 * 用在"输出每一列 = 输入前若干列的组合"且想让"当前正在用哪几列"明确
		 * （如滚动 XOR：2-gram 框前 2 格 → 3-gram 框前 3 格 → 4-gram 框前 4 格，
		 * 前一组消失、框"移动"过去）。缺省 = 累积（候选池页的块列组）。
		 */
		highlightColGroupsSolo?: boolean;
		/**
		 * 列组框**只画在这一行**（高度 = 一格、y 随行移动），而不是整列。
		 *
		 * 配合"右侧输出逐行揭示"的场景（如滚动 XOR）：products 当前行被 XOR 用到
		 * 的那几格，框和右侧 xor 的当前行对齐。
		 */
		highlightColGroupRow?: number;
		/**
		 * `highlightColGroups` 的段起点（= 同一单元里另一个视图的 `pickRatio`）——
		 * 给了它 + `highlightColSteps` 后，列组出现与行标记严格同步。
		 */
		highlightColRatio?: number;
		/** `highlightColRatio` 段内取整的步数（= 行标记的行数）。 */
		highlightColSteps?: number;
		/**
		 * 高亮行组**逐组出现**：行下标组的有序列表，随 `highlightRowProgress` 只框
		 * **当前那一组**、逐组下移（不累计）——结果按组堆叠、方框跟循环走。
		 */
		highlightRowGroups?: number[][];
		/** 0..1：`highlightRowGroups` 的推进进度。 */
		highlightRowProgress?: number;
		/**
		 * 取整方式：`'ceil'`（缺省）= ⌈p·n⌉−1（"这组才算完"）；
		 * `'round'` = round(p·n)（"正在算的就是这组"，与 `transform` 的 `currentRow` 同式）。
		 */
		rowGroupMode?: 'ceil' | 'round';
		/**
		 * 正在累加的那一列（整列加淡底）。
		 *
		 * 不传就按 `reveal` + `revealOrder` 自己推（`matrix` 视图走这条路）；
		 * 调用方自己控制揭示进度时（如 `MatmulView` 的逐元素模式）显式传进来。
		 */
		busyCol?: number;
		/**
		 * 淡底那一段**只覆盖这几行**（闭区间）。
		 *
		 * 逐组揭示时用：正在加的是"某一组的某一列"，不是整列——不限制的话
		 * 另外那几组也跟着变黄，看起来像在加它们。不传就覆盖整个矩阵高度。
		 */
		busyRows?: [number, number];
		/**
		 * 扫描行块：正在被"扫描拼接"的那一段行（浅蓝色行框，随动画移动，闭区间）。
		 *
		 * 与 `highlightRow`（琥珀，表示"正在计算这一行"）区分：这里是"这一整段行正在被拼进
		 * 另一块矩阵"（如 `-sape` 页窗口槽位打分逐行填时，源矩阵上被拷贝的那一段行）。
		 */
		scanRows?: [number, number] | null;
		/**
		 * 框出一个**矩形块**：[r0, c0, r1, c1]（闭区间）。
		 *
		 * 与 `highlightRows` / `highlightCols` 的区别：那两个是"整行 / 整列参与这一步"，
		 * 画出来是一个十字；这里是"矩阵里的一块"，只画一个框——分块调度页用它标当前块。
		 */
		highlightBox?: [number, number, number, number];
		onCellClick?: (i: number, j: number) => void;
	} = $props();

	const rows = $derived(data.length);
	const cols = $derived(data[0]?.length ?? 0);

	/** 第 (i,j) 格在揭示序列里的序号（行优先 / 列优先） */
	const seqOf = (i: number, j: number) => (revealOrder === 'col' ? j * rows + i : i * cols + j);

	/**
	 * 有 `pickRows`（选块标记）时本视图动画分两段：`[0, pickRatio)` 逐格揭示、
	 * `[pickRatio, 1]` 行标记。段1 的局部进度、段2 已标记的行数都从这里推。
	 */
	const pickRatio = $derived(
		pickRows ? (rows * cols) / (rows * cols + pickRows.rowOrder.length * cols) : 1
	);
	/** 段1（逐格揭示）的局部进度 */
	const reveal1 = $derived(reveal === undefined ? undefined : Math.min(1, reveal / pickRatio));
	/** 段2 已标记的行数（按 `rowOrder` 顺序） */
	const pickCount = $derived(
		pickRows && reveal !== undefined && reveal > pickRatio
			? Math.min(
					pickRows.rowOrder.length,
					Math.floor(((reveal - pickRatio) / (1 - pickRatio)) * pickRows.rowOrder.length)
				)
			: 0
	);
	/** 琥珀框的推进进度（`highlightBlockRatio` 压缩：只在 `[0, ratio)` 内动，让位给后面的阶段） */
	const blockP = $derived(
		highlightBlockProgress === undefined
			? undefined
			: highlightBlockRatio !== undefined && highlightBlockRatio > 0
				? Math.min(1, highlightBlockProgress / highlightBlockRatio)
				: highlightBlockProgress
	);
	/**
	 * 高亮列逐组出现的进度：前 `colGroupCount` 组被框出（每组一个琥珀框）。
	 * 没给 `highlightColProgress` 时一次性全框；给了 `highlightColRatio` +
	 * `highlightColSteps` 时与同一单元的"行标记"同步——段进度按步取整、截断到组数
	 * （选中块标记的同时，对应列组亮起）。
	 */
	const colGroupCount = $derived(
		!highlightColGroups
			? 0
			: highlightColProgress === undefined
				? highlightColGroups.length
				: highlightColRatio !== undefined && highlightColRatio < 1
					? Math.min(
							highlightColGroups.length,
							Math.max(
								0,
								Math.floor(
									((highlightColProgress - highlightColRatio) / (1 - highlightColRatio)) *
										(highlightColSteps ?? highlightColGroups.length)
								)
							)
						)
					: Math.min(
							highlightColGroups.length,
							Math.max(0, Math.ceil(highlightColProgress * highlightColGroups.length - 1e-9))
						)
	);
	/**
	 * 高亮行组逐组出现的进度：**只框当前那一组**（不累计）——"结果按组堆叠、
	 * 方框跟着循环逐组下移"（如 GDN 快照栈：一组 2 行 = 一个 token 的 S）。
	 */
	const rowGroupIdx = $derived(
		!highlightRowGroups
			? -1
			: highlightRowProgress === undefined
				? -1
				: rowGroupMode === 'round'
					? Math.min(
							highlightRowGroups.length - 1,
							Math.max(0, Math.round(highlightRowProgress * highlightRowGroups.length))
						)
					: Math.min(
							highlightRowGroups.length - 1,
							Math.max(0, Math.ceil(highlightRowProgress * highlightRowGroups.length - 1e-9) - 1)
						)
	);
	/**
	 * 已经揭示了几格。
	 *
	 * 三种节奏（互斥）：
	 *   - 普通：`round(reveal × 总格数)`；
	 *   - `revealGroup`：**整列一起出现**——`⌊round(reveal × 列数 × group) / group⌋ × 行数`，
	 *     和上游按同一套算式对齐（上游是 `round(reveal × 上游行数 × 列数)`，`列数 × group` 正是它）；
	 *   - `groupRows`：**上游每算完一组的一列就出一格**——
	 *     `⌊round(reveal × 行 × 列 × groupRows) / groupRows⌋`，而 `行 × 列 × groupRows` 正是
	 *     上游的总格数（见 `groupRows` 的说明）。于是"上游第 g 组第 c 列算完" ⟺
	 *     "本矩阵出了第 g 行第 c 格"——先出完第 1 条，再出第 2 条。
	 */
	const revealedCount = $derived(
		reveal1 === undefined
			? rows * cols
			: groupRows > 0
				? Math.floor(Math.round(reveal1 * rows * cols * groupRows) / groupRows)
				: revealGroup > 1
					? Math.floor(Math.round(reveal1 * cols * revealGroup) / revealGroup) * rows
					: Math.round(reveal1 * rows * cols)
	);

	/** 实际渲染的数据：揭示模式下未轮到的格子置为 null */
	const shown = $derived.by(() => {
		if (reveal === undefined) return data;
		const done = revealedCount;
		return data.map((row, i) => row.map((v, j) => (seqOf(i, j) < done ? v : null)));
	});

	/** 揭示模式下当前正在处理的格子（按 `revealOrder` 的顺序取第 `done` 个） */
	const revealCell = $derived.by<[number, number] | null>(() => {
		if (reveal === undefined) return null;
		const total = rows * cols;
		const done = revealedCount;
		if (done >= total) return null;
		return revealOrder === 'col' ? [done % rows, Math.floor(done / rows)] : [Math.floor(done / cols), done % cols];
	});

	/** 列优先揭示时"正在累加的那一列"——整列加淡底，和右边逐个出现的数对上 */
	const busyCol = $derived(
		busyColProp ?? (revealOrder === 'col' && revealCell ? revealCell[1] : null)
	);

	const effectiveHighlight = $derived(highlightCell ?? revealCell);

	/**
	 * 琥珀框随动画逐块推进的"当前块每列 max 格"：在块 b 的列范围里，**每列**取该列
	 * 跨 query 的最大分那一格（跳开 ∅ / 未写出的格）——与块级最大分矩阵"每列取 max"
	 * 的语义严格一致：框住的格子分数 = 块级最大分那一列值的**来源**。
	 * progress 到 1 时动画结束，框消失。
	 */
	const blockTopCells = $derived.by<{ b: number; cells: { i: number; j: number }[] } | null>(() => {
		if (!highlightBlockSize || blockP === undefined) return null;
		const p = blockP;
		if (p >= 1) return null;
		const nBlocks = Math.max(1, Math.ceil(cols / highlightBlockSize));
		const b = Math.min(nBlocks - 1, Math.max(0, Math.floor(p * nBlocks)));
		const c0 = b * highlightBlockSize;
		const c1 = Math.min(cols, c0 + highlightBlockSize);
		const cells: { i: number; j: number }[] = [];
		for (let j = c0; j < c1; j++) {
			let best: { i: number; v: number } | null = null;
			for (let i = 0; i < rows; i++) {
				const v = data[i]?.[j];
				if (v !== null && v !== undefined && Number.isFinite(v) && (best === null || v > best.v)) {
					best = { i, v };
				}
			}
			if (best) cells.push({ i: best.i, j });
		}
		return { b, cells };
	});

	const maxAbs = $derived(maxAbsOf(shown));

	const w = $derived(cols * cellSize);
	const h = $derived(rows * cellSize);
	const fontSize = $derived(Math.max(7, Math.min(11, cellSize * 0.36)));
	const showText = $derived(showValues && cellSize >= 20);
	/** 行标签列宽：最长标签的字符数 × 8px + 右间距（仅 rowLabels 存在时向左扩展）；
	    rowLabelParts 时 = 最长那一行的所有段宽之和 + 右间距 */
	const segW = (s: string) => s.length * 8 + 6;
	const labelW = $derived(
		rowLabelParts?.length
			? Math.max(14, Math.max(...rowLabelParts.map((ps) => ps.reduce((a, s) => a + segW(s), 8))))
			: rowLabels?.length
				? Math.max(14, Math.max(...rowLabels.map((s) => s.length)) * 8 + 14)
				: 0
	);

	/** 列标题占的高度：有 `colLabels` 时整张图向上扩这么多，格子坐标不变 */
	const topH = $derived(colLabels?.length ? 15 : 0);

	const fill = (v: number | null) => cellColor(v, maxAbs);
	const textColor = (v: number | null) => cellTextColor(v, maxAbs);
	const fmt = fmtCell;
</script>

<svg
	width={w + labelW}
	height={h + topH}
	viewBox={labelW || topH ? `${-labelW} ${-topH} ${w + labelW} ${h + topH}` : undefined}
	class="block"
	class:clickable={!!onCellClick}
>
	<!-- 列标题：画在矩阵正上方、按列居中（viewBox 向上扩 topH，格子坐标不动） -->
	{#if colLabels?.length}
		{#each colLabels.slice(0, cols) as lb, j (j)}
			{@const hl = highlightCol === j}
			<text
				x={j * cellSize + cellSize / 2}
				y={-5}
				text-anchor="middle"
				dominant-baseline="auto"
				font-size={cellSize <= 24 ? 8.5 : 10}
				fill={hl ? '#b45309' : '#64748b'}
				font-weight={hl ? 700 : undefined}
				font-family="ui-monospace, SFMono-Regular, Menlo, monospace"
				data-col-label="1"
			>{lb}</text
			>
		{/each}
	{/if}

	<!-- 行左侧标签：viewBox 向左扩展，格子坐标不动；标签右对齐到矩阵左缘 8px。
	     rowLabelParts = 每行多个标签段（如 e₃|e₄ 左侧的 k₃ / k₄ 两个 id），段右对齐，
	     rowLabelPartHighlight 指定的段（正在查的那个 id）琥珀加粗 -->
	{#if rowLabelParts}
		{#each rowLabelParts as parts, i (i)}
			{#each parts as seg, j (j)}
				{@const hl = !!rowLabelPartHighlight && rowLabelPartHighlight[0] === i && rowLabelPartHighlight[1] === j}
				<text
					x={-8 - parts.slice(j + 1).reduce((a, s) => a + segW(s), 0)}
					y={i * cellSize + cellSize / 2}
					text-anchor="end"
					dominant-baseline="central"
					font-size="10"
					fill={hl ? '#b45309' : '#64748b'}
					font-weight={hl ? 700 : undefined}
					font-family="ui-monospace, SFMono-Regular, Menlo, monospace"
					data-row-label="1"
					data-row-label-part={j}
					data-row-label-hl={hl ? '1' : undefined}
				>{seg}</text
				>
			{/each}
		{/each}
	{:else if rowLabels}
		{#each rowLabels as lb, i (i)}
			{@const hl = highlightRow === i}
			<text
				x={-8}
				y={i * cellSize + cellSize / 2}
				text-anchor="end"
				dominant-baseline="central"
				font-size="10"
				fill={hl ? '#b45309' : '#64748b'}
				font-weight={hl ? 700 : undefined}
				font-family="ui-monospace, SFMono-Regular, Menlo, monospace"
				data-row-label="1"
				data-row-label-hl={hl ? '1' : undefined}
			>{lb}</text
			>
		{/each}
	{/if}
	{#each shown as row, i (i)}
		{#each row as v, j (j)}
			<rect
				class="cell"
				x={j * cellSize}
				y={i * cellSize}
				width={cellSize}
				height={cellSize}
				fill={fill(v)}
				stroke="#e2e8f0"
				stroke-width="0.6"
				onclick={() => onCellClick?.(i, j)}
				role={onCellClick ? 'button' : undefined}
			/>
			{#if showText && v !== null}
				<text
					x={j * cellSize + cellSize / 2}
					y={i * cellSize + cellSize / 2}
					text-anchor="middle"
					dominant-baseline="central"
					font-size={fontSize}
					fill={textColor(v)}>{fmt(v)}</text
				>
			{/if}
		{/each}
	{/each}

	<!-- 矩形块框：只框"矩阵里的一块"（分块调度页的当前块） -->
	{#if highlightBox}
		{@const [r0, c0, r1, c1] = highlightBox}
		<rect
			x={c0 * cellSize}
			y={r0 * cellSize}
			width={(c1 - c0 + 1) * cellSize}
			height={(r1 - r0 + 1) * cellSize}
			fill="#4f46e5"
			opacity="0.1"
			pointer-events="none"
			data-highlight-box="1"
		/>
		<rect
			x={c0 * cellSize}
			y={r0 * cellSize}
			width={(c1 - c0 + 1) * cellSize}
			height={(r1 - r0 + 1) * cellSize}
			fill="none"
			stroke="#4f46e5"
			stroke-width="2.5"
			pointer-events="none"
			data-highlight-box="1"
		/>
	{/if}

	<!-- 分组框：浅色虚线（在其它高亮**下面**，所以先画）——"这一段是滑窗、那一段是压缩" -->
	{#each bands ?? [] as b (b.axis + ':' + b.from + '-' + b.to + ':' + b.tone)}
		{@const bx = b.axis === 'col' ? b.from * cellSize : 0}
		{@const by = b.axis === 'row' ? b.from * cellSize : 0}
		{@const bw = b.axis === 'col' ? (b.to - b.from + 1) * cellSize : w}
		{@const bh = b.axis === 'row' ? (b.to - b.from + 1) * cellSize : h}
		<rect x={bx} y={by} width={bw} height={bh} fill={b.tone} opacity="0.12" pointer-events="none" />
		<rect
			x={bx}
			y={by}
			width={bw}
			height={bh}
			fill="none"
			stroke={b.tone}
			stroke-width="1.8"
			stroke-dasharray="4 3"
			pointer-events="none"
			data-band={b.axis}
		/>
	{/each}

	<!-- 列优先揭示：正在累加的那一列整列加淡底（"这一列还没加完"） -->
	{#if busyCol !== null && busyCol !== undefined}
		{@const by = busyRows ? busyRows[0] * cellSize : 0}
		{@const bhh = busyRows ? (busyRows[1] - busyRows[0] + 1) * cellSize : h}
		<rect
			x={busyCol * cellSize}
			y={by}
			width={cellSize}
			height={bhh}
			fill="#f59e0b"
			opacity="0.16"
			pointer-events="none"
		/>
	{/if}

	<!-- 高亮的行（来自 A 的当前行） -->
	{#if highlightRow !== undefined && highlightRow >= 0 && highlightRow < rows}
		<rect
			x="0"
			y={highlightRow * cellSize}
			width={w}
			height={cellSize}
			fill="#f59e0b"
			opacity="0.22"
			stroke="#f59e0b"
			stroke-width="2"
			pointer-events="none"
		/>
	{/if}

	<!-- 高亮的列（来自 B 的当前列） -->
	{#if highlightCol !== undefined && highlightCol >= 0 && highlightCol < cols}
		<rect
			x={highlightCol * cellSize}
			y="0"
			width={cellSize}
			height={h}
			fill="#0ea5e9"
			opacity="0.22"
			stroke="#0ea5e9"
			stroke-width="2"
			pointer-events="none"
		/>
	{/if}

	<!-- 扫描行块（浅蓝）：这一段行正在被拼进另一块矩阵（随动画移动） -->
	{#if scanRows && scanRows[0] >= 0 && scanRows[1] < rows}
		<rect
			x="0"
			y={scanRows[0] * cellSize}
			width={w}
			height={(scanRows[1] - scanRows[0] + 1) * cellSize}
			fill="#38bdf8"
			opacity="0.18"
			stroke="#38bdf8"
			stroke-width="2"
			pointer-events="none"
			data-scan-rows="1"
		/>
	{/if}

	<!-- 框出的列：整列一层淡底 + 一个外框（用来指认"就是这几维"） -->
	{#if highlightCols && highlightCols.length}
		{@const cs = [...highlightCols].sort((a, b) => a - b)}
		<rect
			x={cs[0] * cellSize}
			y="0"
			width={(cs[cs.length - 1] - cs[0] + 1) * cellSize}
			height={h}
			fill="#f59e0b"
			opacity="0.14"
			pointer-events="none"
		/>
		<!-- 外框带 `data-highlight-cols`：探针/校验就靠它数"框了几处" -->
		<rect
			x={cs[0] * cellSize}
			y="0"
			width={(cs[cs.length - 1] - cs[0] + 1) * cellSize}
			height={h}
			fill="none"
			stroke="#f59e0b"
			stroke-width="2.5"
			pointer-events="none"
			data-highlight-cols="1"
		/>
	{/if}

	<!-- 框出的行段：整段加一层淡底 + 一个外框（"只有这几行参与这一步"） -->
	{#if highlightRows}
		{@const rs = highlightRows}
		<rect
			x="0"
			y={rs[0] * cellSize}
			width={w}
			height={(rs[1] - rs[0] + 1) * cellSize}
			fill="#f59e0b"
			opacity="0.14"
			pointer-events="none"
		/>
		<rect
			x="0"
			y={rs[0] * cellSize}
			width={w}
			height={(rs[1] - rs[0] + 1) * cellSize}
			fill="none"
			stroke="#f59e0b"
			stroke-width="2.5"
			pointer-events="none"
			data-highlight-rows="1"
		/>
	{/if}

	<!-- 当前块里分数最高的那几格：各一个琥珀细框（"块级最大分取自这几格"） -->
	{#if blockTopCells}
		{@const b = blockTopCells.b}
		{@const bs = highlightBlockSize!}
		{@const c0 = b * bs}
		{@const c1 = Math.min(cols, c0 + bs)}
		{#if c1 > c0}
			<g data-highlight-block-cells="1">
				<!-- 当前块的整块范围：淡底做底 -->
				<rect
					x={c0 * cellSize}
					y="0"
					width={(c1 - c0) * cellSize}
					height={h}
					fill="#f59e0b"
					opacity="0.08"
					pointer-events="none"
				/>
				{#each blockTopCells.cells as c (c.i + ':' + c.j)}
					<rect
						x={c.j * cellSize}
						y={c.i * cellSize}
						width={cellSize}
						height={cellSize}
						fill="none"
						stroke="#f59e0b"
						stroke-width="2.5"
						pointer-events="none"
					/>
				{/each}
			</g>
		{/if}
	{/if}

	<!-- 行标记阶段（选块）：按 `rowOrder` 顺序逐行标记——前 `selected` 行琥珀"选中"、其余灰化"落选" -->
	{#if pickRows && pickCount > 0}
		<g data-pick-rows="1">
			{#each pickRows.rowOrder.slice(0, pickCount) as row, k (row)}
				{@const selected = k < pickRows.selected}
				<rect
					x="0"
					y={row * cellSize}
					width={w}
					height={cellSize}
					fill={selected ? '#f59e0b' : '#94a3b8'}
					opacity="0.14"
					pointer-events="none"
				/>
				<rect
					x="0"
					y={row * cellSize}
					width={w}
					height={cellSize}
					fill="none"
					stroke={selected ? '#f59e0b' : '#94a3b8'}
					stroke-width="2.5"
					pointer-events="none"
				/>
			{/each}
		</g>
	{/if}

	<!-- 高亮列逐组出现：每组（一个选中块的条目列）一个琥珀框，随动画一组一组框出；
	     solo 时只框**当前那一组**（"移动"而不是累积保留）；
	     `highlightColGroupRow` 给定时框只画在当前行（和右侧逐行揭示对齐） -->
	{#if highlightColGroups && colGroupCount > 0}
		<g data-highlight-col-groups="1">
			{#each (highlightColGroupsSolo
				? highlightColGroups.slice(colGroupCount - 1, colGroupCount)
				: highlightColGroups.slice(0, colGroupCount)) as group, gi (gi)}
				{@const cs = [...group].sort((a, b) => a - b)}
				{@const by = highlightColGroupRow !== undefined ? highlightColGroupRow * cellSize : 0}
				{@const bh = highlightColGroupRow !== undefined ? cellSize : h}
				{#if cs.length}
					<rect
						x={cs[0] * cellSize}
						y={by}
						width={(cs[cs.length - 1] - cs[0] + 1) * cellSize}
						height={bh}
						fill="#f59e0b"
						opacity="0.14"
						pointer-events="none"
					/>
					<rect
						x={cs[0] * cellSize}
						y={by}
						width={(cs[cs.length - 1] - cs[0] + 1) * cellSize}
						height={bh}
						fill="none"
						stroke="#f59e0b"
						stroke-width="2.5"
						pointer-events="none"
						data-highlight-cols="1"
					/>
				{/if}
			{/each}
		</g>
	{/if}

	<!-- 高亮行组：只框当前那一组、随动画逐组下移（如 GDN 快照栈的一组 2 行） -->
	{#if highlightRowGroups && rowGroupIdx >= 0}
		{@const cur = highlightRowGroups[rowGroupIdx]}
		{@const rs = [...cur].sort((a, b) => a - b)}
		{#if rs.length}
			<g data-highlight-row-groups="1">
				<rect
					x="0"
					y={rs[0] * cellSize}
					width={w}
					height={(rs[rs.length - 1] - rs[0] + 1) * cellSize}
					fill="#f59e0b"
					opacity="0.14"
					pointer-events="none"
				/>
				<rect
					x="0"
					y={rs[0] * cellSize}
					width={w}
					height={(rs[rs.length - 1] - rs[0] + 1) * cellSize}
					fill="none"
					stroke="#f59e0b"
					stroke-width="2.5"
					pointer-events="none"
					data-highlight-rows="1"
				/>
			</g>
		{/if}
	{/if}

	<!-- 当前正在算的那一格 -->
	{#if effectiveHighlight}
		<rect
			x={effectiveHighlight[1] * cellSize}
			y={effectiveHighlight[0] * cellSize}
			width={cellSize}
			height={cellSize}
			fill="none"
			stroke="#0f172a"
			stroke-width="2.5"
			pointer-events="none"
		/>
	{/if}
</svg>

<style>
	.clickable :global(rect) {
		cursor: pointer;
	}
</style>
