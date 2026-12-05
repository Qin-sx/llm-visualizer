<script lang="ts">
	/**
	 * 状态循环视图：把一个算子在 **8 个 token 上的整条循环** 演出来（GDN 的 delta rule）。
	 *
	 *   输入条（常显）   瞬态矩阵 ──▶ 结果行 / 常驻 S
	 *   （k_t / v_t−p_t）  （S̃ / Δ）    （p_t / e_t / S）
	 *
	 * 三种形态（`view.mode`）：
	 *   - `pred`   每轮：S_{t−1} →×α_t→ S̃（衰减链，4 个矩阵）→ k_t 左乘 S̃ 读出预测 p_t；
	 *   - `err`    每轮：v_t − p_t 逐元素相减得误差 e_t（没有瞬态，结果占整轮）；
	 *   - `update` 每轮：Δ = k⊗e 出现 → 常驻 S 就地更新（states[r] → states[r+1]）。
	 *
	 * 动画按**轮次**切段（`phaseCells` 返回 8 段、每段 ≥ MIN_PHASE_MS），轮内两段：
	 * 瞬态矩阵揭示（pred 的 S̃ 由 S_{t−1}×α 逐格衰减而来）→ 结果行 / 常驻 S 揭示。
	 * "每个 token 都走同一套运算"就是这一页。
	 */
	import type { LoopView } from '$lib/core/types';
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';
	import Formula from '$lib/components/common/Formula.svelte';
	import { realLabel } from '$lib/components/common/realShape';
	import { MIN_PHASE_MS, MS_PER_CELL, phaseCells } from '$lib/core/steps';

	let {
		view,
		progress = 0,
		compact = false
	}: {
		view: LoopView;
		progress?: number;
		compact?: boolean;
	} = $props();

	/** 并排（`compact`）时缩小格子，和同行的矩阵乘一致（MatmulView 的 compact 上限 22） */
	const CS = $derived(compact ? 22 : 34);
	const CS_STRIP = $derived(compact ? 20 : 30);
	const CS_S = $derived(compact ? 26 : 40);

	const first = $derived(view.rounds[0]);
	const qk = $derived(
		view.state?.shape[0] ?? first?.transient?.data.length ?? first?.inputs[0]?.data.length ?? 1
	);
	const vd = $derived(
		view.state?.shape[1] ??
			first?.transient?.data[0]?.length ??
			first?.result?.data.length ??
			first?.inputs[0]?.data.length ??
			1
	);
	const n = $derived(view.rounds.length);
	/** 每段的格数（与 `steps.ts` 同一份算法） */
	const phases = $derived(phaseCells(view));
	/** 每段时长（毫秒，含每段下限）——和 `viewDurationMs` 完全一致，两边不漂移 */
	const phaseMs = $derived(phases.map((c) => Math.max(MIN_PHASE_MS, c * MS_PER_CELL)));
	const totalMs = $derived(phaseMs.reduce((a, b) => a + b, 0));

	// ── 进度 → （当前轮, 轮内进度） ──────────────
	let cur = $state(0);
	let rp = $state(0);
	$effect(() => {
		const t = progress * totalMs;
		let acc = 0;
		for (let r = 0; r < n; r++) {
			if (t < acc + phaseMs[r]) {
				cur = r;
				rp = Math.min(1, (t - acc) / phaseMs[r]);
				return;
			}
			acc += phaseMs[r];
		}
		cur = n - 1;
		rp = 1;
	});

	const round = $derived(view.rounds[cur]);
	/**
	 * 轮内子段揭示：
	 *   - `update`：四段——衰减 S̃（S_{t−1}→×α）→ Δ 外积（kᵀ⊗e）→ β·Δ 缩放 → 常驻 S 更新；
	 *   - `pred`：两段——衰减 S̃ → p_t 结果；
	 *   - `read` / `err`：一段——y_t / e_t 结果（S_t 与 q_t 是输入，常显）。
	 */
	const tP = $derived(
		view.mode === 'update'
			? Math.min(1, rp / 0.25)
			: view.mode === 'read'
				? 0
				: round?.source
					? Math.min(1, rp / 0.5)
					: 0
	);
	const dP = $derived(
		view.mode === 'update' && round?.delta ? Math.min(1, Math.max(0, (rp - 0.25) / 0.2)) : 0
	);
	const sP = $derived(
		view.mode === 'update' && round?.scaled ? Math.min(1, Math.max(0, (rp - 0.45) / 0.15)) : 0
	);
	const rP = $derived(
		view.mode === 'update'
			? Math.min(1, Math.max(0, (rp - 0.6) / 0.4))
			: view.mode === 'read'
				? Math.min(1, rp)
				: round?.source
					? Math.min(1, Math.max(0, (rp - 0.5) / 0.5))
					: Math.min(1, rp)
	);

	/** 衰减输出（S̃）逐格揭示 */
	const transData = $derived.by(() => {
		const tr = round?.transient;
		if (!tr) return [];
		const cols = tr.data[0]?.length ?? 1;
		const done = Math.round(tP * tr.data.length * cols);
		return tr.data.map((row, i) => row.map((v, j) => (i * cols + j < done ? v : null)));
	});
	/** update：Δ = k⊗e 逐格揭示 */
	const deltaData = $derived.by(() => {
		const d = round?.delta;
		if (!d) return [];
		const cols = d.data[0]?.length ?? 1;
		const done = Math.round(dP * d.data.length * cols);
		return d.data.map((row, i) => row.map((v, j) => (i * cols + j < done ? v : null)));
	});
	/** update：β·Δ 缩放逐格揭示（Δ 逐格 × β） */
	const scaledData = $derived.by(() => {
		const s = round?.scaled;
		if (!s) return [];
		const cols = s.data[0]?.length ?? 1;
		const done = Math.round(sP * s.data.length * cols);
		return s.data.map((row, i) => row.map((v, j) => (i * cols + j < done ? v : null)));
	});
	/** update：k_t 竖起来当列向量（外积的"列 × 行"里 k 是列） */
	const kColData = $derived.by(() => {
		const k = round?.inputs[1]?.data;
		return k ? k.map((v) => [v]) : [];
	});
	/** 结果行逐格揭示（p_t / e_t） */
	const resData = $derived.by(() => {
		const r = round?.result;
		if (!r) return [];
		const done = Math.round(rP * r.data.length);
		return [r.data.map((v, j) => (j < done ? v : null))];
	});
	/** update：常驻 S 就地更新（states[r] → states[r+1]，逐格换帧） */
	const sData = $derived.by(() => {
		const states = view.states;
		if (view.mode !== 'update' || !states?.length) return view.state?.data ?? [];
		const before = states[cur];
		const after = states[cur + 1];
		const done = Math.round(rP * qk * vd);
		return before.map((row, i) => row.map((v, j) => (i * vd + j < done ? after[i][j] : v)));
	});
	/** S 正在更新的那一格（update 子段里高亮） */
	const hlCell = $derived(
		(view.mode === 'update' && rP > 0 && rP < 1
			? [Math.min(qk - 1, Math.floor(rP * qk)), Math.min(vd - 1, Math.floor(rP * vd))]
			: null) as [number, number] | null
	);

	const fmt = (x: number) => (Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(2));
	const fmtV = (row: number[]) => row.map((x) => fmt(x)).join(', ');
</script>

<div class="lp">
	<div class="round">
		正在写 token <b>{cur}</b> / {n}
		{#if round?.gate}
			<span class="gate">{round.gate.name}<sub>{cur}</sub> = {fmt(round.gate.value)}</span>
		{/if}
	</div>

	{#if view.mode === 'pred'}
		<!--
			pred 的 2×2 布局（§10.8 定稿）：
			  ┌─ S_{t−1} ──×α_t▶ S̃ ─┐   ← 上行：衰减链
			  └─ k_tᵀ            p_t ┘   ← 下行：k_tᵀ·S̃ → p_t（k_tᵀ 对齐 S_{t−1}、p_t 对齐 S̃）
			读法：k_tᵀ（左下）× S̃（右上）= p_t（右下），标准矩阵乘 2×2。
		-->
		<div class="pred-grid">
			<div class="mat">
				<span class="nm src-nm">{round?.source?.name}</span>
				<MatrixGrid data={round?.source?.data ?? []} cellSize={CS} />
			</div>
			<div class="chainop"><Formula tex={round?.sourceOp ?? ''} /></div>
			<div class="mat">
				<span class="nm trans-nm">{round?.transient?.name}</span>
				<MatrixGrid data={transData} cellSize={CS} />
			</div>

			<div class="mat">
				<span class="nm in-nm">{round?.inputs[0]?.name}ᵀ</span>
				<MatrixGrid data={[round?.inputs[0]?.data ?? []]} cellSize={CS} />
			</div>
			<div class="caption">· k ▶</div>
			<div class="mat">
				<span class="nm res-nm">{round?.result?.name}</span>
				<MatrixGrid data={resData} cellSize={CS} />
			</div>
		</div>
	{:else if view.mode === 'update'}
		<!--
			update 的详细布局（§4.1 完整链）：
			  ┌ S_{t−1} ──×α▶ S̃ ┐                ┌ S_t ┐
			  └ k_tᵀ ⊗ e_t ──▶ Δ ──×β▶ β·Δ ┘    │ 常驻 │
			                                    └─────┘
			行1 = 衰减链（S̃ = α·S_{t−1}）；行2 = 外积链（k_tᵀ 列 ⊗ e_t 行 = Δ，再 ×β 得 β·Δ）；
			S_t = S̃ + β·Δ 常驻就地更新（右端）。
		-->
		<div class="upd-wrap">
			<div class="upd-grid">
				<div class="mat">
					<span class="nm src-nm">{round?.source?.name}</span>
					<MatrixGrid data={round?.source?.data ?? []} cellSize={compact ? 22 : 30} />
				</div>
				<div class="chainop"><Formula tex={round?.sourceOp ?? ''} /></div>
				<div class="mat">
					<span class="nm trans-nm">{round?.transient?.name}</span>
					<MatrixGrid data={transData} cellSize={compact ? 22 : 30} />
				</div>

				<!-- 行2：k_tᵀ（列）⊗ e_t（行）→ Δ → ×β → β·Δ -->
				<div class="prod-chain">
					<div class="strip">
						<span class="nm">k_{cur}ᵀ</span>
						<MatrixGrid data={kColData} cellSize={compact ? 20 : 26} />
					</div>
					<span class="op">⊗</span>
					<div class="strip">
						<span class="nm">{round?.inputs[0]?.name}</span>
						<MatrixGrid data={[round?.inputs[0]?.data ?? []]} cellSize={compact ? 20 : 26} />
					</div>
					<span class="ar">──▶</span>
					<div class="strip">
						<span class="nm delta-nm">{round?.delta?.name}</span>
						<MatrixGrid data={deltaData} cellSize={compact ? 20 : 26} />
					</div>
					<span class="op">×{fmt(round?.gate?.value ?? 0)}▶</span>
					<div class="strip">
						<span class="nm scaled-nm">{round?.scaled?.name}</span>
						<MatrixGrid data={scaledData} cellSize={compact ? 20 : 26} />
					</div>
				</div>
			</div>

			<!-- 常驻 S：S̃ + β·Δ → S_t（就地更新） -->
			<div class="res">
				<div class="head">
					<span class="nm">S_t</span>
					<span class="sz">[{qk} × {vd}]</span>
					<span class="real">{view.state ? realLabel(view.state) : '\u00a0'}</span>
				</div>
				<MatrixGrid data={sData} cellSize={compact ? 26 : 40} highlightCell={hlCell} />
				<div class="src">S_t = S̃ + β_t·Δ_t（常驻，就地更新）</div>
			</div>
		</div>
	{:else if view.mode === 'read'}
		<!--
			read 的 2×2 布局：S_t 右上（状态，输入常显）、q_tᵀ 左下、y_t 右下（q·S → y）。
			读法：q_tᵀ（左下）× S_t（右上）= y_t（右下），标准矩阵乘 2×2。
		-->
		<div class="read-grid">
			<div class="mat rb">
				<span class="nm src-nm">{round?.source?.name}</span>
				<MatrixGrid data={round?.source?.data ?? []} cellSize={CS} />
			</div>
			<div class="mat ra">
				<span class="nm in-nm">{round?.inputs[0]?.name}ᵀ</span>
				<MatrixGrid data={[round?.inputs[0]?.data ?? []]} cellSize={CS} />
			</div>
			<div class="caption rop">· S_t ▶</div>
			<div class="mat rc">
				<span class="nm res-nm">{round?.result?.name}</span>
				<MatrixGrid data={resData} cellSize={CS} />
			</div>
		</div>
	{:else}
		<!-- err：v_t − p_t → e_t 同一行（loop 已 wide 跨整行，不需要 wrap） -->
		<div class="row">
			<!-- 本轮输入条（常显，随轮切换） -->
			<div class="strips">
				{#each round?.inputs ?? [] as inp, j (inp.name + j)}
					{#if j > 0 && round?.op}<span class="op">{round.op}</span>{/if}
					<div class="strip">
						<span class="nm">{inp.name}</span>
						<MatrixGrid data={[inp.data]} cellSize={CS_STRIP} />
					</div>
				{/each}
			</div>

			{#if round?.transient}
				<div class="trans">
					<span class="nm">{round.transient.name}</span>
					<MatrixGrid data={transData} cellSize={CS} />
				</div>
			{/if}

			<div class="ar">──▶</div>

			<!-- 结果行（e_t）：和输入条同一行（标签与矩阵横排，复用 strip 的结构） -->
			<div class="strip">
				<span class="nm">{round?.result?.name}</span>
				<MatrixGrid data={resData} cellSize={CS} />
			</div>
		</div>
	{/if}

	<div class="hint">8 个 token 依次走完同一套运算——具体数值见下方计算明细。</div>

	<!-- 数值计算明细：放矩阵**下面**，不参与矩阵排布（跟着当前轮走） -->
	<div class="detail">
		{#if view.mode === 'pred'}
			<div class="detail-title">token {cur} · 衰减 + 预测（S̃ = α·S_{'{t−1}'}，p = kᵀ·S̃）</div>
			{#each Array.from({ length: qk }) as _, r}
				{#if round?.source?.data?.[r] && round?.transient?.data?.[r]}
					<div class="drow">
						<span class="dlbl">S_{'{t−1}'}[{r}] × α_{cur}</span>
						<span class="dvals"
							>[{fmtV(round.source.data[r])}] × {fmt(round?.gate?.value ?? 0)} = <b
								>[{fmtV(round.transient.data[r])}]</b
							></span>
					</div>
				{/if}
			{/each}
			<div class="drow">
				<span class="dlbl">p_{cur} = Σ<sub>p</sub> k_{cur}[p]·S̃[p][j]</span>
				<span class="dvals"
					>k_{cur} = [{fmtV(round?.inputs[0]?.data ?? [])}] → <b
						>p_{cur} = [{fmtV(round?.result?.data ?? [])}]</b
					></span>
			</div>
		{:else if view.mode === 'err'}
			<div class="detail-title">token {cur} · 误差（e = v − p 逐元素相减）</div>
			<div class="drow">
				<span class="dlbl">v_{cur} − p_{cur}</span>
				<span class="dvals"
					>[{fmtV(round?.inputs[0]?.data ?? [])}] − [{fmtV(round?.inputs[1]?.data ?? [])}] = <b
						>e_{cur} = [{fmtV(round?.result?.data ?? [])}]</b
					></span>
			</div>
		{:else if view.mode === 'read'}
			<div class="detail-title">token {cur} · 读出（y_t = q_tᵀ·S_t，每列 Σ q[p]·S_t[p][j]）</div>
			<div class="drow">
				<span class="dlbl">q_{cur}ᵀ · S_t</span>
				<span class="dvals"
					>q_{cur} = [{fmtV(round?.inputs[0]?.data ?? [])}] → <b
						>y_{cur} = [{fmtV(round?.result?.data ?? [])}]</b
					></span>
			</div>
		{:else}
			<div class="detail-title">token {cur} · 写回（k_tᵀ 竖为列 ⊗ e_t 行 = Δ，再 ×β，S_t = S̃ + β·Δ）</div>
			{#each Array.from({ length: qk }) as _, r}
				{#if round?.delta?.data?.[r] && round?.scaled?.data?.[r] && view.states?.[cur + 1]?.[r]}
					<div class="drow">
						<span class="dlbl">β_{cur}·Δ_{cur}[{r}]</span>
						<span class="dvals"
							>{fmt(round?.gate?.value ?? 0)} × [{fmtV(round.delta.data[r])}] = <b
								>[{fmtV(round.scaled.data[r])}]</b
							></span>
					</div>
					<div class="drow">
						<span class="dlbl">S̃[{r}] + β_{cur}·Δ_{cur}[{r}]</span>
						<span class="dvals"
							>[{fmtV(round?.transient?.data?.[r] ?? [])}] + [{fmtV(round.scaled.data[r])}] = <b
								>S_t[{r}] = [{fmtV(view.states[cur + 1][r])}]</b
							></span>
					</div>
				{/if}
			{/each}
		{/if}
	</div>
</div>

<style>
	.lp {
		display: flex;
		flex-direction: column;
		gap: 0.7rem;
	}
	.row {
		display: flex;
		align-items: center;
		gap: 1rem;
		flex-wrap: wrap;
	}
	.round {
		font-size: 0.78rem;
		font-weight: 700;
		color: #334155;
		white-space: nowrap;
	}
	.round b {
		color: #3730a3;
	}
	/*
		pred 的 2×2 布局（§10.8 定稿）：k_tᵀ 对齐 S_{t−1}（col 1）、p_t 对齐 S̃（col 3）。
		  col1=source/k_tᵀ   col2=运算/·k   col3=S̃/p_t
		列用 `max-content` 各按内容定宽，同列上下两块天然左对齐——k_4 和 p_4 在同一行。
	*/
	.pred-grid {
		display: grid;
		grid-template-columns: max-content max-content max-content;
		align-items: start;
		gap: 0.5rem 0.6rem;
		width: max-content;
	}
	.caption {
		align-self: center;
		font-size: 0.72rem;
		color: #4338ca;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: nowrap;
	}
	.in-nm {
		color: #334155;
	}
	.res-nm {
		color: #3730a3;
	}
	/* read 的 2×2 布局：S_t 右上、q_tᵀ 左下、y_t 右下（q·S → y） */
	.read-grid {
		display: grid;
		grid-template-columns: max-content max-content max-content;
		align-items: start;
		gap: 0.5rem 0.6rem;
		width: max-content;
	}
	.read-grid .rb {
		grid-column: 3;
		grid-row: 1;
	}
	.read-grid .ra {
		grid-column: 1;
		grid-row: 2;
	}
	.read-grid .rop {
		grid-column: 2;
		grid-row: 2;
		align-self: center;
	}
	.read-grid .rc {
		grid-column: 3;
		grid-row: 2;
	}
	/*
		update 的布局：左 = upd-grid（行1 衰减链、行2 外积链），右 = 常驻 S_t。
		列用 max-content 各按内容定宽。
	*/
	.upd-wrap {
		display: flex;
		align-items: center;
		gap: 1rem;
		flex-wrap: wrap;
	}
	.upd-grid {
		display: grid;
		grid-template-columns: max-content max-content max-content;
		grid-template-rows: auto auto;
		align-items: start;
		gap: 0.6rem;
		width: max-content;
	}
	/* 行2 外积链：k_tᵀ(列) ⊗ e_t(行) → Δ → ×β → β·Δ，跨满 upd-grid 的三列 */
	.prod-chain {
		grid-column: 1 / 4;
		display: flex;
		align-items: center;
		gap: 0.5rem;
		flex-wrap: wrap;
	}
	.prod-chain .op {
		font-size: 0.85rem;
		color: #94a3b8;
		font-weight: 700;
	}
	.delta-nm {
		color: #a21caf;
	}
	.scaled-nm {
		color: #b45309;
	}
	.gate {
		margin-left: 0.5rem;
		font-size: 0.66rem;
		font-weight: 400;
		color: #b45309;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.strips {
		display: flex;
		/* 输入条**横排**（v_t、p_t、e_t 在同一行）；之前是竖排，把行撑到 93px、e_t 被挤下去 */
		flex-direction: row;
		align-items: center;
		gap: 0.4rem;
		flex-wrap: wrap;
	}
	.strip {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	.nm {
		font-size: 0.72rem;
		font-weight: 700;
		color: #3730a3;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: nowrap;
	}
	.op {
		font-size: 0.85rem;
		color: #94a3b8;
		font-weight: 700;
	}
	.trans {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: 0.2rem;
	}
	.trans .nm {
		color: #a21caf;
	}
	.mat {
		display: flex;
		flex-direction: column;
		align-items: flex-start;
		gap: 0.2rem;
	}
	.src-nm {
		color: #334155;
	}
	.trans-nm {
		color: #a21caf;
	}
	.chainop {
		font-size: 0.66rem;
		color: #4338ca;
		white-space: nowrap;
		display: flex;
		align-items: center;
		gap: 0.1rem;
		align-self: center;
	}
	.chainop::after {
		content: '──▶';
		color: #94a3b8;
	}
	.ar {
		color: #cbd5e1;
		font-size: 0.9rem;
		letter-spacing: -0.15em;
	}
	.res {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
		/* head 标签行会撑高本列，居中对齐会把矩阵压到输入条下方——顶对齐保持同行 */
		align-self: flex-start;
	}
	.head {
		display: flex;
		align-items: baseline;
		gap: 0.35rem;
		/* 真实尺寸那串比格子宽得多（如 [2048 × 6144] · 行缩小 1024× · 列缩小 1536×）：
		   允许整体换到下一行 */
		flex-wrap: wrap;
		row-gap: 0.1rem;
	}
	.sz {
		font-size: 0.66rem;
		color: #4f46e5;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.real {
		font-size: 0.58rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: nowrap;
	}
	.src {
		font-size: 0.6rem;
		color: #059669;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.hint {
		font-size: 0.7rem;
		color: #64748b;
		line-height: 1.5;
	}
	/* 数值计算明细：放在矩阵下面，等宽字体逐行列出当前轮的实数计算 */
	.detail {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		padding: 0.55rem 0.7rem;
		border-radius: 0.4rem;
		background: #fbfdff;
		border: 1px dashed #cbd5e1;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.detail-title {
		font-size: 0.72rem;
		font-weight: 700;
		color: #334155;
	}
	.drow {
		display: flex;
		align-items: baseline;
		gap: 0.6rem;
		flex-wrap: wrap;
		font-size: 0.7rem;
		color: #475569;
	}
	.dlbl {
		color: #4338ca;
		white-space: nowrap;
	}
	.dvals {
		color: #64748b;
	}
	.dvals b {
		color: #3730a3;
	}
</style>
