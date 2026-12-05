<script lang="ts">
	/**
	 * 预填充 CP（PCP）：矩阵动画版，版式对齐 Attention TP 那一页。
	 *
	 * 一整块浅底框里走完两步：
	 *   ① 计算——切 token、all-gather K/V、每卡只算自己那几行；
	 *   ② 拼回——把各卡算出的行放回原位。**没有 all-reduce**：
	 *      TP 是四份同形的部分和相加，CP 是四份不同的行取并集。
	 *
	 * all-gather 画成真的矩阵过程：[2×2] 的小 K_r 排成一排 → all gather → [8×2] 全量，
	 * 全量矩阵左边一列色条标出每一行是谁算的。
	 */
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';
	import { rankColor } from '$lib/parallel/config';
	import type { CpPhaseId } from '$lib/parallel/program';
	import {
		layoutBlocks,
		type CpSize,
		type PcpStrategy,
		type PrefillCpTrace
	} from '$lib/parallel/cp';
	import type { Mat } from '$lib/core/types';

	let {
		trace,
		cp,
		stage,
		progress
	}: {
		trace: PrefillCpTrace;
		cp: CpSize;
		stage: CpPhaseId;
		progress: number;
	} = $props();

	const STAGES: CpPhaseId[] = [
		'pcp-split',
		'pcp-qkv',
		'pcp-gather',
		'pcp-attn',
		'pcp-out',
		'pcp-handoff'
	];
	const idx = $derived(Math.max(0, STAGES.indexOf(stage)));
	const seg = (i: number) => (idx > i ? 1 : idx < i ? 0 : progress);
	const splitP = $derived(seg(0));
	const qkvP = $derived(seg(1));
	const gatherP = $derived(seg(2));
	const attnP = $derived(seg(3));
	const outP = $derived(seg(4));
	const handoffP = $derived(seg(5));

	const S = $derived(trace.cfg.seq_len);
	const D = $derived(trace.cfg.d_model);
	const dh = $derived(trace.cfg.head_dim);

	const transpose = (m: Mat) => m[0].map((_, j) => m.map((row) => row[j]));
	const kT = $derived(transpose(trace.kAll));
	const asNull = (m: Mat) => m.map((row) => row.map((v) => (Number.isFinite(v) ? v : null)));
	const fmt = (v: number) => (Math.abs(v) < 0.005 ? '0' : v.toFixed(2));
	const rowLabels = $derived(Array.from({ length: S }, (_, i) => `t${i}`));
	/** 下标 → Unicode 下标数字，画在矩阵名上 */
	const sub = (n: number) => String.fromCharCode(0x2080 + n);
	/**
	 * 一整段 gather 里再分四小段，且"算"和"搬"不许重叠：
	 *   K 在 qkv 阶段就算好了 → 前半段只搬 K；后半段先算 V（35%），再搬 V（65%）
	 */
	/** pcp-qkv 拆成两半：先让 Q 落下来，再让 K 落下来（真实实现里是同一次投影） */
	const qP = $derived(Math.max(0, Math.min(1, qkvP / 0.5)));
	const kP = $derived(Math.max(0, Math.min(1, (qkvP - 0.5) / 0.5)));
	const kGatherP = $derived(Math.max(0, Math.min(1, gatherP * 2)));
	const vGatherP = $derived(Math.max(0, Math.min(1, gatherP * 2 - 1)));
	/** V 的"算"和"搬"分开：先出现矩阵，再开始 fill */
	const vComputeP = $derived(Math.max(0, Math.min(1, vGatherP / 0.35)));
	const vMoveP = $derived(Math.max(0, Math.min(1, (vGatherP - 0.35) / 0.65)));
	const clusters = $derived([
		// K：qkv 阶段就算好（show），gather 阶段只负责搬（p）
		{ nm: 'K', full: trace.kAll, terms: trace.ranks.map((r) => r.k), show: kP, p: kGatherP },
		// V：严格等 K 搬完才开始算，算完才开始搬
		{ nm: 'V', full: trace.vAll, terms: trace.ranks.map((r) => r.v), show: vComputeP, p: vMoveP }
	]);

	/** 正在被收走的是哪张卡：p ∈ [0,1] 按 rank 顺序推进，-1 = 没有 */
	const activeRank = (p: number) => (p <= 0 || p >= 1 ? -1 : Math.min(cp - 1, Math.floor(p * cp)));
	/** 框在这张卡的矩阵上逐行扫过去（= 这一行正在被搬走） */
	const boxOf = (p: number, rank: number, nTok: number) => {
		if (activeRank(p) !== rank) return undefined;
		const frac = p * cp - rank;
		const row = Math.min(nTok - 1, Math.max(0, Math.floor(frac * nTok)));
		return [row, 0, row, 1] as [number, number, number, number];
	};
	/** 已经落到全量矩阵里的行：rank 依次到齐，正在搬的那张卡逐行到 */
	const receivedRows = (p: number) => {
		const units = Math.max(0, Math.min(cp, p * cp));
		const got = new Set<number>();
		trace.ranks.forEach((r, i) => {
			if (units >= i + 1) r.pos.forEach((x) => got.add(x));
			else if (units > i) {
				// 框正压在第 floor(f*n) 行上：那一行同时落进全量，动画和填充才不差一拍
				const n = Math.min(r.pos.length, Math.floor((units - i) * r.pos.length + 1e-9) + 1);
				r.pos.slice(0, n).forEach((x) => got.add(x));
			}
		});
		return got;
	};
	const fullMasked = (full: Mat, p: number) => {
		const got = receivedRows(p);
		return full.map((row, i) => (got.has(i) ? row : row.map(() => null)));
	};

	const ownerOf = (pos: number) => trace.blocks.find((b) => b.pos.includes(pos))?.rank ?? 0;
	const owners = $derived(Array.from({ length: S }, (_, i) => ownerOf(i)));

	/** all-gather 的错峰揭示：第 i 张小矩阵先出现 */

	// 写回顺序：按 rank 依次把自己那几行放回去 → 能看出"每行只来自一张卡"
	const placeOrder = $derived(trace.ranks.flatMap((r) => r.pos));
	const placed = $derived(Math.round(outP * S));
	const yShown = $derived.by(() => {
		const shown = new Set(placeOrder.slice(0, placed));
		return trace.oFull.map((row, i) => (shown.has(i) ? row : row.map(() => null)));
	});
	const writingRank = $derived(placed > 0 ? ownerOf(placeOrder[Math.min(placed, S) - 1]) : -1);

	const interleave = $derived(trace.strategy === 'interleave');
	const maxWork = $derived(Math.max(...trace.work));
	const minWork = $derived(Math.min(...trace.work));
	const balanced = $derived(maxWork === minWork);

	// 两种切法的工作量都算出来：切换时能直接对照，而不是只看到自己这一种
	const workOf = (st: PcpStrategy) =>
		Array.from({ length: cp }, (_, r) =>
			layoutBlocks(S, cp, st)
				.filter((b) => b.rank === r)
				.flatMap((b) => b.pos)
				.reduce((sum, i) => sum + i + 1, 0)
		).join(' / ');
	const zzWork = $derived(workOf('zigzag'));
	const ilWork = $derived(workOf('interleave'));
</script>

<div class="pcp">
	<div class="hdr">
		<span>CP = {cp} · 切的是 <b>token</b>：权重每卡一份完整的，只有"看哪些 token"不一样</span>
		<span class="dim">
			{interleave
				? `interleave：rank r 拿第 r, ${cp}+r, ${2 * cp}+r… 个 token，均匀散布`
				: `zigzag：rank r 拿第 r 块与第 2C−1−r 块，长短块配对`}
		</span>
	</div>

	<!-- ① 计算 + ② 拼回 -->
	<div class="box b1">

		<!-- 切块 -->
		<div class="stripwrap">
			<div class="strip-head">
				{interleave
					? `prompt 的 ${S} 个 token 按 i mod ${cp} 交错分配：每卡 ${S / cp} 个，颜色 = 归哪张卡`
					: `prompt 的 ${S} 个 token → ${trace.blocks.length} 块（每块 ${trace.blocks[0].pos.length} 个）`}
			</div>
			<div class="strip">
				{#each trace.blocks as b, i (b.i)}
					<div
						class="blk"
						style={`--c:${rankColor(b.rank)}`}
						class:on={splitP >= (i + 1) / trace.blocks.length}
					>
						<div class="blk-top">
							<span class="bid">B{b.i}</span><span class="bown">r{b.rank}</span>
						</div>
						<div class="cells">
							{#each b.pos as p (p)}
								<span class="cell">{p}</span>
							{/each}
						</div>
					</div>
				{/each}
			</div>
		</div>

		<!-- all-gather：小矩阵拼成大矩阵 -->
		<div class="gather" class:pending={qkvP <= 0}>
			<div class="g-head">
				<b>all-gather K/V · 先 K 后 V</b>
				<span
					>Q、K、V 本是同一次投影算出来的（动画里先落 Q、再落 K，只为看得清谁是谁）→ 通信则严格按顺序走：先把 K gather 成 K 全量，再 gather V。每张卡交出的都是自己那几行</span
				>
			</div>
			<div class="g-rows">
				{#each clusters as { nm, full, terms, p, show } (nm)}
					<div class="g-cluster" class:waiting={show <= 0} class:done={p >= 1}>
						<div class="g-terms">
							{#each trace.ranks as r (r.rank)}
								<div
									class="g-term"
									style={`--c:${rankColor(r.rank)}`}
									class:on={show > 0}
									class:sending={activeRank(p) === r.rank}
								>
									<span class="tl">{nm}{sub(r.rank)} · {r.pos.map((x) => `t${x}`).join(' ')}</span>
									<MatrixGrid
										data={terms[r.rank]}
										cellSize={22}
										showValues
										reveal={show}
										highlightBox={boxOf(p, r.rank, r.pos.length)}
									/>
								</div>
							{/each}
						</div>
						<div class="g-op">
							<span class="bar gather" class:live={activeRank(p) >= 0}>all gather</span>
							<span class="arrow">→</span>
							{#if p <= 0}
								<span class="queue"
									>{show <= 0 ? (nm === 'K' ? '等 Q 算完' : '等 K 传完') : `算 ${nm} 中…`}</span
								>
							{/if}
						</div>
						<div class="g-out">
							<span class="tl">{nm} 全量</span>
							<div class="g-full">
								<div class="rowtags">
									{#each owners as o, i (i)}
										<i style={`--c:${rankColor(o)}`}></i>
									{/each}
								</div>
								<MatrixGrid data={fullMasked(full, p)} cellSize={22} showValues rowLabels={rowLabels} />
							</div>
						</div>
					</div>
				{/each}
			</div>
			<span class="g-note">
				左边的色条 = 这一行是谁算的 · 只有这一份通信：<b>Q 不参与</b>，权重也不动——切的是 token，不是参数
			</span>
		</div>

		<!-- 每卡一行：Q → S → P → O；算完直接拼回 -->
		<div class="lanes-wrap">
			<div class="lanes">
			{#each trace.ranks as r (r.rank)}
				<div class="lane" style={`--c:${rankColor(r.rank)}`}>
					<div class="who">
						<span class="rk">rank {r.rank}</span>
						<span class="tok">{r.pos.map((p) => `t${p}`).join(' ')}</span>
						<span class="cnt">{r.pos.length} 行</span>
					</div>

					<div class="grp" class:pending={qP <= 0}>
						<span class="lab">Q{sub(r.rank)} [{r.q.length}×{dh}] 本地</span>
						<MatrixGrid data={r.q} cellSize={22} showValues reveal={qP} />
					</div>

					<span class="op" class:pending={gatherP <= 0}>×Kᵀ 全量</span>

					<div class="grp" class:pending={attnP <= 0}>
						<span class="lab">S{sub(r.rank)} [{r.scores.length}×{S}] · 空白 = 因果掩码</span>
						<MatrixGrid
							data={asNull(r.scores)}
							cellSize={20}
							showValues
							rowLabels={r.pos.map((p) => `t${p}`)}
							reveal={attnP}
						/>
					</div>

					<span class="op" class:pending={attnP <= 0.4}>softmax</span>

					<div class="grp" class:pending={attnP <= 0.4}>
						<span class="lab">P{sub(r.rank)} [{r.p.length}×{S}]</span>
						<MatrixGrid data={r.p} cellSize={20} showValues reveal={attnP} />
					</div>

					<span class="op" class:pending={attnP <= 0.6}>×V 全量</span>

					<div class="grp" class:pending={attnP <= 0.6} class:writing={writingRank === r.rank}>
						<span class="lab">O{sub(r.rank)} [{r.o.length}×{dh}]</span>
						<MatrixGrid data={r.o} cellSize={22} showValues reveal={attnP} />
					</div>
				</div>
				{/each}
			</div>

			<div class="wb-op" class:pending={outP <= 0}>
				<span class="bar write">拼回 · 不求和</span>
				<span class="arrow">→</span>
			</div>

			<div class="wb-out" class:pending={outP <= 0}>
				<span class="tl">Y [{S}×{dh}] · 每行来自一张卡</span>
				<div class="g-full">
					<div class="rowtags">
						{#each owners as o, i (i)}
							<i style={`--c:${rankColor(o)}`}></i>
						{/each}
					</div>
					<MatrixGrid data={yShown} cellSize={22} showValues rowLabels={rowLabels} />
				</div>
			</div>
		</div>

		<span class="b-note">
			S 里的空白格 = 因果掩码看不到的 key；每卡只算出<b>自己那几行</b>，算完直接按原位置拼成右边的 Y——行与行互不重叠，
			所以不需要相加——通信只有前面那两段 all-gather（分片拼回与全量的最大误差 {trace.err.toExponential(0)}）
		</span>

		<div class="cmp">
			<div class="cmp-row">
				<span class="cmp-t tp">TP</span>
				<span class="pill">切权重</span><span class="arw">→</span>
				<span class="pill">每卡一份<b>同形</b>部分和</span><span class="arw">→</span>
				<span class="pill no"><span class="sg">Σ</span> all-reduce 相加</span>
				<span class="cmp-hint">← CP 用 all-gather 代替</span>
			</div>
			<div class="cmp-row">
				<span class="cmp-t cp">CP</span>
				<span class="pill">切 token</span><span class="arw">→</span>
				<span class="pill">每卡算<b>不同的行</b></span><span class="arw">→</span>
				<span class="pill ok">只有 all-gather → 直接拼回，不求和</span>
			</div>
		</div>
	</div>

	<!-- 工作量 -->
	<div class="work" class:on={attnP > 0.3}>
		<span class="wk-title">因果掩码下的工作量：每卡要看的 key 总数</span>
		<div class="wk-row">
			{#each trace.ranks as r (r.rank)}
				<div class="wk" style={`--c:${rankColor(r.rank)}`}>
					<span class="wk-lab">rank {r.rank}</span>
					<div class="wk-bar">
						<div
							class="wk-fill"
							style={`width:${maxWork > 0 ? (trace.work[r.rank] / maxWork) * 100 : 0}%`}
						></div>
					</div>
					<span class="wk-num">{trace.work[r.rank]}</span>
				</div>
			{/each}
		</div>
		<span class="wk-note">
			{#if balanced}
				最便宜的块（只看 1 个 key）和最贵的块（看全部 {S} 个）配给同一张卡，所以是
				<b>{zzWork}</b>：完全相等——换成 interleave 就是 {ilWork}
			{:else}
				每卡的位置均匀散布，但因果掩码让靠后的 token 更贵：<b>{ilWork}</b>，
				最多差 {maxWork - minWork} 个 key——这是 interleave 的代价（DSA 模型只能选它）；
				zigzag 配对后是 {zzWork}
			{/if}
		</span>
	</div>

	<div class="annot">
		<span class="red">KV all-gather 是 CP 唯一的集合通信：每层一次，只同步 K/V，Q 不动</span>
		<span>
			{#if interleave}
				切法只影响<b>谁算哪几行</b>与负载是否均匀，通信量一点没变：还是每层一次 K/V all-gather。
				DSA（GLM-5.x / V3.2）按页对齐，只能用 interleave，于是接受这点偏斜
			{:else}
				zigzag 的意义在第 0 块和第 {trace.blocks.length - 1} 块：一个只看得到 {trace.blocks[0].pos
					.length} 个 key，一个要看 {S} 个，配在一起负载才平——换成 interleave 就没有这层配对了
			{/if}
		</span>
		{#if handoffP > 0}
			<span class="dim">→ 拼好的 Y 就是这段 prompt 的 KV，接着进 decode</span>
		{/if}
	</div>
</div>

<style>
	.pcp {
		display: flex;
		flex-direction: column;
		gap: 0.6rem;
	}
	.hdr {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1rem;
		font-size: 0.7rem;
		color: #475569;
	}
	.hdr .dim {
		color: #94a3b8;
	}

	/* ── 计算 + 拼回：一整块浅底框 ── */
	.box {
		position: relative;
		display: flex;
		flex-direction: column;
		gap: 0.55rem;
		padding: 0.7rem 0.75rem 0.65rem;
		border: 1px dashed #cbd5e1;
		border-radius: 0.55rem;
	}
	.box.b1 {
		background: #f8faff;
		border-color: #d8e0f5;
	}
	.b-note {
		font-size: 0.6rem;
		color: #64748b;
	}

	/* ── 切块条 ── */
	.stripwrap {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}
	.strip-head {
		font-size: 0.6rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.strip {
		display: flex;
		gap: 0.4rem;
		overflow-x: auto;
	}
	.blk {
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
		padding: 0.12rem 0.3rem 0.2rem;
		border: 1px solid color-mix(in srgb, var(--c) 45%, #fff);
		border-radius: 0.3rem;
		background: color-mix(in srgb, var(--c) 7%, #fff);
		opacity: 0.3;
		transition:
			opacity 0.3s,
			box-shadow 0.3s;
	}
	.blk.on {
		opacity: 1;
		box-shadow: 0 0 0 1px color-mix(in srgb, var(--c) 38%, #fff);
	}
	.blk-top {
		display: flex;
		justify-content: space-between;
		gap: 0.4rem;
		font-size: 0.54rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		color: #64748b;
	}
	.bown {
		color: var(--c);
		font-weight: 700;
	}
	.cells {
		display: flex;
		gap: 0.18rem;
	}
	.cell {
		font-size: 0.62rem;
		line-height: 1.15rem;
		min-width: 1.15rem;
		text-align: center;
		border-radius: 0.2rem;
		background: #fff;
		color: #334155;
		box-shadow: inset 0 0 0 1px #e2e8f0;
	}

	/* ── all-gather 集群 ── */
	.gather {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		transition: opacity 0.3s;
	}
	.gather.pending {
		opacity: 0.22;
	}
	.g-head {
		display: flex;
		flex-wrap: wrap;
		gap: 0.2rem 0.6rem;
		align-items: baseline;
		font-size: 0.62rem;
		color: #475569;
	}
	.g-head b {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.g-rows {
		display: flex;
		flex-wrap: wrap;
		gap: 1.1rem;
		align-items: flex-start;
	}
	.g-cluster {
		display: flex;
		gap: 0.5rem;
		align-items: center;
		transition: opacity 0.25s;
	}
	.g-terms {
		display: flex;
		gap: 0.45rem;
		align-items: flex-start;
	}
	.g-term,
	.g-out {
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
		align-items: flex-start;
		opacity: 0.25;
		transition: opacity 0.25s;
	}
	.g-term.on {
		opacity: 1;
	}
	/* 正在被搬走的那张卡：矩阵外圈加一道框，配合矩阵内逐行扫过的 highlightBox */
	.g-term.sending {
		opacity: 1;
		border-radius: 0.3rem;
		box-shadow:
			0 0 0 2px var(--c),
			0 0 0 5px color-mix(in srgb, var(--c) 18%, transparent);
	}
	/* V 还没轮到：整条压暗，说明"K 收完才轮到它" */
	.g-cluster.waiting {
		opacity: 0.45;
	}
	.g-cluster.done .bar.gather {
		background: #c7d2fe;
	}
	.bar.gather.live {
		animation: gpulse 1s ease-in-out infinite;
	}
	@keyframes gpulse {
		0%,
		100% {
			background: #e0e7ff;
		}
		50% {
			background: #a5b4fc;
		}
	}
	.g-out {
		opacity: 1;
	}
	.tl {
		font-size: 0.56rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		color: #334155;
		white-space: nowrap;
	}
	.g-term .tl {
		color: var(--c);
		font-weight: 700;
	}
	.g-op,
	.wb-op {
		display: flex;
		flex-direction: column;
		gap: 0.15rem;
		align-items: center;
	}
	.bar {
		font-size: 0.56rem;
		padding: 0.1rem 0.35rem;
		border-radius: 0.25rem;
		writing-mode: vertical-rl;
		letter-spacing: 0.06em;
	}
	.bar.gather {
		background: #e0e7ff;
		color: #3730a3;
		box-shadow: inset 0 0 0 1px #c7d2fe;
	}
	.bar.write {
		background: #dcfce7;
		color: #15803d;
		box-shadow: inset 0 0 0 1px #bbf7d0;
	}
	.arrow {
		font-size: 0.8rem;
		color: #94a3b8;
	}
	.queue {
		font-size: 0.54rem;
		color: #94a3b8;
		white-space: nowrap;
	}
	.g-out {
		opacity: 1;
	}
	.g-full {
		display: flex;
		align-items: flex-start;
		gap: 0.1rem;
	}
	.rowtags {
		display: flex;
		flex-direction: column;
		margin-top: 0;
	}
	.rowtags i {
		width: 4px;
		height: 22px;
		background: var(--c);
		border-radius: 1px;
	}
	.g-note {
		font-size: 0.6rem;
		color: #64748b;
	}

	/* ── 每卡一行 ── */
	.lanes {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
	}
	.lane {
		display: flex;
		align-items: flex-start;
		gap: 0.45rem;
		padding: 0.3rem 0.4rem;
		border-radius: 0.4rem;
		background: #fff;
		box-shadow: inset 0 0 0 1px #e8edf6;
		overflow-x: auto;
	}
	.who {
		display: flex;
		flex-direction: column;
		gap: 0.05rem;
		min-width: 4.6rem;
		flex: 0 0 auto;
	}
	.rk {
		font-size: 0.62rem;
		font-weight: 700;
		color: var(--c);
	}
	.tok {
		font-size: 0.56rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: normal;
		line-height: 1.3;
	}
	.cnt {
		font-size: 0.54rem;
		color: #94a3b8;
	}
	.grp,
	.op {
		flex: 0 0 auto;
	}
	.grp {
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
		transition: opacity 0.3s;
	}
	.op {
		align-self: center;
		font-size: 0.56rem;
		color: #475569;
		padding: 0.1rem 0.25rem;
		border-radius: 0.25rem;
		background: #f1f5f9;
		transition: opacity 0.3s;
	}
	.lab {
		font-size: 0.54rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: nowrap;
	}
	.pending {
		opacity: 0.18;
	}

	/* ── lanes + 右侧的写回列 ── */
	.lanes-wrap {
		display: flex;
		gap: 0.5rem;
		align-items: center;
		flex-wrap: wrap;
	}
	.lanes-wrap .lanes {
		flex: 0 0 auto;
		max-width: 100%;
		overflow-x: auto;
	}
	.grp.writing {
		box-shadow: 0 0 0 2px color-mix(in srgb, var(--c) 55%, #fff);
		border-radius: 0.3rem;
	}
	.wb-out {
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
	}
	.wb-out .tl {
		color: #15803d;
		font-weight: 700;
	}
	.cmp {
		display: flex;
		flex-direction: column;
		gap: 0.22rem;
		padding-top: 0.15rem;
		border-top: 1px dashed #e2e8f0;
	}
	.cmp-row {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
		align-items: center;
		font-size: 0.6rem;
		color: #475569;
	}
	.cmp-t {
		font-weight: 700;
		font-size: 0.58rem;
		padding: 0.02rem 0.3rem;
		border-radius: 0.2rem;
	}
	.cmp-t.tp {
		background: #f1f5f9;
		color: #64748b;
	}
	.cmp-t.cp {
		background: #dcfce7;
		color: #15803d;
	}
	.pill {
		padding: 0.06rem 0.35rem;
		border-radius: 0.25rem;
		background: #fff;
		box-shadow: inset 0 0 0 1px #e2e8f0;
	}
	.pill.no {
		color: #94a3b8;
		box-shadow: inset 0 0 0 1px #e2e8f0;
		border: 1px dashed #cbd5e1;
	}
	.cmp-hint {
		color: #94a3b8;
		font-size: 0.56rem;
	}
	.pill.ok {
		background: #f0fdf4;
		box-shadow: inset 0 0 0 1px #bbf7d0;
		color: #15803d;
	}
	.sg {
		font-size: 0.66rem;
		margin-right: 0.1rem;
	}
	.arw {
		color: #cbd5e1;
	}

	/* ── 工作量 ── */
	.work {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		transition: opacity 0.3s;
	}
	.work.on {
		opacity: 1;
	}
	.wk-title {
		font-size: 0.62rem;
		color: #475569;
	}
	.wk-row {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1rem;
	}
	.wk {
		display: flex;
		align-items: center;
		gap: 0.3rem;
	}
	.wk-lab {
		font-size: 0.56rem;
		font-weight: 700;
		color: var(--c);
	}
	.wk-bar {
		width: 5.5rem;
		height: 0.42rem;
		border-radius: 0.21rem;
		background: #eef2f7;
		overflow: hidden;
	}
	.wk-fill {
		height: 100%;
		background: var(--c);
		opacity: 0.75;
		border-radius: 0.21rem;
	}
	.wk-num {
		font-size: 0.58rem;
		color: #334155;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.wk-note {
		font-size: 0.6rem;
		color: #64748b;
	}

	.annot {
		display: flex;
		flex-direction: column;
		gap: 0.18rem;
		font-size: 0.62rem;
		color: #475569;
	}
	.annot .red {
		color: #b91c1c;
	}
	.annot .dim {
		color: #94a3b8;
	}
</style>
