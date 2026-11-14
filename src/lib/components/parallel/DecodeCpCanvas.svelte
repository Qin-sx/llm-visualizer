<script lang="ts">
	/**
	 * 解码 CP（按位置分条）：一页画完，语法与 PrefillCpCanvas 对齐。
	 *
	 * ① 每卡只读自己那几个位置：K_r / V_r 只含 1/C 的位置，q 每卡都有完整一份，
	 *    于是每卡算出的是"局部 softmax"下的 partial O 与 LSE——单看都不对。
	 * ② 每层一次 packed all-to-all，把各卡的 (O_r, LSE_r) 换齐，再用 log-sum-exp 精确合回。
	 *
	 * 所有数字来自同一份权重；合并结果与全量参考值逐位相同，误差写在合并框里。
	 */
	import MatrixGrid from '$lib/components/common/MatrixGrid.svelte';
	import { rankColor } from '$lib/parallel/config';
	import type { CpPhaseId } from '$lib/parallel/program';
	import type { CpSize, DecodeCpTrace } from '$lib/parallel/cp';

	let {
		trace,
		cp,
		stage,
		progress
	}: {
		trace: DecodeCpTrace;
		cp: CpSize;
		stage: CpPhaseId;
		progress: number;
	} = $props();

	const cl = (x: number) => Math.max(0, Math.min(1, x));

	const STAGES: CpPhaseId[] = ['dcp-q', 'dcp-layout', 'dcp-attn', 'dcp-a2a', 'dcp-merge', 'dcp-next'];
	const idx = $derived(Math.max(0, STAGES.indexOf(stage)));
	const seg = (i: number) => (idx > i ? 1 : idx < i ? 0 : progress);

	const qP = $derived(seg(0));
	const layoutP = $derived(seg(1));
	const attnP = $derived(seg(2));
	const a2aP = $derived(seg(3));
	const mergeP = $derived(seg(4));
	// 合并的数值拆解：lse → 每卡的权重 w_r → w_r·O_r → 求和
	const wts = $derived(trace.ranks.map((r) => Math.exp(r.lse - trace.mergeLse)));
	const scaled = $derived(trace.ranks.map((r, i) => r.o.map((v) => v * wts[i])));
	const expTerms = $derived(trace.ranks.map((r) => Math.exp(r.lse)));
	const sumExp = $derived(expTerms.reduce((a, b) => a + b, 0));
	const m1P = $derived(cl(mergeP / 0.08));
	const m2P = $derived(cl((mergeP - 0.12) / 0.18));
	const m3P = $derived(cl((mergeP - 0.34) / 0.18));
	const m4P = $derived(cl((mergeP - 0.56) / 0.2));
	const m5P = $derived(cl((mergeP - 0.8) / 0.2));
	const lseP = $derived(cl(mergeP / 0.16));
	const wP = (i: number) => cl((mergeP - 0.16 - 0.09 * i) / 0.08);
	const scP2 = (i: number) => cl((mergeP - 0.5 - 0.07 * i) / 0.08);
	const sumP = $derived(cl((mergeP - 0.84) / 0.16));
	const nextP = $derived(seg(5));

	const fmt = (v: number) => (Math.abs(v) < 0.005 ? '0' : v.toFixed(2));
	const owner = (pos: number) => pos % cp;
	const N = $derived(trace.kAll.length);
	const dh = $derived(trace.q.length);
	const sub = (n: number) => String.fromCharCode(0x2080 + n);
	const asCol = (v: number[]) => v.map((x) => [x]);
	/** 转置：K_r 是 [n×dh]，转过来才是矩阵乘法里的 [dh×n] */
	const T = (m: number[][]) => (m.length ? m[0].map((_, j) => m.map((row) => row[j])) : []);

	// KV 分条：8 个位置依次分出去，每张卡的 K/V 矩阵跟着长出来
	const assigned = $derived(Math.round(layoutP * N));
	const gotIt = (pos: number) => pos < assigned;
	const filledP = (r: { owned: number[] }) =>
		r.owned.length === 0 ? 1 : r.owned.filter(gotIt).length / r.owned.length;
	const activeSplit = $derived(assigned <= 0 || assigned >= N ? -1 : owner(assigned - 1));

	// 本地注意力里三段依次出现：scores → p → partial O
	const scP = $derived(cl(attnP / 0.34));
	const pP = $derived(cl((attnP - 0.34) / 0.33));
	const oP = $derived(cl((attnP - 0.67) / 0.33));

	// all-to-all 搬运时正在"发件"的那张卡
	const activePay = $derived(a2aP <= 0 || a2aP >= 1 ? -1 : Math.min(cp - 1, Math.floor(a2aP * cp)));
</script>

<div class="dcp">
	<div class="hdr">
		<span>DCP = {cp} · 切的是 <b>KV 的位置</b>：每卡只读 1/{cp}，逻辑 KV 容量 ×{cp}</span>
		<span class="dim">MLA 只有一个 KV 头，TP 切不动它——这是 DCP 存在的理由</span>
	</div>

	<!-- ① 计算：只有自己那几个位置 -->
	<div class="box b1">

		<div class="strip-head">
			这段 context 的 {N} 个 KV cache 位置：按 p mod {cp} = r 依次分给各卡（颜色 = 归谁）· 分的同时，
			那张卡的 K/V 矩阵就跟着长出来
		</div>
		<div class="strip">
			{#each Array.from({ length: N }, (_, p) => p) as p (p)}
				<div class="pos" style={`--c:${rankColor(owner(p))}`} class:on={gotIt(p)}>
					<span class="pid">t{p}</span>
					<span class="pown">r{owner(p)}</span>
				</div>
			{/each}
		</div>

		<div class="lanes-wrap">
		<div class="lanes">
			{#each trace.ranks as r (r.rank)}
				<div
					class="lane"
					style={`--c:${rankColor(r.rank)}`}
					class:sending={activeSplit === r.rank}
				>
					<div class="who">
						<span class="rk">rank {r.rank}</span>
						<span class="tok">{r.owned.map((p) => `t${p}`).join(' ')}</span>
						<span class="cnt">{r.owned.filter(gotIt).length} / {r.owned.length} 行</span>
					</div>

					<div class="grid2">
						<div class="c cq" class:pending={qP <= 0}>
							<span class="lab">Q [1×{dh}] · 每卡一份</span>
							<MatrixGrid data={[trace.q]} cellSize={24} showValues reveal={qP} />
						</div>

						<div class="c ckt" class:pending={layoutP <= 0}>
							<span class="lab">K{sub(r.rank)}ᵀ [{dh}×{r.owned.length}] · 列 = {r.owned.map((p) => `t${p}`).join(' ')}</span>
							<MatrixGrid
								data={T(r.k)}
								cellSize={24}
								showValues
								reveal={filledP(r)}
								revealOrder="col"
							/>
						</div>

						<div class="c csc" class:pending={scP <= 0}>
							<span class="lab">scores = Q·K{sub(r.rank)}ᵀ [1×{r.owned.length}]</span>
							<MatrixGrid data={[r.scores]} cellSize={24} showValues reveal={scP} />
						</div>

						<span class="sm" class:pending={pP <= 0}>softmax</span>

						<div class="c cp" class:pending={pP <= 0}>
							<span class="lab">p{sub(r.rank)} [1×{r.owned.length}]</span>
							<MatrixGrid data={[r.p]} cellSize={24} showValues reveal={pP} />
						</div>

						<div class="c cv" class:pending={layoutP <= 0}>
							<span class="lab">V{sub(r.rank)} [{r.owned.length}×{dh}]</span>
							<MatrixGrid
								data={r.v}
								cellSize={24}
								showValues
								rowLabels={r.owned.map((p) => `t${p}`)}
								reveal={filledP(r)}
							/>
						</div>

						<div class="c co" class:pending={oP <= 0}>
							<span class="lab">partial O{sub(r.rank)} = p·V [{dh}]</span>
							<MatrixGrid data={[r.o]} cellSize={24} showValues reveal={oP} />
						</div>

						<span class="lse" class:fin={oP > 0.9}>LSE {fmt(r.lse)}</span>
					</div>
				</div>
			{/each}
		</div>

			<div class="merge-col">
				<div class="mc-bar" class:live={activePay >= 0}>
					<span class="bar a2a">packed<br />all-to-all</span>
					<span class="mc-sub">每卡送出 O<sub>r</sub> + LSE<sub>r</sub></span>
				</div>
				<div class="mc-out" class:pending={mergeP <= 0}>
					<span class="lab">o = Σ<sub>r</sub> w<sub>r</sub>·O<sub>r</sub> [{dh}]</span>
					<MatrixGrid data={[trace.merged]} cellSize={30} showValues reveal={mergeP} />
					<span class="ref">全量 {trace.ref.map(fmt).join('  ')} · 误差 {trace.err.toExponential(0)}</span>
				</div>
			</div>
		</div>

		<div class="merge-block" class:pending={mergeP <= 0}>
			<div class="mz-title">
				合并 · 每层一次 <b>packed all-to-all</b>，网线上只有 <b>LSE<sub>r</sub></b> 与
				<b>O<sub>r</sub></b> 两个小向量
			</div>

			<div class="mrow" class:pending={m1P <= 0}>
				<span class="mnum">1</span>
				<span class="mlab">每卡算出的分母</span>
				<span class="mvals">
					{#each trace.ranks as r (r.rank)}
						<span class="chip" style={`--c:${rankColor(r.rank)}`}
							>LSE{sub(r.rank)} = {fmt(r.lse)}</span
						>
					{/each}
				</span>
			</div>

			<div class="mrow" class:pending={m2P <= 0}>
				<span class="mnum">2</span>
				<span class="mlab">换算成同一个分母</span>
				<span class="mvals">
					<span class="mono">lse = log(Σ<sub>r</sub> e<sup>LSE<sub>r</sub></sup>) = log({expTerms
							.map((v) => fmt(v))
							.join(' + ')}) = log({fmt(sumExp)}) = </span
					>
					<span class="chip hot">{fmt(trace.mergeLse)}</span>
				</span>
			</div>

			<div class="mrow" class:pending={m3P <= 0}>
				<span class="mnum">3</span>
				<span class="mlab">每卡的权重 w<sub>r</sub> = e<sup>LSE<sub>r</sub> − lse</sup></span>
				<span class="mvals">
					{#each trace.ranks as r, i (r.rank)}
						<span class="chip w" style={`--c:${rankColor(r.rank)}`}
							>w{sub(r.rank)} = {fmt(wts[i])}</span
						>
					{/each}
					<span class="note"
						>各卡权重之和 = {fmt(wts.reduce((a, b) => a + b, 0))}，所以这是加权平均、不是相加</span
					>
				</span>
			</div>

			<div class="mrow" class:pending={m4P <= 0}>
				<span class="mnum">4</span>
				<span class="mlab">各卡 partial O 按权重相加</span>
				<span class="mvals">
					{#each trace.ranks as r, i (r.rank)}
						{#if i > 0}<span class="sym">+</span>{/if}
						<span class="vec" style={`--c:${rankColor(r.rank)}`}
							>w{sub(r.rank)}·O{sub(r.rank)} = [{scaled[i].map(fmt).join(', ')}]</span
						>
					{/each}
					<span class="sym">=</span>
					<span class="vec out">o = [{trace.merged.map(fmt).join(', ')}]</span>
				</span>
			</div>

			<div class="mrow" class:pending={m5P <= 0}>
				<span class="mnum">5</span>
				<span class="mlab">与全量注意力对照</span>
				<span class="mvals">
					<span class="vec ref">全量 [{trace.ref.map(fmt).join(', ')}]</span>
					<span class="note">最大误差 {trace.err.toExponential(0)}——差一个加法顺序而已</span>
				</span>
			</div>
		</div>

		<span class="b-note">
			每卡的分母只加了自己那 {N / cp} 个 key（甚至看不到后面没算的 token），所以 <b>p 与 O 都不能直接用</b>：
			O 小了一截、分母也小了一截——要合，就得连"分母"一起合
		</span>

	</div>

	<div class="cmp">
		<div class="cmp-row">
			<span class="cmp-t tp">TP</span>
			<span class="pill">切权重</span><span class="arw">→</span>
			<span class="pill">每卡一份<b>全量</b> KV（MLA 切不动）</span><span class="arw">→</span>
			<span class="pill">每卡各自算完整 softmax</span>
		</div>
		<div class="cmp-row">
			<span class="cmp-t cp">DCP</span>
			<span class="pill">切 KV 的位置</span><span class="arw">→</span>
			<span class="pill">每卡只读 1/{cp}，算<b>部分</b> O 与 LSE</span><span class="arw">→</span>
			<span class="pill ok">一次 packed a2a + log-sum-exp 合回</span>
		</div>
	</div>

	<div class="annot">
		<span class="red">KV 依然分条存着，下一层直接复用——省下的是显存与读写，算力一分没少</span>
		<span>
			{#if nextP > 0}
				合并后的 O 回到 TP 的头布局，下游的 O 投影完全不知道刚才发生过 DCP
			{:else}
				注意这里没有 all-reduce：每卡交出的 O<sub>r</sub> 不是"同一形状的部分和"，而是"只看了一部分 key 的完整向量"，只能按 LSE 加权
			{/if}
		</span>
	</div>
</div>

<style>
	.dcp {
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
	.hdr b {
		color: #1e293b;
	}
	.hdr .dim {
		color: #94a3b8;
	}

	/* ── 背景框 + 内层的合并区 ── */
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

	/* ── 位置条 ── */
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
	.pos {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.05rem;
		padding: 0.12rem 0.34rem 0.16rem;
		border: 1px solid color-mix(in srgb, var(--c) 45%, #fff);
		border-radius: 0.3rem;
		background: color-mix(in srgb, var(--c) 7%, #fff);
		opacity: 0.28;
		transition:
			opacity 0.3s,
			box-shadow 0.3s;
	}
	.pos.on {
		opacity: 1;
		box-shadow: 0 0 0 1px color-mix(in srgb, var(--c) 38%, #fff);
	}
	.pid {
		font-size: 0.6rem;
		font-weight: 600;
		color: #334155;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.pown {
		font-size: 0.52rem;
		font-weight: 700;
		color: var(--c);
	}

	/* ── 每卡一条 lane ── */
	.lanes {
		display: flex;
		flex-direction: column;
		gap: 0.45rem;
	}
	.lane {
		display: flex;
		align-items: center;
		gap: 0.55rem;
		padding: 0.3rem 0.35rem;
		border: 1px solid transparent;
		border-radius: 0.4rem;
		transition:
			border-color 0.25s,
			background 0.25s;
		overflow-x: auto;
	}
	.lane.sending {
		border-color: var(--c);
		background: color-mix(in srgb, var(--c) 5%, #fff);
	}
	/* 两行网格：Kᵀ 在 scores 上面，V 在 partial O 上面，Q 竖跨两行 */
	.grid2 {
		display: grid;
		grid-template-areas:
			'q kt . . v l'
			'q sc sm p o l';
		gap: 0.3rem 0.5rem;
		align-items: end;
	}
	.c {
		display: flex;
		flex-direction: column;
		gap: 0.05rem;
		transition: opacity 0.25s;
	}
	.cq {
		grid-area: q;
		align-self: end;
	}
	.ckt {
		grid-area: kt;
	}
	.csc {
		grid-area: sc;
	}
	.cp {
		grid-area: p;
	}
	.cv {
		grid-area: v;
	}
	.co {
		grid-area: o;
	}
	.sm {
		grid-area: sm;
		align-self: center;
		font-size: 0.58rem;
		font-weight: 600;
		color: #64748b;
		padding-bottom: 0.6rem;
		transition: opacity 0.25s;
	}
	.c .lab {
		font-size: 0.54rem;
		color: #64748b;
		white-space: nowrap;
	}
	.who {
		flex: 0 0 auto;
		display: flex;
		flex-direction: column;
		gap: 0.08rem;
		min-width: 6.4rem;
		padding-top: 0.9rem;
	}
	.rk {
		font-size: 0.66rem;
		font-weight: 700;
		color: var(--c);
	}
	.tok {
		font-size: 0.56rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: normal;
		line-height: 1.35;
	}
	.cnt {
		font-size: 0.54rem;
		color: #94a3b8;
	}
	.lse {
		grid-area: l;
		align-self: center;
		font-size: 0.58rem;
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		padding: 0.1rem 0.28rem;
		border-radius: 4px;
		background: #f1f5f9;
		white-space: nowrap;
		transition:
			background 0.2s,
			color 0.2s;
	}
	.lse.fin {
		background: #f3e8ff;
		color: #6d28d9;
		font-weight: 700;
	}
	.pending {
		opacity: 0.16;
	}

	/* ── 合并结果矩阵（在 lane 右侧） ── */
	.lanes-wrap {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 1rem;
	}
	.merge-col {
		display: flex;
		align-items: center;
		gap: 0.5rem;
		flex: 0 0 auto;
	}
	.mc-bar {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.2rem;
	}
	.bar {
		display: inline-block;
		font-size: 0.54rem;
		font-weight: 700;
		line-height: 1.05;
		text-align: center;
		padding: 0.18rem 0.3rem;
		border-radius: 0.25rem;
		background: #dcf0c9;
		color: #3f6212;
		box-shadow: inset 0 0 0 1px #a9d68a;
		transition: background 0.2s;
	}
	.mc-bar.live .bar {
		animation: apulse 1s ease-in-out infinite;
	}
	@keyframes apulse {
		0%,
		100% {
			background: #dcf0c9;
		}
		50% {
			background: #b8e08f;
		}
	}
	.mc-sub {
		font-size: 0.52rem;
		color: #94a3b8;
		white-space: nowrap;
	}
	.mc-out {
		display: flex;
		flex-direction: column;
		gap: 0.12rem;
		padding: 0.3rem 0.4rem;
		border: 1px dashed #c7e3ad;
		border-radius: 0.4rem;
		background: #fafdf7;
		transition: opacity 0.25s;
	}
	.mc-out .lab {
		font-size: 0.54rem;
		color: #475569;
		white-space: nowrap;
	}
	.ref {
		font-size: 0.52rem;
		color: #15803d;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: nowrap;
	}

	/* ── ② 合并：放在 lane 下面，一步一步算给你看 ── */
	.merge-block {
		margin-top: 0.45rem;
		display: flex;
		flex-direction: column;
		gap: 0.26rem;
		padding: 0.5rem 0.6rem 0.55rem;
		border: 1px dashed #c7e3ad;
		border-radius: 0.45rem;
		background: #fafdf7;
		transition: opacity 0.25s;
	}
	.mz-title {
		font-size: 0.6rem;
		font-weight: 600;
		color: #4b7a2b;
		margin-bottom: 0.1rem;
	}
	.mrow {
		display: flex;
		align-items: center;
		gap: 0.45rem;
		transition: opacity 0.25s;
	}
	.mnum {
		flex: 0 0 auto;
		width: 1.05rem;
		height: 1.05rem;
		border-radius: 50%;
		background: #dcf0c9;
		color: #3f6212;
		font-size: 0.56rem;
		font-weight: 700;
		display: grid;
		place-items: center;
	}
	.mlab {
		flex: 0 0 auto;
		width: 10.5rem;
		font-size: 0.6rem;
		color: #475569;
	}
	.mvals {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.3rem;
	}
	.mono {
		font-size: 0.6rem;
		color: #334155;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.mono sup,
	.mono sub {
		font-size: 0.44rem;
	}
	.chip {
		font-size: 0.6rem;
		padding: 0.06rem 0.32rem;
		border-radius: 0.25rem;
		background: #fff;
		border: 1px solid color-mix(in srgb, var(--c) 45%, #fff);
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		color: #1e293b;
	}
	.chip.hot {
		border-color: #c4b5fd;
		background: #f5f3ff;
		color: #6d28d9;
		font-weight: 700;
	}
	.chip.w {
		border-color: #fcd9a8;
		background: #fff8ee;
		color: #b45309;
		font-weight: 700;
	}
	.vec {
		font-size: 0.6rem;
		padding: 0.06rem 0.32rem;
		border-radius: 0.25rem;
		background: #fff;
		border: 1px solid color-mix(in srgb, var(--c) 45%, #fff);
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		color: #1e293b;
	}
	.vec.out {
		background: #eef7e4;
		border-color: #a9d68a;
		font-weight: 700;
	}
	.vec.ref {
		color: #64748b;
	}
	.sym {
		font-size: 0.7rem;
		color: #94a3b8;
	}
	.note {
		font-size: 0.54rem;
		color: #94a3b8;
	}

	/* ── TP / DCP 对照 ── */
	.cmp {
		display: flex;
		flex-direction: column;
		gap: 0.28rem;
		padding: 0.45rem 0.55rem;
		border: 1px solid #e2e8f0;
		border-radius: 0.45rem;
		background: #fbfcfe;
	}
	.cmp-row {
		display: flex;
		align-items: center;
		gap: 0.3rem;
		flex-wrap: wrap;
	}
	.cmp-t {
		font-size: 0.58rem;
		font-weight: 700;
		padding: 0.04rem 0.28rem;
		border-radius: 4px;
	}
	.cmp-t.tp {
		background: #e2e8f0;
		color: #475569;
	}
	.cmp-t.cp {
		background: #ede9fe;
		color: #6d28d9;
	}
	.pill {
		font-size: 0.58rem;
		color: #475569;
		padding: 0.08rem 0.34rem;
		border-radius: 0.3rem;
		background: #f1f5f9;
		border: 1px solid #e2e8f0;
	}
	.pill.ok {
		background: #dcfce7;
		border-color: #86efac;
		color: #166534;
		font-weight: 600;
	}
	.arw {
		font-size: 0.6rem;
		color: #cbd5e1;
	}

	.annot {
		display: flex;
		gap: 0.9rem;
		flex-wrap: wrap;
		font-size: 0.6rem;
		color: #64748b;
	}
	.annot .red {
		color: #b45309;
	}
</style>
