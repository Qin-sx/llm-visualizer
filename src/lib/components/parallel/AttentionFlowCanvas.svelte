<script lang="ts">
	/**
	 * Attention TP 全流程——**一页，每个 rank 一行**。
	 *
	 * 每个矩阵乘都按「右操作数在上、左操作数在左、结果在右下」摆放：
	 *
	 *        W_Q[r]        W_K[r]        W_V[r]
	 *   X    Q_r           K_r           V_r
	 *
	 *        K_rᵀ
	 *   Q_r  S_r      →  mask → softmax →  P    V_r
	 *                                          O_r
	 *
	 *        W_O[r]
	 *   O_r  O_r^partial
	 *
	 * 每行从左到右依次揭示；宽度不够时整体横向滚动。
	 */
	import FlowMat from '$lib/components/common/FlowMat.svelte';
	import MatmulMini from '$lib/components/common/MatmulMini.svelte';
	import ShardMatrix from '$lib/components/parallel/ShardMatrix.svelte';
	import { rankColor } from '$lib/parallel/config';
	import type { AttnTpTrace } from '$lib/parallel/attention-tp';
	import type { AttentionPhaseId } from '$lib/parallel/program';

	let {
		trace,
		tp,
		stage,
		progress
	}: {
		trace: AttnTpTrace;
		tp: number;
		stage: AttentionPhaseId;
		progress: number;
	} = $props();

	const cfg = $derived(trace.cfg);
	const S = $derived(cfg.seq_len);
	const D = $derived(cfg.d_model);
	const dh = $derived(cfg.head_dim);

	const STAGES: AttentionPhaseId[] = [
		'shard',
		'local-qkv',
		'local-attn',
		'softmax',
		'av',
		'partial-o',
		'all-reduce'
	];
	const idx = $derived(STAGES.indexOf(stage));
	const seg = (i: number) => (idx > i ? 1 : idx < i ? 0 : progress);
	const splitP = $derived(seg(0));
	const localQkvP = $derived(seg(1));
	const attnP = $derived(seg(2));
	const softmaxP = $derived(seg(3));
	const avP = $derived(seg(4));
	const partialP = $derived(seg(5));
	const reduceP = $derived(seg(6));

	const maskedOf = (m: number[][]) =>
		m.map((row) => row.map((v) => (Number.isFinite(v) ? v : null)));
	const transpose = (m: number[][]) => m[0].map((_, j) => m.map((row) => row[j]));

	// 完整权重的切分位置：每个 rank 分到 hp·dh 列/行
	const perRank = $derived((cfg.num_heads / tp) * dh);
	const cuts = $derived(Array.from({ length: tp - 1 }, (_, i) => (i + 1) * perRank));
	const cutLabels = $derived(
		Array.from({ length: tp }, (_, i) => `rank ${i} · ${i * perRank}–${(i + 1) * perRank - 1}`)
	);
</script>

<div class="attn-one">
	<div class="hdr">
		<span>TP={tp} · 每个 rank 一行 · 注意力核心展开 head 0；本卡还有其余头时同法</span>
		<span class="dim">每个乘法：右矩阵在上、左矩阵在左、结果在右下</span>
	</div>

	<!-- 最上面：原始 W_Q/W_K/W_V/W_O + 虚线切分过程 -->
	<div class="strip">
		<div class="strip-head">原始权重 · 虚线 = 切分位置（随切分阶段扫过）</div>
		<div class="split-strip">
			<ShardMatrix
				title="W_Q"
				data={trace.weights.Wq}
				shape={[D, D]}
				axis="col"
				{cuts}
				labels={cutLabels}
				cellSize={20}
				note="列切 · 按头"
				progress={splitP}
			/>
			<ShardMatrix
				title="W_K"
				data={trace.weights.Wk}
				shape={[D, D]}
				axis="col"
				{cuts}
				labels={cutLabels}
				cellSize={20}
				note="列切 · 按头"
				progress={splitP}
			/>
			<ShardMatrix
				title="W_V"
				data={trace.weights.Wv}
				shape={[D, D]}
				axis="col"
				{cuts}
				labels={cutLabels}
				cellSize={20}
				note="列切 · 按头"
				progress={splitP}
			/>
			<ShardMatrix
				title="W_O"
				data={trace.weights.Wo}
				shape={[D, D]}
				axis="row"
				{cuts}
				labels={cutLabels}
				cellSize={20}
				note="行切 · 按头拼接维"
				progress={splitP}
			/>
		</div>
	</div>

	<div class="scroll">
		<div class="diagram">
			<FlowMat
				title="X"
				data={trace.x}
				shape={[S, D]}
				shapeText={`(${S}, ${D})`}
				note="每卡一份"
				cellSize={20}
			/>
			<div class="bar copy" title="copy：把 X 复制到每张卡">copy</div>

			<div class="lanes">
				{#each trace.ranks as r (r.rank)}
					{@const h = r.local[0]}
					{@const hp = r.heads.length}
					<div class="lane">
						<span class="rk" style={`--c:${rankColor(r.rank)}`}>rank {r.rank}</span>

						<!-- QKV 投影：X × [W_Q,W_K,W_V] = [Q,K,V]，W 在上、Q/K/V 在下面 -->
						<div class="qkv">
							<div class="xcell">
								<FlowMat
									title="X"
									data={trace.x}
									shape={[S, D]}
									shapeText={`(${S}, ${D})`}
									reveal={1}
									cellSize={20}
								/>
							</div>
							<div class="col">
								<FlowMat
									title={`W_Q[${r.rank}]`}
									data={r.Wq}
									shape={[D, hp * dh]}
									shapeText={`(${D}, ${hp * dh})`}
									reveal={splitP}
									cellSize={20}
								/>
								<FlowMat
									title={`Q_${r.rank}`}
									data={r.q}
									shape={[S, hp * dh]}
									shapeText={`(${S}, ${hp * dh})`}
									reveal={localQkvP}
									cellSize={20}
								/>
							</div>
							<div class="col">
								<FlowMat
									title={`W_K[${r.rank}]`}
									data={r.Wk}
									shape={[D, hp * dh]}
									shapeText={`(${D}, ${hp * dh})`}
									reveal={splitP}
									cellSize={20}
								/>
								<FlowMat
									title={`K_${r.rank}`}
									data={r.k}
									shape={[S, hp * dh]}
									shapeText={`(${S}, ${hp * dh})`}
									reveal={localQkvP}
									cellSize={20}
								/>
							</div>
							<div class="col">
								<FlowMat
									title={`W_V[${r.rank}]`}
									data={r.Wv}
									shape={[D, hp * dh]}
									shapeText={`(${D}, ${hp * dh})`}
									reveal={splitP}
									cellSize={20}
								/>
								<FlowMat
									title={`V_${r.rank}`}
									data={r.v}
									shape={[S, hp * dh]}
									shapeText={`(${S}, ${hp * dh})`}
									reveal={localQkvP}
									cellSize={20}
								/>
							</div>
						</div>
						<span class="arr">→</span>

						<!-- S = Q·Kᵀ：Kᵀ 在上、Q 在左、S 在右下 -->
						<div class="mm">
							<MatmulMini
								a={{ name: `Q_${r.rank}`, data: h.q, shape: [S, dh] }}
								b={{ name: `K_${r.rank}ᵀ`, data: transpose(h.k), shape: [dh, S] }}
								out={{ name: `S_${r.rank}`, data: h.s, shape: [S, S] }}
								progress={attnP}
								aReveal={localQkvP}
								bReveal={localQkvP}
								cellSize={20}
							/>
						</div>

						<FlowMat
							title="mask 后 S"
							data={maskedOf(h.masked)}
							shape={[S, S]}
							shapeText={`(${S}, ${S})`}
							reveal={attnP}
							cellSize={20}
						/>
						<span class="arr labeled"><span class="alabel">softmax</span>→</span>

						<!--
							P·V → O → O·W_O：O 只画一次。
							它既是 P·V 的结果，也是 O·W_O 的左操作数——两块矩阵共用同一个 O，
							所以 V 在 O 上方、P 在 O 左侧；W_O 在 partial 上方、O 在 partial 左侧。
						-->
						<div class="avow">
							<div class="avow-v">
								<FlowMat
									title={`V_${r.rank}`}
									data={h.v}
									shape={[S, dh]}
									reveal={localQkvP}
									cellSize={20}
								/>
							</div>
							<div class="avow-wo">
								<FlowMat
									title={`W_O[${r.rank}]`}
									data={r.Wo}
									shape={[hp * dh, D]}
									reveal={splitP}
									cellSize={20}
								/>
							</div>
							<div class="avow-p">
								<FlowMat title="P" data={h.p} shape={[S, S]} reveal={softmaxP} cellSize={20} />
							</div>
							<div class="avow-o">
								<FlowMat
									title={`O_${r.rank}`}
									data={r.concat}
									shape={[S, hp * dh]}
									reveal={avP}
									cellSize={20}
								/>
							</div>
							<div class="avow-out">
								<FlowMat
									title={`O_${r.rank}^{partial}`}
									data={r.partial}
									shape={[S, D]}
									reveal={partialP}
									cellSize={20}
								/>
							</div>
						</div>
					</div>
				{/each}
			</div>

			<span class="arr">→</span>
			<div class="ar-inline">
				<div class="ar-terms">
					{#each trace.ranks as r, i (r.rank)}
						<FlowMat
							title={`O_${r.rank}^{partial}`}
							data={r.partial}
							shape={[S, D]}
							shapeText={`(${S}, ${D})`}
							reveal={1}
							cellSize={20}
						/>
						{#if i < tp - 1}<span class="plus">+</span>{/if}
					{/each}
				</div>
				<span class="sigma">Σ</span>
				<div class="bar ar" title="all-reduce">all reduce</div>
			</div>
			<span class="arr">→</span>
			<FlowMat
				title="O"
				data={trace.out}
				shape={[S, D]}
				shapeText={`(${S}, ${D})`}
				reveal={reduceP}
				cellSize={20}
			/>
		</div>
	</div>

	<div class="annot">
		<span class="red">列切：W_QKV 按头切成 [W[0] … W[{tp - 1}]]</span>
		<span class="red">行切：W_O 按头拼接维切成 [W_O[0]; …; W_O[{tp - 1}]]</span>
	</div>
</div>

<style>
	.attn-one {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
	}
	.hdr {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1rem;
		font-size: 0.7rem;
		color: #475569;
	}
	.strip {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}
	.strip-head {
		font-size: 0.62rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.split-strip {
		display: flex;
		flex-wrap: nowrap;
		gap: 1rem;
		align-items: flex-start;
		padding-bottom: 0.25rem;
		border-bottom: 1px dashed #e2e8f0;
		overflow-x: auto;
	}
	.dim {
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.6rem;
	}
	.scroll {
		overflow-x: auto;
		padding-bottom: 0.2rem;
	}
	.diagram {
		display: flex;
		align-items: center;
		gap: 0.55rem;
		width: max-content;
		min-width: 100%;
	}
	.lanes {
		display: flex;
		flex-direction: column;
		gap: 0.55rem;
	}
	.lane {
		display: flex;
		align-items: flex-end;
		gap: 0.45rem;
		width: max-content;
	}
	.rk {
		align-self: center;
		flex: 0 0 3.2rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.58rem;
		font-weight: 700;
		color: var(--c);
	}
	.qkv {
		display: grid;
		grid-template-columns: auto repeat(3, auto);
		align-items: end;
		gap: 0.3rem 0.5rem;
	}
	.xcell {
		align-self: end;
	}
	.col {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}
	.mm {
		flex: 0 0 auto;
	}
	/*
	 * P·V → O → O·W_O 的链式排布：O 是共享矩阵，只画一次。
	 *   row 1:        V        W_O
	 *   row 2:  P     O        partial
	 * 第一段：P 左、V 上、O 右下；第二段：O 左、W_O 上、partial 右下。
	 */
	.avow {
		display: grid;
		grid-template-columns: auto auto auto;
		grid-template-areas:
			'. v wo'
			'p o out';
		align-items: end;
		justify-content: start;
		gap: 0.3rem 0.5rem;
	}
	.avow-v {
		grid-area: v;
	}
	.avow-wo {
		grid-area: wo;
	}
	.avow-p {
		grid-area: p;
	}
	.avow-o {
		grid-area: o;
	}
	.avow-out {
		grid-area: out;
	}
	.arr {
		align-self: center;
		color: #94a3b8;
		font-size: 0.72rem;
	}
	/* lane 内所有矩阵底边对齐后，箭头落到矩阵行的垂直中心（80px 行高 / 2） */
	.lane .arr {
		align-self: flex-end;
		margin-bottom: 2.05rem;
	}
	.arr.labeled {
		position: relative;
		/* 给 softmax 备注留出横向空间，避免压到 mask 后 S / P */
		margin-left: 1.1rem;
		margin-right: 1.1rem;
	}
	.alabel {
		position: absolute;
		bottom: 100%;
		left: 50%;
		transform: translateX(-50%);
		margin-bottom: 0.05rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.55rem;
		color: #64748b;
		white-space: nowrap;
	}
	.bar {
		flex: 0 0 1.15rem;
		align-self: stretch;
		border-radius: 999px;
		display: flex;
		align-items: center;
		justify-content: center;
		writing-mode: vertical-rl;
		font-size: 0.66rem;
		font-weight: 700;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.bar.copy,
	.bar.ar {
		background: #86efac;
		color: #14532d;
	}
	.ar-inline {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	.ar-terms {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.2rem;
	}
	.plus {
		color: #4338ca;
		font-size: 0.75rem;
		font-weight: 700;
		line-height: 1;
	}
	.sigma {
		color: #4338ca;
		font-size: 1.2rem;
		font-weight: 700;
	}
	.annot {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1.6rem;
		font-size: 0.62rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.red {
		color: #dc2626;
	}
</style>
