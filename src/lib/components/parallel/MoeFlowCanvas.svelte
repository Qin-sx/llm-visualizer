<script lang="ts">
	/**
	 * MoE 的 TP 全流程——**一页、一条横向数据流**。
	 *
	 * 每个矩阵都写真实数字；宽度不够时**只向右延伸**（横向滚动），不换行。
	 * 切分位置仍用虚线（上方的小条），随「切分」阶段扫过。
	 */
	import FlowMat from '$lib/components/common/FlowMat.svelte';
	import ShardMatrix from '$lib/components/parallel/ShardMatrix.svelte';
	import MatmulMini from '$lib/components/common/MatmulMini.svelte';
	import { rankColor } from '$lib/parallel/config';
	import { busiestExpert, type MoeTpTrace } from '$lib/parallel/moe-tp';
	import type { MoePhaseId } from '$lib/parallel/program';

	let {
		trace,
		tp,
		stage,
		progress,
		focus = null
	}: {
		trace: MoeTpTrace;
		tp: number;
		stage: MoePhaseId;
		progress: number;
		focus?: number | null;
	} = $props();

	const cfg = $derived(trace.cfg);
	const busiest = $derived(busiestExpert(trace));
	const mp = $derived(cfg.moe_intermediate / tp);
	const e = $derived(busiest.e);
	const t = $derived(busiest.tokens.length);

	const STAGES: MoePhaseId[] = [
		'moe-split',
		'moe-up',
		'moe-act',
		'moe-down',
		'moe-all-reduce',
		'moe-combine'
	];
	const idx = $derived(STAGES.indexOf(stage));
	const seg = (i: number) => (idx > i ? 1 : idx < i ? 0 : progress);

	const splitP = $derived(seg(0));
	const upP = $derived(seg(1));
	const actP = $derived(seg(2));
	const downP = $derived(seg(3));
	const reduceP = $derived(seg(4));
	const combineP = $derived(seg(5));

	const cuts = $derived(Array.from({ length: tp - 1 }, (_, i) => (i + 1) * mp));
	const labels = $derived(
		Array.from({ length: tp }, (_, r) => `rank ${r} · ${r * mp}–${(r + 1) * mp - 1}`)
	);
	const topk = $derived(trace.topkIdx.map((ix, i) => `t${i}→${ix.join('/')}`).join(' · '));

	// ── 合并行只取专家 E 分到的 token（与 Z 的 [t × d] 对齐）──
	const tok = $derived(busiest.tokens);
	const gE = $derived(tok.map((tt) => [trace.g[tt][e]]));
	const contrib = $derived(
		tok.map((tt, i) => busiest.O[i].map((v) => trace.g[tt][e] * v))
	);
	const sharedTok = $derived(tok.map((tt) => trace.sharedOut[tt]));
	const partialTok = $derived(
		contrib.map((row, i) => row.map((v, d) => v + sharedTok[i][d]))
	);

</script>

<div class="moe-one">
	<div class="hdr">
		<span>专家 <b>E{e}</b> · {t} 个 token · 中间维 {cfg.moe_intermediate} 切成 {tp} 段（每卡 {mp} 维）</span>
		<span class="dim">路由 top-k 已完成：{topk}</span>
	</div>

	<div class="split-strip">
		<ShardMatrix
			title={`W_up^(E${e})`}
			data={trace.weights.experts[e].Wup}
			shape={[cfg.d_model, cfg.moe_intermediate]}
			axis="col"
			{cuts}
			{labels}
			{focus}
			cellSize={20}
			note="列切（虚线 = 切分位置）"
			progress={splitP}
		/>
		<ShardMatrix
			title={`W_down^(E${e})`}
			data={trace.weights.experts[e].Wdown}
			shape={[cfg.moe_intermediate, cfg.d_model]}
			axis="row"
			{cuts}
			{labels}
			{focus}
			cellSize={20}
			note="行切（虚线 = 切分位置）"
			progress={splitP}
		/>
	</div>

	<div class="scroll">
		<div class="diagram">
			<!-- 单份输入 X -->
			<FlowMat
				title="X"
				data={busiest.X}
				shape={[t, cfg.d_model]}
				shapeText={`(${t}, ${cfg.d_model})`}
				note={`E${e} 的 token`}
				cellSize={22}
			/>

			<div class="bar copy" title="copy：把 X 复制到每张卡">copy</div>

			<!-- 每个 rank 一条 lane：只画矩阵（W_up[r] 在 XA_r 正上方，W_down[r] 在 Y_rB_r 正上方） -->
			<div class="lanes">
				{#each trace.ranks as r (r.rank)}
					{@const sh = r.expertShards[e]}
					<div class="lane" class:dim={focus !== null && focus !== r.rank}>
						<span class="rk" style={`--c:${rankColor(r.rank)}`}>rank {r.rank}</span>
						<MatmulMini
							a={{ name: 'X', data: busiest.X, shape: [t, cfg.d_model] }}
							b={{
								name: `W_up[${r.rank}]`,
								data: sh.Wup,
								shape: [cfg.d_model, mp],
								note: `列 ${r.rank * mp}–${(r.rank + 1) * mp - 1}`
							}}
							out={{ name: `XA_${r.rank}`, data: sh.U, shape: [t, mp] }}
							progress={upP}
							bReveal={splitP}
							cellSize={22}
						/>
						<span class="op-arrow"><span class="op-label">GELU</span>→</span>
						<MatmulMini
							a={{ name: `Y_${r.rank}`, data: sh.H, shape: [t, mp] }}
							b={{
								name: `W_down[${r.rank}]`,
								data: sh.Wdown,
								shape: [mp, cfg.d_model],
								note: `行 ${r.rank * mp}–${(r.rank + 1) * mp - 1}`
							}}
							out={{ name: `Y_${r.rank}B_${r.rank}`, data: sh.partial, shape: [t, cfg.d_model] }}
							progress={downP}
							aReveal={actP}
							bReveal={splitP}
							cellSize={22}
						/>
					</div>
				{/each}
			</div>

			<!-- all-reduce：各卡部分和直接放在 Z 左边 -->
			<div class="ar-inline">
				<div class="ar-terms">
					{#each trace.ranks as r, i (r.rank)}
						<FlowMat
							title={`Z_${r.rank}`}
							data={r.expertShards[e].partial}
							shape={[t, cfg.d_model]}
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
				title="Z"
				data={busiest.O}
				shape={[t, cfg.d_model]}
				shapeText={`(${t}, ${cfg.d_model})`}
				note="Z = Σ Z_r"
				reveal={reduceP}
				cellSize={24}
			/>
		</div>
	</div>

	<div class="annot">
		<span class="red">列切：W_up = [W_up[0] … W_up[{tp - 1}]]</span>
		<span class="red">行切：W_down = [W_down[0]; …; W_down[{tp - 1}]]</span>
	</div>

	<!-- MoE 合并：只画 E 分到的 t 个 token，与 Z 的 [t × d] 对齐 -->
	<div class="combine" class:on={stage === 'moe-combine'}>
		<span class="ctitle">合并（这 {t} 个 token）：</span>
		<FlowMat
			title={`Z^(E${e})`}
			data={busiest.O}
			shape={[t, cfg.d_model]}
			shapeText={`(${t}, ${cfg.d_model})`}
			reveal={1}
			cellSize={20}
		/>
		<span class="op">⊙</span>
		<FlowMat
			title={`g_E${e}`}
			data={gE}
			shape={[t, 1]}
			shapeText={`(${t}, 1)`}
			note="门控权重"
			reveal={combineP}
			cellSize={20}
		/>
		<span class="op">=</span>
		<FlowMat
			title={`E${e} 贡献`}
			data={contrib}
			shape={[t, cfg.d_model]}
			shapeText={`(${t}, ${cfg.d_model})`}
			reveal={combineP}
			cellSize={20}
		/>
		<span class="op">+</span>
		<FlowMat
			title="shared"
			data={sharedTok}
			shape={[t, cfg.d_model]}
			shapeText={`(${t}, ${cfg.d_model})`}
			note="共享专家（这 t 个 token）"
			reveal={combineP}
			cellSize={20}
		/>
		<span class="op">=</span>
		<FlowMat
			title="部分输出"
			data={partialTok}
			shape={[t, cfg.d_model]}
			shapeText={`(${t}, ${cfg.d_model})`}
			note="另一个 top-k 专家未画"
			reveal={combineP}
			cellSize={20}
		/>
	</div>

	<div class="note">
		合并行只画专家 E{e} 分到的 <b>{t}</b> 个 token（与 Z 的 [{t} × {cfg.d_model}] 对齐）。
		每个 token 还有另一个 top-k 专家；全序列的 <code>y [4 × 4]</code> 是所有专家贡献之和。
	</div>

	<div class="note">
		TP 切的是<b>每个专家的中间维</b>：每卡仍有全部 token、全部专家，只是中间通道变窄；
		EP 才是把专家本身分到不同卡上（需要 token A2A）。二者可叠加：<code>moe_tp_size × ep_size = tp_size</code>。
	</div>
</div>

<style>
	.moe-one {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
	}
	.hdr {
		display: flex;
		flex-wrap: wrap;
		gap: 0.35rem 1rem;
		font-size: 0.7rem;
		color: #475569;
	}
	.dim {
		color: #94a3b8;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.62rem;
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
		gap: 0.5rem;
		width: max-content;
	}
	.lane.dim {
		opacity: 0.4;
	}
	.rk {
		flex: 0 0 3.2rem;
		align-self: center;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.58rem;
		font-weight: 700;
		color: var(--c);
	}
	.arr,
	.op {
		flex: 0 0 auto;
		align-self: center;
		color: #94a3b8;
		font-size: 0.72rem;
	}
	.op-arrow {
		position: relative;
		flex: 0 0 auto;
		align-self: center;
		color: #94a3b8;
		font-size: 0.72rem;
		line-height: 1;
	}
	.op-label {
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
	.bar.copy {
		background: #86efac;
		color: #14532d;
	}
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
	.combine {
		display: flex;
		align-items: center;
		flex-wrap: nowrap;
		gap: 0.45rem;
		padding-top: 0.4rem;
		border-top: 1px dashed #e2e8f0;
		overflow-x: auto;
		opacity: 0.55;
	}
	.combine.on {
		opacity: 1;
	}
	.ctitle {
		font-size: 0.64rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.note {
		font-size: 0.68rem;
		line-height: 1.6;
		color: #64748b;
		background: #f8fafc;
		border-radius: 0.5rem;
		padding: 0.45rem 0.6rem;
	}
	.note code {
		font-size: 0.62rem;
		color: #4338ca;
	}
</style>
