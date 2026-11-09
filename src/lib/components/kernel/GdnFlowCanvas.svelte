<script lang="ts">
	/**
	 * 对比页 · GDN（递推形式，**只带 α 衰减**）：φ 核递推 + 遗忘门，简洁版。
	 *
	 *   S̃_t = α_t·S_{t-1}        （遗忘门先衰减旧状态）
	 *   S_t = S̃_t + φ(k_t)v_tᵀ   （φ 核写入，= 经典递推的 writes）
	 *   y_t = φ(q_t)ᵀ·S_t         （φ 核读取）
	 *
	 * 顶部 Q/K/V + φ(Q)/φ(K)ᵀ + α 门控向量；update 分四段：q1 扫 φ(Q) 行 → φq_tᵀ 出现、
	 * q2 扫 φ(K)ᵀ 列 → φk_t 出现、q3 扫 V 行 → v_t 出现（三个输入动画分开），q4 逐 token
	 * 三步（衰减 S̃ → 写 W → 状态 S）；read 阶段出 y_t。
	 *
	 * α 口径镜像主页面 gdn.ts：α_t = exp(−e^(A_log)·softplus(a_t+dt_bias)) ∈ (0,1)。
	 */
	import KernelMatrix from '$lib/components/common/KernelMatrix.svelte';
	import FlowMat from '$lib/components/common/FlowMat.svelte';
	import MatmulMini from '$lib/components/common/MatmulMini.svelte';
	import { linearStateElems, transpose, type LinearTrace } from '$lib/kernels/linear';
	import type { GdnPhaseId } from '$lib/kernels/linearProgram';

	let {
		trace,
		stage,
		progress
	}: {
		trace: LinearTrace;
		stage: GdnPhaseId;
		progress: number;
	} = $props();

	const N = $derived(trace.cfg.N);
	const d = $derived(trace.cfg.d);

	const STAGES: GdnPhaseId[] = ['update', 'read'];
	const idx = $derived(STAGES.indexOf(stage));
	const seg = (i: number) => (idx > i ? 1 : idx < i ? 0 : progress);
	const updateP = $derived(seg(0));
	const readP = $derived(seg(1));

	// update 分四段：q1 扫 φ(Q) → φq_tᵀ；q2 扫 φ(K)ᵀ → φk_t；q3 扫 V → v_t；q4 逐 token 三步。
	// 前三段各 1/6、q4 占 50%——状态链（S̃ → W → S）是重点，放慢看仔细。
	const q = (k: number) =>
		k <= 2 ? Math.min(1, Math.max(0, 6 * updateP - k)) : Math.min(1, Math.max(0, 2 * updateP - 1));
	const q1 = $derived(q(0));
	const q2 = $derived(q(1));
	const q3 = $derived(q(2));
	const q4 = $derived(q(3));

	// 扫框位置：每段只在**自己的时段**亮框
	const hlPos = (p: number) => Math.min(N - 1, Math.floor(p * N));
	const hlRowQ = $derived(stage === 'update' && q1 > 0 && q1 < 1 ? ([hlPos(q1), hlPos(q1)] as [number, number]) : undefined);
	const hlColK = $derived(stage === 'update' && q2 > 0 && q2 < 1 ? [hlPos(q2)] : undefined);
	const hlRowV = $derived(stage === 'update' && q3 > 0 && q3 < 1 ? ([hlPos(q3), hlPos(q3)] as [number, number]) : undefined);
	// α 的框：q4 里每个 token 的**衰减小步**（×α 计算过程）亮对应行
	const curT = $derived(Math.min(N - 1, Math.floor(N * q4)));
	const inDecay = $derived(stage === 'update' && q4 > 0 && q4 < 1 && N * q4 - curT < 1 / 3);
	const hlRowAlpha = $derived(inDecay ? ([curT, curT] as [number, number]) : undefined);

	// 操作数按各自扫框段逐个出现（φq / φk / v 三段互不重叠）
	const phiqReveal = (t: number) => Math.min(1, Math.max(0, N * q1 - t));
	const phikReveal = (t: number) => Math.min(1, Math.max(0, N * q2 - t));
	const vReveal = (t: number) => Math.min(1, Math.max(0, N * q3 - t));
	// q4 段：逐 token 槽内三小步——S̃（衰减）→ W（写）→ S（状态）
	const slotOf = (t: number) => N * q4 - t;
	const dReveal = (t: number) => Math.min(1, Math.max(0, 3 * slotOf(t)));
	const wReveal = (t: number) => Math.min(1, Math.max(0, 3 * slotOf(t) - 1));
	const sReveal = (t: number) => Math.min(1, Math.max(0, 3 * slotOf(t) - 2));
	const yReveal = (t: number) => Math.min(1, Math.max(0, readP * N - t));

	// 操作数切片：φ(k_t) 是 φ(K)ᵀ 的第 t 列（2×1）、v_t / φ(q_t)ᵀ 是行（1×2）
	const phiKtCol = (t: number) => trace.phiKt.map((row) => [row[t]]);
	const vtRow = (t: number) => [trace.V[t]];
	const phiQtRow = (t: number) => [trace.phiQ[t]];
	// 紧凑下标标题
	const SUB = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇'];
	const sub = (t: number) => SUB[t] ?? String(t);

	const stateElems = $derived(linearStateElems(trace.cfg));
	// S_{-1} = 0（t=0 的初始状态；演示 d 恒为 2）
	const ZERO: number[][] = [
		[0, 0],
		[0, 0]
	];
</script>

<div class="gdn">
	<div class="legend">
		GDN 的<b>遗忘门 α</b> 先衰减旧状态，再按 φ 核写入。每列 token 的
		<b>状态链在一行</b>：S<sub>t-1</sub> ─×α<sub>t</sub>→ S̃<sub>t</sub>
		─+W<sub>t</sub>→ S<sub>t</sub>（<b>S̃ = α·S<sub>t-1</sub></b>、
		<b>S = S̃ + W</b>，W<sub>t</sub> = φ(k<sub>t</sub>)v<sub>t</sub>ᵀ），
		读取 y<sub>t</sub> = φ(q<sub>t</sub>)ᵀS<sub>t</sub>。α 口径同模型机制 GDN 页；
		φ 核与上方 Linear 一致（这里是逐 token 递推版）。update 分四段：q1 扫 φ(Q) →
		φq<sub>t</sub>ᵀ、q2 扫 φ(K)ᵀ → φk<sub>t</sub>、q3 扫 V → v<sub>t</sub>（三个输入动画分开），
		q4 逐 token 算 W → 状态链；read 出 y<sub>t</sub>。
	</div>

	<!-- Q/K/V + φ 变换 + α 门控（每列的操作数从这里取） -->
	<div class="inputs">
		<span class="ilabel">同一份随机输入（和上两框一样）+ 门控</span>
		<div class="phi-row">
			<KernelMatrix title="Q" data={trace.Q} shape={[N, d]} cellSize={20} />
			<span class="arr labeled"><span class="alabel">φ</span>→</span>
			<KernelMatrix
				title="φ(Q)"
				data={trace.phiQ}
				shape={[N, d]}
				cellSize={20}
				highlightRows={hlRowQ}
				note="q1：框扫第 t 行 → 下方 φq_tᵀ 出现"
			/>
			<KernelMatrix title="K" data={trace.K} shape={[N, d]} cellSize={20} />
			<span class="arr labeled"><span class="alabel">φ + 转置</span>→</span>
			<KernelMatrix
				title="φ(K)ᵀ"
				data={trace.phiKt}
				shape={[d, N]}
				cellSize={20}
				highlightCols={hlColK}
				note="q2：框扫第 t 列 → 下方 φk_t 出现"
			/>
			<KernelMatrix
				title="V"
				data={trace.V}
				shape={[N, d]}
				cellSize={20}
				highlightRows={hlRowV}
				note="q3：框扫第 t 行 → 下方 v_t 出现"
			/>
			<KernelMatrix
				title="α（遗忘门）"
				data={trace.gdnAlpha.map((a) => [a])}
				shape={[N, 1]}
				cellSize={20}
				highlightRows={hlRowAlpha}
				note="α_t = exp(−e^(A_log)·softplus(a_t+1)) ∈ (0,1)；q4 衰减小步亮对应行"
			/>
		</div>
	</div>

	<div class="scroll">
		<div class="strip">
			{#each trace.gdnStates as st, t (t)}
				<div class="col">
					<!-- 写：φ(k_t) × v_t → W_t（φ 核外积；状态链的 +W 用的就是它） -->
					<div class="row wr">
						<MatmulMini
							a={{ name: `φk${sub(t)}`, data: phiKtCol(t), shape: [d, 1] }}
							b={{ name: `v${sub(t)}`, data: vtRow(t), shape: [1, d] }}
							out={{ name: `W${sub(t)}`, data: trace.gdnWrites[t], shape: [d, d], note: '= φ(k_t)v_tᵀ' }}
							progress={wReveal(t)}
							aReveal={phikReveal(t)}
							bReveal={vReveal(t)}
							cellSize={20}
						/>
					</div>

					<!-- 状态链（一行）：[S_{t-1}] →×α→ S̃ →+W→ S_t
					     S_{t-1} 不重复画：就是上一列的 S_t（紧邻左侧）；第 0 列链首是初始 0 -->
					<div class="row chain">
						{#if t === 0}
							<FlowMat
								title="S₋₁"
								data={ZERO}
								shape={[d, d]}
								shapeText={`(${d}, ${d})`}
								cellSize={20}
								reveal={1}
								note="初始 0"
							/>
						{/if}
						<span class="arr labeled"><span class="alabel">×α{sub(t)} = {trace.gdnAlpha[t].toFixed(2)}</span>→</span>
						<FlowMat
							title={`S̃${sub(t)}`}
							data={trace.gdnDecayed[t]}
							shape={[d, d]}
							shapeText={`(${d}, ${d})`}
							cellSize={20}
							reveal={dReveal(t)}
							note={`S̃ = α·S`}
						/>
						<span class="arr labeled"><span class="alabel">+ W{sub(t)}</span>→</span>
						<FlowMat
							title={`S${sub(t)}`}
							data={st}
							shape={[d, d]}
							shapeText={`(${d}, ${d})`}
							cellSize={20}
							reveal={sReveal(t)}
							note="S = S̃ + W"
						/>
					</div>

					<!-- 读：φ(q_t)ᵀ · S_t → y_t -->
					<div class="row rd">
						<MatmulMini
							a={{ name: `φq${sub(t)}ᵀ`, data: phiQtRow(t), shape: [1, d] }}
							b={{ name: `S${sub(t)}`, data: st, shape: [d, d], note: '← 状态链的 S_t' }}
							out={{ name: `y${sub(t)}`, data: trace.gdnYs[t], shape: [1, d], note: '= φ(q_t)ᵀS' }}
							progress={yReveal(t)}
							aReveal={phiqReveal(t)}
							bReveal={sReveal(t)}
							cellSize={20}
						/>
					</div>

					<span class="tidx">{t}</span>
				</div>
			{/each}
		</div>
	</div>

	<div class="ledger">
		<span class="led-label">状态元素 = d² = <b>{stateElems}</b>（恒定，不随序列涨；α 衰减后 φ 核写入）</span>
		<div class="ledbar"><div class="ledfill fixed" style={`width:100%`}></div></div>
	</div>
</div>

<style>
	.gdn {
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
	}
	.legend {
		font-size: 0.66rem;
		color: #475569;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		line-height: 1.6;
	}
	.legend b {
		color: #4338ca;
	}
	.inputs {
		display: flex;
		align-items: baseline;
		gap: 0.6rem;
	}
	.ilabel {
		font-size: 0.62rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		white-space: nowrap;
	}
	.phi-row {
		display: flex;
		align-items: flex-end;
		gap: 0.9rem;
		/* α 与 QKV 必须同一行（用户 2026-10-27 反馈：不需要单独一行） */
		flex-wrap: nowrap;
	}
	.scroll {
		overflow-x: auto;
		padding-bottom: 0.2rem;
	}
	.strip {
		display: flex;
		align-items: flex-start;
		gap: 0.35rem;
		width: max-content;
		min-width: 100%;
	}
	.col {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.35rem;
		flex: 0 0 auto;
	}
	.row {
		display: flex;
		align-items: flex-end;
		gap: 0.3rem;
	}
	.arr {
		align-self: center;
		color: #94a3b8;
		font-size: 0.72rem;
		flex: 0 0 auto;
	}
	.arr.labeled {
		position: relative;
		margin: 0 0.15rem;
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
	.tidx {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.55rem;
		color: #94a3b8;
	}
	.ledger {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
		padding-top: 0.3rem;
		border-top: 1px dashed #e2e8f0;
	}
	.led-label {
		font-size: 0.66rem;
		color: #475569;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.led-label b {
		color: #4338ca;
	}
	.ledbar {
		height: 6px;
		border-radius: 999px;
		background: #eef2ff;
		overflow: hidden;
	}
	.ledfill {
		height: 100%;
		background: #4f46e5;
	}
	.ledfill.fixed {
		background: #10b981;
	}
</style>
