<script lang="ts">
	/**
	 * 对比页 · 上侧 MHA 画布：**一段横向全链**（全部可见，宽度不够横向滚动）。
	 *
	 *   Kᵀ (上)                       V (上)
	 *   Q (左) · Q·Kᵀ (右下) →×1/√d→ S →softmax→ P · O (右下)
	 *
	 * 主体是各 matmul 块的「左矩阵 + 结果矩阵」：dot 的 Q·Kᵀ 三元组
	 * （右矩阵 Kᵀ 在上、左矩阵 Q 在左、结果 Q·Kᵀ 在右下）与 av 的 P·V 三元组
	 * （V 在上、P 在左、O 在右下）。Q/K/V 不再单独画一行输入条——Q 就是 dot 的
	 * 左矩阵、V 就是 av 的上矩阵。S 拆成「点积 → 缩放」两步，中间矩阵不重复画。
	 *
	 * 阶段只改变各矩阵的**揭示进度**：
	 *   dot 阶段 → Q·Kᵀ 逐格揭示；scale 阶段 → S 逐行揭示；
	 *   softmax 阶段 → P 逐行揭示；av 阶段 → O 逐行揭示。
	 */
	import FlowMat from '$lib/components/common/FlowMat.svelte';
	import MatmulMini from '$lib/components/common/MatmulMini.svelte';
	import { mhaCacheElems, transpose, type LinearTrace } from '$lib/kernels/linear';
	import type { MhaPhaseId } from '$lib/kernels/linearProgram';

	let {
		trace,
		stage,
		progress
	}: {
		trace: LinearTrace;
		stage: MhaPhaseId;
		progress: number;
	} = $props();

	const N = $derived(trace.cfg.N);
	const d = $derived(trace.cfg.d);

	const STAGES: MhaPhaseId[] = ['dot', 'scale', 'softmax', 'av'];
	const idx = $derived(STAGES.indexOf(stage));
	const seg = (i: number) => (idx > i ? 1 : idx < i ? 0 : progress);
	const dotP = $derived(seg(0));
	const scaleP = $derived(seg(1));
	const softmaxP = $derived(seg(2));
	const avP = $derived(seg(3));

	// 账本：随 dot 阶段行揭示增长（每算完一行 = 又多一个 token 的 K/V 进缓存）
	const rowsDone = $derived(Math.min(N, Math.floor(dotP * N)));
	const cacheElems = $derived(mhaCacheElems(trace.cfg, Math.max(0, rowsDone - 1)));
	const cachePct = $derived(rowsDone / N);
</script>

<div class="mha">
	<div class="scroll">
		<div class="chain">
			<!-- dot：Q × Kᵀ → Q·Kᵀ（右矩阵在上、左矩阵在左、结果在右下，不缩放） -->
			<MatmulMini
				a={{ name: 'Q', data: trace.Q, shape: [N, d] }}
				b={{ name: 'Kᵀ', data: transpose(trace.K), shape: [d, N] }}
				out={{ name: 'Q·Kᵀ', data: trace.Sraw, shape: [N, N] }}
				progress={dotP}
				aReveal={1}
				bReveal={1}
				cellSize={20}
			/>

			<!-- scale：×1/√d → S（Q·Kᵀ 只画一次，作为上一步的结果兼本步输入） -->
			<span class="arr labeled"><span class="alabel">× 1/√d = {(1 / Math.sqrt(d)).toFixed(2)}</span>→</span>
			<FlowMat
				title="S"
				data={trace.S}
				shape={[N, N]}
				shapeText={`(${N}, ${N})`}
				cellSize={20}
				reveal={scaleP}
				note="因果：上三角 ∅（−∞）"
			/>

			<!-- softmax：S → P（逐行归一化，行和 = 1） -->
			<span class="arr labeled"><span class="alabel">softmax</span>→</span>

			<!-- av：P × V → O（V 在上、P 在左、O 在右下；P 只画一次） -->
			<div class="avow">
				<div class="avow-v">
					<FlowMat title="V" data={trace.V} shape={[N, d]} shapeText={`(${N}, ${d})`} cellSize={20} reveal={1} />
				</div>
				<div class="avow-p">
					<FlowMat
						title="P"
						data={trace.P}
						shape={[N, N]}
						shapeText={`(${N}, ${N})`}
						cellSize={20}
						reveal={softmaxP}
						note="行和 = 1；掩码位权重 0"
					/>
				</div>
				<div class="avow-o">
					<FlowMat
						title="O = P·V"
						data={trace.O}
						shape={[N, d]}
						shapeText={`(${N}, ${d})`}
						cellSize={20}
						reveal={avP}
						note="凸组合"
					/>
				</div>
			</div>
		</div>
	</div>

	<div class="ledger">
		<span class="led-label">KV cache 元素 = 2d·(t+1) = <b>{cacheElems}</b>（随点积行揭示增长）</span>
		<div class="ledbar"><div class="ledfill grow" style={`width:${cachePct * 100}%`}></div></div>
	</div>
</div>

<style>
	.mha {
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
	}
	.scroll {
		overflow-x: auto;
		padding-bottom: 0.2rem;
	}
	.chain {
		display: flex;
		align-items: flex-end;
		gap: 0.5rem;
		width: max-content;
		min-width: 100%;
	}
	.arr {
		align-self: center;
		color: #94a3b8;
		font-size: 0.72rem;
		flex: 0 0 auto;
	}
	.arr.labeled {
		position: relative;
		/*
		 * 链的交叉轴中心被 avow（V 在上排）撑高了，`align-self: center` 会把箭头
		 * 顶到矩阵上沿。改成 flex-end + 底部留 80px（= 8 行网格 × 20px / 2），
		 * 让箭头和标签落到**两个矩阵的垂直中间**（并行页 softmax 箭头同款手法）。
		 */
		align-self: flex-end;
		margin: 0 0.4rem 80px;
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
	/*
	 * av 的 P·V 三元组：V 在上、P 在左、O 在右下（P 只画一次，充当左操作数）。
	 * 布局同并行页 AttentionFlowCanvas 的 avow：grid 两行两列。
	 */
	.avow {
		display: grid;
		grid-template-columns: auto auto;
		grid-template-areas:
			'. v'
			'p o';
		align-items: end;
		justify-content: start;
		gap: 0.3rem 0.5rem;
	}
	.avow-v {
		grid-area: v;
	}
	.avow-p {
		grid-area: p;
	}
	.avow-o {
		grid-area: o;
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
	.ledfill.grow {
		background: linear-gradient(90deg, #4f46e5, #a5b4fc);
	}
</style>
