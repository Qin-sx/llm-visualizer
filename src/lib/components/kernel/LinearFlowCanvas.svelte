<script lang="ts">
	/**
	 * 对比页 · 下侧 Linear 画布：**矩阵形式**——和 MHA 差不多，但乘法顺序变了、
	 * softmax 换成核函数 φ。
	 *
	 *   K(8×2) ──φ+转置──▶ φ(K)ᵀ(左) · V(上) · Y(右下)      ← 先乘 KV
	 *                            →再乘 φ(Q)→
	 *   Q(8×2) ──φ──▶ φ(Q)(左) · Y(上) · O(右下)            ← 再乘 Q
	 *
	 * K / Q 直接放在各自 matmul 的左操作数旁边（φ 变换箭头画在中间），
	 * φ(K)ᵀ / φ(Q) 只保留 matmul 里的一份；V 是 matmul1 的上操作数（不过 φ）。
	 * MHA 是先 Q·Kᵀ（N×N）再 ×V；Linear 先 φ(K)ᵀ·V（d×d 恒定）再 ×φ(Q)——结合律
	 * 把乘法顺序换过来，中间量从 N×N 变成恒定大小的 Y。Y 是全量累加（演示乘法顺序用），
	 * 因果由递推形式保证（= GDN 页的状态）。
	 *
	 * 阶段只改变各矩阵的**揭示进度**：
	 *   phi 阶段 → φ(Q) / φ(K)ᵀ 操作数逐格出现（过核函数）；
	 *   kv 阶段 → Y 逐格揭示；qy 阶段 → O 逐格揭示。
	 */
	import FlowMat from '$lib/components/common/FlowMat.svelte';
	import MatmulMini from '$lib/components/common/MatmulMini.svelte';
	import { linearStateElems, type LinearTrace } from '$lib/kernels/linear';
	import type { LinearPhaseId } from '$lib/kernels/linearProgram';

	let {
		trace,
		stage,
		progress
	}: {
		trace: LinearTrace;
		stage: LinearPhaseId;
		progress: number;
	} = $props();

	const N = $derived(trace.cfg.N);
	const d = $derived(trace.cfg.d);

	const STAGES: LinearPhaseId[] = ['phi', 'kv', 'qy'];
	const idx = $derived(STAGES.indexOf(stage));
	const seg = (i: number) => (idx > i ? 1 : idx < i ? 0 : progress);
	const phiP = $derived(seg(0));
	const kvP = $derived(seg(1));
	const qyP = $derived(seg(2));

	const stateElems = $derived(linearStateElems(trace.cfg));
</script>

<div class="lin">
	<div class="legend">
		MHA 是先 <b>Q·Kᵀ</b>（6×6）再 ×V；Linear <b>乘法顺序变了</b>：先 φ(K)ᵀ·V（2×2 恒定）
		再 φ(Q)·Y；<b>softmax 换成核函数 φ</b>（Q/K 过 φ，V 不变）。
		<span class="phi-formula">
			当前 φ：
			{#if trace.cfg.phi === 'identity'}
				φ(x) = x（identity，过 φ 数值不变——最简核，无 softmax 无归一化）
			{:else}
				φ(x) = x+1（x &gt; 0）/ eˣ（x ≤ 0）（elu+1，非负核）
			{/if}
		</span>
		Y 是<b>全量累加</b>（演示乘法顺序用）；因果由递推保证——y_t 只读 s≤t，就是 GDN 页的状态形式。
	</div>

	<div class="scroll">
		<div class="chain">
			<!-- 先乘 KV：K ─φ+转置→ φ(K)ᵀ（左操作数） · V（上，不过 φ） · Y（右下） -->
			<div class="mm-block">
				<FlowMat title="K" data={trace.K} shape={[N, d]} shapeText={`(${N}, ${d})`} cellSize={20} reveal={1} />
				<span class="arr labeled"><span class="alabel">φ + 转置</span>→</span>
				<MatmulMini
					a={{
						name: 'φ(K)ᵀ',
						data: trace.phiKt,
						shape: [d, N],
						note: '← K 过 φ 再转置'
					}}
					b={{
						name: 'V',
						data: trace.V,
						shape: [N, d],
						note: '← V（φ 不作用）'
					}}
					out={{
						name: 'Y = φ(K)ᵀ·V',
						data: trace.Y,
						shape: [d, d],
						note: `d×d 恒定（= 递推里的状态）`
					}}
					progress={kvP}
					aReveal={phiP}
					bReveal={1}
					cellSize={20}
				/>
			</div>

			<span class="arr labeled chain-arr"><span class="alabel">再乘 φ(Q)</span>→</span>

			<!-- 再乘 Q：Q ─φ→ φ(Q)（左操作数） · Y（上，← 上一步） · O（右下） -->
			<div class="mm-block">
				<FlowMat title="Q" data={trace.Q} shape={[N, d]} shapeText={`(${N}, ${d})`} cellSize={20} reveal={1} />
				<span class="arr labeled"><span class="alabel">φ</span>→</span>
				<MatmulMini
					a={{
						name: 'φ(Q)',
						data: trace.phiQ,
						shape: [N, d],
						note: '← Q 过 φ'
					}}
					b={{
						name: 'Y',
						data: trace.Y,
						shape: [d, d],
						note: '← 上一步的 φ(K)ᵀ·V'
					}}
					out={{
						name: 'O = φ(Q)·Y',
						data: trace.Olin,
						shape: [N, d],
						note: '输出；softmax 已被 φ 替换'
					}}
					progress={qyP}
					aReveal={phiP}
					bReveal={kvP}
					cellSize={20}
				/>
			</div>
		</div>
	</div>

	<div class="ledger">
		<span class="led-label">状态元素 = d² = <b>{stateElems}</b>（Y 恒定，不随序列涨；MHA 的中间量是 6×6）</span>
		<div class="ledbar"><div class="ledfill fixed" style={`width:100%`}></div></div>
	</div>
</div>

<style>
	.lin {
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
	.phi-formula {
		display: block;
		color: #4338ca;
		background: #eef2ff;
		border-radius: 0.3rem;
		padding: 0.1rem 0.35rem;
		margin: 0.15rem 0;
		width: fit-content;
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
	.mm-block {
		display: flex;
		align-items: flex-end;
		gap: 0.4rem;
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
	/*
	 * matmul 块里的 φ 变换箭头（K→φ(K)ᵀ / Q→φ(Q)）：对齐左操作数 K/Q 的网格中心
	 * （160px 网格，中心距块底 80px）——箭头从 K/Q 指向 matmul 的左操作数。
	 */
	.mm-block .arr.labeled {
		align-self: flex-end;
		margin: 0 0.15rem 80px;
	}
	/*
	 * 主链两个 matmul 块之间的"再乘 φ(Q)"箭头：从 matmul1 底排的 Y
	 * （40px 网格，中心距底 20px）指向 matmul2——对齐 Y 行。
	 */
	.chain-arr {
		align-self: flex-end;
		margin: 0 0.4rem 20px;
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
