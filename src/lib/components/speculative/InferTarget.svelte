<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import { INFER_ORDER } from '$lib/mtp/inferProgram';
	import { ROUNDS, ROUND_AT } from '$lib/mtp/inferDemo';
	import { TF } from '$lib/mtp/cols';

	/**
	 * 第二张图：**target 自己往下走**。
	 *
	 * 和起草图（InferDraft）没有一点共用：这张只讲一件事——
	 * 主模型要 N 个 token，就得老老实实跑 N 次前向，每次把刚采出来的那个词再喂回去。
	 * 所以它是一条从左到右的链：token → 主干 → token → 主干 → token，箭头就是「喂回去」。
	 *
	 * （真正做投机解码时，这 N 次前向被「一次算完整条候选」替代了——那是第 ③ 张图的事。）
	 */
	let {
		phase,
		progress = 0,
		onpick,
		lit = null
	}: { phase: MtpPhase; progress?: number; onpick?: (key: string) => void; lit?: string | null } =
		$props();

	const ORDER: string[] = [...INFER_ORDER];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));
	const roundIdx = $derived(ROUND_AT[Math.min(idx, ROUND_AT.length - 1)] ?? 0);
	const round = $derived(ROUNDS[Math.min(roundIdx, ROUNDS.length - 1)]);

	const b = $derived(Math.max(0, Math.min(1, progress)));
	const ramp = (t: number, span = 0.1) => Math.max(0, Math.min(1, (b - t) / span));
	/** 这一段亮起来的时候才逐格长，离开这一段就定成 1；还没讲到时淡显 */
	const here = $derived(idx === 2 ? 1 : idx > 2 ? 1 : 0);
	const r = (t: number, span = 0.1) => (idx === 2 ? ramp(t, span) : idx > 2 ? 1 : 1);

	/** 还没讲到这一段时整张图淡显（静态），讲到才逐格长 */
	const before = $derived(idx < 2);

	const tok1 = $derived(round.main);
	const tok2 = $derived(round.mainAt[0]);
	const tok3 = $derived(round.mainAt[1]);
	const basePos = $derived(roundIdx === 0 ? 6 : 8);

	// 链路坐标（全部来自 TF）
	const Y = TF.rowY;
	const xTok1 = TF.x0;
	const xArr1 = xTok1 + TF.tokW;
	const xBox1 = xArr1 + TF.arrow;
	const xArr2 = xBox1 + TF.boxW;
	const xTok2 = xArr2 + TF.arrow;
	const xArr3 = xTok2 + TF.tokW;
	const xBox2 = xArr3 + TF.arrow;
	const xArr4 = xBox2 + TF.boxW;
	const xTok3 = xArr4 + TF.arrow;

	const HITS = [
		{ id: 'target', pick: 'target', tip: 'target：主模型自回归往下走，N 个 token = N 次前向', x: 40, y: 20, w: TF.w - 80, h: TF.ih - 40 }
	];
</script>

<svg
	viewBox={`0 0 ${TF.w} ${TF.ih}`}
	class="infer infer-target"
	role="img"
	aria-label="target：主模型自回归地产生 N 个 token，每个 token 需要一次前向"
>
	<defs>
		<marker id="tAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
		<marker id="tArB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#2563eb" />
		</marker>
	</defs>

	<g style="opacity:{before ? 0.2 : 1}">
	<!-- 这张图只画「当前这一轮」：轮次一换，链上的词整条换掉 -->
	<g style="opacity:{r(0.0, 0.16)}">
		<rect x={TF.x0 - 16} y={14} width={122} height={22} rx="11" class="rb" />
		<text x={TF.x0 + 45} y={29} class="rb-t">第 {roundIdx + 1} 轮 / 共 {ROUNDS.length} 轮</text>
	</g>

	<!-- 已落地的那一格（输入） -->
	<g style="opacity:{r(0.02, 0.16)}">
		<rect x={xTok1} y={Y} width={TF.tokW} height={TF.tokH} rx="8" class="tk done" />
		<text x={xTok1 + TF.tokW / 2} y={Y + TF.tokH / 2 + 5} class="tk-t">{tok1}</text>
		<text x={xTok1 + TF.tokW / 2} y={Y - 8} class="cap">上一轮已落地</text>
	</g>

	<!-- 第 1 次前向 -->
	<g style="opacity:{r(0.1, 0.16)}">
		<path d={`M${xArr1 + 2},${Y + TF.tokH / 2} h${TF.arrow - 8}`} class="lk" pathLength="1" style="stroke-dasharray:1;stroke-dashoffset:{1 - r(0.1, 0.12)}" marker-end="url(#tAr)" />
		<rect x={xBox1} y={Y - 5} width={TF.boxW} height={TF.boxH} rx="10" class="mdl" />
		<text x={xBox1 + TF.boxW / 2} y={Y + TF.boxH / 2 + 1} class="mdl-t">主干 · 前向 1</text>
	</g>

	<!-- 第 1 个 token -->
	<g style="opacity:{r(0.26, 0.16)}">
		<path d={`M${xArr2 + 2},${Y + TF.tokH / 2} h${TF.arrow - 8}`} class="lk" pathLength="1" style="stroke-dasharray:1;stroke-dashoffset:{1 - r(0.26, 0.12)}" marker-end="url(#tAr)" />
		<rect x={xTok2} y={Y} width={TF.tokW} height={TF.tokH} rx="8" class="tk out" />
		<text x={xTok2 + TF.tokW / 2} y={Y + TF.tokH / 2 + 5} class="tk-t">{tok2}</text>
		<text x={xTok2 + TF.tokW / 2} y={Y - 8} class="cap">第 1 个 token</text>
	</g>

	<!-- 第 2 次前向：输入是上一步的输出（这根箭头就是「自回归」） -->
	<g style="opacity:{r(0.4, 0.16)}">
		<path d={`M${xArr3 + 2},${Y + TF.tokH / 2} h${TF.arrow - 8}`} class="lk back" pathLength="1" style="stroke-dasharray:1;stroke-dashoffset:{1 - r(0.4, 0.12)}" marker-end="url(#tArB)" />
		<rect x={xBox2} y={Y - 5} width={TF.boxW} height={TF.boxH} rx="10" class="mdl" />
		<text x={xBox2 + TF.boxW / 2} y={Y + TF.boxH / 2 + 1} class="mdl-t">主干 · 前向 2</text>
		<text x={xBox2 + TF.boxW / 2} y={Y + TF.boxH + 18} class="cap">输入 = 刚采出来的 {tok2}</text>
	</g>

	<!-- 第 2 个 token -->
	<g style="opacity:{r(0.56, 0.16)}">
		<path d={`M${xArr4 + 2},${Y + TF.tokH / 2} h${TF.arrow - 8}`} class="lk" pathLength="1" style="stroke-dasharray:1;stroke-dashoffset:{1 - r(0.56, 0.12)}" marker-end="url(#tAr)" />
		<rect x={xTok3} y={Y} width={TF.tokW} height={TF.tokH} rx="8" class="tk out" />
		<text x={xTok3 + TF.tokW / 2} y={Y + TF.tokH / 2 + 5} class="tk-t">{tok3}</text>
		<text x={xTok3 + TF.tokW / 2} y={Y - 8} class="cap">第 2 个 token</text>
	</g>

	<!-- 右侧的账 -->
	<g style="opacity:{r(0.66, 0.2)}">
		<text x={TF.cntX} y={Y + 4} class="big">N = 2</text>
		<text x={TF.cntX} y={Y + 28} class="cap-strong">个 token</text>
		<text x={TF.cntX} y={Y + 56} class="big2">2 次前向</text>
		<text x={TF.cntX} y={Y + 78} class="cap">tokens / forward = 1</text>
	</g>

	<!-- 两句说明 -->
	<g style="opacity:{r(0.78, 0.18)}">
		<text x={TF.x0} y={TF.noteY} class="note">
			自回归的代价：每多要 1 个 token，就得把整条序列再前向一次——N 个 token 就是 N 次前向，时间随 N 线性增长。
		</text>
		<text x={TF.x0} y={TF.noteY2} class="note dim">
			对照第 ① 张图：MTP 头在同一个 2 次前向里就顺带给出了 2 个候选，剩下的问题只是「这些候选对不对」。
		</text>
	</g>

	</g>

	<!-- 可点区域 -->
	<g class="hits">
		{#each HITS as h (h.id)}
			<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
			<rect
				x={h.x}
				y={h.y}
				width={h.w}
				height={h.h}
				rx="14"
				class="hit"
				class:lit={lit === h.pick}
				role="button"
				tabindex="0"
				aria-label={h.tip}
				onclick={() => onpick?.(h.pick)}
				onkeydown={(e) => {
					if (e.key === 'Enter' || e.key === ' ') {
						e.preventDefault();
						onpick?.(h.pick);
					}
				}}
			>
				<title>{h.tip}</title>
			</rect>
		{/each}
	</g>
</svg>

<style>
	.tk {
		fill: #ffffff;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.tk.done {
		fill: #f1f5f9;
		stroke: #94a3b8;
	}
	.tk.out {
		fill: #eef2ff;
		stroke: #6366f1;
	}
	.tk-t {
		font-size: 15px;
		fill: #1e293b;
		text-anchor: middle;
		font-weight: 600;
	}
	.cap {
		font-size: 10.5px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.rb {
		fill: #eef2ff;
		stroke: #c7d2fe;
		stroke-width: 1.1;
	}
	.rb-t {
		font-size: 10.5px;
		fill: #4338ca;
		font-weight: 700;
		text-anchor: middle;
	}
	.cap-strong {
		font-size: 11px;
		fill: #475569;
		text-anchor: middle;
	}
	.mdl {
		fill: #eef2ff;
		stroke: #a5b4fc;
		stroke-width: 1.3;
	}
	.mdl-t {
		font-size: 12.5px;
		font-weight: 700;
		fill: #4338ca;
		text-anchor: middle;
	}
	.lk {
		fill: none;
		stroke: #94a3b8;
		stroke-width: 1.4;
	}
	.lk.back {
		stroke: #2563eb;
		stroke-width: 1.6;
	}
	.big {
		font-size: 22px;
		font-weight: 700;
		fill: #4338ca;
		text-anchor: middle;
	}
	.big2 {
		font-size: 15px;
		font-weight: 700;
		fill: #b91c1c;
		text-anchor: middle;
	}
	.note {
		font-size: 11.5px;
		fill: #475569;
	}
	.note.dim {
		fill: #94a3b8;
	}
	.hit {
		fill: transparent;
		stroke: transparent;
		stroke-width: 2;
		cursor: pointer;
	}
	.hit:hover,
	.hit:focus-visible {
		fill: rgba(79, 70, 229, 0.035);
		stroke: #c7d2fe;
		outline: none;
	}
	.hit.lit {
		fill: rgba(79, 70, 229, 0.03);
		stroke: #4f46e5;
	}
</style>
