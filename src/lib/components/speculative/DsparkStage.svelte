<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import type { Rung } from '$lib/mtp/lineage';
	import BaseCols from './BaseCols.svelte';

	/**
	 * DSpark 的专用图。
	 *
	 * 骨架和 DFlash 一样（① 主模型 + ② 起草模块 + 右侧位置），但这一站有三处自己的东西：
	 *   ① 起草器不是「一次前向硬出整块」，而是独立的 3 层小模型，块内所有位置互相看得见；
	 *   ② 出分布之后还有一道 Markov 低秩修正：用前一个槽位定下来的词，把这一格的分布再挪一点；
	 *   ③ 每格自带 confidence，低于阈值的位置直接不送验 —— 所以 5 个位置只验前 4 个。
	 *
	 * 动画按「落词 → Markov 修正 → 自评 → 送验」四拍走，与其它站一样是逐步长出来的。
	 */
	let { rung, phase, progress = 0 }: { rung: Rung; phase: MtpPhase; progress?: number } = $props();

	const ORDER = ['in', 'draft', 'verify', 'gain'];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));
	const b = $derived(Math.max(0, Math.min(1, progress)));
	const ramp = (t: number, span = 0.12) => Math.max(0, Math.min(1, (b - t) / span));
	/** 只在起草段按进度长，其余段直接给终值 */
	const at = (t: number, span = 0.1) => (idx < 1 ? 0 : idx > 1 ? 1 : ramp(t, span));
	const rev = (stage: number, dep: number, span = 0.14) =>
		idx > stage ? 1 : idx < stage ? 0.45 : 0.55 + 0.45 * ramp(dep, span);

	const WORDS = ['更快', '生成', '完成', '然后', '就'];
	const CONF = [1, 0.97, 0.93, 0.71, 0.35];
	const TAU = 0.5;

	const TX0 = 632;
	const TW = 100;
	const TG = 10;
	const TY = 78;
	const TH = 52;
	const sx = (i: number) => TX0 + i * (TW + TG);

	/** 起草的四拍：落词 → Markov 修正 → 自评 → 送验 */
	const fillAt = (i: number) => 0.1 + i * 0.07;
	const mkAt = (i: number) => 0.44 + i * 0.045;
	const confAt = (i: number) => 0.6 + i * 0.04;
	const sendAt = 0.9;

	/** 起草器里三层逐层亮 */
	const layOn = (i: number) => at(0.04 + i * 0.055, 0.08);
	const kvOn = () => at(0.36, 0.12);

	const COLS = [
		{
			title: '② DSpark drafter（深度 1）',
			sub: '独立 3 层小模型，块内并行',
			inWord: '更快 + ▨×4',
			hFrom: 'h 回灌（kv_from_hidden）',
			outWord: '5 个位置',
			outLabel: '一次前向 · 块内互看'
		}
	];
</script>

{#snippet mod(cx: number, y0: number, y1: number, w: number, col: number)}
	<g>
		<rect x={cx - w / 2} y={y0} width={w} height={y1 - y0} rx="9" class="own" />
		<text x={cx} y={y0 + 15} class="own-t">独立起草器 · 3 层（另一套权重）</text>
		{#each ['L1 · 块内互看', 'L2 · 块内互看', 'L3 · 出 5 个位置的分布'] as row, i (row)}
			<rect x={cx - w / 2 + 10} y={y0 + 22 + i * 13} width={w - 20} height="10" rx="3" class="mb" />
			<rect
				x={cx - w / 2 + 10}
				y={y0 + 22 + i * 13}
				width={(w - 20) * layOn(i)}
				height="10"
				rx="3"
				class="mb-f"
			/>
			<text x={cx} y={y0 + 30 + i * 13} class="mk-s" style="opacity:{0.4 + 0.6 * layOn(i)}">{row}</text>
		{/each}
		<rect
			x={cx - w / 2 + 10}
			y={y0 + 63}
			width={w - 20}
			height="24"
			rx="5"
			class="mkov"
			style="opacity:{0.3 + 0.7 * kvOn()}"
		/>
		<text x={cx} y={y0 + 74} class="mko" style="opacity:{0.35 + 0.65 * kvOn()}">
			＋ Markov 头：用前一个词修正 ℓ
		</text>
		<text x={cx} y={y0 + 84} class="mko-s" style="opacity:{0.35 + 0.65 * kvOn()}">
			ℓᵢ = ℓᵢᵇ + W₂W₁e(t̃ᵢ₋₁)
		</text>
	</g>
{/snippet}

<svg
	viewBox="0 0 1200 588"
	class="ds"
	role="img"
	aria-label="DSpark：主模型 + 独立三层起草器 + Markov 修正 + confidence 截断"
>
	<defs>
		<marker id="dsAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
		<marker id="dsArA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4" markerHeight="4" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#d97706" />
		</marker>
	</defs>

	<BaseCols
		mainTitle="① 主模型（深度 0）"
		mainSub="前缀一次过主干，把 h 留给起草器"
		mainIn="大模型"
		mainWord="更快"
		mainTrunk={['主干网络', '一次前向', '每个位置一份 h']}
		cols={COLS}
		moduleBody={mod}
		feed={false}
	/>

	<!-- ===== 右侧上：5 个位置，逐格落词 + 逐格自评 ===== -->
	<g>
		<path d="M536,97 H624" class="wire" marker-end="url(#dsAr)" />
		<text x={TX0} y="16" class="cap" style="opacity:{at(0.02, 0.06)}">
			一次前向同时出 5 个位置：第 1 个是 bonus（主干给的），后 4 个是草稿
		</text>
		<text x={TX0} y="34" class="cap am" style="opacity:{at(0.4, 0.1)}">
			琥珀弧线 = 前一格定下的词喂进来，把这一格的分布挪一点（Markov 头）
		</text>

		{#each WORDS as wd, i (wd)}
			{@const f = at(fillAt(i), 0.12)}
			{@const c = at(confAt(i), 0.1)}
			<g>
				<rect x={sx(i)} y={TY} width={TW} height={TH} rx="9" class="slot mask" style="opacity:{1 - f}" />
				<text x={sx(i) + TW / 2} y={TY + 34} class="mk" style="opacity:{1 - f}">▨</text>

				<g style="opacity:{f};transform:translateY({(1 - f) * 5}px)">
					<rect
						x={sx(i)}
						y={TY}
						width={TW}
						height={TH}
						rx="9"
						class="slot"
						class:bonus={i === 0}
						class:over={i === 4}
					/>
					<text x={sx(i) + TW / 2} y={TY + 22} class="sw" class:over={i === 4}>{wd}</text>
				</g>

				<g style="opacity:{c}">
					<rect x={sx(i) + 12} y={TY + 30} width={TW - 24} height="6" rx="3" class="cbar" />
					<rect
						x={sx(i) + 12}
						y={TY + 30}
						width={(TW - 24) * CONF[i] * c}
						height="6"
						rx="3"
						class="cbar-f"
						class:low={CONF[i] < TAU}
					/>
					<text x={sx(i) + TW / 2} y={TY + 48} class="cnum" class:low={CONF[i] < TAU}>
						{CONF[i].toFixed(2)}
					</text>
				</g>

				{#if i > 0}
					{@const mk = at(mkAt(i), 0.18)}
					<path
						d={`M${sx(i - 1) + TW / 2},${TY - 4} C${sx(i - 1) + TW / 2},${TY - 26} ${sx(i) + TW / 2},${TY - 26} ${sx(i) + TW / 2},${TY - 6}`}
						class="mkedge"
						pathLength="100"
						stroke-dasharray="100"
						stroke-dashoffset={100 - mk * 100}
						marker-end={mk > 0.92 ? 'url(#dsArA)' : undefined}
					/>
					<rect
						x={sx(i)}
						y={TY}
						width={TW}
						height={TH}
						rx="9"
						class="mkflash"
						style="opacity:{(() => {
							const d = b - mkAt(i);
							if (d < 0 || d > 0.09) return 0;
							return Math.min(1, d / 0.02) * (1 - Math.max(0, (d - 0.03) / 0.06));
						})()}"
					/>
				{/if}
			</g>
		{/each}

		<path d={`M${sx(4) - TG / 2},${TY - 2} V${TY + TH + 2}`} class="cutline" />
		<text x={sx(4) + TW} y={TY + TH + 20} class="cut-t end" style="opacity:{at(0.72, 0.1)}">
			0.35 &lt; 0.50 · 不送验
		</text>

		{#each WORDS as wd, i (wd)}
			<path
				d={`M${sx(i) + TW / 2},${TY + TH + 10} V194`}
				class="wire send"
				class:faint={i === 4}
				style="opacity:{at(sendAt + i * 0.015, 0.08)}"
			/>
		{/each}
	</g>

	<!-- ===== 右侧中：一次验完 ===== -->
	<g>
		<rect x="632" y="196" width="538" height="52" rx="10" class="verify" style="opacity:{rev(2, 0.1)}" />
		<text x="901" y="217" class="vt" style="opacity:{rev(2, 0.16)}">target 一次前向，把整块一起验</text>
		<text x="901" y="234" class="vs" style="opacity:{rev(2, 0.22)}">
			每个位置都能看到「主干在这个位置会写什么」· 只验 confidence 够的那几个
		</text>
		{#each WORDS as wd, i (wd)}
			<text
				x={sx(i) + TW / 2}
				y="268"
				class="ok"
				class:bad={i > 3}
				style="opacity:{idx < 2 ? 0 : idx > 2 ? 1 : ramp(0.16 + i * 0.1, 0.1)}">✓</text
			>
		{/each}
		<g style="opacity:{idx < 2 ? 0 : idx > 2 ? 1 : ramp(0.6, 0.14)}">
			<rect x="700" y="278" width="402" height="22" rx="11" class="res-pill" />
			<text x="901" y="293" class="res">接受 3 个草稿 + 1 个 bonus = 一次前向落地 4 个词</text>
		</g>
	</g>

	<!-- ===== 右侧下：和别人的差别 ===== -->
	<g style="opacity:{rev(3, 0.06)}">
		<rect x="632" y="312" width="538" height="92" rx="10" class="cmp old" />
		<text x="654" y="335" class="ch">MTP / EAGLE 系的链式起草</text>
		<text x="654" y="356" class="cb">第 k 个草稿要等第 k−1 个写好，一次前向只推进一步</text>
		<text x="654" y="376" class="cb bad">γ 从 4 加到 8，起草时间跟着翻倍</text>
	</g>
	<g style="opacity:{rev(3, 0.16)}">
		<rect x="632" y="410" width="538" height="120" rx="10" class="cmp new" />
		<text x="654" y="433" class="ch">DSpark</text>
		<text x="654" y="455" class="cb">块内并行铺 5 个位置，再用 Markov 头按邻居修一遍</text>
		<text x="654" y="476" class="cb">confidence 自评把没把握的位置直接砍掉，不浪费验证</text>
		<text x="654" y="503" class="cb ok">接受率 63.15% · 平均一次接受 3.16 个</text>
	</g>

	<text x="30" y="552" class="note">
		和 DFlash 的区别：DFlash 是一次前向硬出整块、全块都送验；DSpark 多了一个 Markov 头（按前一个词修正后验分布）和一道 confidence 截断。
	</text>
	<text x="30" y="574" class="note">
		和 MTP 的区别：MTP 每个深度换一套模型和一份 KV；DSpark 只有一个独立起草器，起草阶段全程不看 target，验证时才把两边的分布对齐。
	</text>
</svg>

<style>
	.ds {
		width: 100%;
		height: auto;
		display: block;
	}
	text {
		font-family: inherit;
	}
	.own {
		fill: #eef2ff;
		stroke: #6366f1;
		stroke-width: 1.3;
	}
	.own-t {
		font-size: 9px;
		font-weight: 700;
		fill: #4338ca;
		text-anchor: middle;
	}
	.mb {
		fill: #ffffff;
		stroke: #c7d2fe;
		stroke-width: 1;
	}
	.mb-f {
		fill: #c7d2fe;
	}
	.mk-s {
		font-size: 8px;
		fill: #4f46e5;
		text-anchor: middle;
	}
	.mkov {
		fill: #fffbeb;
		stroke: #fcd34d;
		stroke-width: 1;
		stroke-dasharray: 3 2;
	}
	.mko {
		font-size: 8px;
		font-weight: 700;
		fill: #b45309;
		text-anchor: middle;
	}
	.mko-s {
		font-size: 7.5px;
		fill: #d97706;
		text-anchor: middle;
	}
	.wire {
		stroke: #cbd5e1;
		stroke-width: 1.3;
		fill: none;
	}
	.wire.faint {
		opacity: 0.35;
		stroke-dasharray: 3 3;
	}
	.wire.send {
		stroke: #a5b4fc;
	}
	.slot {
		fill: #eef2ff;
		stroke: #6366f1;
		stroke-width: 1.3;
	}
	.slot.mask {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-dasharray: 4 3;
	}
	.slot.bonus {
		fill: #fffbeb;
		stroke: #f59e0b;
	}
	.slot.over {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-dasharray: 4 3;
	}
	.mk {
		font-size: 13px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.sw {
		font-size: 12px;
		font-weight: 700;
		fill: #4338ca;
		text-anchor: middle;
	}
	.sw.over {
		fill: #94a3b8;
	}
	.cap {
		font-size: 9px;
		fill: #94a3b8;
	}
	.cap.am {
		fill: #b45309;
		font-weight: 600;
	}
	.cbar {
		fill: #eef2f7;
	}
	.cbar-f {
		fill: #6366f1;
	}
	.cbar-f.low {
		fill: #cbd5e1;
	}
	.cnum {
		font-size: 8px;
		fill: #4f46e5;
		text-anchor: middle;
	}
	.cnum.low {
		fill: #94a3b8;
	}
	.mkedge {
		fill: none;
		stroke: #d97706;
		stroke-width: 1.5;
		stroke-linecap: round;
	}


	.mkflash {
		fill: none;
		stroke: #f59e0b;
		stroke-width: 2.6;
	}
	.cutline {
		stroke: #ef4444;
		stroke-width: 1.2;
		stroke-dasharray: 3 3;
	}
	.cut-t {
		font-size: 8px;
		fill: #dc2626;
		text-anchor: middle;
	}
	.cut-t.end {
		text-anchor: end;
	}
	.verify {
		fill: #f5f3ff;
		stroke: #a78bfa;
		stroke-width: 1.3;
	}
	.vt {
		font-size: 11px;
		font-weight: 700;
		fill: #6d28d9;
		text-anchor: middle;
	}
	.vs {
		font-size: 8.5px;
		fill: #7c3aed;
		text-anchor: middle;
	}
	.ok {
		font-size: 14px;
		font-weight: 700;
		fill: #10b981;
		text-anchor: middle;
	}
	.ok.bad {
		fill: #cbd5e1;
	}
	.res-pill {
		fill: #ecfdf5;
		stroke: #a7f3d0;
		stroke-width: 1;
	}
	.res {
		font-size: 10px;
		font-weight: 700;
		fill: #047857;
		text-anchor: middle;
	}
	.cmp {
		stroke-width: 1.2;
	}
	.cmp.old {
		fill: #f8fafc;
		stroke: #e2e8f0;
	}
	.cmp.new {
		fill: #f0fdf4;
		stroke: #bbf7d0;
	}
	.ch {
		font-size: 10.5px;
		font-weight: 700;
		fill: #334155;
	}
	.cb {
		font-size: 10px;
		fill: #64748b;
	}
	.cb.bad {
		fill: #b91c1c;
	}
	.cb.ok {
		fill: #047857;
	}
	.note {
		font-size: 10px;
		fill: #94a3b8;
	}
</style>
