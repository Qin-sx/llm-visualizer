<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import type { Rung } from '$lib/mtp/lineage';
	import BaseCols from './BaseCols.svelte';
	import { R } from '$lib/mtp/cols';

	/**
	 * DFlash 的专用图。
	 *
	 * 骨架还是 ① 主模型 + ② 起草模块，但这一站的模块有两处不一样：
	 *   ① 条件不是「最后一个 h + 一个词」，而是 target 的**多层 context 特征**（摊平成一串）；
	 *   ② 模块内部是 block-diffusion 头，但**只跑一次**，一次就把整块 5 个位置同时写出来，
	 *      不是 LLaDA 那种 T 步去噪。
	 * 出完 5 个词，target 一次前向把所有位置一起验。
	 */
	let { rung, phase, progress = 0 }: { rung: Rung; phase: MtpPhase; progress?: number } = $props();

	const ORDER = ['in', 'draft', 'verify', 'gain'];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));
	const b = $derived(Math.max(0, Math.min(1, progress)));

	const ramp = (t: number, span = 0.12) => Math.max(0, Math.min(1, (b - t) / span));
	const rev = (stage: number, dep: number, span = 0.14) =>
		idx > stage ? 1 : idx < stage ? 0.45 : 0.55 + 0.45 * ramp(dep, span);

	const WORDS = ['更快', '生成', '完成', '然后', '就'];
	const TX0 = 632;
	const TW = 100;
	const TG = 10;
	const TY = 58;
	const TH = 38;

	const COLS = [
		{
			title: '② DFlash drafter（深度 1）',
			sub: '轻量块扩散头，一次前向出整块',
			inWord: '更快 + ▨×5',
			hFrom: '',
			outWord: '整块 5 个',
			outLabel: '一次前向 → 5 个分布'
		}
	];
</script>

{#snippet mod(cx: number, y0: number, y1: number, w: number, col: number)}
	<g style="opacity:{rev(1, 0.18)}">
		<rect x={cx - w / 2} y={y0} width={w} height={y1 - y0} rx="9" class="own" />
		<text x={cx} y={y0 + 13} class="own-t">block-diffusion drafter · 5 层</text>
		{#each ['L1', 'L2', 'L3', 'L4', 'L5'] as lay, i (lay)}
			<rect x={cx - 92} y={y0 + 18 + i * 11} width="150" height="8" rx="2.5" class="mb" />
			<text x={cx - 96} y={y0 + 25 + i * 11} class="lay">{lay}</text>
			<text x={cx - 62} y={y0 + 25 + i * 11} class="lay-s">块内双向</text>
			<!-- 每层都有目标特征注入进来的 K/V -->
			<circle cx={cx + 66} cy={y0 + 22 + i * 11} r="2.6" class="kvdot" />
			<path d={`M${cx + 66},${y0 + 22 + i * 11} H${cx + 78}`} class="kvline" />
		{/each}
		<text x={cx + 88} y={y0 + 42} class="kv-lbl">K/V</text>
		<text x={cx} y={y0 + 86} class="own-s">一次前向出整块 · 不是 T 步去噪</text>
	</g>
{/snippet}

<svg
	viewBox="0 -92 1200 580"
	class="df"
	role="img"
	aria-label="DFlash：主模型 + 一次出整块的块扩散起草器"
>
	<defs>
		<marker id="dfAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
	</defs>

	<!-- ===== 顶部：target 特征怎么来，又怎么注入 ===== -->
	<g style="opacity:{rev(1, 0.02)}">
		<text x="30" y="-72" class="fs-h">target 侧：从主干里抽 5 层 h，融合成一个 d 维特征</text>
		<path d={`M40,${R.trunk.y + R.trunk.h / 2} H18 V-20 H105 V-30`} class="ext" marker-end="url(#dfArB)" />
		<text x="24" y="-6" class="ext-lbl">从主干抽 5 层 h</text>
		<rect x="30" y="-60" width="150" height="32" rx="7" class="fx" />
		<text x="105" y="-47" class="fx-t">主干第 2 层 … 倒数第 3 层</text>
		<text x="105" y="-36" class="fx-s">均匀取 5 层，每层一个 h</text>
		<path d="M184,-44 H204" class="fxl" marker-end="url(#dfAr)" />
		<rect x="206" y="-60" width="52" height="32" rx="7" class="fx" />
		<text x="232" y="-41" class="fx-t">拼接</text>
		<path d="M262,-44 H282" class="fxl" marker-end="url(#dfAr)" />
		<rect x="284" y="-60" width="58" height="32" rx="7" class="fx" />
		<text x="313" y="-41" class="fx-t">W_c</text>
		<path d="M346,-44 H366" class="fxl" marker-end="url(#dfAr)" />
		<rect x="368" y="-60" width="80" height="32" rx="7" class="fx" />
		<text x="408" y="-41" class="fx-t">RMSNorm</text>
		<path d="M452,-44 H472" class="fxl" marker-end="url(#dfAr)" />
		<rect x="474" y="-60" width="72" height="32" rx="7" class="fx key" />
		<text x="510" y="-41" class="fx-t key">H_t</text>
		<!-- 从 H_t 绕到起草器右侧，注入每一层的 K/V -->
		<path d="M550,-44 H594 V212 H582" class="inj" marker-end="url(#dfArB)" />
		<text x="604" y="40" class="inj-lbl">注入每一层的</text>
		<text x="604" y="52" class="inj-lbl">K / V</text>
	</g>

	<BaseCols
		mainTitle="① 主模型（深度 0）"
		mainSub="前缀一次过主干，顺便把多层特征留下"
		mainIn="大模型"
		mainWord="更快"
		mainTrunk={['主干网络', '一次前向', '最后几层特征要留下来']}
		cols={COLS}
		moduleBody={mod}
		join="direct"
		hlink={false}
	/>

	<!-- ===== 右侧：5 个位置 + 一次验完 ===== -->
	<g style="opacity:{rev(1, 0.36)}">
		<path d="M536,77 H624" class="wire" marker-end="url(#dfAr)" />
		{#each WORDS as wd, i (wd)}
			<g style="opacity:{rev(1, 0.4 + i * 0.05)}">
				<rect x={TX0 + i * (TW + TG)} y={TY} width={TW} height={TH} rx="9" class="slot" />
				<text x={TX0 + i * (TW + TG) + TW / 2} y={TY + 22} class="sw">{wd}</text>
				<text x={TX0 + i * (TW + TG) + TW / 2} y={TY + 33} class="sp">位置 {4 + i}</text>
			</g>
		{/each}
		<text x={TX0} y={TY + 58} class="cap">
			5 个位置各自出一个分布、同时采样（块首那个词是上一轮验过的 bonus）
		</text>
	</g>

	<g style="opacity:{rev(2, 0.45)}">
		<rect x="632" y="150" width="538" height="56" rx="10" class="verify" />
		<text x="901" y="172" class="vt">target 一次前向，把 5 个位置一起验</text>
		<text x="901" y="190" class="vs">每个位置都能看到「主干在这个位置会写什么」</text>
		{#each WORDS as wd, i (wd)}
			<path d={`M${TX0 + i * (TW + TG) + TW / 2},${TY + TH} V148`} class="wire" />
			<g style="opacity:{rev(2, 0.5 + i * 0.05)}">
				<text x={TX0 + i * (TW + TG) + TW / 2} y="222" class="ok">✓</text>
			</g>
		{/each}
		<text x="901" y="242" class="res">5 个词全收 · 整块只花了 1 次验</text>
	</g>

	<!-- 右侧中段：和链式方法的差别 -->
	<g style="opacity:{rev(2, 0.7)}">
		<rect x="632" y="270" width="538" height="96" rx="10" class="cmp old" />
		<text x="654" y="294" class="ch">EAGLE 系的链式起草</text>
		<text x="654" y="316" class="cb">起草 4 个词要把起草器跑 4 次，每次都得等上一次的词</text>
		<text x="654" y="336" class="cb">块越大，串行越长 —— 起草这一侧先卡住了</text>
		<text x="654" y="356" class="cb bad">γ 从 4 加到 8，起草时间就翻倍</text>
	</g>
	<g style="opacity:{rev(2, 0.78)}">
		<rect x="632" y="380" width="538" height="96" rx="10" class="cmp new" />
		<text x="654" y="404" class="ch">DFlash</text>
		<text x="654" y="426" class="cb">起草那一侧是「一次前向、整块出」，长度几乎不涨时间</text>
		<text x="654" y="446" class="cb">验证侧本来就能并行，两头都并行才有 6× 以上</text>
		<text x="654" y="466" class="cb ok">比 EAGLE-3 再快约 2.5×（ICML 2026）</text>
	</g>

</svg>

<style>
	.df {
		width: 100%;
		height: auto;
		display: block;
	}
	text {
		font-family: inherit;
	}
	.fs-h {
		font-size: 10px;
		font-weight: 700;
		fill: #475569;
	}
	.fx {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-width: 1.1;
	}
	.fx.key {
		fill: #eff6ff;
		stroke: #2563eb;
	}
	.fx-t {
		font-size: 9.5px;
		font-weight: 700;
		fill: #475569;
		text-anchor: middle;
	}
	.fx-t.key {
		fill: #1d4ed8;
	}
	.fx-s {
		font-size: 7.5px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.fxl {
		stroke: #94a3b8;
		stroke-width: 1.1;
		fill: none;
	}
	.inj {
		stroke: #2563eb;
		stroke-width: 1.3;
		fill: none;
		stroke-dasharray: 5 3;
	}
	.inj-lbl {
		font-size: 9px;
		font-weight: 700;
		fill: #1d4ed8;
	}
	.ext {
		stroke: #2563eb;
		stroke-width: 1.3;
		fill: none;
		stroke-dasharray: 4 3;
		opacity: 0.9;
	}
	.ext-lbl {
		font-size: 8.5px;
		font-weight: 700;
		fill: #1d4ed8;
	}
	.lay {
		font-size: 7.5px;
		font-weight: 700;
		fill: #b45309;
	}
	.lay-s {
		font-size: 7px;
		fill: #d97706;
	}
	.kvdot {
		fill: #2563eb;
	}
	.kvline {
		stroke: #2563eb;
		stroke-width: 1.2;
	}
	.kv-lbl {
		font-size: 7.5px;
		font-weight: 700;
		fill: #1d4ed8;
		text-anchor: middle;
	}
	.own {
		fill: #fff7ed;
		stroke: #f59e0b;
		stroke-width: 1.3;
	}
	.own-t {
		font-size: 10px;
		font-weight: 700;
		fill: #b45309;
		text-anchor: middle;
	}
	.own-s {
		font-size: 8.5px;
		fill: #d97706;
		text-anchor: middle;
	}
	.mb {
		fill: #ffffff;
		stroke: #fcd34d;
		stroke-width: 1;
		stroke-dasharray: 3 2;
	}
	.wire {
		stroke: #cbd5e1;
		stroke-width: 1.3;
		fill: none;
	}
	.slot {
		fill: #fffbeb;
		stroke: #f59e0b;
		stroke-width: 1.3;
	}
	.sw {
		font-size: 12px;
		font-weight: 700;
		fill: #b45309;
		text-anchor: middle;
	}
	.sp {
		font-size: 8px;
		fill: #d97706;
		text-anchor: middle;
	}
	.cap {
		font-size: 9px;
		fill: #94a3b8;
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
		font-size: 9px;
		fill: #7c3aed;
		text-anchor: middle;
	}
	.ok {
		font-size: 14px;
		font-weight: 700;
		fill: #10b981;
		text-anchor: middle;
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
</style>
