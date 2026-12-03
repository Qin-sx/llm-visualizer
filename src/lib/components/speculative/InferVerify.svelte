<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import { INFER_ORDER } from '$lib/mtp/inferProgram';
	import { ROUNDS, ROUND_AT } from '$lib/mtp/inferDemo';
	import { VF } from '$lib/mtp/cols';

	/**
	 * verify 图：**N 个 batch，逐层加一个 token**。
	 *
	 * 第 k 个 batch 比第 k−1 个多一个 token，只多验一格：
	 *   batch 1 = [已落地, 草稿1]        → 验草稿1
	 *   batch 2 = [已落地, 草稿1, 草稿2] → 验草稿2（草稿1 的结果上一行已经给过）
	 *
	 * 每格上方是「主干在这个位置给出的词」，下面是草稿自己写的词，✓/✗ 就是两者的对照。
	 * 和起草图没有一块共用：画布、坐标、动画各是各的。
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
	/** 停在这一段的起点时也要看得见整张图：底子给到 0.78，播放时再逐格压深到 1 */
	const r = (t: number, span = 0.1) => (idx === 3 ? 0.78 + 0.22 * ramp(t, span) : idx > 3 ? 1 : 1);
	/** 还没讲到这一段时整张图淡显（静态），讲到才逐格长 */
	const before = $derived(idx < 3);

	const basePos = $derived(roundIdx === 0 ? 6 : 8);

	/** 一格 = 一个位置：谁写的、主干在这里给什么、判得对不对 */
	interface Cell {
		token: string;
		role: string;
		model: string | null;
		pos: number;
		ok: boolean | null;
	}

	const cells = $derived<Cell[]>([
		{ token: round.main, role: '已落地', model: null, pos: basePos - 1, ok: null },
		...round.drafts.map((d, i) => ({
			token: d,
			role: `草稿 ${i + 1}`,
			model: round.mainAt[i] ?? null,
			pos: basePos + i,
			ok: round.verdicts[i] === 'accept'
		}))
	]);

	/** N 个 batch：第 k 个含 1 + k 格 */
	const lanes = $derived(
		Array.from({ length: round.drafts.length }, (_, k) => ({
			k,
			cells: cells.slice(0, k + 2)
		}))
	);

	const laneY = (k: number) => VF.laneY0 + k * VF.laneGap;
	const cellX = (i: number) => VF.cellX0 + i * (VF.cellW + VF.cellGap);

	const HITS = [
		{ id: 'verify', pick: 'verify', tip: 'verify：N 个 batch，每个多一个 token，逐个比草稿', x: 40, y: 20, w: VF.w - 80, h: VF.ih - 40 }
	];
</script>

<svg
	viewBox={`0 0 ${VF.w} ${VF.ih}`}
	class="infer infer-verify"
	role="img"
	aria-label="verify：N 个 batch，第 k 个 batch 比前一个多一个 token，逐格比对草稿"
>
	<defs>
		<marker id="vAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
	</defs>

	<g style="opacity:{before ? 0.2 : 1}">
	{#each lanes as lane (lane.k)}
		{@const ly = laneY(lane.k)}
		{@const a0 = r(0.04 + lane.k * 0.36, 0.14)}
		<g style="opacity:{a0}">
			<!-- 这一整个 batch 的容器 -->
			<rect x={110} y={ly} width={VF.stripW} height={VF.stripH} rx="12" class="batch-box" />
			<text x={110} y={ly - 9} class="batch-ttl">
				batch {lane.k + 1} · {lane.cells.length} 个 token
			</text>
			<text x={110 + VF.stripW} y={ly - 9} class="batch-sub" style="text-anchor:end">
				{lane.k === 0 ? '只多验 1 格' : `比 batch ${lane.k} 多 1 个 token，只多验 1 格`}
			</text>
		</g>

		{#each lane.cells as c, i (i)}
			{@const cx = cellX(i)}
			{@const a = r(0.1 + lane.k * 0.36 + i * 0.06, 0.15)}
			<!-- 主干在这一格给出的词（只有草稿格才有） -->
			{#if c.model !== null}
				<g style="opacity:{a}">
					<rect
						x={cx}
						y={ly + 10}
						width={VF.cellW}
						height={VF.chipH}
						rx="7"
						class="mchip"
						class:ok={c.ok === true}
						class:bad={c.ok === false}
					/>
					<text x={cx + VF.cellW / 2} y={ly + 27} class="mchip-t">
						主干 @{c.pos} → {c.model}
					</text>
					<text
						x={cx + VF.cellW - 8}
						y={ly + 27}
						class="mk"
						class:ok={c.ok === true}
						class:bad={c.ok === false}>{c.ok ? '✓' : '✗'}</text
					>
				</g>
			{:else}
				<text x={cx + VF.cellW / 2} y={ly + 27} class="mchip-none" style="opacity:{a}">
					已落地，不用再验
				</text>
			{/if}

			<!-- 这一格实际写的 token -->
			<g style="opacity:{a}">
				<rect
					x={cx}
					y={ly + VF.tokY}
					width={VF.cellW}
					height={VF.tokH}
					rx="8"
					class="tk"
					class:draft={c.role !== '已落地'}
					class:bad={c.ok === false}
				/>
				<text x={cx + VF.cellW / 2} y={ly + VF.tokY + 25} class="tk-t">{c.token}</text>
				<text x={cx + VF.cellW / 2} y={ly + VF.roleY} class="role">{c.role}</text>
			</g>
		{/each}

		<!-- 这一行的结论 -->
		<text
			x={VF.verdictX}
			y={ly + 58}
			class="verdict"
			class:bad={round.verdicts[lane.k] !== 'accept'}
			style="opacity:{r(0.24 + lane.k * 0.36, 0.14)}"
		>
			{#if round.verdicts[lane.k] === 'accept'}
				✓ 收下草稿「{round.drafts[lane.k]}」
			{:else if round.verdicts.slice(0, lane.k).every((v) => v === 'accept')}
				✗ 草稿「{round.drafts[lane.k]}」没对上 → 从这里截断
			{:else}
				✗ 草稿「{round.drafts[lane.k]}」不用比了 → 前面已经截断
			{/if}
		</text>
	{/each}

	<!-- 底部说明 -->
	<g style="opacity:{r(0.84, 0.16)}">
		<text x={VF.labelX} y={VF.noteY} class="note">
			N 个 batch、第 k 个比第 k−1 个多一个 token：每行只新验一格，前面几格的结论直接沿用。
		</text>
		<text x={VF.labelX} y={VF.noteY2} class="note dim">
			所以 verify 不需要「再过一遍整条序列」——第 ③ 行多出来的那格，就是第 ② 行已经算过的那次前向顺手给的结果。
		</text>
	</g>

	</g>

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
	.batch-box {
		fill: #f8fafc;
		stroke: #e2e8f0;
		stroke-width: 1.2;
	}
	.batch-ttl {
		font-size: 11.5px;
		font-weight: 700;
		fill: #334155;
	}
	.batch-sub {
		font-size: 10.5px;
		fill: #94a3b8;
	}
	.mchip {
		fill: #ffffff;
		stroke: #cbd5e1;
		stroke-width: 1.1;
		stroke-dasharray: 5 3;
	}
	.mchip.ok {
		fill: #ecfdf5;
		stroke: #6ee7b7;
		stroke-dasharray: none;
	}
	.mchip.bad {
		fill: #fef2f2;
		stroke: #fca5a5;
		stroke-dasharray: none;
	}
	.mchip-t {
		font-size: 11px;
		fill: #475569;
		text-anchor: middle;
	}
	.mchip-none {
		font-size: 10px;
		fill: #cbd5e1;
		text-anchor: middle;
	}
	.mk {
		font-size: 13px;
		font-weight: 700;
		text-anchor: end;
	}
	.mk.ok {
		fill: #059669;
	}
	.mk.bad {
		fill: #dc2626;
	}
	.tk {
		fill: #ffffff;
		stroke: #94a3b8;
		stroke-width: 1.2;
	}
	.tk.draft {
		fill: #f5f3ff;
		stroke: #a5b4fc;
		stroke-dasharray: 5 3;
	}
	.tk.bad {
		fill: #fef2f2;
		stroke: #fca5a5;
	}
	.tk-t {
		font-size: 14px;
		font-weight: 600;
		fill: #1e293b;
		text-anchor: middle;
	}
	.role {
		font-size: 10px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.verdict {
		font-size: 12px;
		font-weight: 600;
		fill: #059669;
	}
	.verdict.bad {
		fill: #dc2626;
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
