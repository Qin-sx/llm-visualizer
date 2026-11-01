<script lang="ts">
	/**
	 * 解剖台：一颗芯片的存储阶梯 + 计算单元。
	 *
	 * 坐标是**版式**，不是数据——所以放在组件里；名称、容量都来自 chips.ts。
	 * 配色跟官方图一致：存储蓝、计算绿，箭头一律「往里走」。
	 */
	import type { ChipProfile, MemLevelId } from '$lib/hw/types';

	let { chip }: { chip: ChipProfile } = $props();

	interface Box {
		x: number;
		y: number;
		w: number;
		h: number;
	}
	type Edge = [MemLevelId, MemLevelId];

	const GPU: { vb: string; boxes: Partial<Record<MemLevelId, Box>>; edges: Edge[] } = {
		vb: '0 0 480 316',
		boxes: {
			gm: { x: 20, y: 16, w: 200, h: 50 },
			l2: { x: 20, y: 80, w: 200, h: 46 },
			smem: { x: 20, y: 140, w: 200, h: 56 },
			reg: { x: 20, y: 212, w: 200, h: 50 },
			tmem: { x: 264, y: 140, w: 196, h: 56 },
			tc: { x: 264, y: 212, w: 196, h: 50 }
		},
		edges: [
			['gm', 'l2'],
			['l2', 'smem'],
			['smem', 'reg'],
			['reg', 'tc'],
			['smem', 'tmem'],
			['tmem', 'tc']
		]
	};

	const ASCEND: { vb: string; boxes: Partial<Record<MemLevelId, Box>>; edges: Edge[] } = {
		vb: '0 0 480 490',
		boxes: {
			gm: { x: 20, y: 16, w: 200, h: 50 },
			l2: { x: 20, y: 80, w: 200, h: 46 },
			l1: { x: 20, y: 140, w: 200, h: 52 },
			l0a: { x: 20, y: 206, w: 96, h: 48 },
			l0b: { x: 124, y: 206, w: 96, h: 48 },
			cube: { x: 264, y: 200, w: 196, h: 58 },
			l0c: { x: 264, y: 272, w: 196, h: 50 },
			ub: { x: 264, y: 336, w: 196, h: 52 },
			vector: { x: 264, y: 402, w: 196, h: 50 }
		},
		edges: [
			['gm', 'l2'],
			['l2', 'l1'],
			['l1', 'l0a'],
			['l1', 'l0b'],
			['l0a', 'cube'],
			['l0b', 'cube'],
			['cube', 'l0c'],
			['l0c', 'ub'],
			['ub', 'vector'],
			['l1', 'ub']
		]
	};

	const layout = $derived(chip.family === 'nvidia' ? GPU : ASCEND);
	const has = $derived((id: MemLevelId) => !!layout.boxes[id] && chip.memLevels.some((m) => m.id === id));

	function center(b: Box): { cx: number; cy: number } {
		return { cx: b.x + b.w / 2, cy: b.y + b.h / 2 };
	}

	interface Seg {
		x1: number;
		y1: number;
		x2: number;
		y2: number;
	}

	function line(a: MemLevelId, b: MemLevelId): Seg | null {
		const ba = layout.boxes[a];
		const bb = layout.boxes[b];
		if (!ba || !bb) return null;
		if (Math.abs(ba.x - bb.x) < 4) {
			return ba.y < bb.y
				? { x1: ba.x + ba.w / 2, y1: ba.y + ba.h, x2: bb.x + bb.w / 2, y2: bb.y }
				: { x1: ba.x + ba.w / 2, y1: ba.y, x2: bb.x + bb.w / 2, y2: bb.y + bb.h };
		}
		const ca = center(ba);
		const cb = center(bb);
		return { x1: ca.cx, y1: ca.cy, x2: cb.cx, y2: cb.cy };
	}

	const visible = $derived(
		layout.edges
			.map((e) => ({ e, l: line(e[0], e[1]) }))
			.filter(
				(x): x is { e: Edge; l: Seg } => x.l !== null && has(x.e[0]) && has(x.e[1])
			)
	);

	const kindOf = $derived(
		(id: MemLevelId) => chip.memLevels.find((m) => m.id === id)?.kind ?? 'storage'
	);
</script>

<div class="anatomy">
	<svg viewBox={layout.vb} xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{chip.name} 的存储阶梯">
		<defs>
			<marker id="hwa" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
				<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
			</marker>
		</defs>

		{#each visible as { e, l } (e[0] + '-' + e[1])}
			<line
				x1={l.x1}
				y1={l.y1}
				x2={l.x2}
				y2={l.y2}
				stroke="#94a3b8"
				stroke-width="1.5"
				marker-end="url(#hwa)"
			/>
		{/each}

		{#each chip.memLevels as m (m.id)}
			{@const b = layout.boxes[m.id]}
			{#if b}
				<g class={m.kind}>
					<rect x={b.x} y={b.y} width={b.w} height={b.h} rx="8" />
					<text x={b.x + b.w / 2} y={b.y + b.h / 2 + (m.note ? -2 : 4)} class="lbl">{m.label}</text>
					{#if m.note}
						<text x={b.x + b.w / 2} y={b.y + b.h / 2 + 13} class="note">{m.note}</text>
					{/if}
				</g>
			{/if}
		{/each}
	</svg>

	<div class="legend">
		<span><i class="sw storage"></i>存储</span>
		<span><i class="sw compute"></i>计算</span>
		<span class="hint">{chip.family === 'nvidia' ? '箭头朝里：从显存一路搬到 Tensor Core' : '箭头朝里：GM → L1 → L0A/L0B → Cube → L0C → UB → Vector'}</span>
	</div>
</div>

<style>
	.anatomy {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
	}
	svg {
		width: 100%;
		height: auto;
		display: block;
	}
	rect {
		stroke-width: 1.4;
	}
	g.storage rect {
		fill: #dbeafe;
		stroke: #60a5fa;
	}
	g.compute rect {
		fill: #d1fae5;
		stroke: #34d399;
	}
	.lbl {
		font-size: 11px;
		fill: #334155;
		text-anchor: middle;
	}
	g.compute .lbl {
		font-weight: 600;
	}
	.note {
		font-size: 8.5px;
		fill: #64748b;
		text-anchor: middle;
	}
	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 0.9rem;
		align-items: center;
		font-size: 0.72rem;
		color: #64748b;
	}
	.legend span {
		display: inline-flex;
		align-items: center;
		gap: 0.35rem;
	}
	.sw {
		display: inline-block;
		width: 0.7rem;
		height: 0.7rem;
		border-radius: 3px;
		border: 1px solid;
	}
	.sw.storage {
		background: #dbeafe;
		border-color: #60a5fa;
	}
	.sw.compute {
		background: #d1fae5;
		border-color: #34d399;
	}
	.hint {
		opacity: 0.8;
	}
</style>
