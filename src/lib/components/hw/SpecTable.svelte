<script lang="ts">
	/**
	 * 五代规格对照表：**指标 × 芯片**（列是芯片，行是指标）。
	 *
	 * 之所以横过来：行数可以随便加（阶梯、累加器、搬运、精度……），
	 * 列只受屏幕宽度限制；五列并排也正好和「选一颗看结构图」的交互对上。
	 */
	import {
		CHIPS,
		CHIP_ORDER,
		capOf,
		coreSummary,
		ladderText,
		perCoreTFLOPS,
		ridgePoint
	} from '$lib/hw/chips';
	import type { ChipId, ChipProfile } from '$lib/hw/types';

	let { active, onpick }: { active: ChipId; onpick: (id: ChipId) => void } = $props();

	const fmtT = (v: number) => (v >= 100 ? Math.round(v).toString() : v.toFixed(1));

	const ISSUER: Record<string, string> = {
		warp: '一个 warp 发射',
		warpgroup: '一个 warpgroup 发射',
		'cta-pair': '单线程发射 / 2-CTA 协同',
		cube: '一条指令驱动阵列'
	};

	const smemText = (c: ChipProfile) => {
		const s = capOf(c, 'smem');
		if (s) return `${s}KB（L1 同池）`;
		const l1 = capOf(c, 'l1');
		return l1 ? `L1 ${l1}KB` : '—';
	};

	const accText = (c: ChipProfile) =>
		c.family === 'nvidia'
			? capOf(c, 'tmem')
				? `TMEM ${capOf(c, 'tmem')}KB`
				: '寄存器 256KB / SM'
			: `L0C ${capOf(c, 'l0c')}KB`;

	const hbmText = (c: ChipProfile) => {
		const gb = Math.round((capOf(c, 'gm') ?? 0) / (1024 * 1024));
		return `${gb}GB · ${(c.bandwidthGBs / 1000).toFixed(2)} TB/s`;
	};

	interface Row {
		label: string;
		main: (c: ChipProfile) => string;
		sub?: (c: ChipProfile) => string;
		code?: boolean;
	}

	const ROWS: Row[] = [
		{ label: '架构', main: (c) => c.name, sub: (c) => (c.family === 'nvidia' ? 'SM 级 GPU' : '达芬奇 AI Core') },
		{ label: '工艺 / 发布', main: (c) => c.process },
		{ label: '核心', main: (c) => coreSummary(c), sub: (c) => (c.aivs ? `${c.aivs / c.cores}:1 的 AIV:AIC` : 'SM 内 4 个分区') },
		{ label: '片上阶梯', main: (c) => ladderText(c) },
		{ label: '共享存储', main: (c) => smemText(c), sub: () => 'Cube / TC 的输入都从这里取' },
		{ label: '累加器', main: (c) => accText(c), sub: (c) => (capOf(c, 'tmem') ? '从寄存器搬出' : '') },
		{
			label: '一条 MMA',
			main: (c) => c.mma.name,
			sub: (c) => ISSUER[c.mma.issuer],
			code: true
		},
		{ label: '搬运', main: (c) => c.moveInstr },
		{ label: '显存 / 带宽', main: (c) => hbmText(c) },
		{
			label: '峰值（FP16）',
			main: (c) => `${fmtT(c.denseTFLOPS)} TFLOPS`,
			sub: (c) => `${fmtT(perCoreTFLOPS(c))} / ${c.coreLabel}`
		},
		{
			label: '平衡点',
			main: (c) => `${Math.round(ridgePoint(c))} FLOP/B`,
			sub: () => '峰值 ÷ 带宽'
		},
		{ label: '精度', main: (c) => c.precisions }
	];
</script>

<div class="wrap">
	<table>
		<thead>
			<tr>
				<th class="rowhead"><span class="sr">指标</span></th>
				{#each CHIP_ORDER as id (id)}
					{@const c = CHIPS[id]}
					<th class:on={id === active}>
						<button onclick={() => onpick(id)} aria-pressed={id === active}>
							<span class="name">{c.short}</span>
							<span class="fam">{c.family === 'nvidia' ? c.archFamily.toUpperCase() : '达芬奇'}</span>
						</button>
					</th>
				{/each}
			</tr>
		</thead>
		<tbody>
			{#each ROWS as row (row.label)}
				<tr>
					<th class="rowhead">{row.label}</th>
					{#each CHIP_ORDER as id (id)}
						{@const c = CHIPS[id]}
						<td class:on={id === active} onclick={() => onpick(id)}>
							{#if row.code}
								<code>{row.main(c)}</code>
							{:else}
								<span class="main">{row.main(c)}</span>
							{/if}
							{#if row.sub}
								{@const s = row.sub(c)}
								{#if s}<span class="sub">{s}</span>{/if}
							{/if}
						</td>
					{/each}
				</tr>
			{/each}
		</tbody>
	</table>
</div>

<p class="foot">
	点任意一列（或列头）切换下方结构图。峰值均为 FP16 / BF16 dense（整卡）；「平衡点」= 峰值 ÷ 带宽，意思是每从显存搬 1 字节要算出多少次浮点才不亏。
	910B 取 B2、950 取 950PR Server 版；标「估算」的字段来自第三方整理。
</p>

<style>
	.wrap {
		overflow-x: auto;
		margin: 0 -0.2rem;
	}
	table {
		border-collapse: collapse;
		font-size: 0.76rem;
		min-width: 640px;
		width: 100%;
	}
	th.rowhead {
		position: sticky;
		left: 0;
		z-index: 1;
		background: #fff;
	}
	thead th {
		text-align: left;
		padding: 0.4rem 0.5rem 0.55rem;
		border-bottom: 1px solid #e2e8f0;
		vertical-align: bottom;
		white-space: nowrap;
	}
	thead th.on {
		background: #eef2ff;
	}
	thead button {
		background: none;
		border: 0;
		padding: 0;
		text-align: left;
		cursor: pointer;
		display: flex;
		flex-direction: column;
		gap: 0.1rem;
		color: inherit;
		font: inherit;
	}
	thead .name {
		font-weight: 700;
		font-size: 0.82rem;
		color: #1e293b;
	}
	thead th.on .name {
		color: #3730a3;
	}
	thead .fam {
		font-size: 0.62rem;
		color: #94a3b8;
		letter-spacing: 0.04em;
	}
	.sr {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip: rect(0 0 0 0);
	}
	tbody th {
		text-align: left;
		font-weight: 400;
		color: #64748b;
		font-size: 0.7rem;
		padding: 0.5rem 0.55rem;
		border-bottom: 1px solid #f1f5f9;
		white-space: nowrap;
	}
	tbody td {
		padding: 0.5rem 0.55rem;
		border-bottom: 1px solid #f1f5f9;
		color: #334155;
		vertical-align: top;
		cursor: pointer;
	}
	tbody tr:hover td {
		background: #f8fafc;
	}
	tbody td.on {
		background: #eef2ff;
		color: #312e81;
	}
	.main {
		display: block;
	}
	.sub {
		display: block;
		font-size: 0.64rem;
		color: #94a3b8;
		margin-top: 0.1rem;
	}
	code {
		font-size: 0.7rem;
		background: #f1f5f9;
		padding: 0.05rem 0.28rem;
		border-radius: 4px;
		white-space: nowrap;
	}
	.foot {
		margin: 0.55rem 0 0;
		font-size: 0.7rem;
		line-height: 1.65;
		color: #64748b;
	}
</style>
