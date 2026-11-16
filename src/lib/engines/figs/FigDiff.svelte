<script lang="ts">
	/**
	 * B · 逐去噪步：主链路 + DiT 自环 + 噪声阶梯 + 能并行的维度。
	 *
	 * 这张图要拦住一个误解：扩散不是"生成得像逐 token"，而是**同一张 latent 被改写 T 次**。
	 * 所以左边画阶梯（同一张图在变干净），右边画"哪里能并行"（和 token 那套完全不同）。
	 */
	import FigBox from './FigBox.svelte';
	import { FIG, FLOW, LOOP, DIM, PANEL, PANEL_EDGE } from './palette';

	const W = 1080;
	const H = 500;

	const bw = 150;
	const bh = 54;
	const by = 44;
	const bx = 45;
	const gap = 18;
	const X = (i: number) => bx + i * (bw + gap);
	const CX = (i: number) => X(i) + bw / 2;

	const chain: { title: string; sub: string; tone: 'in' | 'ffn' | 'state' | 'attn' | 'tensor' | 'out' }[] = [
		{ title: '提示词', sub: '一段文字', tone: 'in' },
		{ title: '文本编码', sub: '只跑一次', tone: 'ffn' },
		{ title: '噪声 x_T', sub: '出图尺寸的 1/8', tone: 'state' },
		{ title: 'DiT 一步', sub: '整张图过一遍', tone: 'attn' },
		{ title: '更新 x', sub: '减去预测的噪声', tone: 'tensor' },
		{ title: 'VAE 解码', sub: '只跑一次', tone: 'out' }
	];

	/** 噪声阶梯：条形从"几乎全噪"走到"干净" */
	const steps = [
		{ label: 't = T', ratio: 1, note: '全是噪声' },
		{ label: '0.7T', ratio: 0.62, note: '轮廓出现' },
		{ label: '0.3T', ratio: 0.3, note: '细节收敛' },
		{ label: 't = 0', ratio: 0, note: '交给 VAE' }
	];

	const par = [
		{ tone: 'attn' as const, name: 'CFG 并行', desc: '条件 / 无条件两条一起算，再按权重合' },
		{ tone: 'tensor' as const, name: '序列并行', desc: '把宽度切给几张卡，算完再汇合' },
		{ tone: 'out' as const, name: '跳步缓存', desc: '相邻步高度相似，直接复用上一步结果' },
		{ tone: 'io' as const, name: '按步对齐批', desc: '同一个 t 的请求拼成一个 batch' },
		{ tone: 'ffn' as const, name: '渐进分辨率', desc: '前几步在小的 latent 上跑，后面再放大' }
	];
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="B · 逐去噪步的完整流程：主链路、DiT 自环、噪声阶梯与可并行的维度">
		<defs>
			<marker id="diff-flow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
				<path d="M 0 0 L 10 5 L 0 10 z" fill={FLOW} />
			</marker>
			<marker id="diff-loop" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
				<path d="M 0 0 L 10 5 L 0 10 z" fill={LOOP} />
			</marker>
		</defs>

		{#each chain as c, i (c.title)}
			<FigBox x={X(i)} y={by} w={bw} h={bh} title={c.title} sub={c.sub} tone={c.tone} />
			{#if i < chain.length - 1}
				<line
					x1={X(i) + bw + 2}
					y1={by + bh / 2}
					x2={X(i + 1) - 3}
					y2={by + bh / 2}
					stroke={FLOW}
					stroke-width="1.6"
					marker-end="url(#diff-flow)"
				/>
			{/if}
		{/each}

		<path
			d={`M ${CX(4)} ${by + bh} V ${by + bh + 22} H ${CX(3)} V ${by + bh + 3}`}
			fill="none"
			stroke={LOOP}
			stroke-width="1.6"
			stroke-dasharray="6 4"
			marker-end="url(#diff-loop)"
		/>
		<text x={(CX(3) + CX(4)) / 2} y={by + bh + 38} text-anchor="middle" font-size="11" fill={LOOP}>
			t = T … 1：共 T 步（常见 28 / 50），每一步都过一遍完整的网络
		</text>

		<!-- 噪声阶梯 -->
		<rect x="24" y="160" width="470" height="250" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="40" y="184" dominant-baseline="middle" font-size="12.5" font-weight="700">同一张 latent，被擦 T 次</text>
		{#each steps as s, i (s.label)}
			{@const y = 214 + i * 38}
			<text x="40" y={y + 8} dominant-baseline="middle" font-size="11" fill="#334155">{s.label}</text>
			<rect x="112" y={y} width="260" height="16" rx="4" fill="#f1f5f9" stroke="#e2e8f0" />
			<rect
				x="112"
				y={y}
				width={Math.max(3, 260 * s.ratio)}
				height="16"
				rx="4"
				fill={i === 0 ? FIG.state.stroke : i === 1 ? '#e09a3e' : i === 2 ? '#f1f5f9' : '#e2e8f0'}
				stroke={FIG.state.stroke}
				stroke-width={i > 1 ? 1 : 0}
			/>
			<text x="386" y={y + 8} dominant-baseline="middle" font-size="10.5" fill={DIM}>{s.note}</text>
		{/each}
		<text x="40" y="372" font-size="10.5" fill={DIM}>条越长 = 噪声越多。形状从头到尾不变，变的只有"还剩多少噪声"。</text>

		<!-- 可并行的维度 -->
		<rect x="514" y="160" width="542" height="250" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="530" y="184" dominant-baseline="middle" font-size="12.5" font-weight="700"
			>能并行的维度（和 token 那套完全不同）</text
		>
		{#each par as p, i (p.name)}
			{@const y = 208 + i * 32}
			<rect x="530" y={y} width="12" height="12" rx="3" fill={FIG[p.tone].fill} stroke={FIG[p.tone].stroke} />
			<text x="552" y={y + 9} dominant-baseline="middle" font-size="11" font-weight="650" fill="#0f172a">{p.name}</text>
			<text x="640" y={y + 9} dominant-baseline="middle" font-size="10.5" fill={DIM}>{p.desc}</text>
		{/each}
		<text x="530" y="392" font-size="10.5" fill={DIM}>共同点：省的是"整张图重复算"的钱，省不到"第几步"身上。</text>

		<text x="24" y="436" font-size="11.5" fill={LOOP}>没有 token、没有词表、没有 KV——所以 A 那套 paged KV 在这里一个都用不上。</text>
		<text x="24" y="458" font-size="11.5" fill="#334155">延迟 ≈ 编码一次 + T × 每步时间 + 解码一次；T 是超参，不是长出来的。</text>
		<text x="24" y="480" font-size="11.5" fill="#334155">批的语义也不一样：要"同一个 t"才批得动，所以调度按步对齐，而不是按 token。</text>
	</svg>
	<figcaption>
		<b>B · 逐去噪步。</b>文字只编一次、图只解一次，中间 T 步把同一张 latent 反复改写；
		省钱的招数是"少走几步 / 几步并成一步"，不是"把序列批得更厚"。
	</figcaption>
</figure>

<style>
	.fig {
		margin: 0;
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 12px;
		padding: 0.9rem 1rem 0.7rem;
	}
	svg {
		display: block;
	}
	figcaption {
		margin-top: 0.35rem;
		font-size: 0.78rem;
		line-height: 1.55;
		color: #64748b;
	}
	figcaption b {
		color: #334155;
	}
</style>
