<script lang="ts">
	/**
	 * D · 三条流程放在同一根时间轴上 —— 只有对齐了才看得出差别；
	 * 再配一张嵌套图说明「不是三选一，是包含关系」。
	 */
	import FigBox from './FigBox.svelte';
	import { FIG, FLOW, LOOP, LEAD, DIM } from './palette';

	const W = 1080;
	const H = 424;

	const tokX = (i: number) => 194 + i * 30;
	const stepX = (i: number) => 194 + i * 30;
	const thoughtX = (i: number) => 236 + i * 51;
	const chunkX = (i: number) => 320 + i * 66;
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="D · 三条流程对齐在同一根时间轴上，以及三层之间的包含关系">
		<defs>
			<marker id="tl-flow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
				<path d="M 0 0 L 10 5 L 0 10 z" fill={FLOW} />
			</marker>
			<marker id="tl-loop" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
				<path d="M 0 0 L 10 5 L 0 10 z" fill={LOOP} />
			</marker>
		</defs>

		<!-- 首包位置：只标在 C 这一行，不跨越 A / B -->
		<line x1="320" y1="176" x2="320" y2="240" stroke={LOOP} stroke-width="1.3" stroke-dasharray="5 4" opacity="0.8" />
		<text x="324" y="168" font-size="9.5" fill={LOOP}>C 的首包：声码块 1 一出来就能播（A、B 没有这一步）</text>

		<!-- A -->
		<text x="24" y="60" font-size="11.5" font-weight="700" fill="#0f172a">A · 逐 token</text>
		<text x="24" y="76" font-size="10" fill={DIM}>N 次前向</text>
		<rect x="150" y="50" width="36" height="30" rx="5" fill={FIG.io.fill} stroke={FIG.io.stroke} />
		<text x="168" y="65" text-anchor="middle" dominant-baseline="middle" font-size="9" fill={FIG.io.fg}>p</text>
		{#each Array.from({ length: 8 }, (_, i) => i) as i (i)}
			<rect x={tokX(i)} y="50" width="24" height="30" rx="4" fill={FIG.state.fill} stroke={FIG.state.stroke} stroke-width="1.1" />
		{/each}
		<rect x="194" y="86" width="234" height="7" rx="3.5" fill={FIG.state.stroke} opacity="0.45" />
		<text x="436" y="90" dominant-baseline="middle" font-size="9.5" fill={DIM}>KV 越用越长，每步都更贵</text>

		<!-- B -->
		<text x="24" y="128" font-size="11.5" font-weight="700" fill="#0f172a">B · 逐去噪步</text>
		<text x="24" y="144" font-size="10" fill={DIM}>T 次去噪</text>
		<rect x="150" y="118" width="36" height="30" rx="5" fill={FIG.ffn.fill} stroke={FIG.ffn.stroke} />
		<text x="168" y="133" text-anchor="middle" dominant-baseline="middle" font-size="8.5" fill={FIG.ffn.fg}>编码</text>
		{#each Array.from({ length: 8 }, (_, i) => i) as i (i)}
			<rect
				x={stepX(i)}
				y="118"
				width="24"
				height="30"
				rx="4"
				fill={FIG.attn.fill}
				stroke={FIG.attn.stroke}
				stroke-width="1.1"
			/>
		{/each}
		<rect x="446" y="118" width="70" height="30" rx="6" fill={FIG.out.fill} stroke={FIG.out.stroke} />
		<text x="481" y="133" text-anchor="middle" dominant-baseline="middle" font-size="9.5" fill={FIG.out.fg}>解码一次</text>
		<text x="526" y="137" dominant-baseline="middle" font-size="9.5" fill={DIM}>中间整段都在改同一张 latent</text>

		<!-- C -->
		<text x="24" y="194" font-size="11.5" font-weight="700" fill="#0f172a">C · 逐 stage</text>
		<text x="24" y="210" font-size="10" fill={DIM}>跨进程</text>
		<rect x="150" y="182" width="72" height="20" rx="5" fill={FIG.ffn.fill} stroke={FIG.ffn.stroke} />
		<text x="186" y="192" text-anchor="middle" dominant-baseline="middle" font-size="8.5" fill={FIG.ffn.fg}>编码</text>
		{#each Array.from({ length: 6 }, (_, i) => i) as i (i)}
			<rect x={thoughtX(i)} y="182" width="46" height="20" rx="5" fill={FIG.io.fill} stroke={FIG.io.stroke} stroke-width="1.1" />
			<text x={thoughtX(i) + 23} y="192" text-anchor="middle" dominant-baseline="middle" font-size="8" fill={FIG.io.fg}
				>字 {i + 1}</text
			>
		{/each}
		<text x={thoughtX(6)} y="192" dominant-baseline="middle" font-size="9" fill={DIM}>…</text>
		{#each Array.from({ length: 3 }, (_, i) => i) as i (i)}
			<rect x={chunkX(i)} y="208" width="60" height="20" rx="5" fill={FIG.op.fill} stroke={FIG.op.stroke} stroke-width="1.1" />
			<text x={chunkX(i) + 30} y="218" text-anchor="middle" dominant-baseline="middle" font-size="8.5" fill={FIG.op.fg}>声码 {i + 1}</text>
		{/each}


		<!-- 时间轴 -->
		<line x1="146" y1="252" x2="1024" y2="252" stroke={FLOW} stroke-width="1.4" marker-end="url(#tl-flow)" />
		<text x="146" y="268" font-size="9.5" fill={DIM}>时间 →（三条都从收到请求那一刻开始画）</text>

		<!-- 包含关系 -->
		<rect x="24" y="290" width="500" height="118" rx="12" fill="#f8fafc" stroke={LEAD} stroke-dasharray="6 5" />
		<text x="40" y="310" font-size="11" font-weight="650" fill="#334155">编排层：stage 图 + 进程间搬张量</text>
		<FigBox x={44} y={322} w={216} h={68} title="单模型引擎" sub="逐 token" tone="io" fs={12} />
		<FigBox x={272} y={322} w={232} h={68} title="单模型引擎" sub="逐去噪步" tone="attn" fs={12} />

		<!-- 怎么读 -->
		<text x="556" y="306" font-size="10.5" fill="#334155">· 三条线量的不是同一种东西：A 一个 token、B 整张图、C 一段能播的音频。</text>
		<text x="556" y="330" font-size="10.5" fill="#334155">· A 的尾巴长：KV 越长每步越贵；B 没有尾巴，但每一步都贵。</text>
		<text x="556" y="354" font-size="10.5" fill="#334155">· C 的首包晚于 A 的第一个 token——它还要多走编码和声码两段。</text>
		<text x="556" y="378" font-size="10.5" fill="#334155">· C 的首包比"整段合成完再播"早得多，这部分收益来自拆 stage。</text>
		<text x="556" y="402" font-size="10.5" fill={LOOP}>· 三者不是三选一：C 的每个进程里跑的都是 A 或 B 那样的引擎。</text>
	</svg>
	<figcaption>
		<b>对齐来看。</b>上面三行是同一个请求的三条时间线；下面这张嵌套图说明三层是「包含」而不是「并列」。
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
