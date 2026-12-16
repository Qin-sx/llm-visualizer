<script lang="ts">
	/**
	 * 漂移：同一条命令，隔几天跑出来的数不一样。
	 *
	 * 这张图只讲一件事——参照会旧。基线 A 和父本读数都是「某个时刻的机器状态」，
	 * 机器状态变了，旧读数就不再是分母。所以参照必须能重测，而且重测之后要开新的一版，
	 * 新旧读数不能混着减：混着减，漂移就被记成了增益。
	 */
	import FigShell from '../FigShell.svelte';
	import { FIG, DIM, PANEL_EDGE } from '../palette';

	const W = 1080;
	const H = 430;

	const AXIS = 300;

	type Bar = { x: number; h: number; label: string; sub: string; tone: keyof typeof FIG };

	const E1: Bar[] = [
		{ x: 112, h: 122, label: '基线 A', sub: '当时测的', tone: 'in' },
		{ x: 250, h: 134, label: '对照版本', sub: '当时测的', tone: 'white' }
	];
	const E2: Bar[] = [
		{ x: 668, h: 98, label: '基线 A', sub: '同一条命令', tone: 'in' },
		{ x: 806, h: 108, label: '对照版本', sub: '同一条命令', tone: 'white' }
	];

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const captions = [
		'基线的读数是「某个时刻的机器状态」，不是这台机器的常数——隔一阵再跑，它就变了。',
		'对照版本（父本：改自的那个版本）也一样：它和基线是同一批测出来的，会一起变。',
		'所以比较基准要能重测：重测基线（A）和对照版本，然后把这一版单独记成一个新版本（新 epoch）。',
		'新一版只在同版本内比较；拿两个版本相减，等于把环境变化当成了提升。'
	];
</script>

<FigShell count={4} bind:step bind:playing bind:speed ms={3200} titles={['基线会变', '对照版本也会', '重测开新版', '只跟同版比']} caption={captions[step]}>
	<figure class="fig">
		<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="基准会变：基线与对照版本读数随时间变化，比较基准需要重测并开新的一版，不同版本的读数不能相减">
			<defs>
				<marker id="rs-drift-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
					<path d="M0 0 L10 5 L0 10 z" fill="#b91c1c" />
				</marker>
			</defs>

			<!-- 两版参照各自的底板 -->
			<rect x="52" y="64" width="416" height="300" rx="10" fill="#fbfdff" stroke="#cbd5e1" />
			<text x="68" y="88" font-size="10.5" font-weight="700" fill="#334155">第 1 版基准</text>
			<text x="68" y="106" font-size="8.6" fill={DIM}>一开始测的那一批</text>

			<rect x="612" y="64" width="416" height="300" rx="10" fill={step >= 2 ? '#fbfdff' : '#fafbfc'} stroke={step >= 2 ? '#e09a3e' : PANEL_EDGE} stroke-width={step >= 2 ? 1.6 : 1} />
			<text x="628" y="88" font-size="10.5" font-weight="700" fill="#334155">第 2 版基准</text>
			<text x="628" y="106" font-size="8.6" fill={DIM}>重测之后的那一批</text>

			<!-- 轴线 -->
			<path d={`M72 ${AXIS} H448`} stroke="#cbd5e1" stroke-width="1.2" />
			<path d={`M632 ${AXIS} H1008`} stroke="#cbd5e1" stroke-width="1.2" />

			{#each E1 as b, i (b.label)}
				{@const t = FIG[b.tone]}
				{@const on = step === i}
				<g opacity={on || step === 0 ? 1 : 0.75}>
					<rect x={b.x} y={AXIS - b.h} width="56" height={b.h} rx="4" fill={t.fill} stroke={on ? t.stroke : '#cbd5e1'} stroke-width={on ? 2 : 1.2} />
					<text x={b.x + 28} y={AXIS - b.h - 10} text-anchor="middle" font-size="9" font-weight="700" fill="#334155">{b.label}</text>
					<text x={b.x + 28} y={AXIS + 16} text-anchor="middle" font-size="8" fill={DIM}>{b.sub}</text>
				</g>
			{/each}

			{#each E2 as b, i (b.label)}
				{@const t = FIG[b.tone]}
				<g opacity={step >= 2 ? 1 : 0.45}>
					<rect x={b.x} y={AXIS - b.h} width="56" height={b.h} rx="4" fill={t.fill} stroke={step === 3 && i === 0 ? '#4faa3c' : '#cbd5e1'} stroke-width={step === 3 && i === 0 ? 2 : 1.2} />
					<text x={b.x + 28} y={AXIS - b.h - 10} text-anchor="middle" font-size="9" font-weight="700" fill="#334155">{b.label}</text>
					<text x={b.x + 28} y={AXIS + 16} text-anchor="middle" font-size="8" fill={DIM}>{b.sub}</text>
					<!-- 同一条命令，高度却不一样：这就是漂移 -->
					<text x={b.x + 28} y={AXIS - b.h - 24} text-anchor="middle" font-size="8.2" fill="#b91c1c">{step >= 2 ? '数变了' : ''}</text>
				</g>
			{/each}

			<!-- 中间：重测 + 开新版 -->
			<g opacity={step >= 2 ? 1 : 0.4}>
				<path d="M486 214 H596" stroke="#b91c1c" stroke-width="1.6" stroke-dasharray="6 4" marker-end="url(#rs-drift-arrow)" />
				<text x="492" y="200" font-size="9" font-weight="700" fill="#b91c1c">重测基线与对照版本</text>
				<text x="492" y="234" font-size="8.4" fill={DIM}>开下一版基准</text>
			</g>

			<!-- 跨版相减：两版之间的空隙里画一个红叉，落在轴线的高度上 -->
			<g opacity={step === 3 ? 1 : 0}>
				<path d="M529 289 L551 311" stroke="#b91c1c" stroke-width="2.2" stroke-linecap="round" />
				<path d="M551 289 L529 311" stroke="#b91c1c" stroke-width="2.2" stroke-linecap="round" />
				<text x="540" y="330" text-anchor="middle" font-size="9" font-weight="700" fill="#b91c1c">跨版本相减</text>
				<text x="540" y="344" text-anchor="middle" font-size="8.2" fill="#8a5a5a">＝把环境变化当成提升</text>
			</g>

			<!-- 底部：一句话结论 -->
			<rect x="52" y="376" width="976" height="34" rx="7" fill={step >= 2 ? '#fef7ec' : '#f8fafc'} stroke={step >= 2 ? '#e7c9a0' : PANEL_EDGE} />
			<text x="68" y="398" font-size="9.4" fill="#4b3a26">
				一版基准只对应它自己那批读数：换版就像换了一把尺子，两把尺子的数不能直接相减。
			</text>
		</svg>
	</figure>
</FigShell>

<style>
	.fig {
		margin: 0;
	}
</style>
