<script lang="ts">
	/**
	 * 证据链：一轮跑完，留下的是一个目录，不是一句话。
	 *
	 * 这张图回答「凭什么相信最后那个数」：
	 *   ① 每轮一个 attempt 目录 —— 候选快照、父本快照、执行记录、判定各自分开；
	 *   ② 一份 observation 记五个字段 —— 身份、读数、判定、原因、代价；
	 *   ③ 最佳指针只在 PASS 且更优时动，且指向快照本身；
	 *   ④ 交付是复测之后的报告 + 机器可读结果。
	 */
	import FigShell from '../FigShell.svelte';
	import { DIM, LEAD, PANEL_EDGE } from '../palette';

	const W = 1080;
	const H = 480;

	type Row = { d: number; name: string; note: string; dir?: boolean };

	const TREE: Row[] = [
		{ d: 0, name: 'run/', note: '这次优化的根目录', dir: true },
		{ d: 1, name: 'plan.json', note: '目标与验收标准' },
		{ d: 1, name: 'campaign.json', note: '预算与停轮方式' },
		{ d: 1, name: 'state.json', note: '当前最佳 + 剩余预算' },
		{ d: 1, name: 'frozen/', note: '固定后不再改', dir: true },
		{ d: 2, name: 'baseline/', note: '基线读数' },
		{ d: 2, name: 'protocol/', note: '测量方案' },
		{ d: 1, name: 'rounds/', note: '每轮一个目录', dir: true },
		{ d: 2, name: 'round-01/attempt-…/', note: '候选 · 对照版本 · 执行 · 判定', dir: true },
		{ d: 1, name: 'final/', note: '对当前最佳独立复测', dir: true },
		{ d: 1, name: 'references/epoch-1/', note: '第 1 版基准', dir: true },
		{ d: 1, name: 'report.md', note: '人读的结论' },
		{ d: 1, name: 'report.html', note: '带图的同一份' },
		{ d: 1, name: 'campaign-result.json', note: '机器读的结果' }
	];

	const Y0 = 112;

	/** 估算一段文字的宽度：代码与文件名字宽窄不一，用「窄字符 5.5、宽字符 9.2」分开数更稳 */
	const cw = (text: string) =>
		[...text].reduce((a, c) => a + (/[\u2E80-\u9FFF\uFF00-\uFF60\u2014\u2026\u00B7]/.test(c) ? 9.2 : 5.5), 0);
	const PITCH = 25;
	const ty = (i: number) => Y0 + i * PITCH;

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const captions = [
		'每一轮都落成一个目录：候选、对照版本、执行记录、判定各占一份，失败的那轮也留着。',
		'一份记录写清五件事：测的是哪个版本、候选和对照版本各多少、判定、原因、花了多少时间。',
		'「当前最佳」不是一个数字，而是指向某个版本的记录；只有通过且更好时才更新。',
		'交付包括人读的报告、机器读的结果和产物清单；都建立在最后一次独立复测之上。'
	];
</script>

<FigShell count={4} bind:step bind:playing bind:speed ms={3200} titles={['目录', '记录', '当前最佳', '交付']} caption={captions[step]}>
	<figure class="fig">
		<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="留存结构：每轮一个尝试目录、一份观测记录写五个字段、当前最佳只在通过且更好时更新、交付报告与机器可读结果">
			<defs>
				<marker id="rs-led-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
					<path d="M0 0 L10 5 L0 10 z" fill={LEAD} />
				</marker>
			</defs>

			<!-- 左：目录 -->
			<rect x="20" y="66" width="470" height="392" rx="10" fill="#fbfdff" stroke="#cbd5e1" />
			<text x="36" y="88" font-size="10" font-weight="700" fill="#334155">一次优化的目录</text>
			{#each TREE as r, i (r.name)}
				{@const hot = (step === 0 && i >= 7 && i <= 8) || (step === 3 && i === 9) || (step === 2 && i === 3)}
				<rect x={36 + r.d * 16} y={ty(i) - 13} width={452 - r.d * 16} height="21" rx="4" fill={hot ? '#eef4fb' : 'none'} />
				<text x={44 + r.d * 16} y={ty(i) + 2} font-size="9.4" font-weight={r.dir ? 700 : 400} fill={r.dir ? '#1e293b' : '#334155'}>
					{r.name}
				</text>
				<text x={44 + r.d * 16 + cw(r.name) + 14} y={ty(i) + 2} font-size="8.2" fill={hot ? '#4b5b6e' : '#94a3b8'}>{r.note}</text>
			{/each}

			<!-- 右① ：观测的五个字段 -->
			<g opacity={step === 1 ? 1 : 0.5}>
				<rect x="510" y="66" width="546" height="140" rx="10" fill="#fbfdff" stroke={step === 1 ? '#79b565' : PANEL_EDGE} stroke-width={step === 1 ? 1.6 : 1} />
				<text x="526" y="88" font-size="10" font-weight="700" fill="#334155">一份观测记录写五栏</text>
				{#each [
					{ k: '身份', v: '测的是哪个版本' },
					{ k: '读数', v: '候选和对照版本各多少' },
					{ k: '判定', v: '通过 / 不通过 / 没结论' },
					{ k: '原因', v: '为什么是这个判定' },
					{ k: '代价', v: '花了多少时间与用量' }
				] as f, i (f.k)}
					<rect x={526 + (i % 3) * 172} y={100 + Math.floor(i / 3) * 48} width="160" height="40" rx="6" fill="#ffffff" stroke="#dbe3ec" />
					<text x={534 + (i % 3) * 172} y={117 + Math.floor(i / 3) * 48} font-size="9.4" font-weight="700" fill="#1e293b">{f.k}</text>
					<text x={534 + (i % 3) * 172} y={131 + Math.floor(i / 3) * 48} font-size="8.2" fill={DIM}>{f.v}</text>
				{/each}
				<text x="526" y="200" font-size="8.4" fill={DIM}>失败的那一轮也写满这五栏——它就是下一轮诊断的证据。</text>
			</g>

			<!-- 右②：最佳指针 -->
			<g opacity={step === 2 ? 1 : 0.5}>
				<rect x="510" y="220" width="546" height="120" rx="10" fill="#fbfdff" stroke={step === 2 ? '#4faa3c' : PANEL_EDGE} stroke-width={step === 2 ? 1.6 : 1} />
				<text x="526" y="242" font-size="10" font-weight="700" fill="#334155">「当前最佳」不是数字，而是某个版本的记录</text>
				<rect x="526" y="256" width="118" height="34" rx="6" fill="#ffffff" stroke="#94a3b8" />
				<text x="585" y="277" text-anchor="middle" font-size="9" fill="#334155">state.json</text>
				<path d="M644 273 H682" stroke="#4faa3c" stroke-width="1.6" marker-end="url(#rs-led-arrow)" />
				<rect x="688" y="256" width="172" height="34" rx="6" fill="#d9f0d0" stroke="#79b565" />
				<text x="774" y="277" text-anchor="middle" font-size="9" fill="#1e6b2a">当前最佳 · 版本 a3</text>
				<rect x="872" y="256" width="168" height="34" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-dasharray="4 3" />
				<text x="956" y="277" text-anchor="middle" font-size="8.6" fill="#94a3b8">候选 a4 · 没通过，不替换</text>
				<text x="526" y="316" font-size="8.4" fill={DIM}>它指向存下来的那个版本，所以随时能把这个版本原样拿出来复测。</text>
			</g>

			<!-- 右③：交付 -->
			<g opacity={step === 3 ? 1 : 0.5}>
				<rect x="510" y="354" width="546" height="104" rx="10" fill="#fbfdff" stroke={step === 3 ? '#4faa3c' : PANEL_EDGE} stroke-width={step === 3 ? 1.6 : 1} />
				<text x="526" y="376" font-size="10" font-weight="700" fill="#334155">交付三样东西</text>
				{#each [
					{ t: '报告', v: '人读：做了什么、拿到了什么' },
					{ t: '结果', v: '机器读：判定与数字' },
					{ t: '清单', v: '产物清单与版本' }
				] as c, i (c.t)}
					<rect x={526 + i * 176} y="388" width="164" height="54" rx="6" fill="#ffffff" stroke="#dbe3ec" />
					<text x={538 + i * 176} y="408" font-size="9.4" font-weight="700" fill="#1e293b">{c.t}</text>
					<text x={538 + i * 176} y="426" font-size="8" fill={DIM}>{c.v}</text>
				{/each}
			</g>

			<text x="20" y="474" font-size="8.6" fill={DIM}>目录是骨架，记录是内容，当前最佳是结论，交付是出口——四件事各管一段，互相不替代。</text>
		</svg>
	</figure>
</FigShell>

<style>
	.fig {
		margin: 0;
	}
</style>
