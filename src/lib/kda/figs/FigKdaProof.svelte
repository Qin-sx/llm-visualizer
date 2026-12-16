<script lang="ts">
	/**
	 * KDA「证据与晋升」：证据记录的六个文件 + 晋升规则。
	 *
	 * 口径全部来自 docs/agent-flow.md：
	 * - 证据记录列六个文件；格式不必统一，但要能还原过程。
	 * - 晋升规则：满足契约 + 指标证据才晋升；拒绝要记原因。
	 * - 导出不要求先晋升：docs/huggingface-export.md 说明通过任务校验命令后
	 *   即可导出所选 CuTe-DSL 候选。
	 */
	import FigShell from '$lib/rsi/FigShell.svelte';
	import { FIG, DIM } from '$lib/rsi/palette';

	const W = 1080;
	const H = 548;

	type FileRow = { name: string; desc: string };

	const FILES: FileRow[] = [
		{ name: 'docs/draft.md', desc: '第一版计划草稿（draft）' },
		{ name: 'docs/plan.md', desc: '可以照着执行的计划（plan）' },
		{ name: 'benchmark.csv', desc: '量指标的表格（或另一张记录表）' },
		{ name: 'candidates.jsonl', desc: '候选名称、父本（parent）与状态' },
		{ name: 'profile/', desc: '性能分析输出或报告摘要' },
		{ name: 'runs/ 或 outputs/', desc: '运行生成的文件（产物）' }
	];

	type Decision = { k: string; title: string; sub: string; tone: keyof typeof FIG };

	const DECISIONS: Decision[] = [
		{ k: 'keep', title: '保留（keep）', sub: '满足任务契约 + 有证据改善或保持指标 → 可以晋升（Promote）', tone: 'ffn' },
		{
			k: 'revise',
			title: '再改一版（revise）',
			sub: '不晋升也没被拒绝时，回去再改一版候选（文档未写更细的判定条件）',
			tone: 'in'
		},
		{
			k: 'reject',
			title: '拒绝（reject）',
			sub: '写明原因，不要悄悄丢掉',
			tone: 'state'
		}
	];

	const STEPS = ['① 证据写在哪', '② 三种决定', '③ 晋升规则', '④ 拒绝也留痕'];

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const captions = [
		'证据记在六个地方：计划草稿（draft）、可执行计划（plan）、benchmark.csv（或另一张记录表）、候选清单（candidates.jsonl）、性能分析（profile/）、runs/ 或 outputs/（生成产物）。',
		'对着证据三选一：保留（keep）、再改一版（revise）、拒绝（reject）——来自最小循环第 8 步。',
		'晋升（Promote）的两个条件：满足任务契约（task contract），并且有证据表明它改善或保持目标指标（target metric）。',
		'拒绝也要写原因，不要悄悄丢掉。导出（export）是独立可选项：候选通过校验命令（validation command）后即可导出，不要求先晋升。'
	];
</script>

<FigShell
	count={STEPS.length}
	bind:step
	bind:playing
	bind:speed
	ms={3400}
	titles={['证据在哪', '怎么决定', '晋升条件', '拒绝留痕']}
	caption={captions[step]}
>
	<figure class="fig">
		<svg
			viewBox={`0 0 ${W} ${H}`}
			role="img"
			aria-label="KDA 的证据与晋升：证据记录（Evidence Records）的六个文件、保留/再改/拒绝三种决定、晋升规则（Promotion Rule）的两个条件，以及拒绝要写原因"
		>
			<!-- 顶：四个话题，点哪个看哪个 -->
			{#each STEPS as label, i (label)}
				{@const on = i === step}
				<g
					class="hit"
					role="button"
					tabindex="0"
					aria-label={`看第 ${i + 1} 步：${label}`}
					opacity={on ? 1 : 0.6}
					onclick={() => (step = i)}
					onkeydown={(e) => {
						if (e.key === 'Enter' || e.key === ' ') {
							e.preventDefault();
							step = i;
						}
					}}
				>
					<title>{`点这里看：${label}`}</title>
					<rect
						x={40 + i * 166}
						y="22"
						width="152"
						height="30"
						rx="15"
						fill={on ? '#ffffff' : '#fbfdff'}
						stroke={on ? '#6d94cc' : '#d7dee7'}
						stroke-width={on ? 2 : 1}
					/>
					<text x={40 + i * 166 + 76} y="42" text-anchor="middle" font-size="9.2" font-weight={on ? '700' : '400'} fill="#334155">{label}</text>
				</g>
			{/each}

			<!-- 左：证据写在哪 -->
			<g opacity={step === 0 ? 1 : 0.6}>
				<rect x="40" y="76" width="470" height="320" rx="10" fill="#fbfdff" stroke="#cbd5e1" />
				<text x="58" y="102" font-size="10.5" font-weight="700" fill="#334155">证据记在哪：六个文件（Evidence Records）</text>
				{#each FILES as f, i (f.name)}
					<text x="58" y={122 + i * 42} font-size="9.8" font-weight="700" fill="#1e293b">{f.name}</text>
					<text x="58" y={136 + i * 42} font-size="8.4" fill={DIM}>{f.desc}</text>
				{/each}
				<line x1="58" y1="360" x2="492" y2="360" stroke="#edf2f7" />
				<text x="58" y="376" font-size="8.2" fill="#475467">任务工作区（task workspace）保存：代码、测试、数据集、</text>
				<text x="58" y="388" font-size="8.2" fill="#475467">基准脚本、私有规则和生成产物。</text>
			</g>

			<!-- 右：三种决定 -->
			<g opacity={step === 0 ? 0.6 : 1}>
				<rect x="530" y="76" width="510" height="320" rx="10" fill="#fbfdff" stroke="#cbd5e1" />
				<text x="548" y="102" font-size="10.5" font-weight="700" fill="#334155">记录之后，怎么决定去留</text>
				{#each DECISIONS as d, i (d.k)}
					{@const on = step === 1 || (step === 2 && i === 0) || (step === 3 && i === 2)}
					{@const t = FIG[d.tone]}
					<rect
						x="548"
						y={122 + i * 60}
						width="474"
						height="48"
						rx="8"
						fill={t.fill}
						stroke={on ? t.stroke : '#d7dee7'}
						stroke-width={on ? 2 : 1}
					/>
					<text x="562" y={140 + i * 60} font-size="10" font-weight="700" fill="#1e293b">{d.title}</text>
					<text x="562" y={156 + i * 60} font-size="8.6" fill="#475467">{d.sub}</text>
				{/each}

				<!-- 晋升规则 -->
				<g opacity={step >= 2 ? 1 : 0.45}>
					<rect
						x="548"
						y="296"
						width="474"
						height="88"
						rx="8"
						fill="#fffdf5"
						stroke={step >= 2 ? '#e09a3e' : '#e7d3a3'}
						stroke-width={step >= 2 ? 2 : 1}
					/>
					<text x="562" y="314" font-size="9.2" font-weight="700" fill="#7a5a1e">晋升规则（Promotion Rule）</text>
					<text x="562" y="330" font-size="8.4" fill="#475467">条件：满足任务契约（task contract），而且有证据表明</text>
					<text x="562" y="344" font-size="8.4" fill="#475467">它改善或保持目标指标（target metric）。</text>
					<text x="562" y="360" font-size="8.0" fill="#7a5a1e">两条缺一不可：契约定得清，指标也要量得出。</text>
				</g>
			</g>

			<!-- 底带 -->
			<rect x="40" y="412" width="1000" height="88" rx="9" fill="#fffdf5" stroke={step === 3 ? '#e09a3e' : '#e7d3a3'} stroke-width={step === 3 ? 2 : 1} />
			<text x="56" y="434" font-size="9.2" font-weight="700" fill="#7a5a1e">
				拒绝（reject）也要写原因：不要悄悄丢掉被拒绝的候选。
			</text>
			<text x="56" y="452" font-size="8.8" fill="#475467">
				证据要能还原过程：格式不必统一，但要让人能看懂改了什么、量了什么、为什么晋升。
			</text>
			<text x="56" y="468" font-size="8.8" fill="#475467">
				导出（export）是独立可选项：候选通过校验命令（validation command）后即可导出，不要求先晋升。
			</text>
			<text x="56" y="484" font-size="8.6" fill={DIM}>
				来源：仓库 main 分支 docs/agent-flow.md 的证据记录 / 晋升规则、最小循环第 8 步；docs/huggingface-export.md 开头。
			</text>
		</svg>
	</figure>
</FigShell>

<style>
	.hit {
		cursor: pointer;
	}
	.hit:hover {
		opacity: 1;
	}
	.hit:focus-visible {
		outline: 2px solid #818cf8;
		outline-offset: 2px;
	}
	.fig {
		margin: 0;
	}
</style>
