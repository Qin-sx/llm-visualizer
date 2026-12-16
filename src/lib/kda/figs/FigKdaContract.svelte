<script lang="ts">
	/**
	 * KDA「任务契约」：把 `docs/agent-flow.md` 的任务契约七项与
	 * `prompts/basic-flow.md` 的八行模板逐项并排。
	 *
	 * 每项用中文说明两份材料各怎么说，再给一句「两边的关系」；不再编
	 * 「回答什么 / 写成什么样 / 判错会怎样」。
	 * 两份清单本身并不一一对应：仓库文档有「输入与输出」，模板没有；模板多了「任务名」。
	 */
	import FigShell from '$lib/rsi/FigShell.svelte';
	import { FIG, DIM } from '$lib/rsi/palette';
	import { wrap } from '$lib/rsi/wrap';

	const W = 1080;
	const QX = 40;
	const QW = 444;
	const QY = 72;
	const QH = 48;
	const QP = 54;

	type Field = {
		name: string;
		sub: string;
		tone: keyof typeof FIG;
		docs: string;
		prompt: string | null;
		rel: string;
	};

	const FIELDS: Field[] = [
		{
			name: '① 目标（Objective）',
			sub: '要达到什么',
			tone: 'io',
			docs: '目标。',
			prompt: '目标：填面向用户的目标\n性能或质量目标：填可量化的目标（如果有）',
			rel: '仓库只列了「目标」；提示词模板把它拆成两行：目标是什么，以及可测的目标值（如果没有可测目标，就不填）。'
		},
		{
			name: '② 输入输出（Inputs and outputs）',
			sub: '给什么、产出什么',
			tone: 'white',
			docs: '输入与输出。',
			prompt: null,
			rel: '仓库把它列为任务契约的一项，但提示词模板的 8 行里没有这一项——填模板时要自己补上输入与输出。'
		},
		{
			name: '③ 正确性要求（Correctness）',
			sub: '结果怎样算对',
			tone: 'in',
			docs: '正确性要求。',
			prompt: '正确性要求：填需要的行为、误差范围，或必须保持不变的条件。',
			rel: '两边同名；提示词模板写明要填三类：需要的行为（required behavior）、误差范围（tolerances）、必须保持不变的条件（invariants）。'
		},
		{
			name: '④ 约束（Constraints）',
			sub: '实现语言、依赖、接口、部署',
			tone: 'attn',
			docs: '对实现语言、依赖、接口（API）或部署方式的约束。',
			prompt: '允许的实现方式：填语言、库、接口或约束。',
			rel: '仓库从「约束」角度列语言、依赖、接口（API）、部署；提示词模板叫「允许的实现方式（Allowed implementation approaches）」，括号里仍是语言、库、接口或约束。'
		},
		{
			name: '⑤ 校验命令（Validation）',
			sub: '怎么证明结果正确',
			tone: 'ffn',
			docs: '校验命令。',
			prompt: '校验命令：填能证明结果正确的命令。',
			rel: '两边同名；提示词模板说明：这条命令用来证明结果正确（proves correctness）。'
		},
		{
			name: '⑥ 评测命令（Evaluation）',
			sub: '怎么量目标指标（若与校验不同）',
			tone: 'out',
			docs: '评测命令（如果与校验不同）。',
			prompt: '评测命令：填测量目标指标的命令（如果与校验不同）。',
			rel: '两边同名；都注明「如果与校验不同」，提示词模板补出它量的是目标指标（target）。'
		},
		{
			name: '⑦ 晋升标准（Promotion）',
			sub: '什么条件算可接受',
			tone: 'op',
			docs: '晋升标准。',
			prompt: '晋升标准：填候选被接受前必须成立的条件。',
			rel: '两边同名；提示词模板说清：这是候选被接受（accepted）前必须成立的条件。'
		}
	];

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const PX = 504;
	const PW = 536;
	const PY = 72;
	const FS = 10;
	const LH = 14.2;
	const TW = PW - 36;

	const wrapped = FIELDS.map((f) => ({
		docs: wrap(f.docs, FS, TW),
		prompt: f.prompt
			? f.prompt.split('\n').flatMap((p) => wrap(p, FS, TW))
			: wrap('—（模板里没有独立一行）', FS, TW),
		rel: wrap(f.rel, FS, TW)
	}));
	const maxDocs = Math.max(...wrapped.map((w) => w.docs.length));
	const maxPrompt = Math.max(...wrapped.map((w) => w.prompt.length));
	const maxRel = Math.max(...wrapped.map((w) => w.rel.length));
	const blockH = [maxDocs, maxPrompt, maxRel].map((n) => 28 + n * LH + 10);
	const yDocs = PY + 66;
	const yPrompt = yDocs + blockH[0];
	const yRel = yPrompt + blockH[1];
	const PH = Math.max(yRel + blockH[2] - PY + 10, QY + 7 * QP - PY);
	const BAND_Y = Math.max(QY + 7 * QP, PY + PH) + 16;
	const H = BAND_Y + 64;

	const cur = $derived(FIELDS[step]);
	const r = $derived(wrapped[step]);

	const captions = [
		'仓库的「目标」对应提示词模板的两行：目标是什么（面向用户的目标），以及可测的目标值（如果有）。',
		'仓库把「输入和输出」列进任务契约，但提示词的 8 行模板没有这一行——填模板时要自己补。',
		'「正确性要求」两边同名；提示词模板写明要填：需要的行为、误差范围或必须保持不变的条件。',
		'仓库叫「约束」（语言、依赖、接口、部署）；提示词模板叫「允许的实现方式」（语言、库、接口或约束）。',
		'「校验命令」两边同名；提示词模板说明：这条命令要能证明结果正确。',
		'「评测命令」两边都限定「如果与校验不同」；提示词模板补了一句：它量的是目标指标。',
		'「晋升标准」两边同名；提示词模板说：这是候选被接受前必须成立的条件。'
	];
</script>

<FigShell
	count={FIELDS.length}
	bind:step
	bind:playing
	bind:speed
	ms={3800}
	titles={['目标', '输入输出', '正确性', '约束', '怎么验对', '怎么量指标', '晋升标准']}
	caption={captions[step]}
>
	<figure class="fig">
		<svg
			viewBox={`0 0 ${W} ${H}`}
			role="img"
			aria-label="KDA 任务契约的两份清单对照：仓库文档 docs/agent-flow.md 列 7 项，提示词 prompts/basic-flow.md 是 8 行模板，逐项对照两份清单并指出差异"
		>
			<text x={QX} y="56" font-size="10.5" font-weight="700" fill="#334155">任务契约（Task Contract）· 仓库列 7 项，提示词模板 8 行</text>
			<text x={QX + QW} y="56" text-anchor="end" font-size="8.4" fill="#94a3b8">点左边任一项，右边看两份清单怎么对应</text>

			{#each FIELDS as f, i (f.name)}
				{@const on = i === step}
				{@const past = i < step}
				{@const t = FIG[f.tone]}
				<g
					class="hit"
					role="button"
					tabindex="0"
					aria-label={`跳到第 ${i + 1} 项：${f.name}`}
					opacity={on ? 1 : past ? 0.92 : 0.55}
					onclick={() => (step = i)}
					onkeydown={(e) => {
						if (e.key === 'Enter' || e.key === ' ') {
							e.preventDefault();
							step = i;
						}
					}}
				>
					<title>{`点这里看第 ${i + 1} 项：${f.name}`}</title>
					<rect
						x={QX}
						y={QY + i * QP}
						width={QW}
						height={QH}
						rx="8"
						fill={on ? '#ffffff' : '#fbfdff'}
						stroke={on ? '#6d94cc' : '#d7dee7'}
						stroke-width={on ? 2 : 1}
					/>
					<rect x={QX} y={QY + i * QP} width="4" height={QH} rx="2" fill={t.stroke} opacity={on ? 1 : 0.55} />
					<text x={QX + 18} y={QY + i * QP + 21} font-size="10.6" font-weight="700" fill="#1e293b">{f.name}</text>
					<text x={QX + 18} y={QY + i * QP + 37} font-size="8.6" fill={DIM}>{f.sub}</text>
				</g>
			{/each}

			<!-- 右：两份清单 + 差异 -->
			<rect x={PX} y={PY} width={PW} height={PH} rx="10" fill="#fbfdff" stroke="#cbd5e1" />
			<text x={PX + 18} y={PY + 26} font-size="11" font-weight="700" fill={FIG[cur.tone].stroke}>
				第 {step + 1} / {FIELDS.length} 项 · {cur.name}
			</text>
			<line x1={PX + 16} y1={PY + 42} x2={PX + PW - 16} y2={PY + 42} stroke="#e2e8f0" />

			<text x={PX + 18} y={yDocs + 10} font-size="9.4" font-weight="700" fill="#334155">仓库文档 · docs/agent-flow.md 的 7 项字段</text>
			{#each r.docs as line, li (li)}
				<text x={PX + 18} y={yDocs + 28 + li * LH} font-size={FS} fill="#1e293b">{line}</text>
			{/each}

			<text x={PX + 18} y={yPrompt + 10} font-size="9.4" font-weight="700" fill="#1e6b2a">提示词模板 · prompts/basic-flow.md 的 8 行字段</text>
			{#each r.prompt as line, li (li)}
				<text x={PX + 18} y={yPrompt + 28 + li * LH} font-size={FS} fill={cur.prompt ? '#1e293b' : DIM}>{line}</text>
			{/each}

			<text x={PX + 18} y={yRel + 10} font-size="9.4" font-weight="700" fill="#8a3a3a">两边怎么对应</text>
			{#each r.rel as line, li (li)}
				<text x={PX + 18} y={yRel + 28 + li * LH} font-size={FS} fill="#475467">{line}</text>
			{/each}

			<!-- 底带 -->
			<rect x={QX} y={BAND_Y} width={W - 2 * QX} height="46" rx="8" fill="#fffdf5" stroke="#e7d3a3" />
			<text x={QX + 16} y={BAND_Y + 19} font-size="9.2" font-weight="700" fill="#7a5a1e">
				两份清单并不一一对应：仓库的 7 项里有「输入与输出」，提示词模板的 8 行里有「任务名」；其余字段措辞略有差别。
			</text>
			<text x={QX + 16} y={BAND_Y + 35} font-size="8.6" fill={DIM}>
				仓库 main 分支 docs/agent-flow.md 的「任务契约」列 7 项；prompts/basic-flow.md 的「任务契约」是 8 行模板（用法见 prompts/README.md）。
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
