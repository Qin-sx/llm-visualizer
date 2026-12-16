<script lang="ts">
	/**
	 * KDA「知识从哪来」：四类来源、版本与许可，以及「知识 ≠ 证据」的边界。
	 *
	 * 口径来自 KDA 仓库 README / CLAUDE.md / THIRD_PARTY_NOTICES.md、
	 * skills/ 下 KernelWiki 的 README / SKILL.md、ncu-report-skill 的 SKILL.md。
	 * KernelWiki 的 2,179 PR、48 wiki 等数字是截止 2026-04-27 的快照，会随上游刷新变化；
	 * 图里不写 benchmark 性能数字，只写来源、分层、固定版本和质量门槛。
	 */
	import FigShell from '$lib/rsi/FigShell.svelte';
	import { FIG, DIM, LEAD, PANEL_EDGE } from '$lib/rsi/palette';
	import { wrap } from '$lib/rsi/wrap';

	const W = 1080;
	const X0 = 30;
	const CW = 192;
	const GAP = 15;
	const CY = 36;
	const CH = 64;
	const cx = (i: number) => X0 + i * (CW + GAP);

	const FS = 10;
	const LH = 14.2;
	const COL_X = [48, 562];
	const TEXT_W = 452;
	const PANEL_Y = 160;
	const ROW_Y0 = PANEL_Y + 66;

	type Field = { k: string; v: string; c: string; tone?: 'gate' | 'miss' };
	type Step = { name: string; sub: string; tone: keyof typeof FIG; fields: Field[] };

	const STEPS: Step[] = [
		{
			name: '① 四类来源',
			sub: '外部 + 本地',
			tone: 'io',
			fields: [
				{
					k: '来源',
					c: '#6d94cc',
					v: 'KDA 自己的文档与提示词（docs/agent-flow.md、prompts/basic-flow.md 等）；外部技能：KernelWiki（领域知识）与 ncu-report-skill（性能分析）；任务本地材料：任务契约、wishlist 的 definition / workloads / baseline、工作区代码与测试。'
				},
				{
					k: '组织',
					c: '#e09a3e',
					v: '第一方文档和提示词留在主仓库；KernelWiki 与 ncu-report-skill 是 skills/ 下的固定版本子模块（README 用软链安装到 ~/.claude/skills）；任务材料留在独立工作区，不写进参考仓库（CLAUDE.md）。'
				},
				{
					k: '出处',
					c: '#4faa3c',
					tone: 'gate',
					v: 'KDA main acdd79343c5e9d0c7cb96289f26fd3f1051ce785；KernelWiki 子模块 76d27b56f804e7e7295d4c570e1e5d7eef4b0a75；ncu-report-skill 子模块 d1887948c7d53690cfe6605f59c1329b8a1c6bb5。'
				},
				{
					k: '维护',
					c: '#94a3b8',
					v: '第一方文档与提示词随 KDA 仓库维护；KernelWiki 与 ncu-report-skill 随各自 skills/ 子模块维护；任务方维护自己的代码、数据、校验与评测。'
				},
				{
					k: '使用',
					c: '#6d94cc',
					v: '外部技能只在相关时用：KernelWiki 做背景研究、ncu-report-skill 出性能证据（CLAUDE.md）；Humanize 是规划插件，不是知识库（README）。'
				},
				{
					k: '边界',
					c: '#cf6a6a',
					tone: 'miss',
					v: '参考仓库保持 task-agnostic（不绑定单一任务）；工作流不绑定单一 benchmark harness 或硬件，下游任务可自加 evaluator、数据集、profiling 工具与领域参考（README）。'
				}
			]
		},
		{
			name: '② 知识库分层',
			sub: 'KernelWiki',
			tone: 'white',
			fields: [
				{
					k: '来源',
					c: '#6d94cc',
					v: '2,179 个 PR 引用（CUTLASS 32 / SGLang 645 / vLLM 833 / FlashInfer 583 / PyTorch 85 / DeepGEMM 1，2025-01～2026-04）；48 个 wiki 综合页、20 篇博客摘要、11 篇官方文档摘要、7 个竞赛页；知识截止 2026-04-27。'
				},
				{
					k: '组织',
					c: '#e09a3e',
					v: 'sources/（原始摘要，不可变）→ wiki/（硬件 / 技术 / 内核 / 模式 / 语言 / 迁移六类综合页）→ queries/（6 个自动生成的交叉索引）；data/ 放 schema、80+ 受控标签、别名、版本声称登记表与 cutoff。'
				},
				{
					k: '出处',
					c: '#4faa3c',
					tone: 'gate',
					v: 'artifacts/ 89 个资产包（原样 64 / 提取 13 / 推导 12）逐包带 PROVENANCE.yaml，固定上游 URL、版本和来源；candidates/ 6 份 ledger 记录 4,222 个已合并 PR 的 include / defer / exclude。'
				},
				{
					k: '维护',
					c: '#94a3b8',
					v: 'KernelWiki 项目维护并校验：validate.py 检查 2,265 个页、89 个包、6 份 ledger，当前 0 errors；2,217 个 source ID 可回指原始 PR / 文档（README / SKILL）。'
				},
				{
					k: '使用',
					c: '#6d94cc',
					v: '五个入口：scripts/query.py 统一搜索（关键词 + 过滤 + 别名感知）、get_page.py 按 id 取页、grep_wiki.py 正则搜索、queries/ 索引与 references/primer + schema + examples。'
				},
				{
					k: '边界',
					c: '#cf6a6a',
					tone: 'miss',
					v: 'Blackwell（SM100）优先；Hopper 页必须写 blackwell_relevance；不覆盖通用 CUDA Q&A、host 侧框架集成、分布式系统（DeepEP / EPLB / DualPipe）；当前快照数字会变。'
				}
			]
		},
		{
			name: '③ 质量与版本',
			sub: '能信到什么程度',
			tone: 'attn',
			fields: [
				{
					k: '来源',
					c: '#6d94cc',
					v: '每个 wiki 页的 frontmatter 与 sources: 字段；PR 页有 inclusion_reason 与 status: merged；技术 / 内核 / 语言页带可编译 snippet（KernelWiki SKILL 的质量保证）。'
				},
				{
					k: '组织',
					c: '#e09a3e',
					v: 'confidence 四级：verified（官方文档 + 上游代码证据）> source-reported（来源自报）> inferred（推断）> experimental（实验性）；版本敏感的说法用 version_sensitive 指向 data/version-claims.yaml。'
				},
				{
					k: '出处',
					c: '#4faa3c',
					tone: 'gate',
					v: 'Triton 3.6.0、CUTLASS 4.5.0 等工具版本固定在 data/tool-versions.yaml；cutoff 日期固定为 2026-04-27（data/refresh-cutoff.yaml）；advance 要跑 refresh 脚本并 bump cutoff。'
				},
				{
					k: '维护',
					c: '#94a3b8',
					v: 'validate.py 保证：2,265 个文件 / 89 个包 / 6 份 ledger，0 errors；verified 页必须有官方文档 + 上游代码证据；技术 / 内核 / 语言页必须有可编译 snippet（SKILL）。'
				},
				{
					k: '使用',
					c: '#6d94cc',
					v: '读结论前先看 confidence、版本和 sources；用 get_page.py --follow-sources 追引用、--body-only 看正文；性能声称要报六字段：gpu、dtype、shape、metric、value、source_id。'
				},
				{
					k: '边界',
					c: '#cf6a6a',
					tone: 'miss',
					v: 'wiki 是二次综合，不是原 PR 本身；KernelWiki 基于上游 76d27b5 做发行版清洗，受限 CuTe DSL 材料省略（THIRD_PARTY_NOTICES）；MIT 只覆盖 KernelWiki 原创材料，内嵌 artifact 按上游 PROVENANCE.yaml；不要把 inferred / experimental 当已验证。'
				}
			]
		},
		{
			name: '④ 怎么查／怎么用',
			sub: '按需检索，不靠猜',
			tone: 'ffn',
			fields: [
				{
					k: '来源',
					c: '#6d94cc',
					v: '任务契约、工作区代码、测试与本地文档；外部技能按需：KernelWiki 做背景研究、ncu-report-skill 出性能证据；prompt 第 3 步只要求查这个任务需要的参考资料。'
				},
				{
					k: '组织',
					c: '#e09a3e',
					v: '先读 references/primer.md 找 canonical page id，再 get_page.py；问题宽时用 query.py（--type / --tag / --repo / --architecture / --symptom 过滤）；精确串用 grep_wiki.py。'
				},
				{
					k: '出处',
					c: '#4faa3c',
					tone: 'gate',
					v: '读过的页面路径 / id、版本或 commit、引用的 source_id 要留下；ncu 产物放工作区 profile/<run>/（REPORT.md、reports/、analysis/），每次 profile 一个新目录（ncu-report-skill）。'
				},
				{
					k: '维护',
					c: '#94a3b8',
					v: 'Agent 负责读和判断；KernelWiki 的页面与索引、ncu-report-skill 的流程与报告模板随各自 skills/ 子模块维护；任务的校验命令和数据集由任务方维护。'
				},
				{
					k: '使用',
					c: '#6d94cc',
					v: 'ncu 的硬顺序：Profile → Diagnose → Plan，不靠猜；先跑 ncu、用 ncu_report 解析、按六个分析维度诊断，再给建议；不要先写修复再找证据。'
				},
				{
					k: '边界',
					c: '#cf6a6a',
					tone: 'miss',
					v: '知识只给方向和参考，不等于对本任务适用；KernelWiki 的命中不是适用证明，ncu 报告也必须来自本任务工作负载；不要把外部 benchmark 数字当成本任务结果。'
				}
			]
		},
		{
			name: '⑤ 知识 ≠ 证据',
			sub: '晋升看任务校验',
			tone: 'out',
			fields: [
				{
					k: '来源',
					c: '#6d94cc',
					v: '知识库和外部技能只作参考；任务的最终依据是任务契约（task contract）、wishlist 的 definition / workloads / baseline，以及本工作区的代码、测试、benchmark 与 profile。'
				},
				{
					k: '组织',
					c: '#e09a3e',
					v: '知识用在背景研究、写草稿（docs/draft.md）和提出候选方向；证据来自校验（validation）、测指标（evaluation / benchmark）、性能分析（profile），最后记到 docs/plan.md、benchmark.csv、candidates.jsonl 等。'
				},
				{
					k: '出处',
					c: '#4faa3c',
					tone: 'gate',
					v: '证据记录六类：docs/draft.md、docs/plan.md、benchmark.csv 或另一张表、candidates.jsonl、profile/、runs/ 或 outputs/（docs/agent-flow.md，Evidence Records）。'
				},
				{
					k: '维护',
					c: '#94a3b8',
					v: '任务方拥有校验命令、数据集、评测和晋升标准；KDA 文档只定义可复用流程，不把任何单一 benchmark 或硬件当默认；任务特定产物不进参考仓库（CLAUDE.md）。'
				},
				{
					k: '使用',
					c: '#6d94cc',
					v: '晋升条件两条：满足任务契约 + 有证据改善或保持目标指标；拒绝（reject）要写原因，再改（revise）要回循环；Humanize 只把草稿转成计划，不产生证据。'
				},
				{
					k: '边界',
					c: '#cf6a6a',
					tone: 'miss',
					v: '外部技能升级要改子模块固定版本并重新审查；知识库不是本任务的晋升裁判，也不替它记录证据。'
				}
			]
		}
	];
	const COLS = [
		[0, 1, 2],
		[3, 4, 5]
	];
	const COL_HINT = ['来源 → 组织 → 出处', '维护 / 使用 / 边界'];

	/** 行高按所有段里最长的那个分配：切步时版面不动，图不会跳 */
	const wrapped = STEPS.map((s) => s.fields.map((f) => wrap(f.v, FS, TEXT_W)));
	const rowH = [0, 1, 2, 3, 4, 5].map((i) => 26 + Math.max(...wrapped.map((w) => w[i].length)) * LH + 12);
	const tops = COLS.map((col) => {
		let y = ROW_Y0;
		return col.map((i) => {
			const top = y;
			y += rowH[i];
			return top;
		});
	});
	const colBottom = COLS.map((col, ci) => tops[ci][tops[ci].length - 1] + rowH[col[col.length - 1]]);

	const PANEL_H = Math.max(...colBottom) - PANEL_Y + 18;
	const FOOT_Y = PANEL_Y + PANEL_H + 14;
	const H = FOOT_Y + 104;

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const cur = $derived(STEPS[step]);
	const rows = $derived(wrapped[step]);

	const captions = [
		'知识有四类来源：KDA 自己的文档/提示词、KernelWiki、ncu-report-skill，以及任务本地材料；每一项都能追到固定版本或工作区文件。',
		'KernelWiki 把 2,179 个 PR 摘要（sources/）综合成 48 个 wiki 页，再用 6 个 queries/ 索引串起来；资产包用 PROVENANCE.yaml 固定上游版本。',
		'知识能信到什么程度看 confidence 和证据来源；verified 需要官方文档 + 上游代码证据，版本敏感的说法登记在 version-claims.yaml。',
		'查知识按需：先 primer，再 query.py/get_page.py/--follow-sources；性能证据用 ncu，顺序固定是 Profile → Diagnose → Plan。',
		'知识只是参考，不是证据：能不能晋升只看任务契约、校验与测量结果；拒绝也要写明原因。'
	];
</script>

<FigShell
	count={STEPS.length}
	bind:step
	bind:playing
	bind:speed
	ms={4000}
	titles={STEPS.map((s) => s.name)}
	caption={captions[step]}
>
	<figure class="fig">
		<svg
			viewBox={`0 0 ${W} ${H}`}
			role="img"
			aria-label="KDA 的知识从哪来：四类来源（KDA 文档与提示词、KernelWiki、ncu-report-skill、任务本地材料）、分层与质量门槛、固定版本与许可、检索方式，以及知识只作参考、晋升依据任务契约与证据"
		>
			<defs>
				<marker id="kd-know-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
					<path d="M0 0 L10 5 L0 10 z" fill={LEAD} />
				</marker>
			</defs>

			<!-- 五步：卡片本身就是切换器 -->
			{#each STEPS as s, i (s.name)}
				{@const t = FIG[s.tone]}
				{@const x = cx(i)}
				{@const done = i < step}
				{@const on = i === step}
				<g
					class="hit"
					role="button"
					tabindex="0"
					aria-label={`跳到第 ${i + 1} 步：${s.name}`}
					opacity={on ? 1 : done ? 0.92 : 0.55}
					onclick={() => (step = i)}
					onkeydown={(e) => {
						if (e.key === 'Enter' || e.key === ' ') {
							e.preventDefault();
							step = i;
						}
					}}
				>
					<title>{`点这里看第 ${i + 1} 步：${s.name} · ${s.sub}`}</title>
					<rect
						x={x}
						y={CY}
						width={CW}
						height={CH}
						rx="9"
						fill={on ? t.fill : '#ffffff'}
						stroke={on ? t.stroke : '#cbd5e1'}
						stroke-width={on ? 2 : 1.2}
					/>
					<text x={x + 14} y={CY + 28} font-size="12.5" font-weight="700" fill="#1e293b">{s.name}</text>
					<text x={x + 14} y={CY + 47} font-size="8.8" fill={DIM}>{s.sub}</text>
					<path d={`M${x} ${CY + CH - 2} h${CW}`} stroke={t.stroke} stroke-width="2.5" opacity={on ? 1 : 0} />
					<path
						d={`M${x + CW - 20} ${CY + 14} l5 5 l8 -10`}
						fill="none"
						stroke="#4faa3c"
						stroke-width="1.8"
						stroke-linecap="round"
						opacity={done ? 1 : 0}
					/>
				</g>
				{#if i < STEPS.length - 1}
					<path
						d={`M${x + CW + 0.5} ${CY + CH / 2} H${x + CW + GAP - 0.5}`}
						stroke={i < step ? '#94a3b8' : '#d7dee7'}
						stroke-width="1.4"
						marker-end="url(#kd-know-arrow)"
					/>
				{/if}
			{/each}

			<!-- 四类来源：先一眼看清有哪些来源 -->
			{#each [
				{ t: 'KDA 文档', s: '契约 / 九步 / 晋升 / 导出', tone: 'io' as const },
				{ t: 'KernelWiki', s: '2,179 PR / 48 wiki', tone: 'attn' as const },
				{ t: 'ncu-report-skill', s: 'B200 / SM100 性能分析', tone: 'ffn' as const },
				{ t: '任务本地', s: 'wishlist + 代码 + 校验', tone: 'white' as const }
			] as chip, i (chip.t)}
				{@const t = FIG[chip.tone]}
				<rect x={X0 + i * 259} y="108" width="249" height="40" rx="7" fill={t.fill} stroke={t.stroke} stroke-opacity="0.55" />
				<text x={X0 + i * 259 + 12} y="124" font-size="9.6" font-weight="700" fill="#1e293b">{chip.t}</text>
				<text x={X0 + i * 259 + 12} y="139" font-size="8.2" fill="#475467">{chip.s}</text>
			{/each}

			<!-- 细节板 -->
			<rect x={X0} y={PANEL_Y} width={W - 2 * X0} height={PANEL_H} rx="10" fill="#fbfdff" stroke={PANEL_EDGE} />
			<text x={COL_X[0]} y={PANEL_Y + 26} font-size="11" font-weight="700" fill={FIG[cur.tone].stroke}>
				第 {step + 1} / {STEPS.length} 步 · {cur.name} · {cur.sub}
			</text>
			<text x={W - X0 - 16} y={PANEL_Y + 26} text-anchor="end" font-size="8.6" fill={DIM}>
				点任一步可跳转 · KDA main acdd793 / KernelWiki cutoff 2026-04-27
			</text>
			<line x1="542" y1={PANEL_Y + 44} x2="542" y2={PANEL_Y + PANEL_H - 18} stroke="#e2e8f0" stroke-width="1" />
			{#each COL_HINT as hint, ci (hint)}
				<text x={COL_X[ci]} y={PANEL_Y + 54} font-size="8.6" fill="#94a3b8">{hint}</text>
			{/each}

			{#each COLS as col, ci (ci)}
				{#each col as fi, k (fi)}
					{@const top = tops[ci][k]}
					{@const f = cur.fields[fi]}
					{@const tint = f.tone === 'gate' ? '#1e6b2a' : f.tone === 'miss' ? '#8a3a3a' : '#1e293b'}
					<rect x={COL_X[ci]} y={top + 1} width="3" height="11" rx="1.5" fill={f.c} />
					<text x={COL_X[ci] + 10} y={top + 11} font-size="9.4" font-weight="700" fill={f.tone ? f.c : DIM}>{f.k}</text>
					{#each rows[fi] as line, li (li)}
						<text x={COL_X[ci]} y={top + 30 + li * LH} font-size={FS} fill={tint}>{line}</text>
					{/each}
				{/each}
			{/each}

			<!-- 结论带：知识 ≠ 证据 -->
			<rect x={X0} y={FOOT_Y} width={W - 2 * X0} height="92" rx="9" fill="#fffdf5" stroke="#e7d3a3" />
			<text x={X0 + 18} y={FOOT_Y + 22} font-size="9.8" font-weight="700" fill="#7a5a1e">
				知识 ≠ 证据：外部知识库只给方向和参考
			</text>
			<text x={X0 + 18} y={FOOT_Y + 42} font-size="8.9" fill="#1e293b">
				KDA 文档与提示词 + KernelWiki（2,179 PR / 48 wiki，cutoff 2026-04-27）+ ncu-report-skill（B200 / SM100 诊断）+ 任务本地材料；Humanize 是规划工具，不是知识库。
			</text>
			<text x={X0 + 18} y={FOOT_Y + 60} font-size="8.9" fill="#1e293b">
				能不能晋升只看任务契约 + 本任务的校验与测量证据；知识命中不是适用证明，外部 benchmark 数字不能当本任务结果。
			</text>
			<text x={X0 + 18} y={FOOT_Y + 79} font-size="8.2" fill="#94a3b8">
				来源：KDA README / CLAUDE.md / THIRD_PARTY_NOTICES.md；KernelWiki README / SKILL；ncu-report-skill SKILL。数字是 KDA main acdd793 / KernelWiki cutoff 2026-04-27 的快照。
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
