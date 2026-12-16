<script lang="ts">
	/**
	 * 「知识从哪来」：语料里的知识有出处，每轮候选由检索选出。
	 *
	 * 这张图补的是前五张图没回答的问题：总图里「⑤ 搜索 · 每轮一个候选」，
	 * 那个候选到底从哪儿来？这里按 InferRSI 参考实现的代码画两层：
	 *   1) 语料来源：上游仓库 / 文档 / 论文 / PR / 内部案例 → 条目 → 只读 generation；
	 *   2) 每轮选知识候选：read --task 选入口 → find 词法排序 → read 固定 revision；
	 *      待测的优化候选则由 Agent 自己改代码，不是从知识库里挑。
	 *
	 * 口径：结构与字段照代码（skill_library / knowledge_find / ranking_policy），
	 * 93 skills、48 records 等数字是参考仓库当前快照，不是通用不变量。
	 */
	import FigShell from '../FigShell.svelte';
	import { FIG, DIM, LEAD, PANEL_EDGE } from '../palette';
	import { wrap } from '../wrap';

	const W = 1080;
	const X0 = 30;
	const CW = 160;
	const GAP = 12;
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
			name: '① 内容来源',
			sub: '材料从哪来',
			tone: 'io',
			fields: [
				{
					k: '进来什么',
					c: '#6d94cc',
					v: '上游仓库、论文、官方文档、PR（合并请求）、专家材料；以及内部 campaign（一次连续优化）的诊断材料，例如 issue（问题单）、run（运行记录）、artifact（产物）。'
				},
				{
					k: '怎么做',
					c: '#e09a3e',
					v: '把每个来源的网址、commit（版本号）、读过的文件路径记进 docs/reference-matrix.md（来源总清单）；状态分为 mined（已提取）、located-not-mined（找到但没提取）、unknown（未知）、out-of-scope（不在范围内）。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '来源清单 + 读过的文件列表；mined（已提取）只表示提成了候选知识，不等于做过实验验证。'
				},
				{
					k: '谁在做',
					c: '#94a3b8',
					v: '人工或作者提取并登记；reference-matrix.md 是来源总账，searchspace-matrix.md 记录覆盖了哪些范围。'
				},
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '每个来源都有固定版本号（pin）、检查范围和状态；上游 benchmark（基准测试）的数字标为 author-reported（作者自报）。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '只写「看过某个仓库」却没有文件路径和版本号：不能算知识，过后也无法追回出处。'
				}
			]
		},
		{
			name: '② 条目',
			sub: '过程 / 事实 / 案例',
			tone: 'white',
			fields: [
				{
					k: '进来什么',
					c: '#6d94cc',
					v: '已登记的来源材料，以及要沉淀下来的流程、发现、案例。'
				},
				{
					k: '怎么做',
					c: '#e09a3e',
					v: '过程写成 skill（技能说明，SKILL.md）；一条发现写成一个 record（事实记录 JSON）；案例写进 casebook（案例集）的 cases/*.json。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '当前快照：93 个 skill（任务 8 / 系统 56 / 操作手册 19 / 工作流 8 / 案例集 2）+ 48 条 record（事实记录，全是 v2、imported（导入））+ 案例。'
				},
				{
					k: '谁在做',
					c: '#94a3b8',
					v: '作者或贡献者编写，经评审（review）后通过 PR（合并请求）进库；提交前不改正在运行的语料。'
				},
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '每条都带 metadata.inferrsi.sources（网址 + commit 版本号 + 路径）或 record sources（网址 / 版本号 / 定位 / 内容哈希 content_sha256）。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '状态：candidate（候选）/ imported（导入）；实际验证：not_run（未运行）。没验证过就不能写成已验证。'
				}
			]
		},
		{
			name: '③ 只读语料库',
			sub: '打包成只读版本',
			tone: 'in',
			fields: [
				{
					k: '进来什么',
					c: '#6d94cc',
					v: '条目、拆分/组合描述文件（atom / composition）与发布许可。'
				},
				{
					k: '怎么做',
					c: '#e09a3e',
					v: 'build.py（打包脚本）构建不可变的 generation（语料版本）；skill-index.json 注册 93 个 skill；.github/release-knowledge/grant.json 决定能否再分发。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '_compiled/_provenance.json（打包来源记录）：源仓库版本号 + 输入文件哈希；redistribute:false（禁止再分发）的材料打包时跳过。'
				},
				{
					k: '谁在做',
					c: '#94a3b8',
					v: '打包流程 + 评审 grant（发布许可）；安装后只读，运行时不再改语料。'
				},
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '同一份 generation（语料版本）能复现；查询时记下 ranking policy（排序规则）、版本与语料来源。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '把打包哈希当成单条说法的出处：_provenance（来源记录）只说明哪份输入打成了哪份语料。'
				}
			]
		},
		{
			name: '④ 检索',
			sub: '先选任务，再搜知识',
			tone: 'attn',
			fields: [
				{
					k: '进来什么',
					c: '#6d94cc',
					v: '本轮诊断 / 问题；请求的验收结果；可选的 --skill-root checkout（技能目录）、--store bundle（语料包）、外部通道（外部知识源）。'
				},
				{
					k: '怎么做',
					c: '#e09a3e',
					v: '先用 read --task 从 7 个 primary task（主任务）里选一个，8 个 task-entry（任务入口）不参加 find 排名；再用 find <问题> --session <目录> 在语料里搜索。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: 'find 命中（默认 kinds=case, skill, record，即案例/技能/记录；limit 5 即最多 5 条）+ 固定 read_args（读取参数）；read 后留存正文、revision（版本号）、回执。'
				},
				{
					k: '谁在做',
					c: '#94a3b8',
					v: 'Agent（智能体）提问并读命中；Indexer（索引器）校验 scope（范围）、policy（规则）、generation（语料版本）并记账。'
				},
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '只有 knowledge on（知识开关打开）才允许；ranking policy（排序规则，6 个权重、版本、config_sha256）与语料随 plan（计划）一起固定。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '把 task-entry（任务入口）当普通 skill 来搜：找不到；它只是入口，不参加 find 排名。'
				}
			]
		},
		{
			name: '⑤ 排序',
			sub: '按固定规则打分',
			tone: 'ffn',
			fields: [
				{
					k: '进来什么',
					c: '#6d94cc',
					v: '查询词 + 只读语料 + 固定的排序规则；默认字段权重：title（标题）5 / summary（摘要）4 / tags（标签）4 / findings（发现）4 / applicability（适用范围）2 / body（正文）1。'
				},
				{
					k: '怎么做',
					c: '#e09a3e',
					v: 'query（查询词）按 query_aliases.json（同义词表）单向扩展；每个词得分 = IDF（稀有度）× 字段权重 × sqrt(出现次数)；不同实现方式再 ×0.5。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '按 score（分数）→ state（状态）→ identity（身份）→ ref（引用）排序，返回前 k 条与 --explain 的 matched（匹配项）；命中带固定 read_args（读取参数）。'
				},
				{
					k: '谁在做',
					c: '#94a3b8',
					v: 'knowledge_find.rank + Corpus.score（排序与打分函数）；按字词匹配的确定性规则，不是训练出来的排序模型。'
				},
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '至少命中一个正分词；state（状态）权重：validated（已验证）3 / author_reported（作者自报）与 historical_observation（历史观察）2 / candidate（候选）与 imported（导入）1。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '把文字命中当成「机制适用」：返回文案写明 not a claim that material applies（不保证材料适用）；适用与否要 Agent 读正文判断。'
				}
			]
		},
		{
			name: '⑥ 写候选',
			sub: '知识只当参考',
			tone: 'out',
			fields: [
				{
					k: '进来什么',
					c: '#6d94cc',
					v: '本轮读过的知识、诊断证据、声明允许改动的范围（scope）。'
				},
				{
					k: '怎么做',
					c: '#e09a3e',
					v: 'Agent 自己改 working_candidate（正在改的版本）形成 diff（改动差异），再执行 session round --candidate <路径> --hypothesis ...；可附 --alternative（替代方案）、--selection-reason（选择理由）。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: 'round（轮次）记录假设、替代方案、选择理由、knowledge_refs（引用的知识，必须指向本次已读回执）。'
				},
				{
					k: '谁在做',
					c: '#94a3b8',
					v: 'Agent（智能体）选方向、写代码；系统校验引用、固定版本与快照，不替 Agent 选优。'
				},
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '只有 PASS（通过）且严格优于当前最佳（best）才更新最佳；测量与判定环节负责验证。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '把 campaign 自动保存的结果当成自动写回语料库：它只保存交付结果，要写回语料得经评审 PR；screen-candidates（筛选已提交候选）只筛选，不生成新候选。'
				}
			]
		}
	];
	const COLS = [
		[0, 1, 2],
		[3, 4, 5]
	];
	const COL_HINT = ['进来什么 → 怎么做 → 留下什么', '谁在做 / 怎么算走完 / 判错会怎样'];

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
	const H = FOOT_Y + 92;

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const cur = $derived(STEPS[step]);
	const rows = $derived(wrapped[step]);

	const captions = [
		'先有来源清单：仓库、文档、论文、PR 和内部诊断，都记下网址与版本号；「已提取」只是把材料写出来，不是验证。',
		'过程写成 skill（技能说明）、事实写成 record（事实记录）、案例写进 casebook（案例集）；当前快照是 93 个 skill、48 条 record。',
		'打包把条目和描述文件编成只读的 generation（语料版本），记下源版本号与输入哈希；允许再分发的内容才进包。',
		'每轮先选任务，再在知识开关打开时用 find 搜只读语料；任务入口不参加搜索排名。',
		'打分按固定的字词规则：字段权重、稀有度、出现次数、状态权重和固定的并列规则；搜到不等于适用。',
		'知识候选来自搜索，优化候选由 Agent 读完自己改出来；round 只记录假设、理由和引用，通过且更好才更新当前最佳。'
	];
</script>

<FigShell
	count={STEPS.length}
	bind:step
	bind:playing
	bind:speed
	ms={3600}
	titles={STEPS.map((s) => s.name)}
	caption={captions[step]}
>
	<figure class="fig">
		<svg
			viewBox={`0 0 ${W} ${H}`}
			role="img"
			aria-label="知识从哪来：来源清单、条目、只读语料库、每轮检索的固定规则排序，以及待测优化候选由 Agent 自己改代码，而不是从知识库中选择"
		>
			<defs>
				<marker id="rs-know-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
					<path d="M0 0 L10 5 L0 10 z" fill={LEAD} />
				</marker>
			</defs>

			<!-- 六步：卡片本身就是切换器 -->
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
						marker-end="url(#rs-know-arrow)"
					/>
				{/if}
			{/each}

			<!-- 三句口径：什么时候有源头、什么时候能信、候选从哪来 -->
			{#each [
				{ t: '来源有固定版本', s: '网址 + 版本号 + 文件路径 / 哈希', tone: 'io' as const },
				{ t: '语料只读', s: '打包后不再改，带排序规则', tone: 'in' as const },
				{ t: '候选自己写', s: '知识只是参考，不是现成代码', tone: 'out' as const }
			] as b, i (b.t)}
				{@const t = FIG[b.tone]}
				<rect x={X0 + i * 344} y="112" width="332" height="32" rx="7" fill={t.fill} stroke={t.stroke} stroke-opacity="0.55" />
				<text x={X0 + i * 344 + 14} y="133" font-size="9.6" font-weight="700" fill="#1e293b">{b.t}</text>
				<text x={X0 + i * 344 + 110} y="133" font-size="8.8" fill="#475467">← {b.s}</text>
			{/each}

			<!-- 细节板 -->
			<rect x={X0} y={PANEL_Y} width={W - 2 * X0} height={PANEL_H} rx="10" fill="#fbfdff" stroke={PANEL_EDGE} />
			<text x={COL_X[0]} y={PANEL_Y + 26} font-size="11" font-weight="700" fill={FIG[cur.tone].stroke}>
				第 {step + 1} / {STEPS.length} 步 · {cur.name} · {cur.sub}
			</text>
			<text x={W - X0 - 16} y={PANEL_Y + 26} text-anchor="end" font-size="8.6" fill={DIM}>
				点任一步可跳转 · 依据 InferRSI 参考实现 · 93 个 skill / 48 条 record 为当前快照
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

			<!-- 结论带：知识候选 ≠ 优化候选 -->
			<rect x={X0} y={FOOT_Y} width={W - 2 * X0} height="80" rx="9" fill="#fffdf5" stroke="#e7d3a3" />
			<text x={X0 + 18} y={FOOT_Y + 22} font-size="9.8" font-weight="700" fill="#7a5a1e">
				知识候选 ≠ 优化候选
			</text>
			<text x={X0 + 164} y={FOOT_Y + 22} font-size="8.8" fill="#8a6a2a">
				知识候选 = find 搜出的前几条，或 catalog-select（从目录挑选）的卡片；外部通道结果另列，不混排。
			</text>
			<text x={X0 + 18} y={FOOT_Y + 42} font-size="8.9" fill="#1e293b">
				优化候选不是从知识库选出来的：Agent 读完后自行改 working_candidate（正在改的版本），round 只记录假设、替代方案、选择理由与 knowledge_refs（引用的知识）。
			</text>
			<text x={X0 + 18} y={FOOT_Y + 60} font-size="8.5" fill={DIM}>
				来源身份不可互换：skill 的 commit（版本号）、record 的 sha256（内容哈希）、内部 run 的 artifact（产物）各是各的；mined（提取）/ imported（导入）/ 通过读取测试都不等于验证。
			</text>
			<text x={X0 + 18} y={FOOT_Y + 76} font-size="8.2" fill="#94a3b8">
				依据 InferRSI 代码快照 c7bd174d：skill_library（93 个 skill / 48 条 record）· find 默认 5 条 · 字段权重 5/4/4/4/2/1。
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
