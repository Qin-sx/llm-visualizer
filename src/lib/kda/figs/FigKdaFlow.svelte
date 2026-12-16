<script lang="ts">
	/**
	 * KDA「九步循环」：`docs/agent-flow.md` 的最小循环九步。
	 *
	 * 光有九步名字不够，这里把每一步两份材料各怎么说并排摆出来：
	 * 左边把 `docs/agent-flow.md` 与 `prompts/basic-flow.md` 的说法改写成中文，
	 * 右边是这一步留下什么、还要注意什么。
	 *
	 * 不再给每一步编「判错会怎样」——文档里没有按步写失败模式的地方，
	 * 明确写出来的硬规矩只有三句（下面三枚胶囊），其余按文档意思直说。
	 */
	import FigShell from '$lib/rsi/FigShell.svelte';
	import { FIG, DIM, LEAD, LOOP, PANEL_EDGE } from '$lib/rsi/palette';
	import { wrap } from '$lib/rsi/wrap';

	const W = 1080;
	const X0 = 24;
	const CW = 104;
	const GAP = 12;
	const CY = 42;
	const CH = 64;
	const cx = (i: number) => X0 + i * (CW + GAP);
	const CX4 = cx(4);
	const CX8 = cx(8);

	const FS = 10;
	const LH = 14.2;
	const COL_X = [48, 562];
	const TEXT_W = 452;
	const PILL_Y = 110;
	const PANEL_Y = 160;
	const ROW_Y0 = PANEL_Y + 66;

	type Field = { k: string; v: string; c: string };
	type Step = { name: string; sub: string; tone: keyof typeof FIG; fields: Field[] };

	const STEPS: Step[] = [
		{
			name: '① 定任务',
			sub: '写清任务约定',
			tone: 'io',
			fields: [
				{
					k: '最小循环（docs/agent-flow.md）',
					c: '#6d94cc',
					v: '写清任务契约。'
				},
				{
					k: '提示词任务契约（prompts/basic-flow.md）',
					c: '#e09a3e',
					v: '任务契约块（不在工作流程里）：8 行模板——任务名、目标、正确性要求、性能或质量目标、允许的实现方法、校验命令、评测命令、晋升标准。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '一份填好任务细节的提示词（prompts/basic-flow.md 的任务契约块）。'
				},
				{
					k: '要点',
					c: '#94a3b8',
					v: '仓库的 Task Contract（任务契约）列 7 项；提示词模板是 8 行。两份清单并不一一对应，对照见「任务契约」一节。'
				}
			]
		},
		{
			name: '② 读仓库',
			sub: '先看现状',
			tone: 'white',
			fields: [
				{
					k: '最小循环（docs/agent-flow.md）',
					c: '#6d94cc',
					v: '让 agent 检查本地工作区。'
				},
				{
					k: '提示词工作流程（prompts/basic-flow.md）',
					c: '#e09a3e',
					v: '① 读仓库结构、现有实现、测试和任务文档；② 找到现有基线的行为与验证路径；③ 只查这个任务需要的参考资料。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '对现状的了解：现在怎样、怎么验证、这个任务需要查哪些资料。'
				},
				{
					k: '要点',
					c: '#94a3b8',
					v: '提示词把读仓库拆成 3 步，并限定只查这个任务需要的资料。'
				}
			]
		},
		{
			name: '③ 写草稿',
			sub: 'docs/draft.md',
			tone: 'in',
			fields: [
				{
					k: '最小循环（docs/agent-flow.md）',
					c: '#6d94cc',
					v: '让 agent 写 docs/draft.md。'
				},
				{
					k: '提示词工作流程（prompts/basic-flow.md）',
					c: '#e09a3e',
					v: '把实现计划草稿写到 docs/draft.md。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: 'docs/draft.md——证据记录里的第一版计划草稿。'
				},
				{
					k: '要点',
					c: '#94a3b8',
					v: '草稿要写清 6 件事：现在的基线及怎么验证 / 主要风险与未知 / 候选方向按价值与风险排序 / 下一步具体动作 / 怎么验对与怎么量指标的命令 / 保留、修改、拒绝各需要什么证据。提示词要求：草稿没写出来之前不要开始改代码。'
				}
			]
		},
		{
			name: '④ 转计划',
			sub: 'docs/plan.md',
			tone: 'attn',
			fields: [
				{
					k: '最小循环（docs/agent-flow.md）',
					c: '#6d94cc',
					v: '把草稿转成可执行的计划。'
				},
				{
					k: '提示词工作流程（prompts/basic-flow.md）',
					c: '#e09a3e',
					v: '改代码之前，先把草稿变成可执行的计划。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: 'docs/plan.md——证据记录里的可执行计划。'
				},
				{
					k: '要点',
					c: '#94a3b8',
					v: 'README：可以手工从草稿转成计划，也可以用 Humanize 这类规划工具。'
				}
			]
		},
		{
			name: '⑤ 写候选',
			sub: '一次只改一个',
			tone: 'op',
			fields: [
				{
					k: '最小循环（docs/agent-flow.md）',
					c: '#6d94cc',
					v: '实现第一个候选。'
				},
				{
					k: '提示词工作流程（prompts/basic-flow.md）',
					c: '#e09a3e',
					v: '一次只实现一个候选；最终改动要限制在任务契约范围内。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: 'runs/ 或 outputs/ 里的生成物；候选名、它由哪一版改来（parent）、当前状态记进 candidates.jsonl。'
				},
				{
					k: '要点',
					c: '#94a3b8',
					v: '提示词工作流程第 8 步要求：把候选结果、它由哪一版改来，以及证据记进工作区。'
				}
			]
		},
		{
			name: '⑥ 查对错',
			sub: '跑校验命令',
			tone: 'ffn',
			fields: [
				{
					k: '最小循环（docs/agent-flow.md）',
					c: '#6d94cc',
					v: '校验正确性。'
				},
				{
					k: '提示词工作流程（prompts/basic-flow.md）',
					c: '#e09a3e',
					v: '每个有意义的候选之后都要跑校验。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '校验结果（怎么算对的命令写在任务契约里）。'
				},
				{
					k: '要点',
					c: '#94a3b8',
					v: '任务契约要求提前写死校验命令：填能证明结果正确的命令。'
				}
			]
		},
		{
			name: '⑦ 测指标',
			sub: '跑评测命令',
			tone: 'out',
			fields: [
				{
					k: '最小循环（docs/agent-flow.md）',
					c: '#6d94cc',
					v: '适用时测目标指标。'
				},
				{
					k: '提示词任务契约（prompts/basic-flow.md）',
					c: '#e09a3e',
					v: '评测命令：填能测量目标指标的命令（如果与校验不同）。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: 'benchmark.csv 或另一张可量化结果的表；profile/（性能分析结果或报告摘要）。'
				},
				{
					k: '要点',
					c: '#94a3b8',
					v: '仓库文档限定只有适用时才测；评测命令是任务契约的一项。'
				}
			]
		},
		{
			name: '⑧ 记证据',
			sub: '记下并决定',
			tone: 'state',
			fields: [
				{
					k: '最小循环（docs/agent-flow.md）',
					c: '#6d94cc',
					v: '记录证据，并决定保留、再改一版还是拒绝这个候选。'
				},
				{
					k: '提示词工作流程（prompts/basic-flow.md）',
					c: '#e09a3e',
					v: '把候选结果、它由哪一版改来，以及证据记进工作区。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: 'candidates.jsonl（候选名、由哪一版改来、状态）、benchmark.csv、profile/、runs/ 或 outputs/。'
				},
				{
					k: '要点',
					c: '#94a3b8',
					v: '晋升规则（Promotion Rule）：满足任务契约，并且有证据证明指标变好或没变差，才能晋升；拒绝也要写原因，不要悄悄丢掉。'
				}
			]
		},
		{
			name: '⑨ 再循环',
			sub: '达标或写阻塞',
			tone: 'white',
			fields: [
				{
					k: '最小循环（docs/agent-flow.md）',
					c: '#6d94cc',
					v: '重复循环，直到满足晋升标准，或把剩余阻塞说明白。'
				},
				{
					k: '提示词工作流程（prompts/basic-flow.md）',
					c: '#e09a3e',
					v: '—（提示词工作流程没有单独的「再循环」一步；第 9 步是：把最终改动限制在任务契约范围内。）'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '达到晋升标准的候选；或者一份写清剩余阻塞的说明。'
				},
				{
					k: '要点',
					c: '#94a3b8',
					v: '两种合法结束方式都在仓库文档第 9 步：达到晋升标准，或把剩余阻塞写明白。'
				}
			]
		}
	];

	const COLS = [
		[0, 1],
		[2, 3]
	];
	const COL_HINT = ['最小循环 + 提示词', '留下什么 + 要点'];

	/** 行高按「所有段里最长的那个」分配：切步时版面不动，图不会跳 */
	const wrapped = STEPS.map((s) => s.fields.map((f) => wrap(f.v, FS, TEXT_W)));
	const rowH = [0, 1, 2, 3].map((i) => 26 + Math.max(...wrapped.map((w) => w[i].length)) * LH + 12);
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
	const H = FOOT_Y + 98;

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const cur = $derived(STEPS[step]);
	const rows = $derived(wrapped[step]);

	const captions = [
		'定任务：仓库的 Task Contract（任务契约）列 7 项；提示词模板是 8 行，两处字段并不完全对得上。',
		'读仓库：看结构、已有实现、测试和任务文档 → 找到现在的基线与正确的验证路径 → 只查这个任务需要的资料。',
		'写草稿：先写 docs/draft.md，把 6 个问题写清楚；草稿没写出来前不要开始改代码。',
		'转计划：把草稿变成能照着做的计划 docs/plan.md；README 说可以手工写，也可以交给 Humanize 这类规划工具。',
		'写候选：一次只改一个版本；每个有意义的候选之后都跑校验（validation），最终改动不超出任务契约。',
		'查对错：仓库第 6 步 + 提示词第 7 步；校验命令写在任务契约里，不是最后一刻临时想的。',
		'测指标：仓库第 7 步只在适用时才测；评测命令也在任务契约里，读数与性能分析结果都进证据记录。',
		'记证据并决定：保留（keep）/ 再改一版（revise）/ 拒绝（reject）三选一；满足任务契约 + 有证据证明指标变好或没变差才能晋升，拒绝也要写原因。',
		'再循环：一直到达到晋升标准，或者把剩余阻塞写明白——仓库文档把这两种都算合法结束方式。'
	];
</script>

<FigShell
	count={STEPS.length}
	bind:step
	bind:playing
	bind:speed
	ms={4200}
	titles={STEPS.map((s) => s.name)}
	caption={captions[step]}
>
	<figure class="fig">
		<svg
			viewBox={`0 0 ${W} ${H}`}
			role="img"
			aria-label="KDA 九步主循环：定任务、读仓库、写草稿、转计划、写候选、查对错、测指标、记证据、再循环；每步并排给出两份流程说明、留下什么和要点"
		>
			<defs>
				<marker id="kd-flow-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
					<path d="M0 0 L10 5 L0 10 z" fill={LEAD} />
				</marker>
			</defs>

			<!-- 九步：既当步进开关用，点哪张跳哪步 -->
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
					<text x={x + 10} y={CY + 25} font-size="11.5" font-weight="700" fill="#1e293b">{s.name}</text>
					<text x={x + 10} y={CY + 43} font-size="8.4" fill={DIM}>{s.sub}</text>
					<path d={`M${x} ${CY + CH - 2} h${CW}`} stroke={t.stroke} stroke-width="2.5" opacity={on ? 1 : 0} />
					<path
						d={`M${x + CW - 18} ${CY + 12} l5 5 l8 -10`}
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
						marker-end="url(#kd-flow-arrow)"
					/>
				{/if}
			{/each}

			<!-- ⑨ 回到 ⑤：revise 时带着证据回实现 -->
			<g opacity={step >= 7 ? 1 : 0.4}>
				<path
					d={`M${CX8 + CW / 2} ${CY - 1} C ${CX8 + CW / 2} 4, ${CX4 + CW / 2} 4, ${CX4 + CW / 2} ${CY - 1}`}
					fill="none"
					stroke={LOOP}
					stroke-width="1.3"
					stroke-dasharray="5 4"
				/>
				<text x={(CX4 + CX8) / 2 + CW / 2} y={CY - 4} text-anchor="middle" font-size="8.4" fill={LOOP}>
					revise（改一版）→ 回实现（必要时回 ③ 改草稿）
				</text>
			</g>

			<!-- 三句硬规矩（都有文档依据，不编） -->
			{#each [
				{ t: '先写草稿再动手', s: '提示词第 4 步：先写草稿再改代码', tone: 'in' as const },
				{ t: '一次只改一个候选', s: '提示词工作流程第 6 步', tone: 'op' as const },
				{ t: '拒绝也写原因', s: '仓库文档：晋升规则（Promotion Rule）', tone: 'ffn' as const }
			] as b, i (b.t)}
				{@const t = FIG[b.tone]}
				<rect x={X0 + i * 344} y={PILL_Y} width="340" height="36" rx="7" fill={t.fill} stroke={t.stroke} stroke-opacity="0.55" />
				<text x={X0 + i * 344 + 14} y={PILL_Y + 15} font-size="9.4" font-weight="700" fill="#1e293b">{b.t}</text>
				<text x={X0 + i * 344 + 14} y={PILL_Y + 30} font-size="8.4" fill="#475467">{b.s}</text>
			{/each}

			<!-- 细节板 -->
			<rect x={X0} y={PANEL_Y} width={W - 2 * X0} height={PANEL_H} rx="10" fill="#fbfdff" stroke={PANEL_EDGE} />
			<text x={COL_X[0]} y={PANEL_Y + 26} font-size="11" font-weight="700" fill={FIG[cur.tone].stroke}>
				第 {step + 1} / {STEPS.length} 步 · {cur.name} · {cur.sub}
			</text>
			<text x={W - X0 - 16} y={PANEL_Y + 26} text-anchor="end" font-size="8.6" fill={DIM}>
				点任一步可跳转 · 左：两份流程对照，右：留下什么与要点
			</text>
			<line x1="542" y1={PANEL_Y + 44} x2="542" y2={PANEL_Y + PANEL_H - 18} stroke="#e2e8f0" stroke-width="1" />
			{#each COL_HINT as hint, ci (hint)}
				<text x={COL_X[ci]} y={PANEL_Y + 50} font-size="8.6" fill="#94a3b8">{hint}</text>
			{/each}

			{#each COLS as col, ci (ci)}
				{#each col as fi, k (fi)}
					{@const top = tops[ci][k]}
					{@const f = cur.fields[fi]}
					<rect x={COL_X[ci]} y={top + 1} width="3" height="11" rx="1.5" fill={f.c} />
					<text x={COL_X[ci] + 10} y={top + 11} font-size="9.4" font-weight="700" fill={f.c === '#94a3b8' ? DIM : f.c}>{f.k}</text>
					{#each rows[fi] as line, li (li)}
						<text x={COL_X[ci]} y={top + 30 + li * LH} font-size={FS} fill="#1e293b">{line}</text>
					{/each}
				{/each}
			{/each}

			<!-- 结论带 -->
			<rect x={X0} y={FOOT_Y} width={W - 2 * X0} height="84" rx="9" fill="#fffdf5" stroke="#e7d3a3" />
			<text x={X0 + 18} y={FOOT_Y + 22} font-size="9.8" font-weight="700" fill="#7a5a1e">
				仓库只解释可复用的流程；代码、测试、数据、基准脚本、私有规则和生成产物都留在任务工作区。
			</text>
			<text x={W - X0 - 16} y={FOOT_Y + 22} text-anchor="end" font-size="8.8" fill="#8a6a2a">
				KDA README：早期研究原型
			</text>
			<text x={X0 + 18} y={FOOT_Y + 42} font-size="9.2" fill="#1e293b">
				benchmark 类基准测试只是可能用途之一；同一套流程也能用于编译优化（compiler passes）、运行时算子（runtime kernels）和基础设施改动。
			</text>
			<text x={X0 + 18} y={FOOT_Y + 60} font-size="8.8" fill={DIM}>
				九步来自仓库 main 分支 docs/agent-flow.md 的最小循环；提示词说明来自 main 分支 prompts/basic-flow.md 的工作流程 / 任务契约。
			</text>
			<text x={X0 + 18} y={FOOT_Y + 74} font-size="8.6" fill={DIM}>
				两份文档的步骤并不一一对应：仓库的九步与提示词的九步措辞不同，提示词把读仓库拆成了三步。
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
