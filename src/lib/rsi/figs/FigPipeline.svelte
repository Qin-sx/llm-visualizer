<script lang="ts">
	/**
	 * 「流程骨架」：七段各自**进来什么 / 怎么改 / 留下什么**，以及**凭什么算走完**。
	 *
	 * 和上面那张总图的差别就在这里：总图回答「有哪七段」，这张图回答
	 * 「这一段具体碰哪些文件、跑哪条命令、卡的是哪个条件、做错了长什么样」。
	 *
	 * 下面那块黄底带子是这张图的结论，也是整页最容易被误读的地方：
	 * 它是**证据约束下的贪心局部搜索**，不是自动求全局最优。先改哪里，看的是
	 * 「预期能省下多少暴露时间」（exposed_share × gap_ratio × confidence / cost），
	 * 而不是「谁在 trace 里占比最高」。
	 */
	import FigShell from '../FigShell.svelte';
	import { FIG, DIM, LEAD, LOOP, PANEL_EDGE } from '../palette';
	// SVG 不会自动折行：折行规则（按词断、标点不落行首）见 src/lib/rsi/wrap.ts
	import { wrap } from '../wrap';

	const W = 1080;
	const X0 = 28;
	const CW = 134;
	const GAP = 14;
	const CY = 36;
	const CH = 64;
	const cx = (i: number) => X0 + i * (CW + GAP);
	const CX3 = cx(3);
	const CX4 = cx(4);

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
			name: '① 访谈',
			sub: '把话问清楚',
			tone: 'io',
			fields: [
				{ k: '进来什么', c: '#6d94cc', v: '一句话目标：优化哪个模型、哪个精度、哪套请求、并发多长、按哪一段计时。' },
				{
					k: '怎么做',
					c: '#e09a3e',
					v: '先判断目标靠不靠谱：验收门槛可以是用户给的，也可以从基线实测推算；同一硬件、同一负载多测几次基线，得到一组基线样本和「最多能做到多好」。目标超过这个上限就不许开始。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '需求确认单（intake：把目标、指标、门槛、预算写清楚）+ 校准结果（calibration.json：基线样本与可达上限）；只有确认过的字段才进入下一步。'
				},
				{ k: '谁在做', c: '#94a3b8', v: '人提目标，Agent 追问细节，流程系统只负责记录。' },
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '指标、质量要求、预算、停止条件都能写成可执行的命令，而且「最多能做到多好」是实测校准出来的。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '只说一句「大概快 30%」这种没法验证的目标；系统不会自己从自然语言里猜验收标准。'
				}
			]
		},
		{
			name: '② 冻结',
			sub: '先立规矩',
			tone: 'white',
			fields: [
				{
					k: '进来什么',
					c: '#6d94cc',
					v: '已批准的需求确认单（intake）、测量方案文件夹（协议目录：性能脚本、质量脚本和固定输入）、设备范围（--device-scope：设备型号与拓扑）、基线检查规则（--reference-guard：基线用多久或多少轮后要重测）。'
				},
				{
					k: '怎么做',
					c: '#e09a3e',
					v: '登记要改的目录、测量命令和质量检查命令；固定运行环境版本（解释器、依赖等）和截止时间，这一步一次评测都不跑。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '冻结后的任务书（TASK.md）、基线文件的内容指纹（哈希），以及计划、预算、当前状态三份记录（plan / campaign / state）。'
				},
				{ k: '谁在做', c: '#94a3b8', v: '流程系统：只把文件写下来，不测量。' },
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '测量方案、输入、基线算法、预算四样都固定下来，并留下内容指纹。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '冻结后又改测量方案、换基线：后面所有轮都不算数（发现过期就拒绝）。'
				}
			]
		},
		{
			name: '③ 基线',
			sub: '先测一次基线',
			tone: 'in',
			fields: [
				{ k: '进来什么', c: '#6d94cc', v: '冻结目录里的测量方案和基线源码拷贝。' },
				{
					k: '怎么做',
					c: '#e09a3e',
					v: '先跑一次基线（A：未改动的版本）；每个参照版本只测一次基线，之后所有轮都共用这一版读数。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '基线读数 + 参照版本标记；基线检查规则记着这次用的是哪个基准。'
				},
				{ k: '谁在做', c: '#94a3b8', v: '执行器跑命令，判读器按冻结的规则解释读数。' },
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '基线读数记下来，并且它就是后面每一轮的分母。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '隔几天重测发现数变了（温度、频率、邻居影响）：必须重测基线并开一个新的参照版本，旧数不能混着用。'
				}
			]
		},
		{
			name: '④ 诊断',
			sub: '先说是哪儿慢',
			tone: 'attn',
			fields: [
				{
					k: '进来什么',
					c: '#6d94cc',
					v: '性能记录（trace：逐段记录）和性能汇总（profile：花费时间），上一轮的结果和没采纳的原因。'
				},
				{
					k: '怎么做',
					c: '#e09a3e',
					v: '先用证据说明瓶颈在哪：把性能记录按阶段汇总成「实际忙了多久、覆盖了多少时间」，并把重叠时间段合并，避免重复计时。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '一个诊断编号 + 条件版本（同一套条件才可比）；六段证据：测的指标和范围、卡在哪一步、证据、能到多快的上限、对照组、结论。'
				},
				{ k: '谁在做', c: '#94a3b8', v: 'Agent 找证据，检查器看六段是否齐全。' },
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '六段齐全，而且「上限」是在同样条件下校准出来的，不是芯片手册上的理论峰值。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '只写「某模块占了 60% 时间」：占比高但已经接近上限，可提升的差距约等于 0，不值得动。'
				}
			]
		},
		{
			name: '⑤ 搜索',
			sub: '每轮一个候选',
			tone: 'op',
			fields: [
				{
					k: '进来什么',
					c: '#6d94cc',
					v: '绑定到某次诊断的一个假设，再加一个能被实测结果推翻的预测（例如某个指标应该变快或变慢）。'
				},
				{
					k: '怎么做',
					c: '#e09a3e',
					v: 'Agent 改一处代码，提交一个候选（改后的版本），并写清假设；固定四步：检查基线质量 → 检查候选质量 → 预热 N 次 → 正式测量 R 次。基线和候选交替测（AB/BA：A 是基线、B 是候选，交替顺序抵消先后影响）。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '每轮一个目录（attempt：一次尝试）：候选的完整拷贝、执行记录、观测记录、机制声明（为什么觉得会变快）。'
				},
				{
					k: '谁在做',
					c: '#94a3b8',
					v: 'Agent 改一处，执行器跑测量，判读器判结果（看中位数；需要时也看这轮读数的波动范围）。'
				},
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '提前写下「如果假设成立，哪个指标应该怎么变」；方向相反 = FAIL（不通过），没验出来或没声明 = INCONCLUSIVE（没结论）；只有解释得通且比当前最佳更好，才更新当前最佳。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '拿一轮里的读数当最终结论；执行器自身出错要记 blocked（流程出错）或 INCONCLUSIVE（没结论），绝不能猜成 PASS（通过）。'
				}
			]
		},
		{
			name: '⑥ 复测',
			sub: '把当前最佳再测一次',
			tone: 'ffn',
			fields: [
				{ k: '进来什么', c: '#6d94cc', v: '留下来的当前最佳版本，而不是工作区里还没提交的改动。' },
				{
					k: '怎么做',
					c: '#e09a3e',
					v: '做最后一次独立复测（final），并写明停止原因；仍要过同样的基线检查，只是不再要求固定轮数跑满。'
				},
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '最后复测目录 + 最终判定（通过 / 不通过 / 没结论）。'
				},
				{ k: '谁在做', c: '#94a3b8', v: '判读器独立测一遍，不读轮内数据。' },
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '达到目标，或确认没有更多提升；最后复测不通过但还有余量时，可以申请继续再跑一轮。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '把轮内最好的数当最终结果；换了运行环境版本还接着用旧会话。'
				}
			]
		},
		{
			name: '⑦ 交付',
			sub: '人和机器各拿一份',
			tone: 'out',
			fields: [
				{ k: '进来什么', c: '#6d94cc', v: '完整的证据目录（每次尝试的记录）。' },
				{ k: '怎么做', c: '#e09a3e', v: '导出给人看的报告（可带图）和给机器看的结果；导出过程不重新计算任何数。' },
				{
					k: '留下什么',
					c: '#4faa3c',
					v: '交付目录里：人读的报告（report.md / report.html）、机器读的结果（campaign-result.json）、产物清单（artifacts.json）。'
				},
				{ k: '谁在做', c: '#94a3b8', v: '展示 / 导出层负责导出，不重新计算。' },
				{
					k: '怎么算走完',
					c: '#4faa3c',
					tone: 'gate',
					v: '对外说 PASS（通过）要三样齐全：版本已固定（SHA 内容指纹）、验证脚本在搜索前固定、证据目录完整。'
				},
				{
					k: '判错会怎样',
					c: '#cf6a6a',
					tone: 'miss',
					v: '把「功能测试通过」当成速度收益；证据目录缺一块就只能说 INCONCLUSIVE（没结论）。'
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
	const H = FOOT_Y + 110;

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const cur = $derived(STEPS[step]);
	const rows = $derived(wrapped[step]);

	const captions = [
		'先别改代码：把「优化什么、什么算快、什么不能动」问成能验收的说明，还要有校准过的可达上限。',
		'冻结发生在任何测量之前：测量方案、输入、基线算法、预算四样固定并留下内容指纹；这一步一次评测都不跑。',
		'基线只测一次，之后所有轮共用这一版；所以它必须和候选跑在同一套测量方案下，还得防着它变旧。',
		'诊断是证据活：六段齐全，上限是校准后的可达值。只写「某模块占 60%」不算诊断。',
		'贪心搜索的一轮只改一类地方：一个假设、一个候选、基线与候选交替测、再核对假设；通过且更好才更新当前最佳。',
		'复测不读轮内的数：拿留存版本再独立测一遍，专门抓「轮内侥幸」。',
		'交付给人读的报告和机器读的结果，另附产物清单；对外说通过，要版本指纹、预先固定的验证脚本、完整证据目录三样齐。'
	];
</script>

<FigShell
	count={STEPS.length}
	bind:step
	bind:playing
	bind:speed
	ms={3800}
	titles={STEPS.map((s) => s.name)}
	caption={captions[step]}
>
	<figure class="fig">
		<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="七阶段骨架：每段进来什么、怎么做、留下什么、谁在做、怎么算走完、判错会怎样；底部说明这是走一步看一步的贪心搜索，并解释贪心搜索为什么不保证全局最优">
			<defs>
				<marker id="rs-pipe-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
					<path d="M0 0 L10 5 L0 10 z" fill={LEAD} />
				</marker>
			</defs>

			<!-- 七段：只当步进开关用，细节全在下面的板子里 -->
			{#each STEPS as s, i (s.name)}
				{@const t = FIG[s.tone]}
				{@const x = cx(i)}
				{@const done = i < step}
				{@const on = i === step}
				<!-- 卡片本身就是切换器：点第几张就跳到第几步，不用回到底下的进度条 -->
				<g
					class="hit"
					role="button"
					tabindex="0"
					aria-label={`跳到第 ${i + 1} 段：${s.name}`}
					opacity={on ? 1 : done ? 0.92 : 0.55}
					onclick={() => (step = i)}
					onkeydown={(e) => {
						if (e.key === 'Enter' || e.key === ' ') {
							e.preventDefault();
							step = i;
						}
					}}
				>
					<title>{`点这里看第 ${i + 1} 段：${s.name} · ${s.sub}`}</title>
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
						marker-end="url(#rs-pipe-arrow)"
					/>
				{/if}
			{/each}

			<!-- ⑤ 回到 ④：一组循环，箭头回到诊断 -->
			<g opacity={step >= 4 ? 1 : 0.4}>
				<path
					d={`M${cx(4) + CW / 2} ${CY - 1} C ${cx(4) + CW / 2} 4, ${cx(3) + CW / 2} 4, ${cx(3) + CW / 2} ${CY - 1}`}
					fill="none"
					stroke={LOOP}
					stroke-width="1.3"
					stroke-dasharray="5 4"
				/>
				<text x={cx(3) + CW / 2 + (CX4 - CX3) / 2} y={CY - 4} text-anchor="middle" font-size="8.4" fill={LOOP}>
					每轮带着证据回诊断
				</text>
			</g>

			<!-- 三句「凭什么敢这么改」：这一页的口径，先立在流程图上方 -->
			{#each [
				{ t: '判断有证据', s: '六段诊断证据 + 性能汇总', tone: 'attn' as const },
				{ t: '改动有效', s: '基线与候选交替测 + 核对假设', tone: 'op' as const },
				{ t: '结果可复现', s: '测量方案固定 + 独立复测 + 全程内容指纹', tone: 'out' as const }
			] as b, i (b.t)}
				{@const t = FIG[b.tone]}
				<rect x={X0 + i * 344} y="112" width="340" height="32" rx="7" fill={t.fill} stroke={t.stroke} stroke-opacity="0.55" />
				<text x={X0 + i * 344 + 14} y="133" font-size="9.6" font-weight="700" fill="#1e293b">{b.t}</text>
				<text x={X0 + i * 344 + 76} y="133" font-size="8.8" fill="#475467">← {b.s}</text>
			{/each}

			<!-- 细节板：左边「进来 → 改 → 留下」，右边「谁在做 / 凭什么算过 / 判错什么样」 -->
			<rect x={X0} y={PANEL_Y} width={W - 2 * X0} height={PANEL_H} rx="10" fill="#fbfdff" stroke={PANEL_EDGE} />
			<text x={COL_X[0]} y={PANEL_Y + 26} font-size="11" font-weight="700" fill={FIG[cur.tone].stroke}>
				第 {step + 1} / {STEPS.length} 段 · {cur.name} · {cur.sub}
			</text>
			<text x={W - X0 - 16} y={PANEL_Y + 26} text-anchor="end" font-size="8.6" fill={DIM}>
				点任一段可跳转 · 每一步都有出口条件：没有它，不许往下走
			</text>
			<line x1="542" y1={PANEL_Y + 44} x2="542" y2={PANEL_Y + PANEL_H - 18} stroke="#e2e8f0" stroke-width="1" />
			{#each COL_HINT as hint, ci (hint)}
				<text x={COL_X[ci]} y={PANEL_Y + 50} font-size="8.6" fill="#94a3b8">{hint}</text>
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

			<!-- 结论带：这张图真正想说的两句话 -->
			<rect x={X0} y={FOOT_Y} width={W - 2 * X0} height="92" rx="9" fill="#fffdf5" stroke="#e7d3a3" />
			<text x={X0 + 18} y={FOOT_Y + 22} font-size="9.8" font-weight="700" fill="#7a5a1e">
				这是走一步看一步的贪心搜索，不保证全局最优
			</text>
			<text x={X0 + 268} y={FOOT_Y + 22} font-size="8.8" fill="#8a6a2a">
				每轮只做一件事：一个假设 + 一处改动（只在流程 / 模型 / 基础设施里选一类）+ 一个能被实测推翻的预测
			</text>
			<text x={X0 + 18} y={FOOT_Y + 42} font-size="9.2" fill="#1e293b">
				先改哪里，看「预计能省下多少时间」：暴露时间占比（exposed_share）× 离上限的差距（gap_ratio）× 把握（confidence）÷ 改动成本（cost）；不是看「谁在性能记录里占比最高」。
			</text>
			<text x={X0 + 18} y={FOOT_Y + 60} font-size="8.8" fill={DIM}>
				占比高但已接近上限的模块，能再省的差距很小；被别的计算盖住的通信，根本不在关键路径上，能省的实际时间也少——这两类都排在后面。
			</text>
			<text x={X0 + 18} y={FOOT_Y + 78} font-size="8.8" fill="#8a6a2a">
				贪心（greedy）＝每轮只根据已有证据，选眼前预期收益最大的改法；不穷举所有组合，所以不保证全局最优。
			</text>
		</svg>
	</figure>
</FigShell>
