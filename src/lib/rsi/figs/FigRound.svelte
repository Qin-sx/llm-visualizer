<script lang="ts">
	/**
	 * 一轮 attempt 内部：六个动作，前四个都不产生读数。
	 *
	 * 这张图专门用来纠一个误解——「一轮」不是「改一版代码，跑一次分」。
	 * 在真正跑分之前有四道门：声明校验、候选快照、守卫预检、静态预检；
	 * 任何一道不过，这一轮就结束，一次都没测。测量本身也在执行里一步一查，
	 * 先拒即停：质量不过就不预热，预热不过就不跑正式重复。
	 */
	import FigShell from '../FigShell.svelte';
	import { FIG, DIM, LEAD } from '../palette';

	const W = 1080;
	const H = 520;

	const LX = 24;
	const LW = 296;
	const RH = 58;
	const PITCH = 66;
	const Y0 = 92;
	const ly = (i: number) => Y0 + i * PITCH;

	const PX = 340;
	const PW = 716;
	const PY = 86;
	const PH = 400;

	type Step = {
		name: string;
		sub: string;
		tone: keyof typeof FIG;
		desc: string;
		keep: string;
		bullets: { k: string; v: string }[];
		bad: string;
	};

	const STEPS: Step[] = [
		{
			name: '核对说明',
			sub: '核对说明与实际文件 · 这次要测什么',
			tone: 'white',
			desc: '候选要说清自己动了哪些文件、依赖和配置——和这次提交的说明逐项对上。',
			keep: '一份能逐项核对的说明',
			bullets: [
				{ k: '为什么', v: '测量最怕测的东西和以为的不是同一个。' },
				{ k: '怎么查', v: '把说明和实际文件逐项比对，对不上就整轮作废。' },
				{ k: '在哪查', v: '在放进测量队列之前，不是测完之后。' }
			],
			bad: '说明对不上 → 直接拒，不进测量'
		},
		{
			name: '固定待测版本',
			sub: '存一份待测版本 · 把要测的东西钉住',
			tone: 'white',
			desc: '把代码、依赖、配置整体存成一个版本（快照），并记下它的内容指纹；测量期间源文件再变，也不影响这次。',
			keep: '版本拷贝 + 内容指纹',
			bullets: [
				{ k: '为什么', v: '跑一次要几十秒到几分钟，中间源变了，读数就说不清是谁的。' },
				{ k: '怎么钉', v: '先存盘再测量；测量只认存下来的版本，不认工作目录。' },
				{ k: '防什么', v: '防止「测的是 A、交付的是 B」。' }
			],
			bad: '版本变了 → 拒绝，这一轮不算数'
		},
		{
			name: '检查比较基准',
			sub: '基线 / 当前最佳都还在吗',
			tone: 'white',
			desc: '先确认比较对象（父本：产生这个候选的上一版，通常是当前最佳）还在：没有它，候选测出来的数不知道怎么解释。',
			keep: '一份还在有效期内的比较基准读数',
			bullets: [
				{ k: '为什么', v: '提升是「和谁比」算出来的，缺了分母就没有提升。' },
				{ k: '怎么查', v: '查基准有没有过期；过期就先重测。' },
				{ k: '不通过', v: '不跑候选，先停下来补基准。' }
			],
			bad: '比较基准缺失 → 先补基准，不跑'
		},
		{
			name: '先试着启动',
			sub: '编译 / 导入 / 启动试一下（可选）',
			tone: 'white',
			desc: '编译、导入、起服务这类粗活，先花很小的预算试一次；默认只给一两分钟。',
			keep: '能起来 / 起不来 + 原因',
			bullets: [
				{ k: '为什么', v: '一个连编译都不过的候选，不值得占用正式测量的时间。' },
				{ k: '代价', v: '有时间上限，超时直接跳过这一层，不拖住整轮。' },
				{ k: '不通过', v: '记为候选失败，不进正式测量。' }
			],
			bad: '起不来 → 候选失败，不进测量'
		},
		{
			name: '只测候选',
			sub: '质量 → 预热（先空跑）→ 正式测量',
			tone: 'attn',
			desc: '依次检查质量、预热、正式测量；每跑完一段就检查一次，不过就停。',
			keep: '一组读数 + 每段的记录',
			bullets: [
				{ k: '为什么', v: '基线的数已经量过，这一轮主要测候选；需要配对时，基线和候选交替测。' },
				{ k: '不过就停', v: '质量没过就不预热；预热没过就不做正式测量。' },
				{ k: '省下来的', v: '失败候选通常在几十秒内就被挡住。' }
			],
			bad: '中途超时 / 程序报错退出 → INCONCLUSIVE（没结论）'
		},
		{
			name: '判定并记下来',
			sub: '复核 → 通过 / 不通过 / 没结论',
			tone: 'ffn',
			desc: '把读数再复核一遍，按「通过 / 不通过 / 没结论」判定；无论过不过，这一次尝试都要留下记录。',
			keep: '一份测量记录（观测记录）+ 状态更新',
			bullets: [
				{ k: '为什么', v: '执行器自己出错和候选不行，必须分开记。' },
				{ k: '更新条件', v: '只有 PASS（通过）且比当前最佳更好，才更新「当前最佳」。' },
				{ k: '失败也记', v: '失败的一轮是大头，不留记录就学不到东西。' }
			],
			bad: '执行器异常 → blocked（流程自身出错），不算候选的错'
		}
	];

	const captions = [
		'第一个动作不是跑，是核对：这次要测的东西，和说明里写的是不是同一个。',
		'先把版本存下来，再测量；这一轮从头到尾只认存下来的那一版。',
		'没有比较基准，提升就没法算；先确认基准还在，再测候选。',
		'一层很便宜的过滤：起不来的候选，不该占用正式测量的时间。',
		'只测候选这一侧，一段一查、不过就停：失败候选常常几十秒内就被挡住。',
		'不管过不过，这一轮都要留下记录；只有通过且更好，才更新「当前最佳」。'
	];

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const cur = $derived(STEPS[step]);
</script>

<FigShell
	count={STEPS.length}
	bind:step
	bind:playing
	bind:speed
	ms={3400}
	titles={STEPS.map((s) => s.name)}
	caption={captions[step]}
>
	<figure class="fig">
		<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="一轮内部的六个动作：核对说明、固定待测版本、检查比较基准、先试着启动、只测候选、判定并记下来；前四步不产生读数，执行阶段不过就停">
			<defs>
				<marker id="rs-round-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
					<path d="M0 0 L10 5 L0 10 z" fill={LEAD} />
				</marker>
			</defs>

			<text x={LX} y="56" font-size="10" font-weight="700" fill="#334155">一轮 = 一次尝试</text>
			<text x={LX + 116} y="56" font-size="9" fill={DIM}>前四步一次都没测</text>
		<text x={LX + LW - 2} y="56" text-anchor="end" font-size="8.4" fill="#94a3b8">点任一步可跳转</text>

			<!-- 左列：六步 -->
			{#each STEPS as s, i (s.name)}
				{@const on = i === step}
				{@const done = i < step}
				{@const t = FIG[s.tone]}
				<!-- 左列六步都能点：点第几步就跳到第几步 -->
				<g
					class="hit"
					role="button"
					tabindex="0"
					aria-label={`跳到第 ${i + 1} 步：${s.name}`}
					opacity={on ? 1 : done ? 0.9 : 0.62}
					onclick={() => (step = i)}
					onkeydown={(e) => {
						if (e.key === 'Enter' || e.key === ' ') {
							e.preventDefault();
							step = i;
						}
					}}
				>
					<title>{`点这里看第 ${i + 1} 步：${s.name}`}</title>
					<rect
						x={LX}
						y={ly(i)}
						width={LW}
						height={RH}
						rx="8"
						fill={on ? t.fill : '#ffffff'}
						stroke={on ? t.stroke : '#cbd5e1'}
						stroke-width={on ? 1.8 : 1.1}
					/>
					<circle cx={LX + 24} cy={ly(i) + RH / 2} r="11" fill={on ? '#ffffff' : '#f1f5f9'} stroke={on ? t.stroke : '#cbd5e1'} />
					<text x={LX + 24} y={ly(i) + RH / 2 + 4} text-anchor="middle" font-size="10" font-weight="700" fill={on ? t.stroke : DIM}>
						{i + 1}
					</text>
					<text x={LX + 46} y={ly(i) + 24} font-size="11.4" font-weight="700" fill="#1e293b">{s.name}</text>
					<text x={LX + 46} y={ly(i) + 42} font-size="8.8" fill={DIM}>{s.sub}</text>
					{#if i < STEPS.length - 1}
						<path d={`M${LX + LW / 2} ${ly(i) + RH + 1} V${ly(i) + PITCH - 2}`} stroke="#d7dee7" stroke-width="1.2" marker-end="url(#rs-round-arrow)" />
					{/if}
				</g>
			{/each}

			<!-- 右：当前这一步的说明 -->
			<rect x={PX} y={PY} width={PW} height={PH} rx="11" fill="#fbfdff" stroke="#cbd5e1" />
			<rect x={PX} y={PY} width="5" height={PH} rx="2.5" fill={FIG[cur.tone].stroke} />

			<text x={PX + 26} y={PY + 40} font-size="15.5" font-weight="700" fill="#0f172a">{cur.name}</text>
			<text x={PX + 26 + cur.name.length * 15.5 + 18} y={PY + 40} font-size="10" fill={FIG[cur.tone].stroke} font-weight="700">
				第 {step + 1} / {STEPS.length} 步
			</text>
			<text x={PX + 26} y={PY + 68} font-size="10.6" fill="#334155">{cur.desc}</text>
			<text x={PX + 26} y={PY + 96} font-size="9.6" fill={DIM}>产物：{cur.keep}</text>
			<path d={`M${PX + 26} ${PY + 112} H${PX + PW - 26}`} stroke="#e2e8f0" />

			{#each cur.bullets as b, i (b.k)}
				<circle cx={PX + 33} cy={PY + 138 + i * 34} r="3" fill="#cbd5e1" />
				<text x={PX + 44} y={PY + 142 + i * 34} font-size="9.2" font-weight="700" fill={DIM}>{b.k}</text>
				<text x={PX + 96} y={PY + 142 + i * 34} font-size="10.2" fill="#1e293b">{b.v}</text>
			{/each}

			<rect x={PX + 26} y={PY + 248} width={PW - 52} height="30" rx="6" fill="#fef2f2" stroke="#e7b4b4" />
			<text x={PX + 40} y={PY + 268} font-size="9.4" fill="#9f2f2f">这一轮这么结束：{cur.bad}</text>

			<!-- 右下的位置条：六步在整轮里各占一段 -->
			<text x={PX + 26} y={PY + 316} font-size="9" fill={DIM}>这一轮的位置</text>
			{#each STEPS as s, i (s.name)}
				{@const bx = PX + 26 + i * 111}
				{@const on = i === step}
				<rect x={bx} y={PY + 328} width="105" height="12" rx="3" fill={on ? FIG[s.tone].stroke : i < step ? '#dbe3ec' : '#eef2f6'} />
				<text x={bx + 52} y={PY + 358} text-anchor="middle" font-size="7.6" fill={on ? '#334155' : '#94a3b8'}>{i + 1}</text>
			{/each}
			<text x={PX + 26} y={PY + 384} font-size="8.6" fill={DIM}>越靠左越便宜：前四步不产生读数，最贵的是第 5 步。</text>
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
