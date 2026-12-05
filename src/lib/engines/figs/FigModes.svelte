<script lang="ts">
	/**
	 * C-1 · 同一个运行时，四种装法。
	 *
	 * 三种能力（听、说、对话、边听边说）不是三个框架，而是同一批 stage 的四种接线：
	 * 用哪些 stage、出口有几个、谁决定"该谁说了"。
	 */
	import FigBox from './FigBox.svelte';
	import { FIG, DIM, LOOP, LEAD } from './palette';

	const W = 1080;
	const H = 692;

	type Stage = { t: string; tone: keyof typeof FIG };
	type Row = {
		key: string;
		name: string;
		role: string;
		tone: keyof typeof FIG;
		stages: Stage[];
		right: string[];
		note: string;
	};

	const rows: Row[] = [
		{
			key: 'asr',
			name: '装法 1 · 声音 → 文字',
			role: '一次请求，一段录音',
			tone: 'io',
			stages: [
				{ t: '音频', tone: 'io' },
				{ t: '预处理 16 kHz', tone: 'ffn' },
				{ t: '音频编码器', tone: 'ffn' },
				{ t: '语言模型', tone: 'attn' },
				{ t: '文字', tone: 'out' }
			],
			right: ['出口：文字', '一轮就已结束'],
			note: '录音整段交进来；长音频在入口按 30 秒切开，片与片之间不共享缓存，切点落在静音处。'
		},
		{
			key: 'tts',
			name: '装法 2 · 文字 → 声音',
			role: '一次请求，一段文字',
			tone: 'ffn',
			stages: [
				{ t: '文字', tone: 'in' },
				{ t: '预处理', tone: 'ffn' },
				{ t: '语言模型出码', tone: 'attn' },
				{ t: '声码器', tone: 'op' },
				{ t: '音频块', tone: 'out' }
			],
			right: ['出口：音频块', '首包就决定体感'],
			note: '模型每步吐一行码（约每秒 12 帧）；攒够 8 帧（约 0.6 秒）先解一块发出去，之后每 8–16 帧一块。'
		},
		{
			key: 'dialog',
			name: '装法 3 · 声音 → 对话',
			role: '一轮接一轮，用语音回',
			tone: 'attn',
			stages: [
				{ t: '音频', tone: 'io' },
				{ t: '轮次判定', tone: 'white' },
				{ t: '音频编码器', tone: 'ffn' },
				{ t: '语言模型', tone: 'attn' },
				{ t: '声码器', tone: 'op' },
				{ t: '音频块', tone: 'out' }
			],
			right: ['出口：文字 + 音频', '两个出口同时流'],
			note: '「该谁说了」由轮次判定（静音多久、语气是否收尾）或客户端显式提交决定；定下来这一轮才开始算。'
		},
		{
			key: 'duplex',
			name: '装法 4 · 边听边说',
			role: '一路连着，不停',
			tone: 'op',
			stages: [
				{ t: '音频帧', tone: 'io' },
				{ t: '感知', tone: 'ffn' },
				{ t: '同一个模型', tone: 'attn' },
				{ t: '声码器', tone: 'op' },
				{ t: '音频帧', tone: 'out' }
			],
			right: ['出口：音频帧', '没有轮次'],
			note: '音频按固定的 unit 一直送进去（旧的直接丢，永远用最新的一段）；每到一拍，模型自己决定是继续听还是开口。'
		}
	];

	// 六格网格：链短的也落在同样的格距上，四行才对得齐
	const SLOT = 86;
	const GAP = 12;
	const X0 = 166;
	const xOf = (i: number) => X0 + i * (SLOT + GAP);
	const ROW_H = 146;
	const yOf = (i: number) => 76 + i * ROW_H;
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="C-1 同一个运行时的四种装法：声音转文字、文字转声音、声音对话、边听边说">
		<defs>
			<marker id="modes-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
				<path d="M 0 0 L 10 5 L 0 10 z" fill={LEAD} />
			</marker>
		</defs>

		<!-- 顶栏：这不是四种框架，是四种接线 -->
		<text x="24" y="30" font-size="12" font-weight="700" fill="#334155">同一批 stage，四种接法</text>
		<text x="24" y="52" font-size="10.5" fill={DIM}>
			横轴不是时间，是「数据往哪流」；四行从左到右都是：进来 → 算 → 出去。
		</text>
		<text x="24" y="70" font-size="10.5" fill={LOOP}>
			差别只有三处：入口收多少、出口有几个、「该谁说了」由谁决定。
		</text>

		{#each rows as row, ri (row.key)}
			{@const y = yOf(ri)}
			{@const by = y + 18}

			<!-- 行标 -->
			<rect x="24" y={by} width="124" height="42" rx="9" fill={FIG[row.tone].fill} stroke={FIG[row.tone].stroke} stroke-width="1.2" />
			<text x="86" y={by + 15} text-anchor="middle" dominant-baseline="middle" font-size="10.5" font-weight="700" fill={FIG[row.tone].fg}
				>{row.name}</text
			>
			<text x="86" y={by + 31} text-anchor="middle" dominant-baseline="middle" font-size="8.8" fill={FIG[row.tone].fg}
				>{row.role}</text
			>

			<!-- 链条 -->
			{#each row.stages as s, i (i)}
				{@const x = xOf(i)}
				<FigBox x={x} y={by} w={SLOT} h={42} title={s.t} tone={s.tone} fs={10.5} />
				{#if i > 0}
					<path d={`M ${x - GAP} ${by + 21} H ${x - 1}`} fill="none" stroke={LEAD} stroke-width="1.3" marker-end="url(#modes-arrow)" />
				{/if}
			{/each}

			<!-- 右侧：出口 -->
			<text x="770" y={by + 12} font-size="9.5" font-weight="700" fill="#334155">{row.right[0]}</text>
			<text x="770" y={by + 30} font-size="9.5" fill={DIM}>{row.right[1]}</text>

			<!-- 行注 -->
			<text x={X0} y={by + 74} font-size="10.2" fill="#475569">{row.note}</text>

			{#if ri < rows.length - 1}
				<line x1="24" y1={y + ROW_H - 22} x2="1056" y2={y + ROW_H - 22} stroke="#e8eef5" stroke-width="1" />
			{/if}
		{/each}

		<!-- 底部两条：为什么这四行够了 -->
		<line x1="24" y1="628" x2="1056" y2="628" stroke="#dbe3ec" stroke-width="1" />
		<text x="24" y="650" font-size="10.5" fill="#334155">
			前两种是单向的：进来什么，出去什么，一次就算完。
		</text>
		<text x="24" y="670" font-size="10.5" fill={LOOP}>
			第三种多了一个「轮次判定」，第四种没有它、交给模型自己；「对话」和「边听边说」的区别就在这一处。
		</text>
	</svg>
	<figcaption>
		<b>C-1 · 四种装法。</b>同一个运行时既能只做听写、也能只做朗读，还能把两者接成对话；
		「全双工」不是第四种模型能力，而是把「该谁说了」从运行时交给模型自己。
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
