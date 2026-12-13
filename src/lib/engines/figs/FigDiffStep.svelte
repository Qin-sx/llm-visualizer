<script lang="ts">
	/**
	 * B-1 · 噪声阶梯 + 每一步改了什么。
	 *
	 * 左边是"越往下越干净"的阶梯（只画 5 档，实际是 T 档），右边拆开其中一步，
	 * 底下三个卡片回答"省时间的三种做法"。同样不写代码名——先看懂"改的是什么"。
	 */
	import { FIG, FLOW, LOOP, DIM, PANEL, PANEL_EDGE } from './palette';

	const W = 1080;
	const H = 640;

	/** 阶梯：档位越靠下越干净；fill 越深 = 噪声越多 */
	const rungs = [
		{ t: 't = 28', sigma: '噪声占 92%', what: '几乎全是随机噪声，只有一个模糊的大意', fill: '#6b7280', ink: '#ffffff' },
		{ t: 't = 14', sigma: '噪声占 55%', what: '构图和大色块定下来了，边缘还在晃', fill: '#9aa3af', ink: '#ffffff' },
		{ t: 't = 7', sigma: '噪声占 30%', what: '主体位置稳定，开始抠形状和明暗', fill: '#c3cad4', ink: '#334155' },
		{ t: 't = 1', sigma: '噪声占 5%', what: '只剩细枝末节：纹理、边角、小物件', fill: '#e3e8ef', ink: '#334155' },
		{ t: 't = 0', sigma: '噪声为 0', what: '干净 latent，交给解码器出像素', fill: '#ffffff', ink: DIM, dashed: true }
	];

	/** 一步里发生的六件事 */
	const steps = [
		{ t: '此刻有多脏', d: '读出 latent 和「现在是第几档」，一起当输入' },
		{ t: '条件就位', d: 'prompt 的向量 + 这一档的时间嵌入，喂给模型' },
		{ t: '模型说往哪挪', d: 'DiT 看一眼，输出一个方向（不是一张图）' },
		{ t: '引导修正', d: '正、负两次预测相减再放大，让结果更贴 prompt' },
		{ t: '挪一小步', d: '沿这个方向走「相邻两档的间距」，得到新 latent' },
		{ t: '换下一档', d: '回到第 1 件；latent 变了，像素还没动' }
	];

	const cards = [
		{
			t: '跳步缓存（按块）',
			lines: [
				'首尾各几块每步都算；',
				'中间块若和上一步差得少，',
				'就直接复用上一步的结果。',
				'（前 W 步不缓存：那会儿还在大步变化）'
			]
		},
		{
			t: '负分支复用',
			lines: [
				'跑过 N 步之后，用「正 − 负」',
				'的差值代替重跑负分支，',
				'省掉接近一半的前向。',
				'（要等若干步之后才敢开始复用）'
			]
		},
		{
			t: '换一套更短的档位',
			lines: [
				'28 步和 50 步是两套档位；',
				'档位少一半，每步就得迈大，',
				'细节和稳定性都会掉。',
				'（少步数省时间，但细节换不回来）'
			]
		}
	];
</script>

<figure class="fig">
	<svg
		viewBox={`0 0 ${W} ${H}`}
		width="100%"
		role="img"
		aria-label="B · 噪声阶梯：从纯噪声到干净 latent 的五档，以及其中一步里发生的六件事"
	>
		<defs>
			<marker
				id="ds-flow"
				viewBox="0 0 10 10"
				refX="9"
				refY="5"
				markerWidth="5"
				markerHeight="5"
				orient="auto-start-reverse"
			>
				<path d="M 0 0 L 10 5 L 0 10 z" fill={FLOW} />
			</marker>
			<marker
				id="ds-loop"
				viewBox="0 0 10 10"
				refX="9"
				refY="5"
				markerWidth="5"
				markerHeight="5"
				orient="auto-start-reverse"
			>
				<path d="M 0 0 L 10 5 L 0 10 z" fill={LOOP} />
			</marker>
		</defs>

		<!-- ① 阶梯 -->
		<rect x="16" y="14" width="520" height="430" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="32" y="38" font-size="12.5" font-weight="700">① 噪声阶梯：一共 T 步，越往下越干净</text>

		{#each rungs as r, i (r.t)}
			{@const y = 68 + i * 68}
			<rect
				x="48"
				y={y}
				width="56"
				height="56"
				rx="8"
				fill={r.fill}
				stroke={r.dashed ? '#cbd5e1' : FIG.white.stroke}
				stroke-width="1.2"
				stroke-dasharray={r.dashed ? '4 3' : undefined}
			/>
			<text x="76" y={y + 30} text-anchor="middle" dominant-baseline="middle" font-size="9" fill={r.ink}>{i + 1} / 5</text>
			<text x="120" y={y + 20} font-size="11" font-weight="650">{r.t}　{r.sigma}</text>
			<text x="120" y={y + 38} font-size="9.6" fill={DIM}>{r.what}</text>
			{#if i < rungs.length - 1}
				<line x1="76" y1={y + 58} x2="76" y2={y + 66} stroke={FLOW} stroke-width="1.4" marker-end="url(#ds-flow)" />
			{/if}
		{/each}

		<text x="32" y="424" font-size="9.5" fill={LOOP}>每往下走一格就是一步：前几步定构图，后几步只补细节；档位越少，每步跨得越大。</text>
		<text x="32" y="438" font-size="9.5" fill={DIM}>图里只画 5 档，实际是 T 档（常见 28 或 50）。</text>

		<!-- ② 一步内部 -->
		<rect x="552" y="14" width="512" height="430" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="568" y="38" font-size="12.5" font-weight="700">② 其中一步：到底改了什么</text>
		{#each steps as s, i (s.t)}
			{@const y = 58 + i * 56}
			<circle cx="578" cy={y + 11} r="9" fill={FIG.attn.fill} stroke={FIG.attn.stroke} stroke-width="1.2" />
			<text x="578" y={y + 11} text-anchor="middle" dominant-baseline="middle" font-size="9.5" fill="#7c4a12">{i + 1}</text
			>
			<text x="596" y={y + 7} font-size="11.5" font-weight="650">{s.t}</text>
			<text x="596" y={y + 24} font-size="9.8" fill={DIM}>{s.d}</text>
		{/each}
		<text x="568" y="404" font-size="9.5" fill={LOOP}>整条链只改 latent：像素要到最后一刻才解码出来。</text>
		<text x="568" y="420" font-size="9.5" fill={DIM}>所以「第 20 步的预览」其实是一张 latent，不是半成品图。</text>

		<!-- ③ 省时间的三种做法 -->
		<rect x="16" y="460" width="1048" height="160" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="32" y="484" font-size="12.5" font-weight="700">③ 哪些步可以省：省的是时间，不是「最后那一下解码」</text>
		{#each cards as c, i (c.t)}
			{@const x = 32 + i * 340}
			<rect x={x} y="494" width="326" height="100" rx="8" fill="#fbfcfd" stroke="#e2e8f0" stroke-width="1.1" />
			<text x={x + 14} y="516" font-size="11" font-weight="650">{c.t}</text>
			{#each c.lines as line, k (k)}
				<text x={x + 14} y={532 + k * 15} font-size="9.4" fill={DIM}>{line}</text>
			{/each}
		{/each}
		<text x="32" y="612" font-size="10.5" fill="#334155"
			>三种做法都不改 B 的主循环结构：仍然是 T 档、仍然是每档一次前向，只是算得少一点、跳一点。</text
		>
	</svg>
	<figcaption>
		<b>B-1 · 噪声阶梯。</b>一次生成就是沿阶梯往下走 T 步；每一步模型只回答「往哪挪」，
		挪多快由档位间距决定，到 t = 0 才把 latent 解码成图。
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
