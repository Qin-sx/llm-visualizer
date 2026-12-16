<script lang="ts">
	/**
	 * 判定：同一份读数，只有这四种结局。
	 *
	 * 顺序是有讲究的——先问「这次测量可不可信」，再问「候选好不好」。
	 * 把两件事的顺序反过来，就会出现「候选不行」和「测量炸了」混在一起的记录，
	 * 下一轮照着坏记录去改方向。
	 *
	 * 右边那条带子讲预算：轮次花的是同一口锅里的时间，final 复测必须先留出来。
	 */
	import FigShell from '../FigShell.svelte';
	import { FIG, DIM, LEAD } from '../palette';

	const W = 1080;
	const H = 520;

	type Gate = { q: string; sub: string; exit: string; exitTone: keyof typeof FIG };

	const GATES: Gate[] = [
		{ q: '跑测量的程序自己出错了吗？', sub: '不是候选的问题：环境、依赖、权限', exit: 'blocked（流程自身出错）', exitTone: 'white' },
		{ q: '这次读数可信吗？', sub: '超时 / 程序报错 / 结果文件缺失', exit: 'INCONCLUSIVE（没结论）', exitTone: 'in' },
		{ q: '质量要求过了吗？', sub: '质量不过，提升再大也没有意义', exit: 'FAIL（不通过）', exitTone: 'state' },
		{ q: '比父本（上一版）更好，且没让别的指标变差？', sub: '提升要达到最低门槛，累计变差不能越过允许范围', exit: 'FAIL（不通过）', exitTone: 'state' }
	];

	const QX = 40;
	const QW = 470;
	const QY = 92;
	const QP = 86;
	const QH = 56;

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const captions = [
		'先问「这次测量可不可信」：跑测量的程序出错记 blocked（流程自身出错），超时或缺结果记 INCONCLUSIVE（没结论）——都不算候选的错。',
		'再问质量：质量要求不过，提升再大也不看。这一步刷掉的候选最多。',
		'最后才比数：要超过上一版，要达到最低提升要求，还要确认别的指标没变差。',
		'预算和停轮方式决定「什么时候停」：到截止线就停，最后复测的时间必须提前留出来。'
	];
</script>

<FigShell count={4} bind:step bind:playing bind:speed ms={3400} titles={['可信吗', '质量', '有没有更好', '预算']} caption={captions[step]}>
	<figure class="fig">
		<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="判定的四道检查：跑测量的程序出错记 blocked，读数不可信记 INCONCLUSIVE，质量不过记 FAIL，比上一版提升不够或别的指标变差记 FAIL，全过才 PASS；右侧是时间预算与停轮方式">
			<defs>
				<marker id="rs-judge-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
					<path d="M0 0 L10 5 L0 10 z" fill={LEAD} />
				</marker>
			</defs>

			<text x={QX} y="60" font-size="10.5" font-weight="700" fill="#334155">四道门，按这个顺序问</text>
			<text x={QX + QW} y="60" text-anchor="end" font-size="8.4" fill="#94a3b8">点任一道门可跳转</text>

			{#each GATES as g, i (g.q)}
				{@const on = i === step}
				{@const past = i < step}
				{@const t = FIG[g.exitTone]}
				<!-- 四道门都能点：点第几道就跳到第几步 -->
				<g
					class="hit"
					role="button"
					tabindex="0"
					aria-label={`跳到第 ${i + 1} 道门：${g.q}`}
					opacity={on ? 1 : past ? 0.92 : 0.55}
					onclick={() => (step = i)}
					onkeydown={(e) => {
						if (e.key === 'Enter' || e.key === ' ') {
							e.preventDefault();
							step = i;
						}
					}}
				>
					<title>{`点这里看第 ${i + 1} 道门：${g.q}`}</title>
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
					<circle cx={QX + 24} cy={QY + i * QP + QH / 2} r="11" fill={on ? '#dbe8fa' : '#f1f5f9'} stroke={on ? '#6d94cc' : '#cbd5e1'} />
					<text x={QX + 24} y={QY + i * QP + QH / 2 + 4} text-anchor="middle" font-size="10" font-weight="700" fill="#334155">{i + 1}</text>
					<text x={QX + 46} y={QY + i * QP + 24} font-size="10.8" font-weight="700" fill="#1e293b">{g.q}</text>
					<text x={QX + 46} y={QY + i * QP + 42} font-size="8.8" fill={DIM}>{g.sub}</text>

					<path d={`M${QX + QW + 1} ${QY + i * QP + QH / 2} H${QX + QW + 24}`} stroke="#94a3b8" stroke-width="1.2" marker-end="url(#rs-judge-arrow)" />
					<rect x={QX + QW + 28} y={QY + i * QP + 12} width="200" height="32" rx="6" fill={t.fill} stroke={t.stroke} />
					<text x={QX + QW + 38} y={QY + i * QP + 32} font-size="9" fill="#1e293b">{g.exit}</text>
				</g>
				<text x={QX + 6} y={QY + i * QP + QH + 14} font-size="8.4" fill="#94a3b8">{i === 0 ? '否' : '是'} → 继续往下问</text>
			{/each}

			<!-- PASS：四道门全过的出口 -->
			<g opacity={step >= 2 ? 1 : 0.45}>
				<rect x={QX} y={QY + 4 * QP} width={QW} height="46" rx="8" fill={step === 3 ? '#ffffff' : '#d9f0d0'} stroke="#79b565" stroke-width={step === 3 ? 1.2 : 2} />
				<text x={QX + 20} y={QY + 4 * QP + 22} font-size="11" font-weight="700" fill="#1e6b2a">四道全过 → PASS（通过）</text>
				<text x={QX + 20} y={QY + 4 * QP + 38} font-size="8.8" fill="#3f6b2f">只有这时才更新「当前最佳」，也才写进记录</text>
			</g>
			<path d={`M${QX + QW / 2} ${QY + 4 * QP - 4} V${QY + 4 * QP}`} stroke="#94a3b8" stroke-width="1.2" marker-end="url(#rs-judge-arrow)" />

			<!-- 右：预算 -->
			<g opacity={step === 3 ? 1 : 0.5}>
				<rect x="756" y="80" width="300" height="380" rx="10" fill="#fbfdff" stroke="#cbd5e1" />
				<text x="772" y="106" font-size="10.5" font-weight="700" fill="#334155">总时间预算：先留复测，再给轮次</text>

				<!-- 三段长条：轮次 / 最后复测预留 / 硬截止 -->
				<rect x="772" y="122" width="180" height="16" rx="4" fill="#dbe8fa" stroke="#6d94cc" />
				<rect x="956" y="122" width="56" height="16" rx="4" fill="#fde9cf" stroke="#e09a3e" />
				<path d="M1030 114 V146" stroke="#b91c1c" stroke-width="2" />
				<text x="772" y="158" font-size="8.4" fill={DIM}>轮次已用</text>
				<text x="940" y="158" font-size="8.4" fill="#9a6a24">复测预留</text>
				<text x="1002" y="158" font-size="8.4" fill="#b91c1c">截止</text>

				{#each [
					{ k: '硬截止', v: '到点就停；没跑完的那一轮不猜结果。' },
					{ k: '最后复测先留', v: '先留出一次完整评测的时间，轮次不能吃掉它。' },
					{ k: '两种停轮方式', v: '固定轮数：必须跑满；最多 N 轮：至少跑一轮，并可写明原因提前停。' },
					{ k: '为什么', v: '预算不是「跑多久」，是「什么时候必须停手」。' }
				] as row, i (row.k)}
					<rect x="772" y={182 + i * 60} width="3" height="34" rx="1.5" fill="#e09a3e" />
					<text x="784" y={196 + i * 60} font-size="9.2" font-weight="700" fill="#334155">{row.k}</text>
					<text x="784" y={212 + i * 60} font-size="8.6" fill="#475467">{row.v}</text>
				{/each}
				<text x="772" y="444" font-size="8.4" fill={DIM}>停手后还要复测、再导出，才算完整交付。</text>
			</g>

			<text x={QX} y="500" font-size="8.8" fill={DIM}>只有 PASS（通过）会更新「当前最佳」；其余结局都要把原因记清楚。</text>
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
