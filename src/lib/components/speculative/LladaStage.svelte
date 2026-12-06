<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import type { Rung } from '$lib/mtp/lineage';

	/**
	 * LLaDA2.1 的专用图：它根本不是「起草 + 验证」，是**一块一块地改写**。
	 *
	 * 一整块先摆成 ▨（掩码），然后在 T 步里去噪。每一步做的事不一样：
	 * 大多数步是 M2T（掩码 → 词），有些步是 T2T（词 → 词，回头改）。
	 *
	 * 注意 S / Q **不是某一步的模式**，而是整轮推理的两种「人格」：
	 * 选 S 就把 M2T 阈值整体压低（多写、多改、快），选 Q 就保住阈值
	 * （少写、少改、稳）。一轮里只会用一个，不会 t1 用 S、t2 用 Q。
	 * 所以这里把模式做成图上一个可以点的开关，改了它会同时改阈值和每一步的写入数。
	 */
	let {
		rung,
		phase,
		progress = 0,
		onseek
	}: {
		rung: Rung;
		phase: MtpPhase;
		progress?: number;
		/** 切换 S / Q 时把这一块倒回 t1 重放（模式是整轮设置，不能改写已经演过的历史） */
		onseek?: (phaseId: string, r: number) => void;
	} = $props();

	/** 点了模式：换阈值，并且如果这一块已经演到一半，就倒回去重放 */
	function setMode(next: 's' | 'q') {
		if (next === mode) return;
		mode = next;
		// 演到一半（或已经演完）再切模式，会把这一块倒回 t1 重放，
		// 免得已经落地的词被悄悄改写一遍
		if (idx === 1 ? b > 0.03 : idx > 1) onseek?.('draft', 0);
	}

	const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
	const ORDER = ['in', 'draft', 'verify', 'gain'];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));
	const b = $derived(clamp01(progress));
	const rev = (stage: number, dep: number, span = 0.14) =>
		idx > stage ? 1 : idx < stage ? 0.45 : 0.55 + 0.45 * clamp01((b - dep) / span);

	/** 走到第几步：0 = 还没开始，1..4 = t1..t4 */
	const t = $derived(idx < 1 ? 0 : idx > 1 ? 4 : Math.max(1, Math.min(4, Math.ceil(b * 4 - 1e-9))));
	const pt = $derived(idx === 1 ? clamp01(b * 4 - (t - 1)) : idx > 1 ? 1 : 0);

	const PRE = ['投机', '解码', '让'];
	const W = 104;
	const GAP = 10;
	const X0 = 300;
	const SLOT_Y = 140;
	const SLOT_H = 58;
	const CARD_Y = 272;
	const CARD_W = 284;
	const CARD_H = 94;

	const SLOTS: { w: string; alt?: string; conf: number }[] = [
		{ w: '更快', conf: 0.94 },
		{ w: '生成', conf: 0.88 },
		{ w: '完成', alt: '然后', conf: 0.71 },
		{ w: '就', alt: '才', conf: 0.66 },
		{ w: '结束', conf: 0.58 }
	];
	const STEPS = [1, 2, 3, 4];
	const slotX = (i: number) => X0 + i * (W + GAP);
	const slotCX = (i: number) => slotX(i) + W / 2;

	/** 两种模式：阈值 + 每一步写哪些位置 / 改哪些位置（下标都是 SLOTS 的下标） */
	type Sched = { tau: number[]; write: number[][]; edit: number[][] };
	const SCHED: Record<'s' | 'q', Sched> = {
		// Q：阈值保守，只写有把握的，改写也少
		q: { tau: [0.78, 0.62, 0.62, 0.5], write: [[0, 1], [2, 3], [], [4]], edit: [[], [], [2], []] },
		// S：阈值整体压低，一步多写几个，写错靠 T2T 补
		s: { tau: [0.5, 0.5, 0.5, 0.5], write: [[0, 1, 2], [3, 4], [], []], edit: [[], [], [2], [3]] }
	};
	let mode = $state<'s' | 'q'>('q');
	const sch = $derived(SCHED[mode]);
	const tau = $derived(sch.tau[Math.min(3, Math.max(0, t - 1))]);

	/** 某个位置的写入步 / 改写步（没有就是 99） */
	const writeAt = (i: number) => {
		for (let s = 0; s < 4; s++) if (sch.write[s].includes(i)) return s + 1;
		return 99;
	};
	const editAt = (i: number) => {
		for (let s = 0; s < 4; s++) if (sch.edit[s].includes(i)) return s + 1;
		return 99;
	};
	const fillOp = (i: number) => {
		const at = writeAt(i);
		return t > at ? 1 : t === at ? clamp01(pt / 0.55) : 0;
	};
	const editOp = (i: number) => {
		const at = editAt(i);
		return t > at ? 1 : t === at ? clamp01(pt / 0.6) : 0;
	};
	const isEdited = (i: number) => t >= editAt(i);

	/** 当前这一步的种类与文案 */
	const nowKind = $derived.by(() => {
		if (idx < 1) return 'idle';
		if (idx > 1) return 'done';
		const w = sch.write[t - 1].length;
		const e = sch.edit[t - 1].length;
		if (w && e) return 'both';
		if (e) return 'edit';
		if (w) return 'write';
		return 'idle';
	});
	const info = $derived.by(() => {
		if (idx < 1) return { who: '—', text: '整块都是掩码，还没开始' };
		if (idx > 1) return { who: '—', text: '整块定稿：5 个位置全落地，改写也已经回头改完' };
		const ws = sch.write[t - 1].map((i) => SLOTS[i].w);
		const es = sch.edit[t - 1].map((i) => `「${SLOTS[i].w}」→「${SLOTS[i].alt}」`);
		if (es.length && ws.length) return { who: 'M2T + T2T', text: `同时写 ${ws.join('、')}，再把 ${es.join('、')}` };
		if (es.length) return { who: 'T2T', text: `回头改：${es.join('、')} —— 这一步不写新位置` };
		if (ws.length) return { who: 'M2T', text: `写 ${ws.join('、')}（τ = ${tau.toFixed(2)}）` };
		return { who: '—', text: '这一步没有新位置，整块已定稿' };
	});

	/** 卡片是否点亮：M2T / T2T 看这一步做了什么；S / Q 看当前选的模式 */
	const cardActive = (k: string) => {
		if (k === 'm2t') return idx >= 1 && (nowKind === 'write' || nowKind === 'both' || nowKind === 'done');
		if (k === 't2t') return idx >= 1 && (nowKind === 'edit' || nowKind === 'both' || nowKind === 'done');
		return mode === k;
	};
	const cardHi = (k: string) => (cardActive(k) ? (k === 's' || k === 'q' ? 1 : clamp01((pt - 0.05) / 0.3)) : 0);
	const linkP = (k: string) =>
		cardActive(k) && k !== 's' && k !== 'q' ? clamp01((pt - 0.18) / 0.42) : 0;

	const m2tSrc = $derived(() => {
		if (idx < 1 || t < 1 || t > 4) return slotCX(0);
		const hit = sch.write[t - 1];
		return hit.length ? hit.reduce((a, i) => a + slotCX(i), 0) / hit.length : slotCX(0);
	});
	const t2tSrc = $derived(() => {
		if (idx < 1 || t < 1 || t > 4) return slotCX(2);
		const hit = sch.edit[t - 1];
		if (hit.length) return hit.reduce((a, i) => a + slotCX(i), 0) / hit.length;
		const last = sch.edit.flat();
		return last.length ? slotCX(last[last.length - 1]) : slotCX(2);
	});

	/** 最后一步尾巴上的「收尾」：逐格打勾 + 整块描绿 + 定稿徽标 */
	const finOp = $derived(idx === 1 && t === 4 ? clamp01((pt - 0.52) / 0.3) : idx > 1 ? 1 : 0);
	const okOp = (i: number) => (idx > 1 ? 1 : t === 4 ? clamp01((pt - 0.5 - i * 0.05) / 0.22) : 0);

	const GATE = { x: 880, y: SLOT_Y, w: 270, h: SLOT_H };
	const gateX = (v: number) => GATE.x + 18 + v * (GATE.w - 36);

	const CARDS = [
		{ k: 'm2t', x: 20, h: 'M2T：掩码 → 词', tag: '掩码位置', b: ['把 ▨ 换成当前最有把握的词', '超过阈值的地方一步一起写'] },
		{ k: 't2t', x: 312, h: 'T2T：词 → 词', tag: '已写的位置', b: ['后面发现上下文不对，回头改', '所以它没有「验证」这一步'] },
		{ k: 's', x: 604, h: 'S 模式（快）', tag: '整轮设置', b: ['阈值压到 0.50：一次多写几个', '写错靠 T2T 补回来'] },
		{ k: 'q', x: 896, h: 'Q 模式（稳）', tag: '整轮设置', b: ['阈值守在 0.6 上下：只写有把握的', '改写少、质量稳，代码任务默认'] }
	];
</script>

<svg viewBox="0 30 1200 470" class="ld" role="img" aria-label="LLaDA2.1：掩码块上的 T 步去噪与改写">
	<defs>
		<marker id="ldAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#a5b4fc" />
		</marker>
		<marker id="ldArA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#f59e0b" />
		</marker>
	</defs>

	<!-- ===== T 步时间轴 ===== -->
	<text x="20" y="66" class="tl-hd">T 步去噪</text>
	{#each STEPS as s, i (s)}
		{@const cx = 300 + i * 128}
		{@const on = t > s ? 1 : t === s ? clamp01(pt / 0.35) : 0}
		<g style="opacity:{idx < 1 ? 0.5 : 1}">
			<circle cx={cx} cy="62" r="13" class="step" />
			<circle cx={cx} cy="62" r="13" class="stepf" style="opacity:{on}" />
			<text x={cx} y="66" class="step-t" class:on={on > 0.5}>t{s}</text>
			{#if i < 3}
				<path d={`M${cx + 16},62 H${cx + 110}`} class="tline" style="stroke:{t > s ? '#a5b4fc' : '#dbe3ee'}" />
			{/if}
		</g>
	{/each}
	<text x="1170" y="66" class="tl-cap">一步 = 一次前向，块里所有位置同时算</text>

	<!-- ===== 状态条 ===== -->
	<g style="opacity:{rev(1, 0.02)}">
		<rect x="20" y="86" width="1150" height="30" rx="8" class="now" class:rw={info.who.includes('T2T')} />
		<text x="112" y="106" class="now-t" text-anchor="end">
			{idx < 1 ? '还没开始' : idx > 1 ? '定稿' : `t${Math.max(1, t)} · ${info.who}`}
		</text>
		<text x="124" y="106" class="now-x">{info.text}</text>
		{#if finOp > 0}
			<g style="opacity:{finOp}">
				<rect x="1002" y="88" width="162" height="26" rx="8" class="donebadge" />
				<text x="1083" y="105" class="done-t">T 步跑完 · 整块定稿</text>
			</g>
		{/if}
	</g>

	<!-- ===== 前缀 + 块 ===== -->
	<g style="opacity:{rev(0, 0.14)}">
		{#each PRE as w, i (w)}
			<rect x={60 + i * 74} y={SLOT_Y} width="64" height={SLOT_H} rx="9" class="pre" />
			<text x={92 + i * 74} y={SLOT_Y + 34} class="pt">{w}</text>
		{/each}
		<text x="170" y={SLOT_Y + SLOT_H + 18} class="mini">已落地（前缀，KV 里有）</text>
		<path d="M282,169 H300" class="wire" />
	</g>

	{#each SLOTS as s, i (i)}
		{@const x = slotX(i)}
		{@const fo = fillOp(i)}
		{@const eo = editOp(i)}
		<g style="opacity:{rev(0, 0.26 + i * 0.03)}">
			<rect x={x} y={SLOT_Y} width={W} height={SLOT_H} rx="10" class="maskbg" />
			<rect x={x} y={SLOT_Y} width={W} height={SLOT_H} rx="10" class="mbar" />
			<text x={x + W / 2} y={SLOT_Y + 40} class="mk" style="opacity:{1 - fo}">▨</text>
		</g>
		{#if fo > 0}
			<g style="opacity:{fo * (isEdited(i) ? 0.5 : 1)};transform:translateY({(1 - fo) * 6}px)">
				<rect x={x} y={SLOT_Y} width={W} height={SLOT_H} rx="10" class="filled" class:rw={isEdited(i)} />
				<text x={x + W / 2} y={SLOT_Y + 34} class="wt" class:strike={isEdited(i)}>{s.w}</text>
				<text x={x + W - 11} y={SLOT_Y + 16} class="conf" class:cut={isEdited(i)}>{s.conf.toFixed(2)}</text>
			</g>
		{/if}
		{#if s.alt && eo > 0}
			<g style="opacity:{eo}">
				<rect x={x} y={SLOT_Y + 7} width={W} height={SLOT_H} rx="10" class="new" />
				<text x={x + W / 2} y={SLOT_Y + 36} class="wt newt">{s.alt}</text>
			</g>
		{/if}
		{#if s.alt && eo > 0}
			<text x={x + W / 2} y={SLOT_Y - 12} class="rwtag" style="opacity:{eo}">t{editAt(i)} · T2T 改写</text>
		{:else if fo > 0}
			<text x={x + W / 2} y={SLOT_Y - 12} class="atag" style="opacity:{fo}">t{writeAt(i)} · M2T 写入</text>
		{/if}
		<text x={x + 9} y={SLOT_Y + SLOT_H - 7} class="pnum">位置 {i + 4}</text>
		{#if okOp(i) > 0}
			<g style="opacity:{okOp(i)}">
				<circle cx={x + 13} cy={SLOT_Y + 15} r="6.5" class="okc" />
				<path d={`M${x + 10},${SLOT_Y + 15} l2 2.6 l4.4 -5.4`} class="okt" />
			</g>
		{/if}
	{/each}

	<!-- ===== 收尾：整块定稿 ===== -->
	{#if finOp > 0}
		<g style="opacity:{finOp}">
			<rect
				x={X0 - 8}
				y={SLOT_Y - 8}
				width={5 * (W + GAP) - GAP + 16}
				height={SLOT_H + 16}
				rx="14"
				class="donebox"
			/>
		</g>
	{/if}

	<!-- ===== 置信度门：S / Q 两个模式就作用在这 ===== -->
	<g style="opacity:{rev(0, 0.5)}">
		<rect x={GATE.x} y={GATE.y} width={GATE.w} height={GATE.h} rx="10" class="gate" />
		<text x={GATE.x + 14} y={GATE.y + 19} class="gate-h">置信度门 τ = {tau.toFixed(2)}</text>
		<g role="button" tabindex="0" aria-label="切到 S 模式" onclick={() => setMode('s')} onkeydown={(e) => e.key === 'Enter' && setMode('s')}>
			<rect x={GATE.x + GATE.w - 96} y={GATE.y + 6} width="40" height="17" rx="8" class="chip" class:on={mode === 's'} />
			<text x={GATE.x + GATE.w - 76} y={GATE.y + 18} class="chip-t" class:on={mode === 's'}>S</text>
		</g>
		<g role="button" tabindex="0" aria-label="切到 Q 模式" onclick={() => setMode('q')} onkeydown={(e) => e.key === 'Enter' && setMode('q')}>
			<rect x={GATE.x + GATE.w - 50} y={GATE.y + 6} width="40" height="17" rx="8" class="chip" class:on={mode === 'q'} />
			<text x={GATE.x + GATE.w - 30} y={GATE.y + 18} class="chip-t" class:on={mode === 'q'}>Q</text>
		</g>
		<path d={`M${gateX(0)},${GATE.y + 40} H${gateX(1)}`} class="gate-axis" />
		<path d={`M${gateX(tau)},${GATE.y + 30} V${GATE.y + 50}`} class="gate-tau" />
		<text x={GATE.x + 14} y={GATE.y + GATE.h + 15} class="gate-sub">
			置信度每一步都重新估一次，标在格子上的是定稿值
		</text>
		<text x={GATE.x + 14} y={GATE.y + GATE.h + 29} class="gate-sub dim">
			S / Q 是整轮开关 —— 切换会从 t1 重放这一块
		</text>
		{#each SLOTS as s, i (i)}
			<circle
				cx={gateX(s.conf)}
				cy={GATE.y + 40}
				r="3.2"
				class="gate-dot"
				class:pass={s.conf >= tau}
				style="opacity:{0.3 + 0.7 * fillOp(i)}"
			/>
		{/each}
	</g>

	<!-- ===== 块 → 卡片 ===== -->
	{#each CARDS as c (c.k)}
		{#if linkP(c.k) > 0}
			{@const lp = linkP(c.k)}
			{@const mid = c.x + CARD_W / 2}
			<path
				d={c.k === 'm2t'
					? `M${m2tSrc()},${SLOT_Y + SLOT_H} V226 H${mid} V${CARD_Y - 6}`
					: `M${t2tSrc()},${SLOT_Y + SLOT_H} V226 H${mid} V${CARD_Y - 6}`}
				pathLength="100"
				stroke-dasharray="100"
				stroke-dashoffset={100 - lp * 100}
				class="toCard"
				class:amber={c.k === 't2t'}
				marker-end={lp > 0.93 ? (c.k === 't2t' ? 'url(#ldArA)' : 'url(#ldAr)') : undefined}
			/>
		{/if}
	{/each}

	<!-- ===== 四张卡 ===== -->
	{#each CARDS as c (c.k)}
		{@const hi = cardHi(c.k)}
		<g style="opacity:{idx < 1 ? 0.5 : cardActive(c.k) ? 0.55 + 0.45 * hi : 0.45}">
			<rect x={c.x} y={CARD_Y} width={CARD_W} height={CARD_H} rx="10" class="card" />
			<rect
				x={c.x}
				y={CARD_Y}
				width={CARD_W}
				height={CARD_H}
				rx="10"
				class="card-hl"
				class:amber={c.k === 't2t'}
				style="opacity:{hi}"
			/>
			<text x={c.x + 16} y={CARD_Y + 24} class="cd-h" class:amber={c.k === 't2t'}>{c.h}</text>
			<text x={c.x + CARD_W - 16} y={CARD_Y + 24} class="cd-tag" text-anchor="end">
				{c.k === 's' || c.k === 'q' ? (mode === c.k ? '当前模式' : '点这里切换') : c.tag}
			</text>
			<text x={c.x + 16} y={CARD_Y + 46} class="cd-b">{c.b[0]}</text>
			<text x={c.x + 16} y={CARD_Y + 64} class="cd-b">{c.b[1]}</text>
		</g>
	{/each}
	<g role="button" tabindex="0" aria-label="切到 S 模式" onclick={() => (mode = 's')} onkeydown={(e) => e.key === 'Enter' && (mode = 's')}>
		<rect x="604" y={CARD_Y} width={CARD_W} height={CARD_H} rx="10" fill="transparent" />
	</g>
	<g role="button" tabindex="0" aria-label="切到 Q 模式" onclick={() => (mode = 'q')} onkeydown={(e) => e.key === 'Enter' && (mode = 'q')}>
		<rect x="896" y={CARD_Y} width={CARD_W} height={CARD_H} rx="10" fill="transparent" />
	</g>

	<!-- ===== 结论 ===== -->
	<g style="opacity:{rev(2, 0.1)}">
		<text x="20" y="398" class="note">
			没有起草器、没有逐词验证：并行度来自「同一块里所有位置一起算」，代价是可能写错再回头改。
		</text>
		<text x="20" y="418" class="note">
			S / Q 是整轮的两种人格（一轮只会用一个）：S 把 τ 压到 0.50 换速度，Q 守在 0.6 上下换质量；两者都靠 T2T 收尾。
		</text>
		<text x="20" y="444" class="note dim">
			100B 版本实测：HumanEval+ 892 TPS，BigCodeBench 801，LiveCodeBench 663；T 步是训练出来的超参，不是「每步多写一个词」。
		</text>
	</g>

</svg>

<style>
	.ld {
		width: 100%;
		height: auto;
		display: block;
	}
	text {
		font-family: inherit;
	}
	.tl-hd {
		font-size: 10px;
		font-weight: 700;
		fill: #475569;
	}
	.step {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.stepf {
		fill: #4f46e5;
		stroke: none;
	}
	.step-t {
		font-size: 9.5px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.step-t.on {
		fill: #ffffff;
		font-weight: 700;
	}
	.tline {
		stroke-width: 1.4;
	}
	.tl-cap {
		font-size: 9px;
		fill: #b6c2d2;
		text-anchor: end;
	}
	.now {
		fill: #f5f6ff;
		stroke: #dfe3f7;
		stroke-width: 1;
	}
	.now.rw {
		fill: #fffdf5;
		stroke: #fde68a;
	}
	.now-t {
		font-size: 10.5px;
		font-weight: 700;
		fill: #4338ca;
	}
	.now-x {
		font-size: 10px;
		fill: #475569;
	}
	.pre {
		fill: #f1f5f9;
		stroke: #dbe3ee;
		stroke-width: 1.2;
	}
	.pt {
		font-size: 12px;
		font-weight: 600;
		fill: #475569;
		text-anchor: middle;
	}
	.mini {
		font-size: 9px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.maskbg {
		fill: #ffffff;
		stroke: #e2e8f0;
		stroke-width: 1.2;
	}
	.mbar {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-width: 1;
		stroke-dasharray: 4 3;
	}
	.mk {
		font-size: 20px;
		fill: #cbd5e1;
		text-anchor: middle;
	}
	.filled {
		fill: #ffffff;
		stroke: #a5b4fc;
		stroke-width: 1.3;
	}
	.filled.rw {
		fill: #f8fafc;
		stroke: #e2e8f0;
	}
	.wt {
		font-size: 13px;
		font-weight: 700;
		fill: #3730a3;
		text-anchor: middle;
	}
	.wt.strike {
		fill: #cbd5e1;
		text-decoration: line-through;
	}
	.conf {
		font-size: 8px;
		fill: #818cf8;
		text-anchor: end;
	}
	.conf.cut {
		fill: #cbd5e1;
	}
	.new {
		fill: #fffbeb;
		stroke: #f59e0b;
		stroke-width: 1.5;
	}
	.newt {
		fill: #b45309;
	}
	.rwtag {
		font-size: 8.5px;
		font-weight: 700;
		fill: #d97706;
		text-anchor: middle;
	}
	.atag {
		font-size: 8px;
		fill: #a5b4fc;
		text-anchor: middle;
	}
	.pnum {
		font-size: 7.5px;
		fill: #cbd5e1;
	}
	.okc {
		fill: #ecfdf5;
		stroke: #10b981;
		stroke-width: 1.2;
	}
	.okt {
		fill: none;
		stroke: #10b981;
		stroke-width: 1.6;
		stroke-linecap: round;
		stroke-linejoin: round;
	}
	.donebox {
		fill: none;
		stroke: #10b981;
		stroke-width: 1.4;
		stroke-dasharray: 6 4;
	}
	.donebadge {
		fill: #ecfdf5;
		stroke: #10b981;
		stroke-width: 1.2;
	}
	.done-t {
		font-size: 9px;
		font-weight: 700;
		fill: #059669;
		text-anchor: middle;
	}
	.gate {
		fill: #fbfcff;
		stroke: #e2e8f0;
		stroke-width: 1.1;
	}
	.gate-h {
		font-size: 9.5px;
		font-weight: 700;
		fill: #475569;
	}
	.chip {
		fill: #f8fafc;
		stroke: #dbe3ee;
		stroke-width: 1;
	}
	.chip.on {
		fill: #6366f1;
		stroke: #6366f1;
	}
	.chip-t {
		font-size: 9px;
		font-weight: 700;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.chip-t.on {
		fill: #ffffff;
	}
	.gate-axis {
		stroke: #e2e8f0;
		stroke-width: 1.2;
	}
	.gate-tau {
		stroke: #6366f1;
		stroke-width: 1.6;
		stroke-dasharray: 3 2;
	}
	.gate-dot {
		fill: #dbe3ee;
	}
	.gate-dot.pass {
		fill: #6366f1;
	}
	.gate-sub {
		font-size: 8.5px;
		fill: #64748b;
	}
	.gate-sub.dim {
		fill: #94a3b8;
	}
	.card {
		fill: #ffffff;
		stroke: #e2e8f0;
		stroke-width: 1.2;
	}
	.card-hl {
		fill: #f5f6ff;
		stroke: #818cf8;
		stroke-width: 1.6;
	}
	.card-hl.amber {
		fill: #fffdf5;
		stroke: #f59e0b;
	}
	.cd-h {
		font-size: 11px;
		font-weight: 700;
		fill: #334155;
	}
	.cd-h.amber {
		fill: #b45309;
	}
	.cd-tag {
		font-size: 8.5px;
		fill: #94a3b8;
	}
	.cd-b {
		font-size: 10px;
		fill: #64748b;
	}
	.note {
		font-size: 10px;
		fill: #94a3b8;
	}
	.note.dim {
		fill: #b6c2d2;
	}
	.wire {
		stroke: #cbd5e1;
		stroke-width: 1.3;
		fill: none;
	}
	.toCard {
		stroke: #a5b4fc;
		stroke-width: 1.3;
		fill: none;
	}
	.toCard.amber {
		stroke: #f59e0b;
	}
</style>
