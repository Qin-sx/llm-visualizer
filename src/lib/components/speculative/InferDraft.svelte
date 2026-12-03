<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import { INFER_ORDER } from '$lib/mtp/inferProgram';
	import {
		FRAMES,
		ROUNDS,
		ROUND_AT,
		SLOTS,
		appearAt,
		fromDraft,
		sub,
		tokenAt,
		type Verdict
	} from '$lib/mtp/inferDemo';
	import {
		BOX_H,
		BOX_TOP,
		IK,
		IW,
		IX,
		ICX,
		DR,
		R,
		VW,
		feedPathI,
		hLinkI
	} from '$lib/mtp/cols';

	/**
	 * MTP 的起草图：四个「头」并排 —— 主模型，以及同一个头连跑的起草 1/2/3。
	 *
	 * 每个 MTP 块都画清楚两个输入、一个输出：
	 *   输入 A：上一层（或主模型）给过来的 h（蓝折线从左边绕进来）
	 *   输入 B：上一个头采出来的 token（蓝粗线从顶部绕到底部喂进来）
	 *   输出  ：P^k → 采样 → 一个草稿 token
	 * 那根回灌曲线是 **free-running**：喂回去的是自己采的 token，不是数据集真值。
	 */
	let {
		phase,
		progress = 0,
		onpick,
		lit = null,
		/** 哪些阶段是「一轮的开始」：那一段里四列才逐列长出来。
		 *  独立推理页是 fwd1/fwd2（1/5）；谱系站点只有 4 段，第二轮从「账」那一段开始（1/6）。 */
		starts = [1, 5]
	}: {
		phase: MtpPhase;
		progress?: number;
		onpick?: (key: string) => void;
		lit?: string | null;
		starts?: number[];
	} = $props();

	/** 图上可点的区域：三列都是「草稿」，token 带是「提交」（target / verify 已各自成图，不在这张画布里） */
	const HITS: {
		id: string;
		pick: string;
		tip: string;
		x: number;
		y: number;
		w: number;
		h: number;
	}[] = [
		{ id: 'c0', pick: 'draft', tip: '主模型这一列：一次前向顺带出 3 个草稿', x: IX[0], y: BOX_TOP, w: IW, h: BOX_H },
		{ id: 'c1', pick: 'draft', tip: 'MTP-1 这一列：拼 h⁰ 与 Emb，出第 1 个草稿', x: IX[1], y: BOX_TOP, w: IW, h: BOX_H },
		{ id: 'c2', pick: 'draft', tip: 'MTP-2 这一列：再拼一次，出第 2 个草稿', x: IX[2], y: BOX_TOP, w: IW, h: BOX_H },
		{ id: 'c3', pick: 'draft', tip: 'MTP-3 这一列：再往下推一格，出第 3 个草稿', x: IX[3], y: BOX_TOP, w: IW, h: BOX_H },
		{ id: 'strip', pick: 'commit', tip: 'token 带：被接受的落位，被拒的作废', x: 88, y: 510, w: 848, h: 58 }
	];

	const ORDER: string[] = [...INFER_ORDER];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));
	const roundIdx = $derived(ROUND_AT[Math.min(idx, ROUND_AT.length - 1)] ?? 0);
	const fwd = $derived(ROUNDS[Math.min(roundIdx, ROUNDS.length - 1)]);
	const frame = $derived(FRAMES[Math.min(idx, FRAMES.length - 1)]);

	// ---------- token 带 ----------
	const STRIP_Y = 520;
	const STRIP_H = 40;
	const SLOTW = 84;
	const TOK_W = 76;
	const X0 = 96;
	const slotCX = (j: number) => X0 + (j - 1) * SLOTW + TOK_W / 2;

	// ---------- 这一轮三列各装什么 ----------
	const tokA = $derived(fwd.input);
	const tokB = $derived(fwd.main);
	const tokC = $derived(fwd.drafts[0]);
	const tokD = $derived(fwd.drafts[1]);
	const tokE = $derived(fwd.drafts[2]);

	/** 三个草稿各自的判决：验证阶段之后才显示 */
	const ver = $derived<(Verdict | null)[]>(idx >= 3 ? [...fwd.verdicts] : [null, null, null]);

	// ---------- 揭示 ----------
	// fwd1 是「一次前向拿 1 个真 token + 3 个草稿」的那一段：四列要在这一段里依次长出来，
	// 而不是等到后面的阶段才出现，否则讲「三个草稿」时右边是空的。
	const b = $derived(Math.max(0, Math.min(1, progress)));
	const ramp = (t: number, span = 0.08) => Math.max(0, Math.min(1, (b - t) / span));
	/** 这一轮的第一段：四列要逐列长出来，两轮用同一套节奏 */
	const fresh = $derived(starts.includes(idx));
	/** 列的「建造进度」：一轮的第一段里依次长出来（0.15 / 0.42 / 0.66 起手），其余阶段固定成 1 */
	const lvlB = $derived(idx >= 1 ? (fresh ? ramp(0.12, 0.45) : 1) : 0);
	const lvlC = $derived(idx >= 1 ? (fresh ? ramp(0.34, 0.45) : 1) : 0);
	const lvlD = $derived(idx >= 1 ? (fresh ? ramp(0.56, 0.44) : 1) : 0);
	const colOp = (l: number) => (0.42 + 0.58 * l).toFixed(3);
	const colLift = (l: number) => `translateY(${((1 - l) * 10).toFixed(2)}px)`;
	const showHeadA = $derived(idx >= 1);
	const drawAB = $derived(idx >= 1 ? (fresh ? ramp(0.26) : 1) : 0);
	const drawBC = $derived(idx >= 1 ? (fresh ? ramp(0.52) : 1) : 0);
	const drawCD = $derived(idx >= 1 ? (fresh ? ramp(0.74, 0.26) : 1) : 0);

	const linkAB = $derived(hLinkI(ICX[0] + R.hpill.w / 2, R.hpill.y + R.hpill.h / 2, 1));
	const linkBC = $derived(hLinkI(ICX[1] + R.trm.w / 2, R.trm.y + R.trm.h / 2, 2));
	const linkCD = $derived(hLinkI(ICX[2] + R.trm.w / 2, R.trm.y + R.trm.h / 2, 3));

	// 这张图只画「起草」：四列 + token 带。verify 另有自己的一张图（InferVerify.svelte），
	// 这里一块都不共。
	const IVH = DR.ih;

	const feedAB = $derived(feedPathI(ICX[0] + R.chip.w / 2, 1));
	const feedBC = $derived(feedPathI(ICX[1] + R.chip.w / 2, 2));
	const feedCD = $derived(feedPathI(ICX[2] + R.chip.w / 2, 3));
</script>

<svg
	viewBox={`0 0 ${VW} ${IVH}`}
	class="infer infer-draft"
	role="img"
	aria-label="DeepSeek MTP 推理之起草：主模型与两层 MTP 块的输入输出、以及 token 回灌"
>
	<defs>
		<marker id="iAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
		<marker id="iArB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#2563eb" />
		</marker>
		<marker id="iArA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#d97706" />
		</marker>
	</defs>

	<!-- 这一轮是第几轮：词整条换掉的时候，靠这枚徽标说话 -->
	<g style="opacity:{idx >= 1 ? 1 : 0.45}">
		<rect x={254} y={6} width={118} height={21} rx="10.5" class="rb" />
		<text x={313} y={20} class="rb-t">第 {roundIdx + 1} 轮 / 共 {ROUNDS.length} 轮</text>
	</g>

	<!-- ===================== 列容器 ===================== -->
	{#each IX as x, i (x)}
		{@const lv = i === 0 ? 1 : i === 1 ? lvlB : i === 2 ? lvlC : lvlD}
		{@const up = lv > 0.02}
		<g class="col" style="opacity:{colOp(lv)};transform:{colLift(lv)}">
			<rect
				x={x}
				y={BOX_TOP}
				width={IW}
				height={BOX_H}
				rx="16"
				fill={IK[i]}
				fill-opacity="0.035"
				stroke={IK[i]}
				stroke-opacity={up ? 0.28 : 0.4}
				stroke-width="1.2"
				stroke-dasharray={up ? 'none' : '6 5'}
			/>
			<text x={ICX[i]} y={30} class="col-h" fill={IK[i]}>
				{i === 0
					? '① 主模型（深度 0）'
					: i === 1
						? '② MTP 模块 1（深度 1）'
						: i === 2
							? '③ MTP 模块 2（深度 2）'
							: '④ MTP 模块 3（深度 3）'}
			</text>
			<text x={ICX[i]} y={47} class="col-s">
				{i === 0
					? `第 ${fwd.n} 次前向：读入「${fwd.input}」，出 h⁰ 与 P⁰`
					: i === 1
						? '同一次前向里接着跑：h⁰ + Emb(刚采的 token) → 草稿'
						: i === 2
							? '再往下推一格：h¹ + Emb(上一格的草稿) → 更远的草稿'
							: '最后一格：h² + Emb(上一个草稿) → 第 3 个草稿'}
			</text>
		</g>
	{/each}

	<!-- ===================== ① 主模型 ===================== -->
	<rect x={ICX[0] - R.tok.w / 2} y={R.tok.y} width={R.tok.w} height={R.tok.h} rx="8" class="chip-in" />
	<text x={ICX[0]} y={R.tok.y + 21} class="tok-t">{tokA}</text>

	<path d={`M${ICX[0]},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#iAr)" />
	<rect x={ICX[0] - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
	<text x={ICX[0]} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
	<text x={ICX[0]} y={R.emb.y + 29} class="bx-s">token → d</text>

	<path d={`M${ICX[0]},${R.emb.y} V${R.trunk.y + R.trunk.h}`} class="link" marker-end="url(#iAr)" />
	<rect
		x={ICX[0] - R.trunk.w / 2}
		y={R.trunk.y}
		width={R.trunk.w}
		height={R.trunk.h}
		rx="10"
		class="box-trunk"
	/>
	<text x={ICX[0]} y={R.trunk.y + 42} class="bx-t">主干网络</text>
	<text x={ICX[0]} y={R.trunk.y + 66} class="bx-s">61 层 · 一次前向</text>
	<text x={ICX[0]} y={R.trunk.y + 88} class="bx-s dim">整条序列并行，每个位置一份 h</text>

	<g class="col" style="opacity:{showHeadA ? 1 : 0.3}">
		<path d={`M${ICX[0]},${R.trunk.y} V${R.hpill.y + R.hpill.h}`} class="link" marker-end="url(#iAr)" />
		<rect
			x={ICX[0] - R.hpill.w / 2}
			y={R.hpill.y}
			width={R.hpill.w}
			height={R.hpill.h}
			rx="8"
			class="box-h"
		/>
		<text x={ICX[0]} y={R.hpill.y + 20} class="bx-t sm">h⁰ · d</text>

		<path d={`M${ICX[0]},${R.hpill.y} V${R.head.y + R.head.h}`} class="link" marker-end="url(#iAr)" />
		<rect
			x={ICX[0] - R.head.w / 2}
			y={R.head.y}
			width={R.head.w}
			height={R.head.h}
			rx="9"
			class="box-shared"
		/>
		<text x={ICX[0]} y={R.head.y + 16} class="bx-t sm">OutHead（共享）</text>
		<text x={ICX[0]} y={R.head.y + 31} class="bx-s">d → |V|</text>

		<path d={`M${ICX[0]},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#iAr)" />
		<rect
			x={ICX[0] - R.chip.w / 2}
			y={R.chip.y}
			width={R.chip.w}
			height={R.chip.h}
			rx="9"
			class="chip-out i"
		/>
		<text x={ICX[0]} y={R.chip.y + 15} class="mini">P⁰ → 采样</text>
		<text x={ICX[0]} y={R.chip.y + 30} class="chip-strong i">{tokB}</text>
	</g>

	<!-- ===================== ②③ MTP 块 ===================== -->
	{#snippet mtpCol(col: number, k: number, tIn: string, tOut: string, hFrom: string, v: Verdict | null)}
		<path d={`M${ICX[col]},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#iAr)" />
		<rect
			x={ICX[col] - R.chip.w / 2}
			y={R.chip.y}
			width={R.chip.w}
			height={R.chip.h}
			rx="9"
			class="chip-out a"
		/>
		<text x={ICX[col]} y={R.chip.y + 15} class="mini">P{sub(k)} → 采样</text>
		<text x={ICX[col]} y={R.chip.y + 30} class="chip-strong a">{tOut}</text>
		{#if v !== null}
			<circle
				cx={ICX[col] + R.chip.w / 2 + 14}
				cy={R.chip.y + 16}
				r="11"
				class="vbadge"
				class:ok={v === 'accept'}
				class:no={v === 'reject'}
			/>
			<text
				x={ICX[col] + R.chip.w / 2 + 14}
				y={R.chip.y + 20}
				class="vbadge-t"
				class:ok={v === 'accept'}
				class:no={v === 'reject'}>{v === 'accept' ? '✓' : '✗'}</text
			>
		{/if}

		<rect
			x={ICX[col] - R.head.w / 2}
			y={R.head.y}
			width={R.head.w}
			height={R.head.h}
			rx="9"
			class="box-shared"
		/>
		<text x={ICX[col]} y={R.head.y + 16} class="bx-t sm">OutHead（共享）</text>
		<text x={ICX[col]} y={R.head.y + 31} class="bx-s">d → |V|</text>

		<path d={`M${ICX[col]},${R.trm.y} V${R.head.y + R.head.h}`} class="link" marker-end="url(#iAr)" />
		<rect
			x={ICX[col] - R.trm.w / 2}
			y={R.trm.y}
			width={R.trm.w}
			height={R.trm.h}
			rx="9"
			class="box-own"
		/>
		<text x={ICX[col]} y={R.trm.y + 18} class="bx-t am">TRM{sub(k)}</text>
		<text x={ICX[col]} y={R.trm.y + 34} class="bx-s">d → d · 这一层只属于这个模块</text>

		<path d={`M${ICX[col]},${R.mk.y} V${R.trm.y + R.trm.h}`} class="link" marker-end="url(#iAr)" />
		<rect
			x={ICX[col] - R.mk.w / 2}
			y={R.mk.y}
			width={R.mk.w}
			height={R.mk.h}
			rx="9"
			class="box-own"
		/>
		<text x={ICX[col]} y={R.mk.y + 16} class="bx-t am">M{sub(k)} · 2d → d</text>
		<text x={ICX[col]} y={R.mk.y + 30} class="bx-s">投影回模型的宽度</text>

		<path d={`M${ICX[col]},${R.cat.y} V${R.mk.y + R.mk.h}`} class="link" marker-end="url(#iAr)" />
		<rect
			x={ICX[col] - R.cat.w / 2}
			y={R.cat.y}
			width={R.cat.w}
			height={R.cat.h}
			rx="9"
			class="cat"
		/>
		<text x={ICX[col]} y={R.cat.y + 13} class="cat-t">两路归一化后拼接 → 2d</text>

		{@const rxL = ICX[col] - (R.rms.w + R.rms.gap) / 2}
		{@const rxR = ICX[col] + (R.rms.w + R.rms.gap) / 2}
		<path d={`M${rxL},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#iAr)" />
		<path d={`M${rxR},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#iAr)" />
		<rect x={rxL - R.rms.w / 2} y={R.rms.y} width={R.rms.w} height={R.rms.h} rx="8" class="box-rms" />
		<text x={rxL} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
		<rect x={rxR - R.rms.w / 2} y={R.rms.y} width={R.rms.w} height={R.rms.h} rx="8" class="box-rms" />
		<text x={rxR} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
		<text x={rxL} y={R.rms.y + R.rms.h + 14} class="mini">{hFrom}</text>
		<text x={rxR} y={R.rms.y + R.rms.h + 14} class="mini">Emb({tIn})</text>

		<path d={`M${rxR},${R.emb.y} V${R.rms.y + R.rms.h}`} class="link" marker-end="url(#iAr)" />
		<rect
			x={ICX[col] - R.emb.w / 2}
			y={R.emb.y}
			width={R.emb.w}
			height={R.emb.h}
			rx="9"
			class="box-shared"
		/>
		<text x={ICX[col]} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
		<text x={ICX[col]} y={R.emb.y + 29} class="bx-s">token → d</text>

		<path d={`M${ICX[col]},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#iAr)" />
		<rect
			x={ICX[col] - R.tok.w / 2}
			y={R.tok.y}
			width={R.tok.w}
			height={R.tok.h}
			rx="8"
			class="chip-in draft"
		/>
		<text x={ICX[col]} y={R.tok.y + 21} class="tok-t">{tIn}</text>
	{/snippet}

	<!-- 还没讲到的列先淡色摆着，首屏能看出「三列 = 三次前向」 -->
	<g class="col" style="opacity:{colOp(lvlB)};transform:{colLift(lvlB)}">
		{@render mtpCol(1, 1, tokB, tokC, 'h⁰ · d', ver[0])}
	</g>
	<g class="col" style="opacity:{colOp(lvlC)};transform:{colLift(lvlC)}">
		{@render mtpCol(2, 2, tokC, tokD, 'h¹ · d', ver[1])}
	</g>
	<g class="col" style="opacity:{colOp(lvlD)};transform:{colLift(lvlD)}">
		{@render mtpCol(3, 3, tokD, tokE, 'h² · d', ver[2])}
	</g>

	<!-- ===================== h 的传递（蓝折线） ===================== -->
	<path
		d={linkAB.d}
		class="link-h"
		pathLength="1"
		style="stroke-dasharray:1;stroke-dashoffset:{1 - drawAB};opacity:{drawAB > 0.02 ? 1 : 0}"
	/>
	<path
		d={linkBC.d}
		class="link-h"
		pathLength="1"
		style="stroke-dasharray:1;stroke-dashoffset:{1 - drawBC};opacity:{drawBC > 0.02 ? 1 : 0}"
	/>
	<path
		d={linkCD.d}
		class="link-h"
		pathLength="1"
		style="stroke-dasharray:1;stroke-dashoffset:{1 - drawCD};opacity:{drawCD > 0.02 ? 1 : 0}"
	/>
	{#if lvlB > 0.02}
		<text x={(ICX[0] + R.hpill.w / 2 + IX[1]) / 2} y={R.hpill.y + R.hpill.h / 2 - 9} class="h-t">h 从上一列来</text>
	{/if}

	<!-- ===================== token 回灌（free-running） ===================== -->
	<path
		d={feedAB.d}
		class="link-feed"
		pathLength="1"
		style="stroke-dasharray:1;stroke-dashoffset:{1 - drawAB};opacity:{drawAB > 0 ? 1 : 0}"
		marker-end="url(#iArB)"
	/>
	<path
		d={feedBC.d}
		class="link-feed"
		pathLength="1"
		style="stroke-dasharray:1;stroke-dashoffset:{1 - drawBC};opacity:{drawBC > 0 ? 1 : 0}"
		marker-end="url(#iArB)"
	/>
	<path
		d={feedCD.d}
		class="link-feed"
		pathLength="1"
		style="stroke-dasharray:1;stroke-dashoffset:{1 - drawCD};opacity:{drawCD > 0 ? 1 : 0}"
		marker-end="url(#iArB)"
	/>

	<!-- ===================== token 带 ===================== -->
	{#each Array.from({ length: SLOTS }, (_, i) => i + 1) as j (j)}
		{@const landed = appearAt(j) <= idx}
		{@const rawGhost = frame.ghosts.find((g) => g.slot === j) ?? null}
		{@const ghostHere =
			rawGhost && (rawGhost.slot === 7 ? lvlB : rawGhost.slot === 8 ? lvlC : lvlD) > 0.02 && idx >= 1
				? rawGhost
				: null}
		<!-- 刚落地的那一格在这一段里淡入，而不是「啪」一下出现 -->
		{@const slotOp = landed && appearAt(j) === idx ? Math.min(1, b * 1.4).toFixed(2) : '1'}
		<g style="opacity:{slotOp}">
		<rect
			x={slotCX(j) - TOK_W / 2}
			y={STRIP_Y}
			width={TOK_W}
			height={STRIP_H}
			rx="9"
			class="tok"
			class:solid={landed}
			class:drafted={landed && fromDraft(j)}
			class:ghost={!landed && ghostHere !== null}
			class:bad={ghostHere?.state === 'bad'}
		/>
		{#if landed}
			<text x={slotCX(j)} y={STRIP_Y + 26} class="tok-t">{tokenAt(j)}</text>
		{:else if ghostHere}
			<text x={slotCX(j)} y={STRIP_Y + 26} class="tok-t ghost-t">{ghostHere.word}</text>
		{/if}
		{#if ghostHere}
			<text x={slotCX(j)} y={STRIP_Y - 7} class="ghost-tag" class:bad={ghostHere.state === 'bad'}>
				{ghostHere.state === 'bad' ? '被拒' : ghostHere.state === 'ok' ? '通过' : '草稿'}
			</text>
		{/if}
		{#if ghostHere?.state === 'ok'}
			<text x={slotCX(j) - TOK_W / 2 + 11} y={STRIP_Y + 15} class="tick">✓</text>
		{/if}
		{#if j === 6 && idx >= 1}
			<!-- 「主模型这一格自己采出来的」只用一个角标说明，不再单独占一个框 -->
			<text x={slotCX(j)} y={STRIP_Y - 7} class="ghost-tag tgt">target</text>
		{/if}
		<text x={slotCX(j)} y={STRIP_Y + STRIP_H + 17} class="slot-no">{j}</text>
		</g>
	{/each}

	<!-- ===================== 可点区域：把图变成索引 ===================== -->
	<g class="hits">
		{#each HITS as h (h.id)}
			<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
			<rect
				x={h.x}
				y={h.y}
				width={h.w}
				height={h.h}
				rx="14"
				class="hit"
				class:lit={lit === h.pick}
				role="button"
				tabindex="0"
				aria-label={h.tip}
				onclick={() => onpick?.(h.pick)}
				onkeydown={(e) => {
					if (e.key === 'Enter' || e.key === ' ') {
						e.preventDefault();
						onpick?.(h.pick);
					}
				}}
			>
				<title>{h.tip}</title>
			</rect>
		{/each}
	</g>
</svg>

<style>
	.rb {
		fill: #eef2ff;
		stroke: #c7d2fe;
		stroke-width: 1.1;
	}
	.rb-t {
		font-size: 10px;
		fill: #4338ca;
		font-weight: 700;
		text-anchor: middle;
	}
	.infer {
		width: 100%;
		height: auto;
		display: block;
		font-family: inherit;
	}
	text {
		font-family: inherit;
	}
	.col-h {
		font-size: 12.5px;
		font-weight: 700;
		text-anchor: middle;
	}
	.col-s {
		font-size: 10.5px;
		fill: #64748b;
		text-anchor: middle;
	}
	.bx-t {
		font-size: 12px;
		font-weight: 700;
		fill: #334155;
		text-anchor: middle;
	}
	.bx-t.sm {
		font-size: 11.5px;
	}
	.bx-t.am {
		fill: #b45309;
	}
	.bx-s {
		font-size: 10px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.bx-s.dim {
		fill: #cbd5e1;
	}
	.mini {
		font-size: 9.5px;
		fill: #94a3b8;
		text-anchor: middle;
	}
	.box-trunk {
		fill: #f1f5f9;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.box-shared {
		fill: #ecfdf5;
		stroke: #10b981;
		stroke-width: 1.3;
	}
	.box-own {
		fill: #fff7ed;
		stroke: #f59e0b;
		stroke-width: 1.3;
	}
	.box-h {
		fill: #eef2ff;
		stroke: #6366f1;
		stroke-width: 1.3;
	}
	.box-rms {
		fill: #ffffff;
		stroke: #cbd5e1;
		stroke-width: 1.1;
	}
	.cat {
		fill: #f8fafc;
		stroke: #94a3b8;
		stroke-width: 1;
		stroke-dasharray: 3 3;
	}
	.cat-t {
		font-size: 9.5px;
		fill: #64748b;
		text-anchor: middle;
	}
	.chip-in {
		fill: #ffffff;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.chip-in.draft {
		fill: #fffbeb;
		stroke: #f59e0b;
		stroke-dasharray: 4 3;
	}
	.chip-out {
		stroke-width: 1.3;
	}
	.chip-out.i {
		fill: #eef2ff;
		stroke: #6366f1;
	}
	.chip-out.a {
		fill: #fffbeb;
		stroke: #f59e0b;
		stroke-dasharray: 4 3;
	}
	.chip-strong {
		font-size: 13px;
		font-weight: 700;
		text-anchor: middle;
	}
	.chip-strong.i {
		fill: #4f46e5;
	}
	.chip-strong.a {
		fill: #b45309;
	}
	.tok-t {
		font-size: 13px;
		font-weight: 600;
		fill: #334155;
		text-anchor: middle;
	}
	.link {
		stroke: #cbd5e1;
		stroke-width: 1.4;
		fill: none;
	}
	.link-h {
		stroke: #2563eb;
		stroke-width: 1.6;
		fill: none;
	}
	.link-feed {
		stroke: #2563eb;
		stroke-width: 2;
		fill: none;
		stroke-linecap: round;
	}
	.h-t {
		font-size: 9.5px;
		fill: #2563eb;
		text-anchor: middle;
		font-weight: 600;
	}
	.tok {
		fill: #ffffff;
		stroke: #e2e8f0;
		stroke-width: 1.2;
		stroke-dasharray: 3 3;
	}
	.tok.solid {
		stroke: #c7d2fe;
		fill: #f8faff;
		stroke-dasharray: none;
	}
	.tok.drafted {
		stroke: #f59e0b;
		fill: #fffdf5;
		stroke-dasharray: none;
	}
	.tok.ghost {
		stroke: #f59e0b;
		fill: #fffbeb;
		stroke-dasharray: 4 3;
	}
	.tok.ghost.bad {
		stroke: #ef4444;
		fill: #fef2f2;
	}
	.ghost-t {
		fill: #b45309;
	}
	.ghost-tag {
		font-size: 9px;
		fill: #b45309;
		text-anchor: middle;
	}
	.ghost-tag.bad {
		fill: #b91c1c;
	}

	.vbadge {
		fill: #ffffff;
		stroke-width: 1.5;
	}
	.vbadge.ok {
		stroke: #10b981;
		fill: #ecfdf5;
	}
	.vbadge.no {
		stroke: #ef4444;
		fill: #fef2f2;
	}
	.vbadge-t {
		font-size: 11px;
		text-anchor: middle;
		font-weight: 700;
	}
	.vbadge-t.ok {
		fill: #047857;
	}
	.vbadge-t.no {
		fill: #b91c1c;
	}
	.tick {
		font-size: 11px;
		fill: #059669;
		font-weight: 700;
		text-anchor: middle;
	}
	.slot-no {
		font-size: 9.5px;
		fill: #cbd5e1;
		text-anchor: middle;
	}
	.ghost-tag.tgt {
		fill: #4f46e5;
		letter-spacing: 0.02em;
	}
	.hit {
		fill: transparent;
		stroke: transparent;
		stroke-width: 2;
		cursor: pointer;
	}
	.hit:hover {
		fill: rgba(79, 70, 229, 0.055);
		stroke: #c7d2fe;
	}
	.hit:focus-visible {
		outline: none;
		stroke: #6366f1;
		stroke-width: 2.5;
	}
	.hit.lit {
		fill: rgba(79, 70, 229, 0.045);
		stroke: #4f46e5;
	}
</style>
