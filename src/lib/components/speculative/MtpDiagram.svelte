<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import { PHASE_ORDER } from '$lib/mtp/program';
	import { LOSS, POS, predict, sub, sup, isMiss, WORDS, LAMBDA, D, totalLoss } from '$lib/mtp/demo';
	import { BAR, BOX_H, BOX_TOP, CE_Y, COL_K, COL_W, COL_X, CX, FOOT_Y, R, VW, VH, hLink } from '$lib/mtp/cols';

	/**
	 * 训练视图：三列 = 三个深度，每列一个「头」。
	 *
	 * 每列自下而上：输入 token → Emb（共享）→ 块 → OutHead（共享）→ P^k → 预测的 chip。
	 * MTP 列多一个动作：把**上一层给过来的 h** 与**下一个词的真值嵌入**拼在一起，
	 * 所以每列都有「两个输入、一个输出」—— 与推理视图同一副骨架，
	 * 唯一差别是底部三个输入框填的是**真值**（teacher forcing），不是自己的预测。
	 */
	let {
		phase,
		progress = 0,
		onpick,
		lit = null
	}: { phase: MtpPhase; progress?: number; onpick?: (key: string) => void; lit?: string | null } =
		$props();

	/** 图上可点的三块：三列 + 底部通栏。key 与 flow.ts 里的下钻 id 同名 */
	const HITS: { key: string; tip: string; x: number; y: number; w: number; h: number }[] = [
		{ key: 'trunk', tip: '主干这一步：token → Emb → TRM₀ → OutHead → 槽位 6', x: COL_X[0], y: BOX_TOP, w: COL_W, h: BOX_H },
		{ key: 'mtp1', tip: 'MTP-1：拼接 → M₁ → TRM₁ → 共享 OutHead → 槽位 7', x: COL_X[1], y: BOX_TOP, w: COL_W, h: BOX_H },
		{ key: 'mtp2', tip: 'MTP-2：再拼一次 → M₂ → TRM₂ → 槽位 8', x: COL_X[2], y: BOX_TOP, w: COL_W, h: BOX_H },
		{ key: 'loss', tip: '三份 CE 怎么加权成总损失', x: BAR.x, y: BAR.y, w: BAR.w, h: BAR.h }
	];

	const ORDER: string[] = [...PHASE_ORDER];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));

	// ---------- 这一格的数据（位置 i = POS） ----------
	const srcTok = $derived(WORDS[POS - 1]); // t₅
	const tB = $derived(WORDS[POS]); // t₆
	const tC = $derived(WORDS[POS + 1]); // t₇
	const tD = $derived(WORDS[POS + 2]); // t₈
	const p0 = $derived(predict(0, POS));
	const p1 = $derived(predict(1, POS));
	const p2 = $derived(predict(2, POS));
	const miss2 = $derived(isMiss(2, POS));

	// ---------- 揭示 ----------
	const showLoss = $derived(idx >= 5);
	const showDrop = $derived(idx >= 6);

	/**
	 * 每一列在自己的那一段里**慢慢长出来**，而不是等这一段结束、跳到下一段时"啪"地出现：
	 * 播放条每推进一点，列的不透明度就从 0.3 爬到 1，同时轻轻上浮 10px；
	 * 顶上的预测 chip 与 CE 再晚半拍（长到一半才开始出现）。
	 * 这样一段 4 秒的阶段里画面一直在动，而不是"等四秒、然后全出来"。
	 */
	// span 取大值：让「长出来」这件事铺满整段，而不是前 1 秒就长完、后面干等。
	const ramp = (from: number, span = 0.86) =>
		Math.max(0, Math.min(1, (progress - from) / span));
	const lvlA = $derived(idx > 2 ? 1 : idx === 2 ? ramp(0.04) : 0);
	const lvlB = $derived(idx > 3 ? 1 : idx === 3 ? ramp(0.04) : 0);
	const lvlC = $derived(idx > 4 ? 1 : idx === 4 ? ramp(0.04) : 0);
	/** 底部通栏（总损失）与「整块丢掉」的遮罩也各自在一段里淡入 */
	const lvlLoss = $derived(idx > 5 ? 1 : idx === 5 ? ramp(0.04, 0.8) : 0);
	const lvlDrop = $derived(idx === 6 ? ramp(0.06, 0.85) : 0);

	const colOp = (l: number) => (0.42 + 0.58 * l).toFixed(3);
	const colLift = (l: number) => `translateY(${((1 - l) * 10).toFixed(2)}px)`;
	/**
	 * 顶上的预测 chip 与 CE：等这一列长到一半才出现，并且**自带**淡入。
	 * 注意要补偿外层整列的透明度（外层此时约 0.8），否则会被二次压暗成灰字。
	 */
	const chipOwn = (l: number) => (l <= 0.5 ? 0 : Math.min(1, (l - 0.5) / 0.22));
	const chipOp = (l: number) => Math.min(1, chipOwn(l) / Math.max(0.42, 0.42 + 0.58 * l)).toFixed(3);
	const chipLift = (l: number) => ((1 - chipOwn(l)) * 6).toFixed(2);

	/**
	 * 第 0 段（认三列）和第 1 段（固定位置 i）是最长的两段「没有方块可长」的阶段，
	 * 但播放条也不能空转：第 0 段让三个列框从右往左依次浮出来，第 1 段让高亮在三个输入框上走一遍。
	 */
	const containerOp = (i: number) =>
		idx > 0 ? '1' : Math.max(0, Math.min(1, (progress - i * 0.2) / 0.6)).toFixed(3);
	const tokOp = $derived(idx === 0 ? Math.max(0, Math.min(1, (progress - 0.55) / 0.4)) : 1);
	/** 第 1 段：高亮依次走过三个输入框（每 ~1/3 换一个） */
	const hlCol = $derived(idx === 1 ? Math.min(2, Math.floor(progress * 3)) : -1);

	/** 一列的框是否已建起来（决定容器实线/虚线） */
	function colUp(i: number): boolean {
		return (i === 0 ? lvlA : i === 1 ? lvlB : lvlC) > 0.02;
	}

	const linkAB = $derived(hLink(CX[0] + R.hpill.w / 2, R.hpill.y + R.hpill.h / 2, 1));
	const linkBC = $derived(hLink(CX[1] + R.trm.w / 2, R.trm.y + R.trm.h / 2, 2));

	const ceOf = (k: number) => (k === 0 ? LOSS.main : k === 1 ? LOSS.mtp1 : LOSS.mtp2);
	const totalText = $derived(totalLoss().toFixed(2));
</script>

<svg
	viewBox={`0 0 ${VW} ${VH}`}
	class="mtp"
	role="img"
	aria-label="DeepSeek MTP 训练：三个深度各自的输入、输出与 CE"
>
	<defs>
		<marker id="tAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
			<path d="M0,0 L10,5 L0,10 z" fill="#94a3b8" />
		</marker>
	</defs>

	<!-- ===================== 列容器 ===================== -->
	{#each COL_X as x, i (x)}
		{@const up = colUp(i)}
		<g class="col" style="opacity:{containerOp(i)}">
			<rect
				x={x}
				y={BOX_TOP}
				width={COL_W}
				height={BOX_H}
				rx="16"
				fill={COL_K[i]}
				fill-opacity="0.035"
				stroke={COL_K[i]}
				stroke-opacity={up ? 0.28 : 0.4}
				stroke-width="1.2"
				stroke-dasharray={up ? 'none' : '6 5'}
			/>
			<text x={CX[i]} y={30} class="col-h" fill={COL_K[i]}>
				{i === 0 ? '① 深度 0 · 主模型' : i === 1 ? '② 深度 1 · MTP-1' : '③ 深度 2 · MTP-2'}
			</text>
			<text x={CX[i]} y={47} class="col-s">
				{i === 0
					? `一次前向：读入「${srcTok}」，出 h⁰ 与 P⁰`
					: i === 1
						? `两个输入：h⁰ + Emb(真值「${tB}」)`
						: `两个输入：h¹ + Emb(真值「${tC}」)`}
			</text>
		</g>
	{/each}

	<!-- ===================== 输入 token（三个都是真值） ===================== -->
	<g class="col" style="opacity:{tokOp.toFixed(3)}">
		<rect
		x={CX[0] - R.tok.w / 2}
		y={R.tok.y}
		width={R.tok.w}
		height={R.tok.h}
		rx="8"
		class="chip-in"
	/>
		<text x={CX[0]} y={R.tok.y + 21} class="tok-t">{srcTok}</text>
		<rect
		x={CX[1] - R.tok.w / 2}
		y={R.tok.y}
		width={R.tok.w}
		height={R.tok.h}
		rx="8"
		class="chip-in"
	/>
		<text x={CX[1]} y={R.tok.y + 21} class="tok-t">{tB}</text>
		<rect
		x={CX[2] - R.tok.w / 2}
		y={R.tok.y}
		width={R.tok.w}
		height={R.tok.h}
		rx="8"
		class="chip-in"
	/>
		<text x={CX[2]} y={R.tok.y + 21} class="tok-t">{tC}</text>

		<g style="opacity:{idx === 0 ? Math.max(0, Math.min(1, (progress - 0.72) / 0.26)).toFixed(3) : 1}">
		<text x={CX[0]} y={FOOT_Y} class="foot" class:hl={hlCol === 0}>输入 t{sub(POS)}（真值，来自数据集）</text>
		<text x={CX[0]} y={FOOT_Y + 15} class="foot dim">位置 i = {POS} → 预测槽位 {POS + 1}</text>
		<text x={CX[1]} y={FOOT_Y} class="foot" class:hl={hlCol === 1}>输入 t{sub(POS + 1)}（真值，不是预测）</text>
		<text x={CX[1]} y={FOOT_Y + 15} class="foot dim">位置 i = {POS} → 预测槽位 {POS + 2}</text>
		<text x={CX[2]} y={FOOT_Y} class="foot" class:hl={hlCol === 2}>输入 t{sub(POS + 2)}（真值，不是预测）</text>
		<text x={CX[2]} y={FOOT_Y + 15} class="foot dim">位置 i = {POS} → 预测槽位 {POS + 3}</text>
		</g>
	</g>

	<!-- ===================== ① 主模型列 ===================== -->
	<g class="col" style="opacity:{colOp(lvlA)};transform:{colLift(lvlA)}">
		<path d={`M${CX[0]},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#tAr)" />
		<rect x={CX[0] - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
		<text x={CX[0]} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
		<text x={CX[0]} y={R.emb.y + 29} class="bx-s">token → d</text>

		<path d={`M${CX[0]},${R.emb.y} V${R.trunk.y + R.trunk.h}`} class="link" marker-end="url(#tAr)" />
		<rect
			x={CX[0] - R.trunk.w / 2}
			y={R.trunk.y}
			width={R.trunk.w}
			height={R.trunk.h}
			rx="10"
			class="box-trunk"
		/>
		<text x={CX[0]} y={R.trunk.y + 42} class="bx-t">主干网络</text>
		<text x={CX[0]} y={R.trunk.y + 66} class="bx-s">61 层 · 一次前向</text>
		<text x={CX[0]} y={R.trunk.y + 88} class="bx-s dim">整条序列并行，每个位置一份 h</text>

		<path d={`M${CX[0]},${R.trunk.y} V${R.hpill.y + R.hpill.h}`} class="link" marker-end="url(#tAr)" />
		<rect x={CX[0] - R.hpill.w / 2} y={R.hpill.y} width={R.hpill.w} height={R.hpill.h} rx="8" class="box-h" />
		<text x={CX[0]} y={R.hpill.y + 20} class="bx-t sm">h⁰ · d</text>

		<path d={`M${CX[0]},${R.hpill.y} V${R.head.y + R.head.h}`} class="link" marker-end="url(#tAr)" />
		<rect x={CX[0] - R.head.w / 2} y={R.head.y} width={R.head.w} height={R.head.h} rx="9" class="box-shared" />
		<text x={CX[0]} y={R.head.y + 16} class="bx-t sm">OutHead（共享）</text>
		<text x={CX[0]} y={R.head.y + 31} class="bx-s">d → |V|</text>

		<path d={`M${CX[0]},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#tAr)" />
		<!-- 框先摆在那儿（结构完整），字后出来（结果出现） -->
		<rect x={CX[0] - R.chip.w / 2} y={R.chip.y} width={R.chip.w} height={R.chip.h} rx="9" class="chip-out i" />
		<g style="opacity:{chipOp(lvlA)};transform:translateY({chipLift(lvlA)}px)">
			<text x={CX[0]} y={R.chip.y + 15} class="mini">P⁰ → 预测</text>
			<text x={CX[0]} y={R.chip.y + 32} class="chip-strong i">{p0}</text>
			<text x={CX[0]} y={CE_Y} class="ce ok">真值 t{sub(POS + 1)}「{tB}」· CE {ceOf(0).toFixed(2)}</text>
		</g>
	</g>

	<!-- ===================== ②③ MTP 块 ===================== -->
	{#snippet mtpCol(col: number, k: number, tIn: string, tTruth: string, hFrom: string, pred: string, miss: boolean)}
		<path d={`M${CX[col]},${R.head.y} V${R.chip.y + R.chip.h}`} class="link" marker-end="url(#tAr)" />
		{@const lv = col === 1 ? lvlB : lvlC}
		<rect
			x={CX[col] - R.chip.w / 2}
			y={R.chip.y}
			width={R.chip.w}
			height={R.chip.h}
			rx="9"
			class="chip-out k"
			class:miss
		/>
		<g style="opacity:{chipOp(lv)};transform:translateY({chipLift(lv)}px)">
			<text x={CX[col]} y={R.chip.y + 15} class="mini">P{sup(k)} → 预测</text>
			<text x={CX[col]} y={R.chip.y + 32} class="chip-strong k" class:miss>{pred}</text>
			<text x={CX[col]} y={CE_Y} class="ce" class:ok={!miss} class:bad={miss}>
				真值 t{sub(POS + k + 1)}「{tTruth}」· CE {ceOf(k).toFixed(2)}{miss ? ' ✗' : ''}
			</text>
		</g>

		<rect x={CX[col] - R.head.w / 2} y={R.head.y} width={R.head.w} height={R.head.h} rx="9" class="box-shared" />
		<text x={CX[col]} y={R.head.y + 16} class="bx-t sm">OutHead（共享）</text>
		<text x={CX[col]} y={R.head.y + 31} class="bx-s">d → |V|</text>

		<path d={`M${CX[col]},${R.trm.y} V${R.head.y + R.head.h}`} class="link" marker-end="url(#tAr)" />
		<rect x={CX[col] - R.trm.w / 2} y={R.trm.y} width={R.trm.w} height={R.trm.h} rx="9" class="box-own" />
		<text x={CX[col]} y={R.trm.y + 18} class="bx-t am">TRM{sub(k)}</text>
		<text x={CX[col]} y={R.trm.y + 34} class="bx-s">d → d · 这一层只属于这个模块</text>

		<path d={`M${CX[col]},${R.mk.y} V${R.trm.y + R.trm.h}`} class="link" marker-end="url(#tAr)" />
		<rect x={CX[col] - R.mk.w / 2} y={R.mk.y} width={R.mk.w} height={R.mk.h} rx="9" class="box-own" />
		<text x={CX[col]} y={R.mk.y + 16} class="bx-t am">M{sub(k)} · 2d → d</text>
		<text x={CX[col]} y={R.mk.y + 30} class="bx-s">投影回模型的宽度</text>

		<path d={`M${CX[col]},${R.cat.y} V${R.mk.y + R.mk.h}`} class="link" marker-end="url(#tAr)" />
		<rect x={CX[col] - R.cat.w / 2} y={R.cat.y} width={R.cat.w} height={R.cat.h} rx="9" class="cat" />
		<text x={CX[col]} y={R.cat.y + 13} class="cat-t">concat 两个 RMSNorm 的输出 → 2d</text>

		{@const rxL = CX[col] - (R.rms.w + R.rms.gap) / 2}
		{@const rxR = CX[col] + (R.rms.w + R.rms.gap) / 2}
		<path d={`M${rxL},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#tAr)" />
		<path d={`M${rxR},${R.rms.y} V${R.cat.y + R.cat.h}`} class="link" marker-end="url(#tAr)" />
		<rect x={rxL - R.rms.w / 2} y={R.rms.y} width={R.rms.w} height={R.rms.h} rx="8" class="box-rms" />
		<text x={rxL} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
		<rect x={rxR - R.rms.w / 2} y={R.rms.y} width={R.rms.w} height={R.rms.h} rx="8" class="box-rms" />
		<text x={rxR} y={R.rms.y + 20} class="bx-t sm">RMSNorm</text>
		<text x={rxL} y={R.rms.y + R.rms.h + 14} class="mini">{hFrom}</text>
		<text x={rxR} y={R.rms.y + R.rms.h + 14} class="mini">Emb({tIn})</text>

		<path d={`M${rxR},${R.emb.y} V${R.rms.y + R.rms.h}`} class="link" marker-end="url(#tAr)" />
		<rect x={CX[col] - R.emb.w / 2} y={R.emb.y} width={R.emb.w} height={R.emb.h} rx="9" class="box-shared" />
		<text x={CX[col]} y={R.emb.y + 18} class="bx-t sm">Emb（共享）</text>
		<text x={CX[col]} y={R.emb.y + 29} class="bx-s">token → d</text>

		<path d={`M${CX[col]},${R.tok.y} V${R.emb.y + R.emb.h}`} class="link" marker-end="url(#tAr)" />
	{/snippet}

	<!-- 还没讲到的列先淡色摆着：首屏要能看出「三列 = 三个深度」，而不是三个空框 -->
	<g class="col" style="opacity:{colOp(lvlB)};transform:{colLift(lvlB)}">
		{@render mtpCol(1, 1, tB, tC, 'h⁰ · d', p1, false)}
	</g>
	<g class="col" style="opacity:{colOp(lvlC)};transform:{colLift(lvlC)}">
		{@render mtpCol(2, 2, tC, tD, 'h¹ · d', p2, miss2)}
	</g>

	<!-- ===================== h 的传递（训练里唯一的跨列依赖） ===================== -->
	<path
		d={linkAB.d}
		class="link-h"
		pathLength="1"
		style="stroke-dasharray:1;stroke-dashoffset:{(1 - Math.min(1, lvlB / 0.3)).toFixed(3)};opacity:{Math.min(1, lvlB / 0.15).toFixed(3)}"
	/>
	<path
		d={linkBC.d}
		class="link-h"
		pathLength="1"
		style="stroke-dasharray:1;stroke-dashoffset:{(1 - Math.min(1, lvlC / 0.3)).toFixed(3)};opacity:{Math.min(1, lvlC / 0.15).toFixed(3)}"
	/>
	<g style="opacity:{Math.max(0, Math.min(1, (lvlB - 0.2) / 0.4)).toFixed(3)}">
		<text x={(CX[0] + R.hpill.w / 2 + COL_X[1]) / 2} y={R.hpill.y + R.hpill.h / 2 - 9} class="h-t">h 从左边一列来</text>
	</g>
	<g style="opacity:{Math.max(0, Math.min(1, (lvlC - 0.2) / 0.4)).toFixed(3)}">
		<text x={(CX[1] + R.trm.w / 2 + COL_X[2]) / 2} y={R.trm.y + R.trm.h / 2 - 9} class="h-t">h¹ 也一样</text>
	</g>

	<!-- ===================== 底部：loss / teacher forcing 说明 ===================== -->
	<g class="col">
		<rect x={BAR.x} y={BAR.y} width={BAR.w} height={BAR.h} rx="10" class="verdict" class:ok={showLoss} />
		{#if showLoss}
			<text x={600} y={BAR.y + 24} class="vd ok">
				L = L_main + (λ/D)(L¹ + L²) = {LOSS.main.toFixed(2)} + ({LAMBDA}/{D})×({LOSS.mtp1.toFixed(2)}+{LOSS.mtp2.toFixed(2)}) ≈ {totalText}
				—— 三份 CE 一起反传
			</text>
		{:else}
			<text x={600} y={BAR.y + 24} class="vd dim">
				三个输入框填的都是数据集里的真值（teacher forcing）；推理时这三个位置改填自己的预测
			</text>
		{/if}
	</g>

	<!-- ===================== 训练完可以整块丢掉 ===================== -->
	{#if showDrop}
		<g class="drop" style="opacity:{lvlDrop.toFixed(3)}">
			<rect x={COL_X[1] - 8} y={BOX_TOP + 4} width={COL_W * 2 + 16} height={BOX_H - 8} rx="16" />
			<rect x={286} y={522} width={620} height={56} rx="12" class="paper" />
			<text x={596} y={546} class="dt">推理时右边这两列整块丢掉</text>
			<text x={596} y={566} class="ds">主模型不依赖它们 —— 成本与没有 MTP 的基线完全相同</text>
		</g>
	{/if}
	<!-- ===================== 可点区域：把图变成索引 ===================== -->
	<g class="hits">
		{#each HITS as h (h.key)}
			<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
			<rect
				x={h.x}
				y={h.y}
				width={h.w}
				height={h.h}
				rx="16"
				class="hit"
				class:lit={lit === h.key}
				role="button"
				tabindex="0"
				aria-label={h.tip}
				onclick={() => onpick?.(h.key)}
				onkeydown={(e) => {
					if (e.key === 'Enter' || e.key === ' ') {
						e.preventDefault();
						onpick?.(h.key);
					}
				}}
			>
				<title>{h.tip}</title>
			</rect>
		{/each}
	</g>
</svg>

<style>
	.mtp {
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
	.foot {
		font-size: 10.5px;
		fill: #475569;
		text-anchor: middle;
	}
	.foot.hl {
		fill: #4338ca;
		font-weight: 700;
	}

	.foot.dim {
		fill: #94a3b8;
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
		stroke: #94a3b8;
		stroke-width: 1.2;
	}
	.chip-out {
		stroke-width: 1.3;
	}
	.chip-out.i {
		fill: #eef2ff;
		stroke: #6366f1;
	}
	.chip-out.k {
		fill: #f5f3ff;
		stroke: #a78bfa;
	}
	.chip-out.miss {
		fill: #fef2f2;
		stroke: #f87171;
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
	.chip-strong.k {
		fill: #6d28d9;
	}
	.chip-strong.miss {
		fill: #b91c1c;
	}
	.ce {
		font-size: 10px;
		text-anchor: middle;
		fill: #475569;
	}
	.ce.ok {
		fill: #047857;
	}
	.ce.bad {
		fill: #b91c1c;
		font-weight: 600;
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
	.h-t {
		font-size: 9.5px;
		fill: #2563eb;
		text-anchor: middle;
		font-weight: 600;
	}
	.verdict {
		fill: #f8fafc;
		stroke: #e2e8f0;
		stroke-width: 1.2;
	}
	.verdict.ok {
		fill: #ecfdf5;
		stroke: #6ee7b7;
	}
	.vd {
		font-size: 12px;
		text-anchor: middle;
		fill: #475569;
	}
	.vd.ok {
		fill: #047857;
		font-weight: 600;
	}
	.vd.dim {
		fill: #94a3b8;
	}
	.drop rect:first-child {
		fill: #ffffff;
		fill-opacity: 0.55;
		stroke: #cbd5e1;
		stroke-width: 1.2;
		stroke-dasharray: 7 5;
	}
	.paper {
		fill: #ffffff;
		stroke: #cbd5e1;
		stroke-width: 1.2;
	}
	.dt {
		font-size: 13px;
		font-weight: 700;
		fill: #334155;
		text-anchor: middle;
	}
	.ds {
		font-size: 11px;
		fill: #64748b;
		text-anchor: middle;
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
