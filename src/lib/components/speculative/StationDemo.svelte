<script lang="ts">
	import type { MtpPhase } from '$lib/mtp/program';
	import { SEGS, type Rung } from '$lib/mtp/lineage';

	/**
	 * 单站的推理过程 —— 拆成两张图，和 MTP 站那两张同构：
	 *
	 *   ① which='draft'  ：起草。一次前向顺手给出「下一个词」和 γ 个草稿（形态随站变）
	 *   ② which='verify' ：verify。N 个 batch，第 k 个比第 k−1 个多一个 token
	 *
	 * 两张图共用一套 token：『更快 / 生成 / 完成 / 然后』，最后一格故意对不上，
	 * 让 ✓ ✗ 一眼可见。
	 */
	let {
		rung,
		phase,
		progress = 0,
		onpick,
		lit = null,
		which = 'draft'
	}: {
		rung: Rung;
		phase: MtpPhase;
		progress?: number;
		onpick?: (key: string) => void;
		lit?: string | null;
		which?: 'draft' | 'verify';
	} = $props();

	const ORDER = ['in', 'draft', 'verify', 'gain'];
	const idx = $derived(Math.max(0, ORDER.indexOf(phase.id)));
	const b = $derived(Math.min(1, Math.max(0, progress)));
	const ramp = (t: number, span = 0.14) => Math.max(0, Math.min(1, (b - t) / span));

	const PRE = ['投机', '解码', '让', '大模型'];
	const WORDS = ['更快', '生成', '完成', '然后'];
	const POS0 = 7 + PRE.length; // 8
	const self = $derived(!!rung.self);
	const serial = $derived(rung.mode === 'serial');
	const gamma = $derived(SEGS[rung.id].gamma);
	/** 树只有 3 层：4 个节点是 1 + 2 + 1，按层递交就是 3 批 */
	const TREE_CUM = [1, 3, 4];
	const batches = $derived(SEGS[rung.id].b);
	/** 树这条路径上的 4 个节点是「最长的一条全部对上」，所以每层都收；链式最后一格故意对不上 */
	const verdictAt = (k: number) => (rung.mode === 'tree' ? true : k < gamma - 1);
	/** 主干在这个位置给出的词：链式前 γ−1 格对得上、最后一格对不上；树上整条路径都对 */
	const targetOf = (i: number) =>
		rung.mode === 'tree' ? WORDS[i] : i < gamma - 1 ? WORDS[i] : (WORDS[i + 1] ?? '结束');
	const okAt = (i: number) => (rung.mode === 'tree' ? true : i < gamma - 1);

	/** 第 i 个草稿此刻是否已经画出来 */
	const drafted = (i: number) => {
		if (which === 'verify') return true;
		if (idx === 0) return false;
		if (idx > 1) return true;
		if (rung.mode === 'serial') return i < Math.ceil(b * gamma);
		if (rung.mode === 'diffusion') return i < [0, 2, 3, 4][Math.min(3, Math.floor(b * 3.4))];
		return b > 0.2;
	};

	const verifiedAt = (k: number) => (which === 'draft' ? idx > 2 : idx > 1 ? true : ramp(0.08 + k * 0.16) >= 0.999);
	const verifyAlpha = (k: number) => (which === 'draft' ? 1 : idx > 1 ? 1 : ramp(0.08 + k * 0.16));

	// ── ① 起草图几何 ─────────────────────────────────────
	const FZ = { x: 156, w: 168, h: 46 };
	const CHIP = { w: 118, h: 34 };
	const OUTX = 344;

	// ── ② verify 图几何 ──────────────────────────────────
	const VX0 = 178;
	const CW = 116;
	const CG = 8;
	const RH2 = 54;
	const RG2 = 68;
	const VY0 = 52;

	const DH = $derived(rung.mode === 'serial' ? 320 : 244);

	const laneCount = $derived(rung.mode === 'diffusion' ? 0 : rung.mode === 'block' ? 1 : batches);
	const DV = $derived(
		rung.mode === 'diffusion' ? 300 : rung.mode === 'block' ? 210 : VY0 + laneCount * RG2 + 62
	);
	const cellsIn = (k: number) =>
		rung.mode === 'block' ? gamma + 1 : rung.mode === 'tree' ? TREE_CUM[k] + 1 : k + 2;

	/** 图上可点的区域（目前只用来标亮当前段，未接下钻） */
	const HITS = $derived([
		{ key: which === 'draft' ? 'draft' : 'verify', x: 130, y: 34, w: 560, h: 250 }
	]);
</script>

{#if which === 'draft'}
	<svg
		viewBox={`0 0 1200 ${DH}`}
		class="st st-draft"
		role="img"
		aria-label={`${rung.name}：起草，一次前向给出「下一个词」和草稿`}
	>
		<defs>
			<marker id="stAr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
				<path d="M0,0 L10,5 L0,10 z" fill="#b9c2d0" />
			</marker>
			<marker id="stAr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
				<path d="M0,0 L10,5 L0,10 z" fill="#8fa6ff" />
			</marker>
		</defs>

		<!-- 输入：已经落地的前缀尾巴 -->
		<text x="16" y="26" class="lab">输入 · 已落地</text>
		{#each PRE.slice(-2) as w, i (i)}
			<rect x={16 + i * 66} y="34" width="58" height="30" rx="8" class="chip pre" />
			<text x={16 + i * 66 + 29} y="54" class="chip-t">{w}</text>
		{/each}
		<text x={FZ.x + FZ.w + 6} y="26" class="lab dim">＋ h（主干这一层的隐状态）</text>

		{#if rung.mode === 'serial'}
			{#each Array(gamma) as _, i (i)}
				{@const y = 64 + i * 58}
				<rect
					x={FZ.x}
					y={y}
					width={FZ.w}
					height={FZ.h}
					rx="10"
					class="fwd"
					class:on={idx > 0 && (idx > 1 || i < Math.max(1, Math.ceil(b * gamma)))}
				/>
				<text x={FZ.x + FZ.w / 2} y={y + 19} class="fwd-t">第 {i + 1} 次前向</text>
				<text x={FZ.x + FZ.w / 2} y={y + 35} class="fwd-s">一层小模块 · 只出一个词</text>

				<line x1={FZ.x + FZ.w} y1={y + 23} x2={OUTX - 8} y2={y + 23} class="wire" marker-end="url(#stAr)" />
				<rect
					x={OUTX}
					y={y + 6}
					width={CHIP.w}
					height={CHIP.h}
					rx="9"
					class="chip"
					class:bonus={i === 0}
					class:out={i > 0 && drafted(i - 1)}
				/>
				<text x={OUTX + CHIP.w / 2} y={y + 27} class="chip-t">{i === 0 ? '更快' : WORDS[i]}</text>
				<text x={OUTX + CHIP.w + 10} y={y + 19} class="role">{i === 0 ? '下一个词' : `草稿 ${i}`}</text>
				<text x={OUTX + CHIP.w + 10} y={y + 33} class="role dim">{i === 0 ? '主干自己给的' : '喂回 Emb'}</text>

				{#if i < gamma - 1}
					<path
						d="M{OUTX + CHIP.w / 2},{y + 40} V{y + 52} H{FZ.x + FZ.w / 2} V{y + 58}"
						class="feed"
						marker-end="url(#stAr2)"
					/>
				{/if}
			{/each}
			<text x="16" y={DH - 20} class="note">
				串行：一次前向只多一个词，下一个草稿要靠上一个草稿的词再跑一次 —— γ 个草稿 = γ 次前向。
			</text>
		{:else if rung.mode === 'tree'}
			<rect x={FZ.x} y="64" width={FZ.w} height="150" rx="10" class="fwd on" />
			<text x={FZ.x + FZ.w / 2} y="88" class="fwd-t">一次前向</text>
			<text x={FZ.x + FZ.w / 2} y="104" class="fwd-s">整棵树一起算</text>

			{#each [0, 1, 2, 3] as i (i)}
				{@const tx = OUTX + (i % 2) * 132}
				{@const ty = 62 + Math.floor(i / 2) * 62}
				<rect
					x={tx}
					y={ty}
					width={CHIP.w}
					height={CHIP.h}
					rx="9"
					class="chip"
					class:bonus={i === 0}
					class:cut={i === 3}
				/>
				<text x={tx + CHIP.w / 2} y={ty + 21} class="chip-t">{i === 0 ? '更快' : WORDS[i]}</text>
				<text x={tx + CHIP.w / 2} y={ty + 33} class="role" style="text-anchor:middle">
					{i === 0 ? '主干给的' : i === 3 ? '剪掉' : `草稿 ${i}`}
				</text>
				<line x1={FZ.x + FZ.w} y1="139" x2={tx - 6} y2={ty + 17} class="wire dim" />
			{/each}
			<text x="16" y={DH - 20} class="note">
				树：一次前向把 4 条候选路径一起算出来，验完只留命中的那条 —— 旁支白算，但买到了命中率。
			</text>
		{:else if rung.mode === 'block'}
			<rect x={FZ.x} y="64" width={FZ.w} height="78" rx="10" class="fwd on" />
			<text x={FZ.x + FZ.w / 2} y="96" class="fwd-t">1 次前向</text>
			<text x={FZ.x + FZ.w / 2} y="114" class="fwd-s">一次铺满整块</text>

			{#each Array(gamma + 1) as _, i (i)}
				{@const tx = OUTX + i * 122}
				{@const bw = i === 0 ? '更快' : i <= 3 ? WORDS[i] : '结束'}
				<rect
					x={tx}
					y="82"
					width={CHIP.w}
					height={CHIP.h}
					rx="9"
					class="chip"
					class:bonus={i === 0}
					class:out={i > 0 && drafted(i - 1)}
				/>
				<text x={tx + CHIP.w / 2} y="104" class="chip-t">{bw}</text>
				<text x={tx + CHIP.w / 2} y="130" class="role" style="text-anchor:middle">
					{i === 0 ? '下一个词' : `草稿 ${i}`}
				</text>
			{/each}
			<text x="16" y={DH - 20} class="note">
				块：一次前向并行铺 γ+1 个位置，{rung.id === 'dspark'
					? 'Markov 头补上「前一个词」的信息。'
					: '块内靠扩散式补全。'}
			</text>
		{:else}
			{#each [0, 1, 2] as t (t)}
				{@const tx = FZ.x + t * 200}
				<rect x={tx} y="64" width="160" height="96" rx="10" class="fwd on" />
				<text x={tx + 80} y="90" class="fwd-t">去噪第 {t + 1} 步</text>
				<text x={tx + 80} y="106" class="fwd-s">
					{t === 0 ? '全是 ▨' : t === 1 ? '改掉两个' : '剩下一个'}
				</text>
				{#each [0, 1, 2, 3] as i (i)}
					<rect
						x={tx + 12 + (i % 2) * 72}
						y={118 + Math.floor(i / 2) * 26}
						width="62"
						height="20"
						rx="6"
						class={i < [0, 2, 3][t] ? 'tk fill' : 'tk empty'}
					/>
				{/each}
			{/each}
			<text x="16" y={DH - 20} class="note">
				扩散：没有「一次前向出草稿」，块里的每个位置都是反复去噪出来的 —— 步数就是时间。
			</text>

		{/if}
		<!-- 右侧小结：这一站为了 γ 个词，付了几次前向 -->
		{#if rung.mode === 'serial' || rung.mode === 'tree'}
		<g>
			<line x1="620" y1="60" x2="620" y2="240" class="vline" />
			<text x="644" y="92" class="big">
				{rung.mode === 'serial' ? `${gamma} 次前向` : '1 次前向'}
			</text>
			<text x="644" y="120" class="bigg">
				{rung.mode === 'serial' ? `才换来 ${gamma} 个词` : `换来 ${gamma + 1} 个位置`}
			</text>
			<text x="644" y="152" class="note">
				{rung.mode === 'serial'
					? '时间随草稿数线性增长 —— 串行是它的天花板。'
					: '树宽是白送的并行度，代价是旁支白算。'}
			</text>
		</g>
		{/if}
	</svg>
{:else}
	<svg
		viewBox={`0 0 1200 ${DV}`}
		class="st st-verify"
		role="img"
		aria-label={`${rung.name}：verify 的 batch 阶梯，第 k 个比第 k−1 个多一个 token`}
	>
		{#if rung.mode === 'diffusion'}
			<rect x="150" y="56" width="700" height="120" rx="12" class="void" />
			<text x="500" y="106" class="vnone" style="text-anchor:middle">扩散没有 verify 这一步</text>
			<text x="500" y="130" class="vnone dim" style="text-anchor:middle">
				块里的词是去噪出来的，不存在「草稿 vs 主干」的比对
			</text>
			<text x="150" y="212" class="note">
				它的质量旋钮是两个模式：S（Speedy，少去噪几步）与 Q（Quality，多去噪几步）。
			</text>
			<text x="150" y="234" class="note dim">所以它既不用批 verify，也没有接受率这笔账 —— 速度全花在那 T 步上。</text>
		{:else}
			<text x="16" y="26" class="lab">
				{rung.mode === 'block'
					? '1 个 batch · 整块一次验完'
					: rung.mode === 'tree'
						? `${batches} 层 · 每层递交一次，整棵树一次算完`
						: `${batches} 个 batch · 第 k 个比第 k−1 个多一个 token`}
			</text>
			{#each Array(laneCount) as _, k (k)}
				{@const y = VY0 + k * RG2}
				{@const n = cellsIn(k)}
				<text x="16" y={y + 22} class="lane-lab">
					{rung.mode === 'block' ? 'batch 1' : rung.mode === 'tree' ? `第 ${k + 1} 层` : `batch ${k + 1}`}
				</text>
				<rect x="120" y={y} width={n * (CW + CG) + 10} height={RH2} rx="10" class="lane" />

				{#each Array(n) as _, i (i)}
					{@const cx = VX0 + i * (CW + CG)}
					{@const isPre = i === 0}
					{@const di = i - 1}
					{@const ok = !isPre && okAt(di)}
					<rect
						x={cx}
						y={y + 4}
						width={CW}
						height={RH2 - 8}
						rx="8"
						class="vcell"
						class:pre={isPre}
						class:bad={!isPre && !ok}
					/>
					<text x={cx + CW / 2} y={y + 20} class="vtop">
						{isPre ? '已落地' : `主干 @${POS0 + di - 1} → ${targetOf(di)}`}
					</text>
					<text x={cx + CW / 2} y={y + 40} class="vtk">{isPre ? '大模型' : WORDS[di]}</text>
				{/each}

				{#if rung.mode !== 'block'}
					<text
						x="836"
						y={y + 34}
						class="vd"
						class:bad={!verdictAt(k)}
						style="opacity:{verifyAlpha(k)}"
					>
						{verdictAt(k) ? '✓ 收' : '✗ 停'}
					</text>
				{:else}
					<text x="836" y={y + 34} class="vd">一次全验完</text>
				{/if}
			{/each}

			<text x="16" y={VY0 + laneCount * RG2 + 18} class="note">
				{rung.mode === 'block'
					? '整块塞进 target 一次前向：每个位置都拿到「主干在这个位置会说什么」，一次比完全部草稿。'
					: '一条已落地的前缀 + k 个草稿喂一次，只比新增的那一格 —— 前面几格的结论上一行已经给过了。'}
			</text>
			{#if rung.mode !== 'block'}
				<text x="16" y={VY0 + laneCount * RG2 + 38} class="note dim">
					所以「N 个 batch」本身就是 N 次 target 前向 —— 这也是它比块式方案慢的地方。
				</text>
			{/if}
		{/if}

		{#if rung.mode !== 'diffusion'}
			<line x1="910" y1="60" x2="910" y2="230" class="vline" />
			<text x="934" y="100" class="big">{rung.mode === 'block' ? '1 次' : `${batches} 次`}</text>
			<text x="934" y="128" class="bigg">target 前向</text>
			<text x="934" y="160" class="note">
				{rung.mode === 'block' ? '整块一次跑完，所以它敢一次铺 γ 个位置。' : '每多验一个草稿，就多跑一次 target。'}
			</text>
		{/if}
	</svg>
{/if}

<style>
	.st {
		display: block;
		width: 100%;
		height: auto;
	}
	text {
		font-family: inherit;
	}
	.lab {
		font-size: 10px;
		fill: #6b7280;
	}
	.lab.dim {
		fill: #9aa4b2;
	}
	.chip {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-width: 1;
	}
	.chip.pre {
		fill: #eef2f8;
		stroke: #dbe3ee;
	}
	.chip.bonus {
		fill: #eef2ff;
		stroke: #a5b4fc;
	}
	.chip.out {
		fill: #eef2ff;
		stroke: #6366f1;
	}
	.chip.cut {
		fill: #f8fafc;
		stroke: #cbd5e1;
		stroke-dasharray: 4 3;
		opacity: 0.6;
	}
	.chip-t {
		font-size: 12.5px;
		font-weight: 600;
		fill: #1f2937;
		text-anchor: middle;
	}
	.fwd {
		fill: #f4f6fb;
		stroke: #d7dee9;
		stroke-width: 1;
	}
	.fwd.on {
		fill: #eef2ff;
		stroke: #c7d2fe;
	}
	.fwd-t {
		font-size: 12px;
		font-weight: 600;
		fill: #312e81;
		text-anchor: middle;
	}
	.fwd-s {
		font-size: 9.5px;
		fill: #6d76a8;
		text-anchor: middle;
	}
	.role {
		font-size: 9.5px;
		fill: #4b5563;
	}
	.role.dim {
		fill: #9aa4b2;
	}
	.wire {
		stroke: #b9c2d0;
		stroke-width: 1.4;
		fill: none;
	}
	.wire.dim {
		stroke: #dfe5ee;
	}
	.feed {
		stroke: #8fa6ff;
		stroke-width: 1.4;
		fill: none;
		stroke-dasharray: 4 3;
	}
	.tk {
		stroke: none;
	}
	.tk.fill {
		fill: #c7d2fe;
	}
	.tk.empty {
		fill: #e6eaf1;
	}
	.note {
		font-size: 10.5px;
		fill: #55607a;
	}
	.big {
		font-size: 26px;
		font-weight: 700;
		fill: #312e81;
		letter-spacing: -0.01em;
	}
	.bigg {
		font-size: 13px;
		fill: #4b5563;
	}
	.vline {
		stroke: #e5eaf2;
		stroke-width: 1;
	}
	.note.dim {
		fill: #9aa4b2;
	}
	.lane {
		fill: #fbfcfe;
		stroke: #e5eaf2;
	}
	.lane-lab {
		font-size: 10.5px;
		font-weight: 600;
		fill: #374151;
	}
	.vcell {
		fill: #fff;
		stroke: #dfe5ee;
	}
	.vcell.pre {
		fill: #f1f4f9;
		stroke: #e2e8f0;
	}
	.vcell.bad {
		stroke: #fecaca;
		fill: #fff7f7;
	}
	.vtop {
		font-size: 8.5px;
		fill: #6b7280;
		text-anchor: middle;
	}
	.vtk {
		font-size: 12.5px;
		font-weight: 600;
		fill: #1f2937;
		text-anchor: middle;
	}
	.vd {
		font-size: 13px;
		font-weight: 600;
		fill: #059669;
	}
	.vd.bad {
		fill: #dc2626;
	}
	.void {
		fill: #fafbfd;
		stroke: #e2e8f0;
		stroke-dasharray: 5 4;
	}
	.vnone {
		font-size: 13px;
		font-weight: 600;
		fill: #8b93a3;
	}
	.vnone.dim {
		font-size: 10px;
		font-weight: 400;
	}
</style>
