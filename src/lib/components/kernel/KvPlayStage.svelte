<script lang="ts">
	/**
	 * 稀疏注意力动画舞台（紧凑版，六联播用）：一个 Q_t + 64 个 token 的 KV cache。
	 *
	 * 每一步由外层时间轴驱动，p = 本步进度 0..1。步的**种类**决定画什么；
	 * 具体有几步、每步叫什么，由外层按模型各自定义（见 KernelSparseTab 的 PLANS）：
	 *   intro   Q 出现，cache 就位
	 *   split   定义打分单元：4 / 16 个 token 收成 1 块、圈出滑窗、划出池化组；
	 *           不压缩的模型（V3.2）就在这一步把「64 个全是候选」扫一遍
	 *   score   索引器从左到右扫过打分单元，分数条逐个长出来
	 *   pick    top-k 按分数高低逐个亮起，落选的淡出（块级或 token 级）
	 *   coarse  只有 V4.1：先粗选 2 个 8-token 粗块，候选整体泛绿
	 *   fine    只有 V4.1：在候选里按分数精挑 8 个 token
	 *   read    Q 的注意力只连到选中的条目上
	 */
	type Phase = 'intro' | 'split' | 'score' | 'pick' | 'coarse' | 'fine' | 'read';
	type ModelId = 'v32' | 'v4swa' | 'v4csa' | 'v4hca' | 'v41' | 'glm';

	/** reveal = 这一步同时负责「点亮条目」（该模型没有 pick 步，比如 SWA / HCA） */
	type Props = { model?: ModelId; phase?: Phase; p?: number; reveal?: boolean };
	let { model = 'v32', phase = 'intro', p = 0, reveal = false }: Props = $props();

	const N = 64;
	const PITCH = 10.2;
	const CW = 8.6;
	const X0 = 4;
	const Y_TOK = 58;
	const H_TOK = 13;
	const BAR_MAX = 16;
	const W = X0 * 2 + N * PITCH;
	const H = 74;

	type Cfg = {
		ratio: number;
		k: number;
		swa?: number;
		coarse?: number;
		coarseK?: number;
		pool?: number;
		accent: string;
	};

	const MODELS: Record<ModelId, Cfg> = {
		v32: { ratio: 1, k: 8, accent: '#4f46e5' },
		v4swa: { ratio: 1, k: 0, swa: 8, accent: '#0ea5e9' },
		v4csa: { ratio: 4, k: 4, accent: '#4f46e5' },
		v4hca: { ratio: 16, k: 0, accent: '#8b5cf6' },
		v41: { ratio: 1, k: 8, coarse: 8, coarseK: 2, accent: '#059669' },
		glm: { ratio: 1, k: 8, pool: 4, accent: '#d97706' }
	};

	const cfg = $derived(MODELS[model]);
	const seed = $derived(model === 'v41' ? 2.1 : model === 'glm' ? 1.3 : 0.7);
	/** 确定性的假分数：同一个模型每次画都一样，换模型才换一条曲线 */
	const scores = $derived(
		Array.from({ length: N }, (_, i) => 0.08 + 0.9 * Math.abs(Math.sin(i * 2.31 + seed)))
	);
	const IDX = Array.from({ length: N }, (_, i) => i);

	const bx = (i: number) => X0 + i * PITCH;
	const bcx = (i: number) => bx(i) + CW / 2;

	/** 是否「整行折叠」（CSA / HCA） */
	const shrink = $derived(cfg.ratio > 1);
	const sw = $derived(cfg.swa ?? 0);
	const Y_BAR = $derived(Y_TOK - 18);
	/** 不压缩、不定窗、不粗块、不池化 → 这一步只能把整行扫一遍（只有 V3.2） */
	const sweep = $derived(!shrink && !sw && !cfg.coarse && !cfg.pool);

	type Unit = { a: number; b: number; sc: number };

	/** 打分单元：CSA=4 token 一块、HCA=16 token 一块、V4.1=8 token 一个粗块、其余=单 token */
	const units = $derived.by<Unit[]>(() => {
		const r = cfg.coarse ?? (cfg.ratio > 1 ? cfg.ratio : 1);
		const out: Unit[] = [];
		for (let i = 0; i < N; i += r) {
			const b = Math.min(N - 1, i + r - 1);
			let sum = 0;
			for (let j = i; j <= b; j++) sum += scores[j];
			out.push({ a: i, b, sc: sum / (b - i + 1) });
		}
		return out;
	});

	const ease = (v: number) => 1 - Math.pow(1 - Math.max(0, Math.min(1, v)), 3);
	const e = $derived(ease(p));
	const fold = $derived(phase === 'intro' ? 0 : phase === 'split' ? e : 1);

	/** 每个块占住自己那 4 / 16 个 token 的时间位置，只是宽度从 4 格收到 1 格 */
	const step = $derived(shrink ? PITCH * cfg.ratio : PITCH);
	const unitW = $derived(shrink ? (1 - fold) * (step - 1) + fold * CW : CW);
	const unitX = (ui: number) => X0 + ui * step + (step - unitW) / 2;
	const unitCx = (ui: number) => unitX(ui) + unitW / 2;
	/** 分数条的中心：粗块（V4.1）要落在自己那 8 个 token 的中间，而不是第 ui 个 token 上 */
	const barCx = (ui: number) =>
		cfg.coarse ? (bx(units[ui].a) + bx(units[ui].b) + CW) / 2 : unitCx(ui);

	/** 最终读哪些 token */
	const picked = $derived.by(() => {
		const s = new Set<number>();
		if (sw) {
			for (let i = N - sw; i < N; i++) s.add(i);
			return s;
		}
		if (cfg.ratio > 1) {
			const take = cfg.k === 0 ? units.length : cfg.k;
			[...units.keys()]
				.sort((a, b) => units[b].sc - units[a].sc)
				.slice(0, take)
				.forEach((ui) => {
					for (let i = units[ui].a; i <= units[ui].b; i++) s.add(i);
				});
			return s;
		}
		if (cfg.coarse) {
			[...units.keys()]
				.sort((a, b) => units[b].sc - units[a].sc)
				.slice(0, cfg.coarseK ?? 2)
				.flatMap((ui) => {
					const arr: number[] = [];
					for (let i = units[ui].a; i <= units[ui].b; i++) arr.push(i);
					return arr;
				})
				.sort((a, b) => scores[b] - scores[a])
				.slice(0, cfg.k)
				.forEach((i) => s.add(i));
			return s;
		}
		[...Array(N).keys()]
			.sort((a, b) => scores[b] - scores[a])
			.slice(0, cfg.k)
			.forEach((i) => s.add(i));
		return s;
	});

	const ranked = $derived([...units.keys()].sort((a, b) => units[b].sc - units[a].sc));
	const coarseChosen = $derived(cfg.coarse ? ranked.slice(0, cfg.coarseK ?? 2) : []);

	/**
	 * V4.1 的候选粗块：coarse 步里逐个泛绿，fine / read 步里固定是选中的那 2 块
	 */
	const candBlocks = $derived.by(() => {
		if (!cfg.coarse) return [] as number[];
		if (phase === 'coarse')
			return ranked.slice(0, Math.round(Math.min(1, p * 1.5) * (cfg.coarseK ?? 2)));
		if (phase === 'fine' || phase === 'read') return coarseChosen;
		return [] as number[];
	});
	const cand = $derived.by(() => {
		const s = new Set<number>();
		for (const ui of candBlocks) for (let i = units[ui].a; i <= units[ui].b; i++) s.add(i);
		return s;
	});
	/** V4.1 的精选：候选里按分数取前 k 个，随 p 逐个亮 */
	const fineLit = $derived.by(() => {
		const s = new Set<number>();
		if (phase !== 'fine') return s;
		[...cand]
			.sort((a, b) => scores[b] - scores[a])
			.slice(0, Math.round(p * cfg.k))
			.forEach((i) => s.add(i));
		return s;
	});

	/** 当前已经亮起的单元 / token */
	const litUnits = $derived.by(() => {
		const s = new Set<number>();
		if (phase === 'read') {
			const order = reveal
				? ranked.slice(0, Math.max(1, Math.round(p * units.length)))
				: [...units.keys()];
			for (const ui of order) {
				let all = true;
				for (let i = units[ui].a; i <= units[ui].b; i++) if (!picked.has(i)) all = false;
				if (all) s.add(ui);
			}
			return s;
		}
		if (phase !== 'pick') return s;
		if (sw) return s;
		const take = shrink && cfg.k === 0 ? units.length : Math.round(e * cfg.k);
		ranked.slice(0, take).forEach((ui) => s.add(ui));
		return s;
	});

	const lit = $derived.by(() => {
		const s = new Set<number>();
		// SWA：② 就是把最近 sw 个圈出来，逐个亮；③ 只读时保持全亮
		if (sw && phase === 'split') {
			const n = Math.max(1, Math.round(p * sw));
			for (let i = N - sw; i < N - sw + n; i++) s.add(i);
			return s;
		}
		if (phase === 'read') {
			if (!reveal) return new Set(picked);
			if (sw) {
				for (let i = N - sw; i < N; i++) s.add(i);
				return s;
			}
			return new Set(picked);
		}
		if (phase === 'coarse') return s;
		if (phase === 'fine') return fineLit;
		if (phase !== 'pick') return s;
		if (sw) {
			if (p > 0.2) for (let i = N - sw; i < N; i++) s.add(i);
			return s;
		}
		if (cfg.coarse) return s;
		[...litUnits].forEach((ui) => {
			for (let i = units[ui].a; i <= units[ui].b; i++) s.add(i);
		});
		return s;
	});

	const afterScore = $derived(
		phase === 'pick' || phase === 'coarse' || phase === 'fine' || phase === 'read'
	);
	const swept = $derived(phase === 'score' ? p * units.length : afterScore ? units.length : 0);

	/** token 格的不透明度：亮起 > 候选 > 落选 */
	const cellOpacity = (i: number) => {
		if (lit.has(i)) return 1;
		if (cand.has(i)) return 0.95;
		if (phase === 'intro') return 1;
		if (phase === 'pick' || phase === 'fine' || phase === 'read') return picked.has(i) ? 0.6 : 0.4;
		return 1;
	};
</script>

<svg viewBox={`0 0 ${W} ${H}`} class="stage" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
	<!-- Q -->
	<g opacity={phase === 'intro' ? 0.45 + 0.55 * Math.min(1, p * 2.5) : 1}>
		<rect x="0" y="0" width="46" height="19" rx="3.5" fill="#fff" stroke={cfg.accent} stroke-width="1.4" />
		<text x="23" y="13.4" text-anchor="middle" font-size="8.4" font-weight="700" fill={cfg.accent}>Q_t</text>
		<line x1="48" y1="9.5" x2="58" y2="9.5" stroke={cfg.accent} stroke-width="1.1" opacity="0.55" />
	</g>

	<!-- 折叠：整行从 64 格缩到 16 格 / 4 格 -->
	{#if shrink}
		{#each units as u, ui}
			{@const on = litUnits.has(ui)}
			{@const dim = (phase === 'pick' || phase === 'read') && !picked.has(u.a) && !on}
			<g opacity={dim ? 0.5 : phase === 'intro' ? 0.86 + 0.14 * Math.min(1, p * 2) : 1}>
				<rect
					x={unitX(ui)}
					y={Y_TOK}
					width={unitW}
					height={H_TOK}
					rx="2"
					fill={on ? cfg.accent : fold > 0.3 ? '#c7d2fe' : '#cbd5e1'}
					stroke={on ? cfg.accent : fold > 0.3 ? '#818cf8' : '#94a3b8'}
					stroke-width={on ? 1.1 : fold > 0.3 ? 0.8 : 0.6}
				/>
				{#if fold < 0.92}
					{#each Array.from({ length: cfg.ratio - 1 }, (_, k) => k + 1) as k}
						<line
							x1={unitX(ui) + k * (unitW / cfg.ratio) - 0.4}
							y1={Y_TOK + 1}
							x2={unitX(ui) + k * (unitW / cfg.ratio) - 0.4}
							y2={Y_TOK + H_TOK - 1}
							stroke="#fff"
							stroke-width="1"
							opacity={Math.min(1, (1 - fold) * 1.4)}
						/>
					{/each}
				{/if}
			</g>
		{/each}
	{/if}

	<!-- 分数条 -->
	{#if !sw && (phase === 'score' || afterScore)}
		{#each units as u, ui}
			{#if ui < swept || afterScore}
				{@const h = Math.max(2, BAR_MAX * u.sc)}
				{@const w = cfg.coarse ? 26 : shrink ? Math.max(3.5, Math.min(20, unitW - 4)) : 6}
				<rect
					x={barCx(ui) - w / 2}
					y={Y_BAR - h}
					width={w}
					height={h}
					rx="1.2"
					fill={litUnits.has(ui) || candBlocks.includes(ui) ? cfg.accent : '#6366f1'}
					opacity={litUnits.has(ui) || candBlocks.includes(ui) ? 0.95 : phase === 'score' ? 0.7 : 0.42}
				/>
			{/if}
		{/each}
		{#if phase === 'score'}
			{@const sx = X0 + Math.min(1, p) * N * PITCH}
			<line x1={sx} y1={Y_BAR - BAR_MAX - 4} x2={sx} y2={Y_TOK - 1} stroke="#4f46e5" stroke-width="0.9" opacity="0.4" />
		{/if}
	{/if}

	<!-- 粗块（V4.1）：8 个 token 一个虚线框 -->
	{#if cfg.coarse}
		{#each units as u, ui}
			{@const chosen = candBlocks.includes(ui)}
			<rect
				x={bx(u.a) - 1.5}
				y={Y_TOK - 4}
				width={(u.b - u.a + 1) * PITCH}
				height={H_TOK + 7}
				rx="2.5"
				fill={chosen ? '#d1fae5' : 'none'}
				stroke={chosen ? '#047857' : '#86efac'}
				stroke-width={chosen ? 1.1 : 0.9}
				stroke-dasharray="3 1.6"
				opacity={phase === 'intro' ? 0 : Math.min(1, (phase === 'split' ? e : 1) * 1.6)}
			/>
			{#if p > 0.05 || phase !== 'split'}
				<text
					x={barCx(ui)}
					y={Y_TOK - 6.5}
					text-anchor="middle"
					font-size="5"
					fill={chosen ? '#047857' : '#94a3b8'}
					font-weight={chosen ? 700 : 400}
				>{ui + 1}</text>
			{/if}
		{/each}
	{/if}

	<!-- 滑窗 -->
	{#if sw}
		<rect
			x={bx(N - sw) - 2}
			y={Y_TOK - 4}
			width={(sw - 1) * PITCH + CW + 3}
			height={H_TOK + 7}
			rx="2.5"
			fill="#e0f2fe"
			stroke="#0ea5e9"
			stroke-width="1"
			stroke-dasharray="3 1.6"
			opacity={phase === 'intro' ? 0 : Math.min(1, (phase === 'split' ? e : 1) * 1.4)}
		/>
	{/if}

	<!-- GLM 的索引池化 -->
	{#if cfg.pool}
		{#each Array.from({ length: N / cfg.pool }, (_, b) => b) as b}
			<rect
				x={bx(b * cfg.pool) - 1.5}
				y={Y_TOK - 6}
				width={cfg.pool * PITCH - 4}
				height={H_TOK + 10}
				rx="2.5"
				fill="none"
				stroke="#fbbf24"
				stroke-width="0.8"
				stroke-dasharray="2 1.6"
				opacity={phase === 'intro' ? 0 : Math.min(1, (phase === 'split' ? e : 1) * 2.4) * 0.8}
			/>
		{/each}
	{/if}

	<!-- token 格（未整行折叠的模型） -->
	{#if !shrink}
		{#each IDX as i}
			{@const on = lit.has(i)}
			{@const isCand = cand.has(i)}
			<g opacity={cellOpacity(i)}>
				<rect
					x={bx(i)}
					y={Y_TOK}
					width={CW}
					height={H_TOK}
					rx="1.8"
					fill={on ? cfg.accent : isCand ? '#a7f3d0' : '#cbd5e1'}
					stroke={on ? cfg.accent : isCand ? '#34d399' : '#94a3b8'}
					stroke-width={on ? 1 : isCand ? 0.85 : 0.55}
				/>
			</g>
		{/each}
	{/if}

	<!-- V3.2：没有压缩，切分这一步就把「64 个全是候选」逐个标出来 -->
	{#if sweep && phase === 'split'}
		{#each IDX as i}
			{#if i < Math.ceil(p * N)}
				<rect x={bx(i)} y={Y_TOK + H_TOK + 0.8} width={CW} height={1.8} rx="0.9" fill="#4f46e5" opacity="0.55" />
			{/if}
		{/each}
		{@const ex = X0 + Math.min(1, p) * N * PITCH}
		<line x1={ex} y1={Y_TOK - 2} x2={ex} y2={Y_TOK + H_TOK + 1.5} stroke="#4f46e5" stroke-width="1" opacity="0.5" />
	{/if}

	<!-- read：Q 只连到被选中的条目 -->
	{#if phase === 'read'}
		{#each shrink ? [...litUnits].map((ui) => unitCx(ui)) : [...lit].map((i) => bcx(i)) as x2}
			<path
				d={`M 23 19 Q ${x2} 40 ${x2} ${Y_TOK - 2}`}
				fill="none"
				stroke={cfg.accent}
				stroke-width="0.6"
				opacity={reveal ? Math.min(0.42, Math.max(0, (p - 0.45) / 0.55) * 1.2) : Math.min(0.4, p * 1.8)}
			/>
		{/each}
	{/if}
</svg>

<style>
	.stage {
		display: block;
		width: 100%;
		height: auto;
	}
</style>
