<script lang="ts">
	/**
	 * 内核机制 · 稀疏注意力：同一个 Q_t，怎么在 KV cache 里挑出要读的那几个。
	 *
	 * 六个面板同屏：DeepSeek-V3.2 / V4 的 SWA·CSA·HCA / V4.1 / GLM-5.3-Flash。
	 * 每个面板是独立的一条时间轴（可以只播它，也可以顶上一键全播），
	 * 这样既能横向比「同一时刻各模型在干什么」，也能单独盯着一个看完。
	 */
	import KvPlayStage from '$lib/components/kernel/KvPlayStage.svelte';

	type Model = 'v32' | 'v4swa' | 'v4csa' | 'v4hca' | 'v41' | 'glm';
	type PhaseId = 'intro' | 'split' | 'score' | 'pick' | 'coarse' | 'fine' | 'read';

	/**
	 * 每个模型自己的一条时间轴：步数、步名、时长都按它的机制来，不共用一套。
	 * 这样 SWA 不会顶着「索引器打分」什么都不画，HCA 也不会假装在「挑 top-k」。
	 */
	type Step = { kind: PhaseId; t: string; d: number; real: string };

	const PLANS: Record<Model, Step[]> = {
		// V3.2：不压缩、不滑窗，64 个 token 全是候选 → 5 步
		v32: [
			{ kind: 'intro', t: '① 发 Q', d: 800, real: '历史已 1,000,000 token，这一刻只进来 1 个' },
			{ kind: 'split', t: '② 64 个都是候选', d: 1100, real: '候选 = 全部 1,000,000 个，一个都不预筛' },
			{ kind: 'score', t: '③ 索引器逐 token 打分', d: 2100, real: '每层扫 1,000,000 条 × 61 层 = 61,000,000 次' },
			{ kind: 'pick', t: '④ 留 top-8', d: 1500, real: '真实留 2,048 个，占 1,000,000 的 0.2%' },
			{ kind: 'read', t: '⑤ 只读这 8 个', d: 1000, real: '每层读 2,048 条 × 61 层 = 124,928 条' }
		],
		// SWA：没有索引器、没有选取 → 3 步
		v4swa: [
			{ kind: 'intro', t: '① 发 Q', d: 800, real: '历史 1,000,000 token，这一刻只进来 1 个' },
			{ kind: 'split', t: '② 圈出最近 8 个', d: 1500, real: '真实窗口固定 128 个，与上下文长度无关' },
			{ kind: 'read', t: '③ 只读窗口 · 没索引器', d: 1400, real: '2 层各读 128 条，合计 256 条' }
		],
		// CSA：4:1 压缩后仍要挑 → 5 步
		v4csa: [
			{ kind: 'intro', t: '① 发 Q', d: 800, real: '历史 1,000,000 token，先压再挑' },
			{ kind: 'split', t: '② 4 个压成 1 块', d: 1600, real: '1,000,000 → 250,000 条（4:1）' },
			{ kind: 'score', t: '③ 16 个块打分', d: 1900, real: '索引器只扫 250,000 条，比 V3.2 省 4×' },
			{ kind: 'pick', t: '④ 留 top-4 块', d: 1500, real: '真实留 512 条 ≈ 2,048 个 token 的信息' },
			{ kind: 'read', t: '⑤ 只读 4 块', d: 1000, real: '512 条 × 21 层 = 10,752 条' }
		],
		// HCA：压完全读，没有「挑」→ 4 步
		v4hca: [
			{ kind: 'intro', t: '① 发 Q', d: 800, real: '历史 1,000,000 token，压到很粗再读' },
			{ kind: 'split', t: '② 16 个压成 1 块', d: 1600, real: '1,000,000 → 7,813 条（128:1）' },
			{ kind: 'score', t: '③ 4 个块打分', d: 1900, real: 'HCA 没有索引器，画分数只为和 CSA 对照' },
			{ kind: 'read', t: '④ 4 块全读 · 无 top-k', d: 1700, real: '7,813 条/层 × 20 层 ≈ 156,000 条' }
		],
		// V4.1：粗选、精挑拆成两步 → 6 步
		v41: [
			{ kind: 'intro', t: '① 发 Q', d: 800, real: '历史 1,000,000，只有 4 个 Full 层算全局 KV' },
			{ kind: 'split', t: '② 8 个 token 一粗块', d: 1400, real: '1,000,000 → 125,000 个粗块（8:1）' },
			{ kind: 'score', t: '③ 8 个粗块打分', d: 1700, real: '8 层跑索引器：4 层 Full 扫全量，4 层 Reindex 只在候选池里打分' },
			{ kind: 'coarse', t: '④ 粗选 2 个候选块', d: 1300, real: '候选池 2,048 块 × 8 = 16,384 位置，由解码器第一个 Full 层（L20）建立' },
			{ kind: 'fine', t: '⑤ 候选里精挑 8 个', d: 1400, real: '每层各留 512 条：Reindex 层（L24/28/32/36）在这一步重算索引' },
			{ kind: 'read', t: '⑥ 只读这 8 个', d: 1000, real: '每层都读 512 条：4 Full + 4 Reindex 算索引，30 Reuse 连 top-k 一起复用，不跑索引器' }
		],
		// GLM：token 级挑选，但索引器的 K 先池化 → 5 步
		glm: [
			{ kind: 'intro', t: '① 发 Q', d: 800, real: '历史 1,000,000，只有 11/45 层查这张表' },
			{ kind: 'split', t: '② 索引 K 池化 4→1', d: 1400, real: '索引器的 K 4 个一组 → 250,000 个槽' },
			{ kind: 'score', t: '③ 逐 token 打分', d: 2000, real: '索引器扫 250,000 槽，索引算力省 4×' },
			{ kind: 'pick', t: '④ 留 top-8', d: 1500, real: '真实留 2,048 个 token，占 0.2%' },
			{ kind: 'read', t: '⑤ 只读这 8 个', d: 1000, real: '2,048 条 × 11 层 = 22,528 条' }
		]
	};

	/**
	 * 每帧、每个面板都要问「现在第几步、这一步走到哪」，所以总长和各步起点只算一次。
	 * 放到渲染里现算就是 6 个面板 × 60fps 的 slice + reduce。
	 */
	const TOTALS = {} as Record<Model, number>;
	const STARTS = {} as Record<Model, number[]>;
	for (const m of Object.keys(PLANS) as Model[]) {
		const acc = [0];
		for (let i = 1; i < PLANS[m].length; i++) acc.push(acc[i - 1] + PLANS[m][i - 1].d);
		STARTS[m] = acc;
		TOTALS[m] = acc[acc.length - 1] + PLANS[m][PLANS[m].length - 1].d;
	}

	const totalOf = (m: Model) => TOTALS[m];
	const startsOf = (m: Model) => STARTS[m];
	const idxOf = (m: Model, t: number) => STARTS[m].reduce((acc, s, i) => (t >= s ? i : acc), 0);
	const pOf = (m: Model, t: number) => {
		const i = idxOf(m, t);
		return Math.max(0, Math.min(1, (t - STARTS[m][i]) / PLANS[m][i].d));
	};
	/** 没有「挑」这一步的模型（SWA / HCA），最后一步要自己把条目点亮 */
	const revealOf = (m: Model) => !PLANS[m].some((s) => s.kind === 'pick');

	/** 步号用带圈数字，一眼能数出「这个模型几步」；超过 6 步就退回阿拉伯数字 */
	const CIRCLED = ['①', '②', '③', '④', '⑤', '⑥'];

	const MODELS: {
		id: Model;
		name: string;
		layer: string;
		tone: string;
		badge: string;
		cap: string;
		why: string;
		topk: string;
		ln: string;
		kvLabel: string;
		kv: string;
		kvSub: string;
		kvTotal: string;
		kvTip: string;
		/** 只有 V4.1 有：跨层复用把层分成 Full / Reindex / Reuse 三种 */
		modes?: string;
	}[] = [
		{
			id: 'v32',
			name: 'DeepSeek-V3.2',
			layer: 'DSA · 61 层全是这样',
			tone: '#4f46e5',
			badge: 'token 级 · 索引器扫全量',
			cap: '索引器把 64 个 token 逐个打分，主注意力只读分数最高的 8 个。分辨率最高：单个 token 也能被单独挑中。',
			why: '代价是索引器要扫完整条 cache——decode 每生一个 token 都扫一遍，索引器自己成了瓶颈。',
			topk: '2048',
			ln: '61 / 61',
			kvLabel: 'KV / token',
			kv: '35.1 kB',
			kvSub: '61 层 × 576 B（FP8）',
			kvTotal: '1M → 35.1 GB',
			kvTip: 'MLA 每个 token 每层存 512 维 latent + 64 维 rope，FP8 即 576 B；× 61 层 = 35,136 B/token'
		},
		{
			id: 'v4swa',
			name: 'DeepSeek-V4',
			layer: 'SWA 层 · 43 层里 2 层（首尾）',
			tone: '#0ea5e9',
			badge: 'window=128 · 不挑，固定',
			cap: '窗口滑到最后 8 个 token，前面的直接不读。没有索引器、没有打分，便宜到极致，但记忆只有窗口这么长。',
			why: '所以只放在首尾两层：局部语法靠它，长程信息交给中间 41 层。',
			topk: '—（不打分）',
			ln: '2 / 43',
			kvLabel: 'KV / 窗口',
			kv: '150 kB',
			kvSub: '2 层 × 128 × 584 B',
			kvTotal: '恒定 · 不随上下文涨',
			kvTip: 'SWA 只保留最近 128 个 token 的 KV：每层 128 × 584 B = 74,752 B，2 层合计 149,504 B ≈ 150 kB，与上下文长度无关；不计入全局 3514 B/token'
		},
		{
			id: 'v4csa',
			name: 'DeepSeek-V4',
			layer: 'CSA 层 · 43 层里 21 层（4:1）',
			tone: '#4f46e5',
			badge: '重叠压缩 4:1 · top-4 块',
			cap: '先把相邻 4 个 token 压成 1 条，索引器只在 16 个块上打分，留 4 块 = 16 个 token 的信息。',
			why: '打分对象从 64 个变成 16 个，索引器便宜 4 倍；重叠压缩让块边界的信息不被切碎。',
			topk: '512 条',
			ln: '21 / 43',
			kvLabel: 'KV / token',
			kv: '163 B',
			kvSub: '× 21 层 ≈ 3.4 KB',
			kvTotal: '1M → 3.4 GB',
			kvTip: '每条压缩条目 584 B 主 KV + 68 B 索引 = 652 B，按 4:1 摊到每个 token = 163 B；21 层合计 ≈ 3.4 KB/token'
		},
		{
			id: 'v4hca',
			name: 'DeepSeek-V4',
			layer: 'HCA 层 · 43 层里 20 层（16:1）',
			tone: '#8b5cf6',
			badge: '重度压缩 16:1 · 全读',
			cap: '压得更狠：16 个 token 压成 1 块，只剩 4 块，而且不做 top-k——4 块全读。',
			why: '这是「摘要」而不是「检索」：预算固定 4 条，永远付得起，负责兜住全局。',
			topk: '无（全读）',
			ln: '20 / 43',
			kvLabel: 'KV / token',
			kv: '4.6 B',
			kvSub: '× 20 层 ≈ 91 B',
			kvTotal: '1M → 91 MB',
			kvTip: '每条 584 B 主 KV，按 128:1 摊到每个 token ≈ 4.6 B；20 层合计 ≈ 91 B/token，几乎不占容量'
		},
		{
			id: 'v41',
			name: 'DeepSeek-V4.1',
			layer: 'CSA2 层 · 40 层（取消 HCA）· 4 Full / 4 Reindex / 30 Reuse',
			tone: '#059669',
			badge: '两级：粗选 2 块 → 精选 8 token',
			cap: '先用 8:1 的粗块扫一遍，选出 2 个粗块（16 个 token 的候选），再在候选里精挑 8 个 token。',
			why: '把「索引器扫全量」拆成两段：粗扫便宜、精扫只在 16 个候选里做。V4.1 用它替掉了 HCA。',
			topk: '512（候选 ≤ 16k）',
			ln: '20 / 40',
			kvLabel: 'KV / token',
			kv: '890 B',
			kvSub: '全模型 · 4 层共享',
			kvTotal: '1M → 890 MB',
			kvTip: '4 个 owner 层（0 基 2/8/14/20）里 3 个半速 1 个全速：(3/2+1)×(288+68)=890 B/token；先粗筛 2048×8=16384 候选，再在候选中选 512',
			modes: '层模式（0 基）：L2/8/14/20 Full · L24/28/32/36 Reindex · 其余 30 层 Reuse'
		},
		{
			id: 'glm',
			name: 'GLM-5.3-Flash',
			layer: 'DSA 层 · 45 层里 11 层',
			tone: '#d97706',
			badge: 'token 级 · 索引器 K 池化 4→1',
			cap: '和 V3.2 一样按 token 挑 8 个，但索引器的 K 先 4 个一组池化再打分——索引器自己轻了 4 倍。',
			why: '另外 34 层是 KDA 线性注意力，根本不进这张表：只有 1/4 的层需要在这里挑。',
			topk: '2048',
			ln: '11 / 45',
			kvLabel: 'KV / token',
			kv: '5.6 kB',
			kvSub: '11 层 × 512 B（估算）',
			kvTotal: '1M → 5.6 GB',
			kvTip: 'NoPE MLA 每层只存 512 维 latent（无 rope 维度），按 FP8 记 512 B；只有 11 个 DSA 层持有 KV，× 11 = 5632 B/token'
		}
	];

	let speed = $state(1);
	let states = $state<Record<Model, { t: number; playing: boolean }>>({
		v32: { t: 0, playing: true },
		v4swa: { t: 0, playing: true },
		v4csa: { t: 0, playing: true },
		v4hca: { t: 0, playing: true },
		v41: { t: 0, playing: true },
		glm: { t: 0, playing: true }
	});

	const running = $derived(MODELS.some((m) => states[m.id].playing));

	function toggle(id: Model) {
		const st = states[id];
		if (st.t >= totalOf(id)) st.t = 0;
		st.playing = !st.playing;
	}
	function restart(id: Model) {
		states[id].t = 0;
		states[id].playing = true;
	}
	function seek(id: Model, r: number) {
		states[id].playing = false;
		states[id].t = Math.max(0, Math.min(totalOf(id), r * totalOf(id)));
	}
	function jump(id: Model, i: number) {
		const starts = startsOf(id);
		states[id].playing = false;
		states[id].t = starts[Math.max(0, Math.min(starts.length - 1, i))];
	}
	/** 单步前进 / 后退：停在那一步的开头，方便一格一格看 */
	function stepBy(id: Model, d: number) {
		const starts = startsOf(id);
		const cur = idxOf(id, states[id].t);
		const target = Math.max(0, Math.min(starts.length - 1, cur + d));
		states[id].playing = false;
		states[id].t = starts[target];
	}
	function playAll() {
		for (const m of MODELS) {
			if (states[m.id].t >= totalOf(m.id)) states[m.id].t = 0;
			states[m.id].playing = true;
		}
	}
	function pauseAll() {
		for (const m of MODELS) states[m.id].playing = false;
	}
	function resetAll() {
		for (const m of MODELS) {
			states[m.id].playing = false;
			states[m.id].t = 0;
		}
	}

	$effect(() => {
		if (!running) return;
		let raf = 0;
		let last = performance.now();
		const step = (now: number) => {
			const dt = Math.min(80, now - last);
			last = now;
			for (const m of MODELS) {
				const st = states[m.id];
				if (!st.playing) continue;
				const total = totalOf(m.id);
				const nt = Math.min(total, st.t + dt * speed);
				st.t = nt;
				if (nt >= total) st.playing = false;
			}
			raf = requestAnimationFrame(step);
		};
		raf = requestAnimationFrame(step);
		return () => cancelAnimationFrame(raf);
	});

	/** 层排布条：一眼看出这种层在整网里占多少 */
	const STACKS: {
		name: string;
		note: string;
		cells: string[];
		bpt: string;
		calc: string;
		legend?: { cls: string; text: string }[];
	}[] = [
		{
			name: 'DeepSeek-V3.2',
			note: '61 层全部 DSA：每层一个索引器，都要扫历史',
			cells: Array.from({ length: 61 }, () => 'dsa'),
			bpt: '35,136 B',
			calc: '61 × 576 B（MLA 512+64，FP8）'
		},
		{
			name: 'DeepSeek-V4',
			note: '43 层：前 2 层纯 SWA + 21 CSA（4:1，带索引器）+ 20 HCA（16:1，不带）；2 层 SWA 的窗口 KV 另算，固定 150 kB，不摊进 3,514 B',
			cells: [
				'swa',
				'swa',
				...Array.from({ length: 21 }, () => 'csa'),
				...Array.from({ length: 20 }, () => 'hca')
			],
			bpt: '3,514 B',
			calc: '21 × 652/4 + 20 × 584/128'
		},
		{
			name: 'DeepSeek-V4.1',
			note: '40 层：2 SWA + 18 编码器（2:1，3 组 × [1 Full + 5 Reuse]）+ 20 解码器（5 组 × [1 Full 或 Reindex + 3 Reuse]）→ 4 Full + 4 Reindex + 30 Reuse。只有 8 层跑索引器；SWA 窗口另算，不摊进 890 B',
			cells: [
				'swa',
				'swa',
				// 编码器：3 组 × (1 Full + 5 Reuse)
				'full',
				...Array.from({ length: 5 }, () => 'reuse'),
				'full',
				...Array.from({ length: 5 }, () => 'reuse'),
				'full',
				...Array.from({ length: 5 }, () => 'reuse'),
				// 解码器第 1 组：1 Full + 3 Reuse
				'full',
				...Array.from({ length: 3 }, () => 'reuse'),
				// 解码器其余 4 组：1 Reindex + 3 Reuse
				...Array.from({ length: 4 }, () => ['reindex', 'reuse', 'reuse', 'reuse']).flat()
			],
			bpt: '890 B',
			calc: '(3/2 + 1) × (288 + 68)',
			legend: [
				{ cls: 'full', text: 'Full × 4：自建全局 KV，索引器扫全量、出 top-512' },
				{ cls: 'reindex', text: 'Reindex × 4：复用 KV 与索引 K，只用自己的 Q 重打分' },
				{ cls: 'reuse', text: 'Reuse × 30：KV 和 top-k 一起复用，完全不跑索引器' }
			]
		},
		{
			name: 'GLM-5.3-Flash',
			note: '45 层：34 层 KDA 线性注意力 + 11 层 DSA（每 4 层 1 次），只有 11 层进这张 KV 表',
			cells: Array.from({ length: 45 }, (_, i) => (i % 4 === 3 ? 'dsa' : 'kda')),
			bpt: '5,632 B',
			calc: '11 × 512 B（NoPE，无 rope）'
		}
	];

	/** 层排布条每格的含义，鼠标悬停时给全称 */
	const LK_NAME: Record<string, string> = {
		swa: 'SWA · 纯滑窗，只看最近 128 个 token',
		full: 'Full · 自建全局 KV，索引器扫全量、出 top-512',
		reindex: 'Reindex · 复用 KV 与索引 K，只重算索引分',
		reuse: 'Reuse · KV 与 top-k 一起复用，不跑索引器',
		csa: 'CSA · 4:1 压缩后挑 top-k 块',
		hca: 'HCA · 128:1 压缩后全读',
		dsa: 'DSA · 索引器挑 token',
		enc: '编码器层',
		dec: '解码器层',
		kda: 'KDA · 线性注意力，不进 KV 表'
	};

	/** 官方原文：每个模型的数字都能追到一条出处 */
	const LINKS: { name: string; href: string; host: string }[] = [
		{
			name: 'GLM-5.3-Flash · 官方发布与架构说明',
			href: 'https://www.zhipuai.cn/zh/research/163',
			host: 'zhipuai.cn'
		},
		{
			name: 'DeepSeek-V3.2 · 官方技术报告',
			href: 'https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/main/assets/paper.pdf',
			host: 'huggingface.co/deepseek-ai'
		},
		{
			name: 'DeepSeek-V4 · 技术报告 arXiv:2606.19348',
			href: 'https://arxiv.org/abs/2606.19348',
			host: 'arxiv.org'
		},
		{
			name: 'DeepSeek-V4.1-Flash · 技术报告 arXiv:2609.19969',
			href: 'https://arxiv.org/abs/2609.19969',
			host: 'arxiv.org'
		}
	];
</script>

<section class="sparse">
	<div class="head">
		<div>
			<h2>同一个 Q，六种「挑 KV」的方式</h2>
			<p class="sub">画布是缩略图：64 格 ↔ 真实 1M token（1/15,625）· 每步下方给真实规模 · 各面板 3–6 步</p>
		</div>
		<div class="tools">
			<button class="btn" onclick={playAll}>全部播放</button>
			<button class="btn" onclick={pauseAll}>全部暂停</button>
			<button class="btn" onclick={resetAll}>重置</button>
			<div class="seg">
				{#each [0.5, 1, 1.5, 2] as s}
					<button class:on={speed === s} onclick={() => (speed = s)}>×{s}</button>
				{/each}
			</div>
		</div>
	</div>

	<div class="board">
		{#each MODELS as m}
			{@const st = states[m.id]}
			{@const steps = PLANS[m.id]}
			{@const total = totalOf(m.id)}
			{@const i = idxOf(m.id, st.t)}
			{@const ph = steps[i]}
			{@const pr = pOf(m.id, st.t)}
			{@const done = st.t >= total}
			<article class="panel" class:running={st.playing}>
				<header>
					<i style={`background:${m.tone}`}></i>
					<b>{m.name}</b>
					<span class="tag" style={`color:${m.tone}`}>{m.badge}</span>
					<span class="ph" class:live={st.playing}>{done ? '播完' : ph.t}</span>
				</header>
				<div class="ly">{m.layer}</div>
				<div class="nums">
					<span><em>index_topk</em><b>{m.topk}</b></span>
					<span><em>层数</em><b>{m.ln}</b></span>
					<span title={m.kvTip}><em>{m.kvLabel}</em><b>{m.kv}</b><small>{m.kvSub}</small><small class="tot">{m.kvTotal}</small></span>
				</div>

				<KvPlayStage model={m.id} phase={ph.kind} p={pr} reveal={revealOf(m.id)} />

				<p class="real"><em>真实</em>{ph.real}</p>
				{#if m.modes}
					<p class="modes">{m.modes}</p>
				{/if}

				<div class="ctl">
					<button class="play" onclick={() => toggle(m.id)} aria-label={st.playing ? '暂停' : '播放'}>
						{#if st.playing}
							<svg viewBox="0 0 10 10" width="9" height="9"><rect x="1" y="1" width="3" height="8" fill="currentColor" /><rect x="6" y="1" width="3" height="8" fill="currentColor" /></svg>
						{:else}
							<svg viewBox="0 0 10 10" width="9" height="9"><path d="M2 1 L9 5 L2 9 Z" fill="currentColor" /></svg>
						{/if}
					</button>
					<button class="mini" onclick={() => restart(m.id)} aria-label="从头播">↺</button>
					<button class="mini stp" onclick={() => stepBy(m.id, -1)} disabled={i === 0} aria-label="上一步">‹</button>
					<button class="mini stp" onclick={() => stepBy(m.id, 1)} disabled={i >= steps.length - 1} aria-label="下一步">›</button>
					<input
						class="scrub"
						type="range"
						min="0"
						max="1000"
						step="1"
						value={Math.round((st.t / total) * 1000)}
						oninput={(e) => seek(m.id, Number((e.currentTarget as HTMLInputElement).value) / 1000)}
					/>
					<div class="steps">
						{#each steps as s2, k}
							<button class="sd" class:on={k === i} class:done={k < i} onclick={() => jump(m.id, k)} title={s2.t}>{CIRCLED[k] ?? k + 1}</button>
						{/each}
					</div>
				</div>

				<p class="cap">{m.cap}</p>
				<p class="why">{m.why}</p>
			</article>
		{/each}
	</div>

	<div class="strip-card">
		<div class="card-head">
			<h2>放在整网里看</h2>
			<span class="sub">同一页里，这些层各自占多少 · 右列是整网摊到每个 token 的字节</span>
		</div>
		{#each STACKS as s}
			<div class="row">
				<span class="nm">{s.name}</span>
				<div class="strip">
					{#each s.cells as c, i}
						<span class={`lk ${c}`} title={`第 ${i + 1} 层（0 基 ${i}）· ${LK_NAME[c] ?? c.toUpperCase()}`}></span>
					{/each}
				</div>
				<span class="bpt"><b>{s.bpt}</b><em>/ token</em><small>{s.calc}</small></span>
			</div>
			<p class="strip-note">{s.note}</p>
			{#if s.legend}
				<div class="strip-legend">
					{#each s.legend as g}
						<span><i class={`lk ${g.cls}`}></i>{g.text}</span>
					{/each}
				</div>
			{/if}
		{/each}
		<p class="strip-sum">
			同样 1 个 token 的全局 KV：<b>35,136 B</b>（V3.2）→ <b>3,514 B</b>（V4）→ <b>890 B</b>（V4.1），最省与最贵差
			<b>39×</b>；GLM 只让 11 层进这张表，落在 <b>5,632 B</b>。
		</p>
	</div>

	<div class="refs">
		<div class="card-head">
			<h2>数字从哪来</h2>
			<span class="sub">官方原文 · 点开可核对</span>
		</div>
		<ul>
			{#each LINKS as l}
				<li>
					<a href={l.href} target="_blank" rel="noreferrer">
						<b>{l.name}</b>
						<span>{l.host}</span>
					</a>
				</li>
			{/each}
		</ul>
		<p class="refs-note">
			每个模型只留一条官方出处：三个 DeepSeek 模型都有官方技术报告（V3.2 的 PDF 挂在官方仓库，V4 与 V4.1 是 arXiv）；<b>智谱没有为 GLM-5.3-Flash 发论文</b>，架构与倍率以官方发布页为准，逐层参数（层数、index_topk、compress_ratios）取自官方 config。字节数用官方生产缓存布局（主 KV + 索引）；V3.2 与 GLM 未公开同口径数字，按 MLA 维度与 FP8 推导，只看量级。面板「真实」一行统一按 1M 上下文折算（V3.2 官方最大 160K，1M 只为对齐）。
		</p>
	</div>
</section>

<style>
	.sparse {
		max-width: 1180px;
		margin: 0 auto;
		padding: 1.1rem 1rem 2.4rem;
	}
	.head {
		display: flex;
		align-items: flex-end;
		justify-content: space-between;
		gap: 1rem;
		flex-wrap: wrap;
		margin-bottom: 0.8rem;
	}
	h2 {
		font-size: 0.86rem;
		font-weight: 700;
		margin: 0;
		color: #1e293b;
	}
	.sub {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.66rem;
		color: #94a3b8;
		margin: 0.15rem 0 0;
	}
	.tools {
		display: flex;
		align-items: center;
		gap: 0.35rem;
	}
	.btn {
		border: 1px solid #e2e8f0;
		background: #fff;
		color: #475569;
		font-size: 0.64rem;
		padding: 0.26rem 0.55rem;
		border-radius: 0.4rem;
		cursor: pointer;
	}
	.btn:hover {
		border-color: #c7d2fe;
		color: #4338ca;
		background: #f8faff;
	}
	.seg {
		display: flex;
		border: 1px solid #e2e8f0;
		border-radius: 0.4rem;
		overflow: hidden;
	}
	.seg button {
		border: 0;
		background: #fff;
		color: #94a3b8;
		font-size: 0.6rem;
		padding: 0.26rem 0.4rem;
		cursor: pointer;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.seg button + button {
		border-left: 1px solid #f1f5f9;
	}
	.seg button.on {
		background: #eef2ff;
		color: #4338ca;
		font-weight: 600;
	}

	.board {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.6rem;
	}
	.panel {
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.5rem 0.65rem 0.55rem;
		transition: border-color 0.16s, box-shadow 0.16s;
	}
	.panel.running {
		border-color: #c7d2fe;
		box-shadow: 0 0 0 1px #e0e7ff inset;
	}
	header {
		display: flex;
		align-items: center;
		gap: 0.35rem;
	}
	header i {
		width: 7px;
		height: 7px;
		border-radius: 2px;
		flex: none;
	}
	header b {
		font-size: 0.72rem;
		color: #1e293b;
		font-weight: 700;
	}
	.tag {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.56rem;
		font-weight: 600;
		background: #f8fafc;
		border-radius: 999px;
		padding: 0.08rem 0.4rem;
		white-space: nowrap;
	}
	.ph {
		margin-left: auto;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.58rem;
		color: #94a3b8;
		white-space: nowrap;
	}
	.ph.live {
		color: #4338ca;
	}
	.ly {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.56rem;
		color: #b6c2d2;
		margin: 0.1rem 0 0.15rem 0.72rem;
	}
	.real {
		display: flex;
		align-items: baseline;
		gap: 0.36rem;
		margin: 0.02rem 0 0.36rem;
		font-size: 0.64rem;
		line-height: 1.5;
		color: #475569;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.real em {
		flex: none;
		font-style: normal;
		font-size: 0.56rem;
		color: #b45309;
		background: #fffbeb;
		border: 1px solid #fde68a;
		border-radius: 0.2rem;
		padding: 0.02rem 0.22rem;
	}
	.ctl {
		display: flex;
		align-items: center;
		gap: 0.3rem;
		margin-top: 0.1rem;
	}
	.play {
		width: 20px;
		height: 20px;
		display: grid;
		place-items: center;
		border: 0;
		border-radius: 999px;
		background: #4f46e5;
		color: #fff;
		cursor: pointer;
		flex: none;
	}
	.play:hover {
		background: #4338ca;
	}
	.mini {
		border: 1px solid #e2e8f0;
		background: #fff;
		color: #94a3b8;
		width: 20px;
		height: 20px;
		border-radius: 999px;
		font-size: 0.66rem;
		line-height: 1;
		cursor: pointer;
		flex: none;
	}
	.mini.stp {
		font-size: 0.95rem;
		color: #475569;
		line-height: 1;
		padding-bottom: 0.12rem;
	}
	.mini:disabled {
		opacity: 0.3;
		cursor: default;
	}
	.scrub {
		flex: 1;
		min-width: 40px;
		height: 3px;
		-webkit-appearance: none;
		appearance: none;
		background: #eef2f7;
		border-radius: 999px;
		cursor: pointer;
	}
	.scrub::-webkit-slider-thumb {
		-webkit-appearance: none;
		width: 9px;
		height: 9px;
		border-radius: 999px;
		background: #6366f1;
		border: 2px solid #fff;
		box-shadow: 0 0 0 1px #c7d2fe;
	}
	.scrub::-moz-range-thumb {
		width: 9px;
		height: 9px;
		border-radius: 999px;
		background: #6366f1;
		border: 2px solid #fff;
	}
	.steps {
		display: flex;
		gap: 1px;
		flex: none;
	}
	.sd {
		width: 16px;
		height: 16px;
		border: 1px solid transparent;
		padding: 0;
		border-radius: 0.24rem;
		background: transparent;
		color: #cbd5e1;
		font-size: 0.62rem;
		line-height: 1;
		display: grid;
		place-items: center;
		cursor: pointer;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.sd:hover {
		background: #f1f5f9;
		color: #64748b;
	}
	.sd.done {
		color: #a5b4fc;
	}
	.sd.on {
		background: #4f46e5;
		color: #fff;
		font-weight: 700;
	}
	.cap {
		margin: 0.4rem 0 0;
		font-size: 0.68rem;
		line-height: 1.6;
		color: #475569;
	}
	.why {
		margin: 0.2rem 0 0;
		font-size: 0.64rem;
		line-height: 1.55;
		color: #b45309;
	}
	.why::before {
		content: '取舍 ';
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		color: #d97706;
	}

	.nums {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.26rem;
		margin: 0.05rem 0 0.3rem;
	}
	.nums > span {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		column-gap: 0.3rem;
		row-gap: 0.01rem;
		min-width: 0;
		background: #f8fafc;
		border: 1px solid #eef2f7;
		border-radius: 0.35rem;
		padding: 0.14rem 0.34rem 0.16rem;
	}
	.nums em {
		font-style: normal;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.49rem;
		letter-spacing: 0.02em;
		color: #94a3b8;
		white-space: nowrap;
	}
	.nums b {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.68rem;
		font-weight: 700;
		color: #1e293b;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.nums small.tot {
		color: #64748b;
	}
	.nums small {
		flex: 0 0 100%;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.48rem;
		line-height: 1.3;
		color: #b6c2d2;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}

	.strip-card {
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.7rem 0.85rem 0.5rem;
		margin-top: 0.6rem;
	}
	.card-head {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.6rem;
		flex-wrap: wrap;
		margin-bottom: 0.45rem;
	}
	.row {
		display: grid;
		grid-template-columns: 118px minmax(0, 1fr) 168px;
		gap: 0.6rem;
		align-items: center;
	}
	.bpt {
		text-align: right;
		line-height: 1.25;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.bpt b {
		font-size: 0.72rem;
		color: #1e293b;
	}
	.bpt em {
		font-style: normal;
		font-size: 0.56rem;
		color: #94a3b8;
		margin-left: 0.12rem;
	}
	.bpt small {
		display: block;
		margin-top: 0.06rem;
		font-size: 0.54rem;
		color: #94a3b8;
	}
	.row .nm {
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.6rem;
		color: #64748b;
		white-space: nowrap;
	}
	.strip {
		display: flex;
		gap: 2px;
	}
	.lk {
		flex: 1;
		height: 13px;
		border-radius: 2px;
		background: #eef2f7;
		border: 1px solid #e2e8f0;
	}
	.lk.dsa {
		background: #4f46e5;
		border-color: #4338ca;
	}
	.lk.csa {
		background: #c7d2fe;
		border-color: #a5b4fc;
	}
	.lk.hca {
		background: #ede9fe;
		border-color: #ddd6fe;
	}
	.lk.swa {
		background: #0ea5e9;
		border-color: #0284c7;
	}
	.lk.full {
		background: #064e3b;
		border-color: #022c22;
	}
	.lk.reindex {
		background: #059669;
		border-color: #047857;
	}
	.lk.reuse {
		background: #cbd5e1;
		border-color: #94a3b8;
	}
	.lk.enc {
		background: #a7f3d0;
		border-color: #6ee7b7;
	}
	.lk.dec {
		background: #059669;
		border-color: #047857;
	}
	.lk.kda {
		background: #f1f5f9;
		border-color: #e2e8f0;
	}
	.strip-sum {
		margin: 0.2rem 0 0.1rem;
		padding-top: 0.4rem;
		border-top: 1px dashed #e2e8f0;
		font-size: 0.64rem;
		line-height: 1.6;
		color: #64748b;
	}
	.strip-sum b {
		color: #1e293b;
	}
	.strip-legend {
		display: flex;
		flex-wrap: wrap;
		gap: 0.1rem 0.9rem;
		margin: 0.32rem 0 0.42rem 118px;
		font-size: 0.6rem;
		color: #475569;
	}
	.strip-legend span {
		display: inline-flex;
		align-items: center;
		gap: 0.26rem;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.strip-legend i {
		width: 10px;
		height: 10px;
		border-radius: 2px;
		border: 1px solid transparent;
		flex: none;
	}
	.modes {
		margin: 0 0 0.3rem;
		font-size: 0.55rem;
		line-height: 1.5;
		color: #047857;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.strip-note {
		margin: 0.15rem 0 0.5rem 118px;
		font-size: 0.64rem;
		line-height: 1.5;
		color: #94a3b8;
	}

	.refs {
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.7rem 0.85rem 0.75rem;
		margin-top: 0.6rem;
	}
	.refs ul {
		list-style: none;
		margin: 0.15rem 0 0;
		padding: 0;
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.3rem 0.45rem;
	}
	.refs a {
		display: flex;
		align-items: baseline;
		gap: 0.45rem;
		min-width: 0;
		text-decoration: none;
		background: #fcfdff;
		border: 1px solid #eef2f7;
		border-radius: 0.4rem;
		padding: 0.3rem 0.45rem;
		transition: border-color 0.15s, background 0.15s;
	}
	.refs a:hover {
		border-color: #c7d2fe;
		background: #f8faff;
	}
	.refs b {
		font-size: 0.64rem;
		font-weight: 600;
		color: #334155;
		white-space: nowrap;
	}
	.refs span {
		margin-left: auto;
		min-width: 0;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
		font-size: 0.52rem;
		color: #a8b5c6;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.refs-note {
		margin: 0.5rem 0 0;
		font-size: 0.58rem;
		line-height: 1.6;
		color: #b6c2d2;
	}
	@media (max-width: 760px) {
		.refs ul {
			grid-template-columns: 1fr;
		}
	}
	@media (max-width: 1000px) {
		.board {
			grid-template-columns: 1fr;
		}
		.row {
			grid-template-columns: 92px minmax(0, 1fr) 132px;
		}
		.strip-note,
		.strip-legend {
			margin-left: 92px;
		}
	}
</style>
