/**
 * 投机解码页「训练」视图的时间轴：一条线性时间，7 个阶段。
 *
 * 顺序对应三列图的读法：先认三列（深度 0/1/2），再固定一个位置 i，
 * 然后一列一列把「两个输入 → 一个输出」摆出来，最后合并三份 CE。
 */
import { gsap } from 'gsap';
import { D, T, cellsOf, totalLoss } from './demo';
import { LOSS, MISS_WORD, VERIFY_WORD } from './flow';

export type MtpPhaseId = 'intro' | 'pos' | 'main' | 'mtp1' | 'mtp2' | 'loss' | 'infer';

export interface MtpPhase {
	id: string;
	title: string;
	/** 播放条 / 卡片头部的一句话 */
	hint: string;
	/** 卡片里的两三条叙述 */
	detail: string[];
	/** katex 公式（每行一条） */
	formula: string[];
	startMs: number;
	durationMs: number;
}

export interface MtpProgram {
	phases: MtpPhase[];
	totalMs: number;
}

const PHASE_ORDER: MtpPhaseId[] = ['intro', 'pos', 'main', 'mtp1', 'mtp2', 'loss', 'infer'];

const RAW: Omit<MtpPhase, 'startMs'>[] = [
	{
		id: 'intro',
		title: '0 · 三列 = 三个深度',
		hint: '每列一个头，自下而上：token → Emb → 块 → OutHead → 预测',
		detail: [
			'左列是主模型；右边两列是 MTP-1、MTP-2，各自多三步：拼嵌入、乘投影、过一层 Transformer。',
			'骨架和推理视图完全一样；还没讲到的列是淡色的，按播放会一列一列变实。'
		],
		formula: ['D=2\\ \\text{（示意图）}\\qquad T=7'],
		durationMs: 2000
	},
	{
		id: 'pos',
		title: '1 · 一次前向，同时监督三个位置',
		hint: '固定位置 i=5，三个深度分别预测槽位 6 / 7 / 8',
		detail: [
			'这句话是「投机 解码 让 大模型 推理 更快 生成 。」，位置 5 的 token 是「推理」。',
			'深度 k 在位置 i 上预测槽位 i+k+1：越深看得越远，但能算的位置越少（i ≤ T−k）。'
		],
		formula: ['\\text{slot}_k\\big|_{i=5}=i+k+1\\;\\Rightarrow\\;6,\\ 7,\\ 8'],
		durationMs: 2000
	},
	{
		id: 'main',
		title: '2 · 主模型：h⁰ → P⁰ → 槽位 6',
		hint: '读出 t₅ 的 h⁰，过共享 OutHead 得到槽位 6 的分布',
		detail: [
			`预测「更快」，与真值一致，CE ≈ ${LOSS.main.toFixed(2)}。`,
			'h⁰ 不会用完就扔：它马上要被 MTP-1 拿走当输入。'
		],
		formula: ['P^0_{i+1}=\\mathrm{OutHead}(h^0_i)'],
		durationMs: 2200
	},
	{
		id: 'mtp1',
		title: '3 · MTP-1：两个输入，一个输出',
		hint: '左 RMSNorm 吃 h⁰，右 RMSNorm 吃 Emb(真值 t₆)',
		detail: [
			'拼接成 2d → M₁ 压回 d → TRM₁ → 共享 OutHead → P¹，预测槽位 7。',
			'训练时右半边喂的是**真值** t₆（teacher forcing）；推理视图里这个位置喂的是自己的预测 —— 这就是两张图唯一的差别。'
		],
		formula: [
			"h'^1_i = M_1\\left[\\mathrm{RMSNorm}(h^0_i);\\ \\mathrm{RMSNorm}(\\mathrm{Emb}(t_{i+1}))\\right]",
			'P^1_{i+2}=\\mathrm{OutHead}(h^1_i)'
		],
		durationMs: 2400
	},
	{
		id: 'mtp2',
		title: '4 · MTP-2：再叠一层',
		hint: 'h¹ + Emb(真值 t₇) → P²，预测槽位 8',
		detail: [
			`图中这一格故意标了猜错：预测「${MISS_WORD}」，真值是「。」，CE 跳到 ${LOSS.mtp2.toFixed(2)}。`,
			'越深越远，也越依赖前面几格的判断，所以这一路的损失本来就更大。'
		],
		formula: [
			"h'^2_i = M_2\\left[\\mathrm{RMSNorm}(h^1_i);\\ \\mathrm{RMSNorm}(\\mathrm{Emb}(t_{i+2}))\\right]",
			'P^2_{i+3}=\\mathrm{OutHead}(h^2_i)'
		],
		durationMs: 2400
	},
	{
		id: 'loss',
		title: '5 · 三份 CE 加权求和',
		hint: 'L = L_main + (λ/D)(L¹ + L²)',
		detail: [
			'深度 k 的项只在自己那一段槽位上算；1/D 是归一化，深度数变了总损失量级不变。',
			`${LOSS.main.toFixed(2)} + (0.3/2)×(${LOSS.mtp1.toFixed(2)}+${LOSS.mtp2.toFixed(2)}) ≈ ${totalLoss().toFixed(2)}（这三个 CE 是下面矩阵里真算出来的）。`,
		],
		formula: [
			'\\mathcal{L}=\\mathcal{L}_{\\mathrm{main}}+\\frac{\\lambda}{D}\\sum_{k=1}^{D}\\mathcal{L}^{k}_{\\mathrm{MTP}}',
			`\\approx ${LOSS.main.toFixed(2)}+0.15\\times ${(LOSS.mtp1 + LOSS.mtp2).toFixed(2)}\\approx ${totalLoss().toFixed(2)}`
		],
		durationMs: 2000
	},
	{
		id: 'infer',
		title: '6 · 训练完，这两列可以整块丢掉',
		hint: '推理时 MTP 模块不参与，主模型成本一模一样',
		detail: [
			'留着它才划算：把 MTP 当草稿头，主模型一次前向顺手算完整条候选序列（target），再逐个比草稿（verify），第二个 token 接受率 85%–90%，TPS 约 1.8×。',
			'切到「推理」视图：那里把 target（只算）和 verify（只比）拆成了两段各自的动画。'
		],
		formula: ['\\text{accept}\\approx 85\\%\\text{–}90\\%,\\qquad \\mathrm{TPS}\\approx 1.8\\times'],
		durationMs: 2200
	}
];

export function buildPhases(rows: Omit<MtpPhase, 'startMs'>[]): MtpPhase[] {
	let t = 0;
	return rows.map((p) => {
		const startMs = t;
		t += p.durationMs;
		return { ...p, startMs };
	});
}

export function buildMtpProgram(): MtpProgram {
	const phases = buildPhases(RAW);
	const last = phases[phases.length - 1];
	return { phases, totalMs: last.startMs + last.durationMs };
}

export interface MtpCursor {
	phase: MtpPhase;
	phaseIndex: number;
	/** 当前阶段内的进度 0..1 */
	progress: number;
}

/** 时间 → 游标（与 kernel / parallel 页同一份二分实现，只依赖 startMs / durationMs） */
export function cursorAt(phases: MtpPhase[], timeMs: number): MtpCursor {
	const t = Math.max(0, timeMs);
	let lo = 0;
	let hi = phases.length - 1;
	while (lo < hi) {
		const mid = (lo + hi + 1) >> 1;
		if (phases[mid].startMs <= t + 1e-6) lo = mid;
		else hi = mid - 1;
	}
	const p = phases[lo];
	const progress = p.durationMs > 0 ? Math.min(1, Math.max(0, (t - p.startMs) / p.durationMs)) : 1;
	return { phase: p, phaseIndex: lo, progress };
}

export interface MtpPlayer {
	play(): void;
	pause(): void;
	toggle(): void;
	nextPhase(): void;
	prevPhase(): void;
	seekRatio(r: number): void;
	setSpeed(s: number): void;
	restart(): void;
	destroy(): void;
	readonly totalMs: number;
}

const EPS = 1e-3;

export function createMtpPlayer(
	program: MtpProgram,
	onCursor: (c: MtpCursor) => void,
	onPlayState?: (playing: boolean) => void
): MtpPlayer {
	const phases = program.phases;
	const totalMs = Math.max(1, program.totalMs);
	const total = totalMs / 1000;
	const proxy = { t: 0 };

	const emit = () => {
		const tMs = tl.time() * 1000;
		onCursor(cursorAt(phases, Math.min(totalMs, tMs)));
	};

	const tl = gsap.timeline({ paused: true, onUpdate: emit });
	tl.to(proxy, { t: total, duration: total, ease: 'none' });
	tl.eventCallback('onComplete', () => onPlayState?.(false));

	const atEnd = () => tl.time() >= total - EPS / 1000;
	const cursorNow = () => cursorAt(phases, tl.time() * 1000);

	const seekMs = (ms: number) => {
		tl.pause();
		tl.time(Math.min(totalMs, Math.max(0, ms)) / 1000);
		emit();
	};

	return {
		play() {
			if (atEnd()) {
				tl.time(0);
				emit();
			}
			tl.play();
			onPlayState?.(true);
		},
		pause() {
			tl.pause();
			onPlayState?.(false);
		},
		toggle() {
			if (tl.isActive()) this.pause();
			else this.play();
		},
		nextPhase() {
			const c = cursorNow();
			const next = phases[Math.min(phases.length - 1, c.phaseIndex + 1)];
			seekMs(next.startMs);
		},
		prevPhase() {
			const c = cursorNow();
			if (c.progress > 0.02) seekMs(c.phase.startMs);
			else seekMs(phases[Math.max(0, c.phaseIndex - 1)].startMs);
		},
		seekRatio(r) {
			seekMs(Math.min(1, Math.max(0, r)) * totalMs);
		},
		setSpeed(s) {
			tl.timeScale(s);
		},
		restart() {
			seekMs(0);
		},
		destroy() {
			tl.kill();
		},
		get totalMs() {
			return totalMs;
		}
	};
}

export { PHASE_ORDER, cellsOf, T, D };
