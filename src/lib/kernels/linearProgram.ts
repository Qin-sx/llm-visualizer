/**
 * 对比页的时间轴：MHA / Linear / GDN **各一条**线性时间，各自独立播放。
 *
 * MHA 与 Linear 是**矩阵形式的一段链**（全部可见、阶段只改揭示进度），
 * GDN 是**带 α 衰减的递推形式**（逐 token：衰减 S̃ → 写 W → 累加 S → 读 y）：
 * MHA 侧 dot → scale → softmax → av；Linear 侧 phi → kv → qy（乘法顺序与 MHA 相反、
 * softmax 换成核函数 φ）；GDN 侧 update → read（φ 核递推 + α 遗忘门）。
 * 时长按每阶段**动画工作量**算（格数 × 每格毫秒），三个程序刻意不对称——MHA 的
 * 中间量是 N×N（随行变长），Linear / GDN 是 d×d（恒定）。
 */
import { gsap } from 'gsap';
import { MIN_PHASE_MS, MS_PER_CELL } from '$lib/core/steps';
import type { LinearTrace } from './linear';

export type MhaPhaseId = 'dot' | 'scale' | 'softmax' | 'av';
export type LinearPhaseId = 'phi' | 'kv' | 'qy';
export type GdnPhaseId = 'update' | 'read';
export type LinearPhaseIdAll = MhaPhaseId | LinearPhaseId | GdnPhaseId;

export interface LinearPhase {
	id: LinearPhaseIdAll;
	title: string;
	/** 页内一句话结论（播放条 / 卡片头部提示用） */
	hint: string;
	startMs: number;
	durationMs: number;
}

export interface LinearProgram {
	kind: 'mha' | 'linear' | 'gdn';
	phases: LinearPhase[];
	totalMs: number;
}

export interface LinearCursor {
	phase: LinearPhase;
	phaseIndex: number;
	/** 当前阶段内的进度 0..1 */
	progress: number;
}

/** 至少 `MIN_PHASE_MS`，否则小矩阵一闪而过 */
function ms(cells: number, perCell = MS_PER_CELL): number {
	return Math.max(MIN_PHASE_MS, Math.round(cells * perCell));
}

function buildPhases(rows: Omit<LinearPhase, 'startMs'>[]): LinearPhase[] {
	let t = 0;
	return rows.map((p) => {
		const startMs = t;
		t += p.durationMs;
		return { ...p, startMs };
	});
}

/** MHA 侧：dot → scale → softmax → av，4 阶段（S 拆成点积 + 缩放两步） */
export function buildMhaProgram(trace: LinearTrace): LinearProgram {
	const N = trace.cfg.N;
	const d = trace.cfg.d;
	const total = N * N; // S 的格数
	const phases = buildPhases([
		{
			id: 'dot',
			title: 'Q·Kᵀ（点积）',
			hint: `逐行 × 逐列 → 逐项求和，先不缩放；第 t 行要重扫 t+1 个历史 token`,
			durationMs: ms(total, 90)
		},
		{
			id: 'scale',
			title: '× 1/√d → S',
			hint: `每个分数除以 √${d} = ${(1 / Math.sqrt(d)).toFixed(2)}；因果上三角为 ∅`,
			durationMs: ms(total, 55)
		},
		{
			id: 'softmax',
			title: '行 softmax → P',
			hint: `逐行归一化，输出是 V 的凸组合（掩码位置为 ∅）`,
			durationMs: ms(total, 55)
		},
		{
			id: 'av',
			title: 'P·V → O',
			hint: `加权读取历史 V，得到第 t 个输出行`,
			durationMs: ms(N * d, 55)
		}
	]);
	return { kind: 'mha', phases, totalMs: phases[phases.length - 1].startMs + phases[phases.length - 1].durationMs };
}

/** Linear 侧：phi → kv → qy，3 阶段（先过核函数，再先乘 KV、再乘 Q） */
export function buildLinearProgram(trace: LinearTrace): LinearProgram {
	const N = trace.cfg.N;
	const d = trace.cfg.d;
	const phases = buildPhases([
		{
			id: 'phi',
			title: 'φ：softmax → 核函数',
			hint: `Q、K 过核函数 φ（identity / elu+1），V 不变`,
			durationMs: ms(N * d * 2, 55)
		},
		{
			id: 'kv',
			title: 'φ(K)ᵀ·V → Y',
			hint: `乘法顺序变了：先乘 KV（MHA 是先 Q·Kᵀ）；Y 是 ${d}×${d} = ${d * d} 格，恒定`,
			durationMs: ms(N * d * d, 55)
		},
		{
			id: 'qy',
			title: 'φ(Q)·Y → O',
			hint: `再乘 φ(Q)；softmax 已被核函数 φ 替换`,
			durationMs: ms(N * d, 90)
		}
	]);
	return { kind: 'linear', phases, totalMs: phases[phases.length - 1].startMs + phases[phases.length - 1].durationMs };
}

/** GDN（只带 α 衰减的 φ 核递推）：update → read，2 阶段（逐 token：衰减 → 写 → 累加，再读取） */
export function buildGdnProgram(trace: LinearTrace): LinearProgram {
	const N = trace.cfg.N;
	const d = trace.cfg.d;
	const phases = buildPhases([
		{
			id: 'update',
			title: 'S_t ← α·S_{t-1} + φ(k_t)v_tᵀ',
			hint: `分四段：φ(Q) → φ(K)ᵀ → V 三个扫框动画分开加载输入，再逐 token 走状态链 S̃ → W → S（q4 占 50%，慢放；×α 时 α 向量亮行）；α 是遗忘门`,
			durationMs: ms(N * d * d * 8, 55)
		},
		{
			id: 'read',
			title: 'y_t = φ(q_t)ᵀS_t',
			hint: `用更新后的状态读输出`,
			durationMs: ms(N * d, 90)
		}
	]);
	return { kind: 'gdn', phases, totalMs: phases[phases.length - 1].startMs + phases[phases.length - 1].durationMs };
}

// ── 时间 → 游标（与并行页同一份实现，只依赖 startMs / durationMs）────────
export function cursorAt(phases: LinearPhase[], timeMs: number): LinearCursor {
	const t = Math.max(0, timeMs);
	let lo = 0;
	let hi = phases.length - 1;
	while (lo < hi) {
		const mid = (lo + hi + 1) >> 1;
		if (phases[mid].startMs <= t + 1e-6) lo = mid;
		else hi = mid - 1;
	}
	const p = phases[lo];
	const progress =
		p.durationMs > 0 ? Math.min(1, Math.max(0, (t - p.startMs) / p.durationMs)) : 1;
	return { phase: p, phaseIndex: lo, progress };
}

// ── 播放器：每条播放条一个实例，互不影响 ─────────────────────────
export interface LinearPlayer {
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

export function createLinearPlayer(
	program: LinearProgram,
	onCursor: (c: LinearCursor) => void,
	onPlayState?: (playing: boolean) => void
): LinearPlayer {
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
			tl.pause();
			tl.timeScale(1);
			tl.time(0);
			emit();
			onPlayState?.(false);
		},
		destroy() {
			tl.kill();
		},
		get totalMs() {
			return totalMs;
		}
	};
}
