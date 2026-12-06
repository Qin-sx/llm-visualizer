/**
 * 投机解码页的播放核心：一串阶段（时刻表）+ 一个可 seek 的播放器。
 *
 * 阶段内容由 `lineage.ts` 与它们各自的 `buildXxxProgram()` 生产；这里只管
 * 「怎么排时间」「某时刻落在哪一段」「播放/暂停/拖动」。
 */
import { gsap } from 'gsap';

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

export function buildPhases(rows: Omit<MtpPhase, 'startMs'>[]): MtpPhase[] {
	let t = 0;
	return rows.map((p) => {
		const startMs = t;
		t += p.durationMs;
		return { ...p, startMs };
	});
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
