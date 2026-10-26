/**
 * 并行机制的播放器：一条线性时间轴 + 页游标。
 *
 * 和内核页的 `createProgramPlayer` 是同一套做法（gsap 只负责推进时间，页面状态由
 * `cursorAt()` 反推），但这里没有 Q×KV 二维循环，所以接口更小：
 * 播放 / 暂停 / 上一页 / 下一页 / 重播本页 / 拖到比例 / 设速度。
 */
import { gsap } from 'gsap';
import { cursorAt, type ParallelCursor, type ParallelPhase, type ParallelProgram } from './program';

export interface ParallelPlayer {
	play(): void;
	pause(): void;
	toggle(): void;
	nextPhase(): void;
	prevPhase(): void;
	replayPage(): void;
	seekPhase(id: ParallelPhase['id']): void;
	seekRatio(r: number): void;
	setSpeed(s: number): void;
	restart(): void;
	destroy(): void;
	readonly totalMs: number;
}

const EPS = 1e-3;

export function createParallelPlayer(
	program: ParallelProgram,
	onCursor: (c: ParallelCursor) => void,
	onPlayState?: (playing: boolean) => void
): ParallelPlayer {
	const phases = program.phases;
	const totalMs = Math.max(1, program.totalMs);
	const total = totalMs / 1000;
	const proxy = { t: 0 };
	let stopAt: number | null = null;

	const emit = () => {
		const tMs = tl.time() * 1000;
		if (stopAt !== null && tl.isActive() && tMs >= stopAt) {
			const end = stopAt;
			stopAt = null;
			tl.pause();
			const at = Math.max(0, end - 1);
			tl.time(at / 1000);
			onCursor(cursorAt(phases, at));
			onPlayState?.(false);
			return;
		}
		onCursor(cursorAt(phases, Math.min(totalMs, tMs)));
	};

	const tl = gsap.timeline({ paused: true, onUpdate: emit });
	tl.to(proxy, { t: total, duration: total, ease: 'none' });
	tl.eventCallback('onComplete', () => onPlayState?.(false));

	const atEnd = () => tl.time() >= total - EPS / 1000;
	const cursorNow = () => cursorAt(phases, tl.time() * 1000);

	const seekMs = (ms: number) => {
		stopAt = null;
		tl.pause();
		tl.time(Math.min(totalMs, Math.max(0, ms)) / 1000);
		emit();
	};

	const playRange = (startMs: number, endMs: number) => {
		stopAt = Math.max(startMs + 1, endMs - 1);
		tl.time(startMs / 1000);
		emit();
		tl.play();
		onPlayState?.(true);
	};

	return {
		play() {
			stopAt = null;
			if (atEnd()) {
				tl.time(0);
				emit();
			}
			tl.play();
			onPlayState?.(true);
		},
		pause() {
			stopAt = null;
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
		replayPage() {
			const c = cursorNow();
			playRange(c.phase.startMs, c.phase.startMs + c.phase.durationMs);
		},
		seekPhase(id) {
			const p = phases.find((x) => x.id === id);
			if (p) seekMs(p.startMs);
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
