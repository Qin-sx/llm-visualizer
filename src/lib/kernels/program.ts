/**
 * FlashAttention 的**循环程序**：把 `computeFlash()` 里的嵌套循环显式建模，
 * 而不是拍平成"第 N 步"。
 *
 * FA1（默认）：
 *
 *   for j in KV 块:              # 外层
 *     load K_j, V_j              # 每个外层一次
 *     for i in Q 块:             # 内层
 *       if 整块在因果线右侧: skip
 *       load Q_i, Õ_i            # 每个内层重读（FA1 的代价）
 *       S_ij = Q_i K_j^T / √d
 *       if 与因果线相交: mask
 *       m̃ = rowmax(S_ij); m = max(m, m̃)
 *       P̃ = exp(S_ij − m̃)
 *       ℓ̃ = rowsum(P̃)               # 块内行和，独立演一页
 *       m, ℓ, Õ_i ← online update
 *       store Õ_i
 *   O = Õ / ℓ                    # 全部循环结束后一次
 *
 * 时间轴仍是一条线性时间（为了能拖动 / 倒放），但页面状态由 `cursorAt(t)`
 * 回推成 `(kv, q, phase)`，不再用 stepIndex。
 */
import { gsap } from 'gsap';
import type { FlashBlock, FlashCfg, FlashTrace } from './flash';

export type FlashScheduleId = 'fa1' | 'fa2' | 'fa3';

export type FlashPhaseKind =
	| 'intro'
	| 'load-kv'
	| 'skip'
	| 'load-q'
	| 'score'
	| 'mask'
	| 'max'
	| 'exp'
	| 'lsum'
	| 'pv'
	| 'update'
	| 'normalize'
	| 'final';

export interface FlashPhase {
	id: string;
	kind: FlashPhaseKind;
	/** 外层循环轴（FA1 = kv，FA2 = q） */
	outer: 'kv' | 'q';
	outerIndex: number;
	/** 内层循环下标；load-k / load-v / normalize / final 为 null */
	innerIndex: number | null;
	q: number | null;
	kv: number | null;
	blockIndex: number | null;
	startMs: number;
	durationMs: number;
}

export interface FlashIteration {
	q: number;
	kv: number;
	skipped: boolean;
	startMs: number;
}

export interface FlashIoFa1 {
	naive: number;
	flash: number;
	ratio: number;
	parts: { label: string; naive: number; flash: number }[];
	projected: { n: number; d: number; bc: number; ratio: number };
	demo: { n: number; d: number; bc: number };
}

export interface FlashProgram {
	schedule: FlashScheduleId;
	cfg: FlashCfg;
	phases: FlashPhase[];
	/** 每个内层迭代（Q 块）的起点；FA1 的顺序是 KV 外层、Q 内层 */
	iterations: FlashIteration[];
	/** 每个外层（KV 块）的起点，含 load-k */
	outerStarts: number[];
	totalMs: number;
	/** 跳过的 (q,kv) 与需要 mask 的 (q,kv)，key = `${q}:${kv}` */
	skipped: Set<string>;
	masked: Set<string>;
	processed: Set<string>;
	io: FlashIoFa1;
}

export interface FlashCursor {
	phase: FlashPhase;
	phaseIndex: number;
	/** 当前阶段内的进度 0..1 */
	progress: number;
	q: number | null;
	kv: number | null;
	outerIndex: number;
	innerIndex: number | null;
}

// ── 时长（显式，和 step 数量无关）──────────────────────────
const MS = {
	intro: 1200,
	load: 700,
	skip: 250,
	maskMin: 900,
	maxMin: 900,
	normalize: 2400,
	final: 1400
} as const;

function scoreMs(b: FlashBlock): number {
	return Math.max(1200, (b.q1 - b.q0) * (b.k1 - b.k0) * 90);
}
function updateMs(b: FlashBlock): number {
	// 三段：旧项乘 e、新项乘 e、相加；4×8 时约 3.8s
	return Math.min(6000, Math.max(3600, (b.q1 - b.q0) * (b.k1 - b.k0) * 120));
}
function maskMs(b: FlashBlock): number {
	return Math.max(MS.maskMin, (b.q1 - b.q0) * (b.k1 - b.k0) * 70);
}
/** 求行最大值：按行推进，至少 1200ms（4 行时每行 300ms） */
function maxMs(b: FlashBlock): number {
	return Math.max(1200, (b.q1 - b.q0) * 300);
}
/** S−m̃ 与 exp 两段动画（mask 已在上一阶段完成），至少 2400ms */
function expMs(b: FlashBlock): number {
	return Math.max(2400, (b.q1 - b.q0) * (b.k1 - b.k0) * 120);
}
/**
 * ℓ̃ = rowsum(P̃)：逐列累加，每列一个节拍。
 *
 * 和求行最大值（max）对称：那边一行一个数、按行推进，这边**一列加一次**、
 * 每行各攒一个和。4 列时至少 1600ms（每列 400ms），8 列时 2560ms。
 */
function lsumMs(b: FlashBlock): number {
	const cols = b.k1 - b.k0;
	return Math.max(1600, cols * 320);
}
/** P̃V_j = P̃·V_j */
function pvMs(b: FlashBlock): number {
	const cells = (b.q1 - b.q0) * (b.k1 - b.k0) + (b.q1 - b.q0) * (b.OOld[0]?.length ?? 0);
	return Math.min(4000, Math.max(2400, cells * 50));
}

const key = (q: number, kv: number) => `${q}:${kv}`;

function needsMask(b: FlashBlock): boolean {
	return b.mask.some((row) => row.some((v) => v === 0));
}

// ── IO：FA1 的账本 ────────────────────────────────────────
/**
 * FA1 的 HBM 元素数：
 *   K/V 每个外层块读一次：2Nd
 *   每个内层迭代读 Q、读 Õ、写 Õ：3Nd，共 T_c 次：3Nd·T_c
 *   最后归一化读 Õ、写 O：2Nd
 * 合计 4Nd + 3Nd·T_c。序列短时它可能比标准注意力还差——这正是 FA2 重排循环的动机。
 */
export function flashIoFa1(trace: FlashTrace): FlashIoFa1 {
	const { N, d } = trace.cfg;
	const tc = trace.kvBlocks.length;
	const naive = 4 * N * N + 4 * N * d;
	const flash = 4 * N * d + 3 * N * d * tc;
	const pn = 8192;
	const pd = 128;
	const pbc = 128;
	const projected =
		(4 * pn * pn + 4 * pn * pd) / (4 * pn * pd + 3 * pn * pd * (pn / pbc));
	return {
		naive,
		flash,
		ratio: naive / flash,
		parts: [
			{ label: 'S / P 的 HBM 往返', naive: 4 * N * N, flash: 0 },
			{ label: 'K / V 读取（每个外层一次）', naive: 2 * N * d, flash: 2 * N * d },
			{ label: 'Q / Õ 的读写（每个内层一次）', naive: 2 * N * d, flash: 3 * N * d * tc },
			{ label: '最终 O 归一化', naive: 0, flash: 2 * N * d }
		],
		projected: { n: pn, d: pd, bc: pbc, ratio: projected },
		demo: { n: N, d, bc: trace.cfg.Bc }
	};
}

// ── 构建 FA1 程序 ─────────────────────────────────────────
function buildFa1(trace: FlashTrace): FlashProgram {
	const cfg = trace.cfg;
	const phases: FlashPhase[] = [];
	const skipped = new Set(trace.skipped.map((s) => key(s.i, s.j)));
	const processed = new Set(trace.blocks.map((b) => key(b.i, b.j)));
	const masked = new Set<string>();
	const iterations: FlashIteration[] = [];
	const outerStarts: number[] = [];

	const push = (p: Omit<FlashPhase, 'startMs'>) => {
		phases.push({ ...p, startMs: 0 });
	};

	push({
		id: 'intro',
		kind: 'intro',
		outer: 'kv',
		outerIndex: 0,
		innerIndex: null,
		q: null,
		kv: null,
		blockIndex: null,
		durationMs: MS.intro
	});

	for (const kb of trace.kvBlocks) {
		const j = kb.index;
		const outerStart = phases.length;
		outerStarts.push(outerStart);
		const base = { outer: 'kv' as const, outerIndex: j };

		push({
			id: `load-kv-${j}`,
			kind: 'load-kv',
			...base,
			innerIndex: null,
			q: null,
			kv: j,
			blockIndex: null,
			durationMs: MS.load
		});

		for (const qb of trace.qBlocks) {
			const i = qb.index;
			const k = key(i, j);
			const b = trace.blocks.find((x) => x.i === i && x.j === j);

			if (!b) {
				// 整块在因果线右侧：不读、不算
				push({
					id: `skip-${j}-${i}`,
					kind: 'skip',
					...base,
					innerIndex: i,
					q: i,
					kv: j,
					blockIndex: null,
					durationMs: MS.skip
				});
				iterations.push({ q: i, kv: j, skipped: true, startMs: 0 });
				continue;
			}

			const innerBase = { ...base, innerIndex: i, q: i, kv: j, blockIndex: b.index };

			push({
				id: `load-q-${j}-${i}`,
				kind: 'load-q',
				...innerBase,
				durationMs: MS.load
			});
			iterations.push({ q: i, kv: j, skipped: false, startMs: 0 });
			push({
				id: `score-${j}-${i}`,
				kind: 'score',
				...innerBase,
				durationMs: scoreMs(b)
			});
			if (needsMask(b)) {
				masked.add(k);
				push({
					id: `mask-${j}-${i}`,
					kind: 'mask',
					...innerBase,
					durationMs: maskMs(b)
				});
			}
			push({
				id: `max-${j}-${i}`,
				kind: 'max',
				...innerBase,
				durationMs: maxMs(b)
			});
			push({
				id: `exp-${j}-${i}`,
				kind: 'exp',
				...innerBase,
				durationMs: expMs(b)
			});
			push({
				id: `lsum-${j}-${i}`,
				kind: 'lsum',
				...innerBase,
				durationMs: lsumMs(b)
			});
			push({
				id: `pv-${j}-${i}`,
				kind: 'pv',
				...innerBase,
				durationMs: pvMs(b)
			});
			push({
				id: `update-${j}-${i}`,
				kind: 'update',
				...innerBase,
				durationMs: updateMs(b)
			});
		}
	}

	push({
		id: 'normalize',
		kind: 'normalize',
		outer: 'kv',
		outerIndex: trace.kvBlocks.length - 1,
		innerIndex: null,
		q: null,
		kv: null,
		blockIndex: null,
		durationMs: MS.normalize
	});
	push({
		id: 'final',
		kind: 'final',
		outer: 'kv',
		outerIndex: trace.kvBlocks.length - 1,
		innerIndex: null,
		q: null,
		kv: null,
		blockIndex: null,
		durationMs: MS.final
	});

	// 时间轴：首尾相接
	let t = 0;
	for (const p of phases) {
		p.startMs = t;
		t += p.durationMs;
	}

	// 回填每个内层迭代的起点（该迭代的第一个 phase）
	const firstPhaseOf = (q: number, kv: number) =>
		phases.find((p) => p.q === q && p.kv === kv && (p.kind === 'load-q' || p.kind === 'skip'));
	for (const it of iterations) it.startMs = firstPhaseOf(it.q, it.kv)?.startMs ?? 0;

	// outerStarts 是 phases 下标；页面用不到，保留给未来 FA2 的循环索引
	void outerStarts;

	return {
		schedule: 'fa1',
		cfg,
		phases,
		iterations,
		outerStarts,
		totalMs: t,
		skipped,
		masked,
		processed,
		io: flashIoFa1(trace)
	};
}

// ── 调度注册表：FA2 / FA3 先留接口 ────────────────────────
export interface FlashSchedule {
	id: FlashScheduleId;
	name: string;
	outer: 'kv' | 'q';
	implemented: boolean;
	build(trace: FlashTrace): FlashProgram;
}

export const FLASH_SCHEDULES: Record<FlashScheduleId, FlashSchedule> = {
	fa1: {
		id: 'fa1',
		name: 'FlashAttention-1（KV 外层 / Q 内层）',
		outer: 'kv',
		implemented: true,
		build: buildFa1
	},
	fa2: {
		id: 'fa2',
		name: 'FlashAttention-2（Q 外层 / KV 内层）',
		outer: 'q',
		implemented: false,
		build() {
			throw new Error('[kernel] FA2 调度接口已预留，尚未实现');
		}
	},
	fa3: {
		id: 'fa3',
		name: 'FlashAttention-3（Hopper：warp specialization / TMA）',
		outer: 'q',
		implemented: false,
		build() {
			throw new Error('[kernel] FA3 调度接口已预留，尚未实现');
		}
	}
};

export function buildFlashProgram(trace: FlashTrace, id: FlashScheduleId = 'fa1'): FlashProgram {
	const s = FLASH_SCHEDULES[id];
	if (!s.implemented) throw new Error(`[kernel] 调度 ${id} 尚未实现`);
	return s.build(trace);
}

// ── 时间 → 游标 ───────────────────────────────────────────
export function cursorAt(phases: FlashPhase[], timeMs: number): FlashCursor {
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
	return {
		phase: p,
		phaseIndex: lo,
		progress,
		q: p.q,
		kv: p.kv,
		outerIndex: p.outerIndex,
		innerIndex: p.innerIndex
	};
}

// ── 播放器：线性时间 + 循环游标 ──────────────────────────
export interface ProgramPlayer {
	play(): void;
	pause(): void;
	toggle(): void;
	nextPhase(): void;
	prevPhase(): void;
	nextKV(): void;
	nextQ(): void;
	/** 重播当前“阶段”＝本块 load-q → update（阶段会依次变化） */
	replayStage(): void;
	/** 重播当前“页”＝当前阶段卡片：只播当前阶段，不切换阶段 */
	replayPage(): void;
	seekBlock(q: number, kv: number): void;
	seekPhase(q: number, kv: number, kind: FlashPhaseKind): void;
	seekTime(ms: number): void;
	seekRatio(r: number): void;
	setSpeed(s: number): void;
	restart(): void;
	destroy(): void;
	readonly totalMs: number;
}

const EPS = 1e-3; // ms

export function createProgramPlayer(
	program: FlashProgram,
	onCursor: (c: FlashCursor) => void,
	onPlayState?: (playing: boolean) => void
): ProgramPlayer {
	const phases = program.phases;
	const totalMs = Math.max(1, program.totalMs);
	const total = totalMs / 1000;
	const proxy = { t: 0 };
	/** 播到这个时刻就自动暂停（replayStage / replayPage） */
	let stopAt: number | null = null;

	const emit = () => {
		const tMs = tl.time() * 1000;
		if (stopAt !== null && tl.isActive() && tMs >= stopAt) {
			const end = stopAt;
			stopAt = null;
			tl.pause();
			// 钳回停在**当前阶段/本页的末尾**，而不是下一阶段的开头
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

	const play = () => {
		stopAt = null;
		if (atEnd()) {
			tl.time(0);
			emit();
		}
		tl.play();
		onPlayState?.(true);
	};

	const pause = () => {
		stopAt = null;
		tl.pause();
		onPlayState?.(false);
	};

	/** 从 startMs 播到 endMs（不含末端，留 1ms 以免跨进下一阶段） */
	const playRange = (startMs: number, endMs: number) => {
		stopAt = Math.max(startMs + 1, endMs - 1);
		tl.time(startMs / 1000);
		emit();
		tl.play();
		onPlayState?.(true);
	};

	const cursorNow = () => cursorAt(phases, tl.time() * 1000);

	const seekMs = (ms: number) => {
		stopAt = null;
		tl.pause();
		tl.time(Math.min(totalMs, Math.max(0, ms)) / 1000);
	};

	const phaseAt = (q: number, kv: number, kind: FlashPhaseKind) =>
		phases.find((p) => p.q === q && p.kv === kv && p.kind === kind);

	const iterationOf = (q: number, kv: number) =>
		program.iterations.findIndex((it) => it.q === q && it.kv === kv);

	return {
		play,
		pause,
		toggle() {
			if (tl.isActive()) pause();
			else play();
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
		nextKV() {
			const c = cursorNow();
			// intro 的 outerIndex 只是占位：从总览点“下一个 KV”应去第一个外层
			const next =
				c.phase.kind === 'intro'
					? phases.find((p) => p.kind === 'load-kv')
					: phases.find((p) => p.outerIndex > c.outerIndex && p.kind === 'load-kv');
			seekMs(next ? next.startMs : totalMs);
		},
		nextQ() {
			const c = cursorNow();
			const idx = c.q !== null && c.kv !== null ? iterationOf(c.q, c.kv) : -1;
			// 当前在 load-kv（还没进内层）：跳到本外层的第一个内层迭代
			if (idx < 0) {
				const first = program.iterations.find((it) => it.kv === c.outerIndex);
				if (first) seekMs(first.startMs);
				else seekMs(totalMs);
				return;
			}
			const next = program.iterations.slice(idx + 1).find((it) => it.kv === c.outerIndex);
			seekMs(next ? next.startMs : totalMs);
		},
		replayStage() {
			const c = cursorNow();
			// 外层 load-kv：本阶段 = load-kv + 该外层第一个内层块（不是只播 load-kv 这一页）
			if (c.phase.kind === 'load-kv') {
				const first = program.iterations.find((it) => it.kv === c.outerIndex);
				if (first) {
					const own = phases.filter((x) => x.q === first.q && x.kv === first.kv);
					const last = own[own.length - 1];
					if (last) {
						playRange(c.phase.startMs, last.startMs + last.durationMs);
						return;
					}
				}
			}
			// 内层：本阶段 = 当前 Q×KV 块
			if (c.q !== null && c.kv !== null) {
				const own = phases.filter((x) => x.q === c.q && x.kv === c.kv);
				const last = own[own.length - 1];
				if (last) {
					playRange(own[0].startMs, last.startMs + last.durationMs);
					return;
				}
			}
			// intro / normalize / final：退化为当前阶段
			playRange(c.phase.startMs, c.phase.startMs + c.phase.durationMs);
		},
		replayPage() {
			// “本页”= 当前阶段这张卡片：只播当前阶段，不切换阶段
			const c = cursorNow();
			playRange(c.phase.startMs, c.phase.startMs + c.phase.durationMs);
		},
		seekBlock(q, kv) {
			const it = program.iterations.find((x) => x.q === q && x.kv === kv);
			seekMs(it ? it.startMs : 0);
		},
		seekPhase(q, kv, kind) {
			const p = phaseAt(q, kv, kind);
			if (p) seekMs(p.startMs);
		},
		seekTime(ms) {
			seekMs(ms);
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
		},
		destroy() {
			tl.kill();
		},
		get totalMs() {
			return totalMs;
		}
	};
}
