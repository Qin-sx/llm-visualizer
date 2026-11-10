/**
 * 并行机制（TP）的「总图」
 *
 *   ┌─ Y = f(X) ───────────────────────────┐  ┌─ Z = g(Y·B) ──────────────┐
 *   │  X → ▮f ─┬→ X → Q K V → ⊗ → Softmax   │  │  Y₀·W_O[0] → Z₀ ─┐        │
 *   │          │        ↘ ⊗ → Y₀           │  │  Y₁·W_O[1] → Z₁ ─┴→ ▮g → O │
 *   │          └→ …（第二条 lane 同法）      │  └───────────────────────────┘
 *   │            Q = [Q₀, Q₁]              │        B = [B₀ ; B₁]
 *   └──────────────────────────────────────┘
 *
 * 左边一个虚线框 = **列并行**：权重按列切开，每张卡拿自己那一列，先算出一个中间结果；
 * 右边一个虚线框 = **行并行**：中间结果再乘自己那一行块，竖条 g 把部分和加起来。
 * 竖条 f / g、黄（输入）/ 青（中间张量）/ 绿（结果）/ 粉（算子）这套画法和配色都照论文来，
 * 读者拿论文对着看就行。
 *
 * 每个框挂着 `picks`（= `ParallelPhase.id`）：播到某一步，两张卡上对应的框一起亮。
 * 图本身不响应点击——这一页只有一个动画流程，入口就是底部播放条。
 *
 * 坐标是手调的设计稿坐标（逻辑 1180×~450）。改坐标后跑 `npm run verify`：
 * 它检查框重叠、标题撑出框、连线接不到框边、折点落在框里、以及每个阶段都被某个框点亮。
 */
import type { PosterEdge, PosterGroup, PosterNode, PosterSpec } from '../types';
import type { ParallelCfg, TpSize } from '$lib/parallel/config';
import type { ParallelKind, ParallelPhaseId } from '$lib/parallel/program';

const W = 1180;
/** 两个虚框的顶：上面要留出海报标题 + 副标题 */
const GROUP_Y = 96;
const LEFT_X = 20;
const LEFT_W = 558;
const RIGHT_X = LEFT_X + LEFT_W + 16;
const RIGHT_W = W - 20 - RIGHT_X;

/** 一条 lane 的高度半径：X 到 Q/K/V 的上下沿，竖条 f / g 也按这个范围画 */
const LANE_HALF = 46;
const CARD_H = 26;

const SUB = ['₀', '₁', '₂', '₃'];
const sub = (r: number) => SUB[r] ?? String(r);

type Box = PosterNode & { pick: ParallelPhaseId };

export interface ParallelPosterInput {
	kind: ParallelKind;
	tp: TpSize;
	cfg: ParallelCfg;
}

export function buildParallelPoster({ kind, tp, cfg }: ParallelPosterInput): PosterSpec {
	const moe = kind === 'moe';
	/** MoE 的阶段 id 全都带 moe- 前缀，picks 写错会让「图跟着动画亮」静默失效 */
	const splitId: ParallelPhaseId = moe ? 'moe-split' : 'shard';
	const arId: ParallelPhaseId = moe ? 'moe-all-reduce' : 'all-reduce';
	const outId: ParallelPhaseId = moe ? 'moe-combine' : 'all-reduce';

	/** lane 的竖直中线：TP=2 上下两条，TP=1 只有中间一条 */
	const cy = tp === 2 ? [190, 310] : [218];
	const laneTop = cy[0] - LANE_HALF;
	const laneBottom = cy[cy.length - 1] + LANE_HALF;
	const CENTER = (laneTop + laneBottom) / 2;
	const groupH = laneBottom + 34 - GROUP_Y;
	const H = GROUP_Y + groupH + 60;

	const box = (b: Omit<Box, 'picks' | 'center'>): Box => ({
		...b,
		picks: [b.pick],
		center: true
	});

	const nodes: PosterNode[] = [
		box({ id: 'x', pick: splitId, title: 'X', x: 34, y: CENTER - 28, w: 60, h: 56, tone: 'in', fontSize: 15 }),
		box({ id: 'f', pick: splitId, title: 'f', x: 104, y: laneTop, w: 34, h: laneBottom - laneTop, tone: 'bar', fontSize: 19 }),
		box({ id: 'g', pick: arId, title: 'g', x: 884, y: laneTop, w: 34, h: laneBottom - laneTop, tone: 'bar', fontSize: 19 }),
		box({
			id: 'out',
			pick: outId,
			title: moe ? 'y' : 'Y',
			sub: tp === 1 ? (moe ? '门控 + 共享专家' : '单卡，无需相加') : moe ? '门控 + 共享专家' : '与单卡逐位相同',
			x: 942,
			y: CENTER - 32,
			w: 158,
			h: 64,
			tone: 'out',
			fontSize: 14
		})
	];

	const edges: PosterEdge[] = [{ from: 'x', to: 'f', fromSide: 'r', toSide: 'l', arrow: true }];

	cy.forEach((c, r) => {
		const k = sub(r);
		/** 右框那一行的中线：Attention 的主链在 c-17，MoE 就在 c */
		const rowC = moe ? c : c - 17;

		// 竖条 f → 本 lane 的 X：先横一小段，再拐进这一行
		edges.push({
			points: [
				[138, CENTER],
				[145, CENTER],
				[145, c],
				[152, c]
			],
			arrow: true
		});

		const lane: Box[] = moe
			? [
					box({ id: `r${r}-0`, pick: splitId, title: 'X', x: 152, y: c - 30, w: 60, h: 60, tone: 'in', fontSize: 14 }),
					box({ id: `r${r}-1`, pick: 'moe-up', title: `U${k} = X·W_up[${r}]`, x: 228, y: c - 22, w: 150, h: 44, tone: 'tensor', fontSize: 10.5 }),
					box({ id: `r${r}-2`, pick: 'moe-act', title: 'SiLU', x: 392, y: c - 22, w: 76, h: 44, tone: 'op', fontSize: 11 }),
					box({ id: `r${r}-3`, pick: 'moe-act', title: `H${k}`, x: 482, y: c - 22, w: 74, h: 44, tone: 'out', fontSize: 11 })
				]
			: [
					box({ id: `r${r}-0`, pick: splitId, title: 'X', x: 152, y: c - 30, w: 60, h: 60, tone: 'in', fontSize: 14 }),
					box({ id: `r${r}-1`, pick: 'local-qkv', title: `Q${k}`, x: 224, y: c - 46, w: 80, h: CARD_H, tone: 'tensor', fontSize: 11 }),
					box({ id: `r${r}-2`, pick: 'local-qkv', title: `K${k}`, x: 224, y: c - 13, w: 80, h: CARD_H, tone: 'tensor', fontSize: 11 }),
					box({ id: `r${r}-3`, pick: 'local-qkv', title: `V${k}`, x: 224, y: c + 20, w: 80, h: CARD_H, tone: 'tensor', fontSize: 11 }),
					box({ id: `r${r}-4`, pick: 'local-attn', title: '⊗', x: 318, y: c - 30, w: 26, h: CARD_H, tone: 'white', fontSize: 13 }),
					box({ id: `r${r}-5`, pick: 'softmax', title: 'Softmax', x: 356, y: c - 30, w: 92, h: CARD_H, tone: 'op', fontSize: 11 }),
					box({ id: `r${r}-6`, pick: 'av', title: '⊗', x: 460, y: c - 30, w: 26, h: CARD_H, tone: 'white', fontSize: 13 }),
					box({ id: `r${r}-7`, pick: 'av', title: `Y${k}`, x: 498, y: c - 30, w: 60, h: CARD_H, tone: 'out', fontSize: 11 })
				];

		// 右框那一行：中间结果 × 行块 = 部分和
		lane.push(
			box({
				id: `b${r}`,
				pick: moe ? 'moe-down' : 'partial-o',
				title: moe ? `H${k}·W_down[${r}]` : `Y${k}·W_O[${r}]`,
				sub: tp === 1 ? '本卡就是全部' : '部分和',
				x: 612,
				y: rowC - 16,
				w: 150,
				h: 32,
				tone: 'tensor',
				fontSize: 10.5
			}),
			box({
				id: `z${r}`,
				pick: moe ? 'moe-down' : 'partial-o',
				title: `Z${k}`,
				x: 776,
				y: rowC - 16,
				w: 90,
				h: 32,
				tone: 'out',
				fontSize: 11
			})
		);

		nodes.push(...lane);

		// ── 连线 ────────────────────────────────────────────
		if (moe) {
			edges.push(
				{ from: `r${r}-0`, to: `r${r}-1`, fromSide: 'r', toSide: 'l', arrow: true },
				{ from: `r${r}-1`, to: `r${r}-2`, fromSide: 'r', toSide: 'l', arrow: true },
				{ from: `r${r}-2`, to: `r${r}-3`, fromSide: 'r', toSide: 'l', arrow: true }
			);
		} else {
			edges.push(
				// 本卡的 X 一分为三，喂给 Q / K / V
				{ points: [[212, c], [217, c], [217, c - 33], [224, c - 33]], arrow: true },
				{ from: `r${r}-0`, to: `r${r}-2`, fromSide: 'r', toSide: 'l', arrow: true },
				{ points: [[212, c], [220, c], [220, c + 33], [224, c + 33]], arrow: true },
				// Q、K → ⊗（点积）→ Softmax → ⊗（乘 V）
				{ points: [[304, c - 33], [311, c - 33], [311, c - 21], [318, c - 21]], arrow: true },
				{ points: [[304, c], [311, c], [311, c - 13], [318, c - 13]], arrow: true },
				{ from: `r${r}-4`, to: `r${r}-5`, fromSide: 'r', toSide: 'l', arrow: true },
				{ from: `r${r}-5`, to: `r${r}-6`, fromSide: 'r', toSide: 'l', arrow: true },
				// V 从下面绕上来，和概率相乘
				{ points: [[304, c + 33], [472, c + 33], [472, c - 4]], arrow: true },
				{ from: `r${r}-6`, to: `r${r}-7`, fromSide: 'r', toSide: 'l', arrow: true }
			);
		}

		// 左框的出口 → 右框的部分和卡（跨过虚线，正是"行并行拿到的输入"）
		edges.push({ from: `r${r}-${moe ? 3 : 7}`, to: `b${r}`, fromSide: 'r', toSide: 'l', arrow: true });
		edges.push({ from: `b${r}`, to: `z${r}`, fromSide: 'r', toSide: 'l', arrow: true });
		// 部分和 → 竖条 g
		edges.push({
			points: [
				[866, rowC],
				[875, rowC],
				[875, CENTER],
				[884, CENTER]
			],
			arrow: true
		});
	});

	edges.push({ from: 'g', to: 'out', fromSide: 'r', toSide: 'l', arrow: true });

	const groups: PosterGroup[] = [
		{
			id: 'col-parallel',
			label: '',
			heading: moe ? 'Y = SiLU(X·W_up)' : 'Y = Self-Attention(X)',
			caption: moe
				? `A = [A${tp === 2 ? '₀ | A₁' : '₀'}] · W_up 按中间维列切`
				: `Q = [Q${tp === 2 ? '₀, Q₁' : '₀'}] · K、V 同理（按头切）`,
			x: LEFT_X,
			y: GROUP_Y,
			w: LEFT_W,
			h: groupH
		},
		{
			id: 'row-parallel',
			label: '',
			heading: moe ? 'Z = Y·W_down' : 'Z = Y·W_O',
			caption: `B = [B${tp === 2 ? '₀ ; B₁' : '₀'}] · ${moe ? 'W_down 按中间维行切' : 'W_O 按头拼接维行切'}`,
			x: RIGHT_X,
			y: GROUP_Y,
			w: RIGHT_W,
			h: groupH
		}
	];

	return {
		id: `parallel-${kind}`,
		title: moe ? 'MoE TP：切开中间维，专家不搬家' : 'Attention TP：按头切开，算完拼回',
		subtitle:
			tp === 1
				? 'TP = 1 · 只有一张卡：权重不切、也没有 all-reduce（g 只是恒等）'
				: `TP = ${tp} · 左框列并行：每卡拿自己那一列 · 右框行并行：g 把部分和加起来`,
		width: W,
		height: H,
		nodes,
		groups,
		panels: [],
		edges,
		legend: [
			{ label: '输入', tone: 'in' },
			{ label: '本卡算出的张量', tone: 'tensor' },
			{ label: '结果 / 输出', tone: 'out' },
			{ label: '算子', tone: 'op' },
			{ label: '竖条 = 切分 / 合并', tone: 'bar' }
		],
		legendAt: { x: 24, y: H - 30 }
	};
}
