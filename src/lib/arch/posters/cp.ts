/**
 * 上下文并行（CP）的「总图」——预填充 CP 与解码 CP 各一张。
 *
 * 两张图讲的是同一件事的两个方面：
 *
 *   PCP：切 **token**。每卡只算自己那几个 token 的输出行，K/V 用 all-gather 凑齐。
 *        因为每卡算的是不同的行，结尾**没有 all-reduce**（和 TP 正好相反）。
 *
 *   DCP：切 **KV 的位置**。每卡只存 1/C 的 KV，注意力只能看到一部分 key，
 *        于是每卡留下 (partial O, LSE)，一次 packed all-to-all 之后用 log-sum-exp 合并。
 *
 * 坐标是手调的设计稿坐标（逻辑 1180×~470）。改坐标后跑 `npm run verify`：
 * 它检查框重叠、标题撑出框、连线接不到框边，以及每个阶段都被某个框点亮。
 */
import type { PosterEdge, PosterGroup, PosterNode, PosterSpec } from '../types';
import type { ParallelCfg } from '$lib/parallel/config';
import { layoutBlocks, type CpSize, type PcpStrategy } from '$lib/parallel/cp';
import type { CpPhaseId } from '$lib/parallel/program';

const W = 1180;

type Box = PosterNode & { pick: CpPhaseId };

const SUB = ['₀', '₁', '₂', '₃'];
const sub = (r: number) => SUB[r] ?? String(r);

export interface CpPosterInput {
	kind: 'pcp' | 'dcp';
	cp: CpSize;
	cfg: ParallelCfg;
	/** 预填充 CP 的切分策略（zigzag / interleave），对 DCP 无意义 */
	strategy?: PcpStrategy;
}

/** 预填充 CP：切 token → 本地 Q → K/V all-gather → 本地注意力 → 写回 */
function prefillPoster(cp: CpSize, cfg: ParallelCfg, strategy: PcpStrategy): PosterSpec {
	const S = cfg.seq_len;
	const nb = 2 * cp;
	const blk = Math.floor(S / nb);
	const nTok = Math.floor(S / cp);
	const interleave = strategy === 'interleave';
	const mine = (r: number) => layoutBlocks(S, cp, strategy).filter((b) => b.rank === r);

	/** 因果掩码下每卡要看的 key 总数：zigzag 配对后相等，interleave 越靠后越贵 */
	const workOf = (pos: number[]) => pos.reduce((s, i) => s + i + 1, 0);
	const workLine = (st: PcpStrategy) =>
		Array.from({ length: cp }, (_, r) =>
			workOf(
				layoutBlocks(S, cp, st)
					.filter((b) => b.rank === r)
					.flatMap((b) => b.pos)
			)
		).join('/');

	const box = (b: Omit<Box, 'picks' | 'center'>): Box => ({
		...b,
		picks: [b.pick],
		center: true
	});

	const nodes: PosterNode[] = [];
	// 顶上一排 token：每个 token 一个框，颜色统一（块归属写在 rank 框里）
	const tkW = 54;
	const tkGap = 8;
	for (let i = 0; i < S; i++) {
		nodes.push(
			box({
				id: `t${i}`,
				pick: 'pcp-split',
				title: `t${i}`,
				x: 40 + i * (tkW + tkGap),
				y: 142,
				w: tkW,
				h: 44,
				tone: 'in',
				fontSize: 12
			})
		);
	}

	const LANE_TOP = 232;
	const CARD_H = 28;
	const ROW = 40; // 上下两小行：上面投影 + 通信，下面注意力
	const LANE_H = cp > 2 ? 70 : 76;
	const LANE_GAP = cp > 2 ? 10 : 18;
	const laneY = Array.from({ length: cp }, (_, r) => LANE_TOP + r * (LANE_H + LANE_GAP));
	const LANES_H = laneY[laneY.length - 1] + LANE_H - LANE_TOP;

	// 每一行里，K/V 与 all-gather 竖条在上，Q → S → softmax → O 在下：
	// 这样"每卡自己算 K/V，再凑齐"和"各算各的行"两条线不会互相压线。
	laneY.forEach((y, r) => {
		const s = sub(r);
		const yB = y + ROW;
		const blocksOf = mine(r);
		const chunkIds = blocksOf.map((b) => `B${b.i}`);
		const spanOf = (b: (typeof blocksOf)[number]) =>
			b.pos.length > 1 ? `t${b.pos[0]}–t${b.pos[b.pos.length - 1]}` : `t${b.pos[0]}`;
		nodes.push(
			box({
				id: `rank${r}`,
				pick: 'pcp-split',
				title: `rank ${r}`,
				sub: blocksOf.map(spanOf).join(' · '),
				x: 24,
				y: y + 14,
				w: 120,
				h: 42,
				tone: 'state',
				fontSize: 11
			}),
			// 上排：本卡自己投影出的 K/V
			box({
				id: `k${r}`,
				pick: 'pcp-qkv',
				title: `K${s}`,
				x: 160,
				y,
				w: 58,
				h: CARD_H,
				tone: 'tensor',
				fontSize: 12
			}),
			box({
				id: `v${r}`,
				pick: 'pcp-qkv',
				title: `V${s}`,
				x: 224,
				y,
				w: 58,
				h: CARD_H,
				tone: 'tensor',
				fontSize: 12
			}),
			// 下排：Q 与注意力
			box({
				id: `q${r}`,
				pick: 'pcp-qkv',
				title: `Q${s}`,
				x: 160,
				y: yB,
				w: 130,
				h: CARD_H,
				tone: 'tensor',
				fontSize: 12
			}),
			box({
				id: `s${r}`,
				pick: 'pcp-attn',
				title: `S${s}=Q${s}Kᵀ`,
				x: 356,
				y: yB,
				w: 140,
				h: CARD_H,
				tone: 'tensor',
				fontSize: 12
			}),
			box({
				id: `sm${r}`,
				pick: 'pcp-attn',
				title: 'softmax',
				x: 508,
				y: yB,
				w: 80,
				h: CARD_H,
				tone: 'op',
				fontSize: 11
			}),
			box({
				id: `o${r}`,
				pick: 'pcp-out',
				title: `O${s}`,
				x: 600,
				y: yB,
				w: 96,
				h: CARD_H,
				tone: 'out',
				fontSize: 12
			})
		);
	});

	// 一段 all-gather：把各卡的 K/V 拼成全量（和 TP 图里的 f / g 竖条同一套语法）
	nodes.push(
		box({
			id: 'kv',
			pick: 'pcp-gather',
			title: 'K·V',
			sub: '全量',
			x: 292,
			y: LANE_TOP,
			w: 44,
			h: LANES_H,
			tone: 'bar',
			fontSize: 13
		})
	);

	nodes.push(
		box({
			id: 'handoff',
			pick: 'pcp-handoff',
			title: 'prompt 的 KV 就绪',
			sub: '接着进 decode · 通信只有 K/V all-gather',
			x: 720,
			y: LANE_TOP + (LANES_H - 84) / 2,
			w: 400,
			h: 84,
			tone: 'out',
			fontSize: 13
		})
	);

	const edges: PosterEdge[] = [];
	const barMidY = LANE_TOP + LANES_H / 2;
	laneY.forEach((y, r) => {
		const yB = y + ROW;
		edges.push(
			// 本卡 token → 自己的 Q / K / V（同一次投影）
			{ from: `rank${r}`, to: `q${r}`, fromSide: 'r', toSide: 'l', fromOffset: 8, arrow: true },
			{ from: `rank${r}`, to: `k${r}`, fromSide: 'r', toSide: 'l', fromOffset: -8, arrow: true },
			{ from: `rank${r}`, to: `v${r}`, fromSide: 'r', toSide: 'b', fromOffset: -8, arrow: true },
			// K/V 一起 all-gather 成全量（K 要从 V 上方绕过去，否则连线会压过 v 框）
			{
				from: `k${r}`,
				to: 'kv',
				points: [
					[218, y + 14],
					[218, y - 9],
					[292, y - 9],
					[292, y + 14]
				],
				arrow: true
			},
			{ from: `v${r}`, to: 'kv', fromSide: 'r', toSide: 'l', toOffset: y + 14 - barMidY, arrow: true },
			// Q 留下，和全量 K/V 做注意力
			{ from: `q${r}`, to: `s${r}`, fromSide: 'r', toSide: 'l', arrow: true },
			{ from: 'kv', to: `s${r}`, fromSide: 'r', toSide: 'l', fromOffset: yB + 14 - barMidY, arrow: true },
			{ from: `s${r}`, to: `sm${r}`, fromSide: 'r', toSide: 'l', arrow: true },
			{ from: `sm${r}`, to: `o${r}`, fromSide: 'r', toSide: 'l', arrow: true },
			{
				from: `o${r}`,
				to: 'handoff',
				fromSide: 'r',
				toSide: 'l',
				arrow: true,
				toOffset: Math.round((r - (cp - 1) / 2) * Math.min(16, 40 / Math.max(1, cp - 1)))
			}
		);
	});

	const groups: PosterGroup[] = [
		{
			id: 'tokens',
			label: `${S} 个 token`,
			heading: interleave
				? `prompt = ${S} 个 token → 按 i mod ${cp} 交错分给 ${cp} 张卡`
				: `prompt = ${S} 个 token → ${nb} 块（每块 ${blk} 个）`,
			caption: interleave
				? `interleave：rank r 拿第 r, ${cp}+r, ${2 * cp}+r… 个（DSA 模型必需的切法）`
				: `zigzag：rank r 拿第 r 块与第 ${nb}−1−r 块`,
			x: 24,
			y: 110,
			w: 520,
			h: 106
		}
	];

	const H = LANE_TOP + LANES_H + 64;

	return {
		id: 'cp-pcp',
		title: interleave
			? 'Prefill CP：交错切 token，KV 凑齐，各算各的行'
			: 'Prefill CP：切 token，KV 凑齐，各算各的行',
		subtitle:
			`CP = ${cp} · 每卡用自己的 token 算 Q/K/V，只有 K、V 各做一次 all-gather · 每卡算 ${nTok} 个 token 的输出` +
			` · 工作量（要看的 key 总数）：zigzag ${workLine('zigzag')} vs interleave ${workLine('interleave')}`,
		width: W,
		height: H,
		nodes,
		groups,
		panels: [],
		edges,
		legend: [
			{ label: 'prompt token', tone: 'in' },
			{ label: '本卡负责的块', tone: 'state' },
			{ label: '本地张量', tone: 'tensor' },
			{ label: '凑齐的 K/V', tone: 'bar' },
			{ label: '算子', tone: 'op' },
			{ label: '输出行', tone: 'out' }
		],
		legendAt: { x: 40, y: H - 40 }
	};
}

/** 解码 CP：先看"存什么"，再看"怎么算" */
function decodePoster(cp: CpSize, cfg: ParallelCfg): PosterSpec {
	const S = cfg.seq_len;
	const sz = cp;

	const box = (b: Omit<Box, 'picks' | 'center'>): Box => ({
		...b,
		picks: [b.pick],
		center: true
	});

	const allPos = Array.from({ length: S }, (_, i) => `t${i}`).join(' ');
	const ownedT = (r: number) =>
		Array.from({ length: S }, (_, i) => i)
			.filter((p) => p % sz === r)
			.map((p) => `t${p}`)
			.join(' ');
	const ownedAll = Array.from({ length: sz }, (_, r) => `r${r}·${ownedT(r)}`).join('   ');

	// 和 PCP 同一套骨架：每个 rank 两小行——上面是它手里那份 KV，下面是它算出的部分结果
	const LANE_TOP = 272;
	const CARD_H = 28;
	const ROW = 40;
	const LANE_H = sz > 2 ? 70 : 76;
	const LANE_GAP = sz > 2 ? 10 : 18;
	const laneY = Array.from({ length: sz }, (_, r) => LANE_TOP + r * (LANE_H + LANE_GAP));
	const LANES_H = laneY[laneY.length - 1] + LANE_H - LANE_TOP;

	const nodes: PosterNode[] = [
		box({
			id: 'tp',
			pick: 'dcp-layout',
			title: 'TP：每卡一份全量 KV',
			sub: `rank 0 · ${allPos}`,
			x: 40,
			y: 146,
			w: 470,
			h: 44,
			tone: 'state',
			fontSize: 12
		}),
		box({
			id: 'dcpkv',
			pick: 'dcp-layout',
			title: `DCP：每卡只存 p mod ${sz} = r`,
			sub: ownedAll,
			x: 528,
			y: 146,
			w: 590,
			h: 44,
			tone: 'tensor',
			fontSize: 12
		}),
		// q 每张卡都有完整的一份：所以切的是 KV 的位置，不是 query
		box({
			id: 'q',
			pick: 'dcp-q',
			title: 'q',
			sub: '每卡一份',
			x: 24,
			y: LANE_TOP,
			w: 110,
			h: LANES_H,
			tone: 'in',
			fontSize: 14
		})
	];

	laneY.forEach((y, r) => {
		const s = sub(r);
		const yB = y + ROW;
		nodes.push(
			// 上排：这张卡手里那 1/C 的 KV
			box({
				id: `k${r}`,
				pick: 'dcp-attn',
				title: `K${s} · ${ownedT(r)}`,
				x: 160,
				y,
				w: 150,
				h: CARD_H,
				tone: 'tensor',
				fontSize: 11
			}),
			box({
				id: `v${r}`,
				pick: 'dcp-attn',
				title: `V${s}`,
				x: 322,
				y,
				w: 90,
				h: CARD_H,
				tone: 'tensor',
				fontSize: 12
			}),
			// 下排：只在这几个 key 上算，得到"不完整"的 softmax
			box({
				id: `s${r}`,
				pick: 'dcp-attn',
				title: `S${s}=qK${s}ᵀ`,
				x: 160,
				y: yB,
				w: 150,
				h: CARD_H,
				tone: 'tensor',
				fontSize: 11
			}),
			box({
				id: `sm${r}`,
				pick: 'dcp-attn',
				title: 'softmax',
				x: 326,
				y: yB,
				w: 76,
				h: CARD_H,
				tone: 'op',
				fontSize: 11
			}),
			box({
				id: `o${r}`,
				pick: 'dcp-a2a',
				title: `O${s}·LSE${s}`,
				x: 418,
				y: yB,
				w: 120,
				h: CARD_H,
				tone: 'attn',
				fontSize: 11
			})
		);
	});

	nodes.push(
		box({
			id: 'a2a',
			pick: 'dcp-a2a',
			title: 'a2a',
			sub: 'packed',
			x: 556,
			y: LANE_TOP,
			w: 44,
			h: LANES_H,
			tone: 'bar',
			fontSize: 13
		}),
		box({
			id: 'merge',
			pick: 'dcp-merge',
			title: 'lse = logsumexp LSE_r',
			sub: 'O = Σ exp(LSE_r − lse)·O_r',
			x: 616,
			y: LANE_TOP + (LANES_H - 68) / 2,
			w: 210,
			h: 68,
			tone: 'op',
			fontSize: 12
		}),
		box({
			id: 'next',
			pick: 'dcp-next',
			title: '输出这个 token',
			sub: '新 KV 各自落到位置 p mod C',
			x: 846,
			y: LANE_TOP + (LANES_H - 84) / 2,
			w: 280,
			h: 84,
			tone: 'out',
			fontSize: 13
		})
	);

	const barMidY = LANE_TOP + LANES_H / 2;
	const edges: PosterEdge[] = [];
	laneY.forEach((y, r) => {
		const yB = y + ROW;
		edges.push(
			// q → 本卡的分数
			{ from: 'q', to: `s${r}`, fromSide: 'r', toSide: 'l', toOffset: 0, fromOffset: yB + 14 - barMidY, arrow: true },
			// 本卡的 K → 分数，本卡的 V → 部分 O（两条都是竖直短箭头）
			{ from: `k${r}`, to: `s${r}`, fromSide: 'b', toSide: 't', arrow: true },
			{ from: `v${r}`, to: `o${r}`, fromSide: 'b', toSide: 't', arrow: true },
			{ from: `s${r}`, to: `sm${r}`, fromSide: 'r', toSide: 'l', arrow: true },
			{ from: `sm${r}`, to: `o${r}`, fromSide: 'r', toSide: 'l', arrow: true },
			// 各卡的 (O_r, LSE_r) 打包成一份 payload 发出去
			{ from: `o${r}`, to: 'a2a', fromSide: 'r', toSide: 'l', toOffset: yB + 14 - barMidY, arrow: true }
		);
	});
	edges.push(
		{ from: 'a2a', to: 'merge', fromSide: 'r', toSide: 'l', arrow: true },
		{ from: 'merge', to: 'next', fromSide: 'r', toSide: 'l', arrow: true }
	);

	const groups: PosterGroup[] = [
		{
			id: 'store',
			label: '存什么',
			heading: '同一段 context：TP 存 C 份，DCP 只存 1 份',
			caption: `同样的 context：DCP 释放的显存直接变成逻辑 KV 容量（×${sz}），这是 agent 长会话能塞下更多请求的原因`,
			x: 24,
			y: 100,
			w: 1116,
			h: 132
		}
	];

	const H = LANE_TOP + LANES_H + 76;

	return {
		id: 'cp-dcp',
		title: 'Decode CP：KV 按位置切开，LSE 合并拼回',
		subtitle:
			`DCP = ${sz} · q 每卡都有完整一份 · 每卡只读 1/${sz} 的 KV，留下 partial O 与 LSE` +
			` · 每层只多一次 packed all-to-all，再用 log-sum-exp 精确合回`,
		width: W,
		height: H,
		nodes,
		groups,
		panels: [],
		edges,
		legend: [
			{ label: 'query', tone: 'in' },
			{ label: '全量 KV', tone: 'state' },
			{ label: '分条的 KV', tone: 'tensor' },
			{ label: '本地注意力 / 部分结果', tone: 'attn' },
			{ label: '集合通信', tone: 'bar' },
			{ label: '算子 / 输出', tone: 'out' }
		],
		legendAt: { x: 40, y: H - 40 }
	};
}

export function buildCpPoster({ kind, cp, cfg, strategy }: CpPosterInput): PosterSpec {
	return kind === 'pcp'
		? prefillPoster(cp, cfg, strategy ?? 'zigzag')
		: decodePoster(cp, cfg);
}
