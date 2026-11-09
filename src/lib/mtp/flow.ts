/**
 * MTP（Multi-Token Prediction，DeepSeek-V3 的那套）板块的数据与动画步骤。
 *
 * 和扩散板块一样，这里的矩阵是**真的算出来的**，不是手画的数字：
 * 用一份 9 个词的演示词表（投机 / 解码 / 让 / 大模型 / 推理 / 更快 / 生成 / 。/ 完成）
 * 和 8 维隐藏态，把小矩阵真的乘一遍，才得到图上那些概率、预测词和 CE。
 *
 * 词表和维度都缩到「能逐格写数字」的规模，真实规模（129280 词、7168 维）只写在
 * `realShape` 里用于标注：画面画 9×8，标签写 129280×7168。
 *
 * 种子是固定值（`SEED = 696`），由 `pickSample()` 离线搜出来：这个种子下主模型猜对
 * 「更快」、MTP-1 猜对「生成」、MTP-2 猜成「完成」（错），一眼看得出「越深越不准」。
 * 模块加载时 `checkSample()` 会自检这些 argmax，矩阵一改就抛错，不会悄悄和文案对不上。
 *
 * 下钻（点图上的模块展开）：
 *
 *   - `trunk`  主干在槽位 5 的那一步（普通下一个词预测）
 *   - `mtp1` / `mtp2`  MTP 头深度 1 / 2（拼接 → 投影 → 一层 TRM → 共享输出头）
 *   - `loss`   三处损失怎么合起来
 *   - `draft`  推理①：一次主干前向 + 两个 MTP 头，一次吐出 3 个候选
 *   - `target` 推理②：主模型自己往下走，N 个 token = N 次前向
 *   - `verify` 推理③：N 个 batch，第 k 个比第 k−1 个多一格，逐个和草稿比
 *   - `commit` 接受的才算数，tokens/forward 怎么算出来
 */

import type { Mat, Vec } from '$lib/core/mat';
import { matmul, mulberry32, randMat, rmsNorm, silu, softmaxRow, softmaxRows } from '$lib/core/mat';
import type { MatRef, Step } from '$lib/core/types';

/** 教学词表：整段演示只用这 9 个词，所以"词表"可以真的画出来 */
export const WORDS = ['投机', '解码', '让', '大模型', '推理', '更快', '生成', '。', '完成'];

/** 演示形状：词表 8、隐藏维 8、深度 2 —— 都能画成矩阵 */
const V = WORDS.length;
const D = 8;
/** 固定看槽位 5（下标 4）：主干在它上面猜槽位 6 */
const POS = 5;
/** 真实 V3 规模，只用于标注 */
const REAL = { d: 7168, vocab: 129280, twoD: 14336 };
/** 槽位 6 / 7 / 8 的真值 */
const TRUE = { main: 5, d1: 6, d2: 7 };
/** 深度 2 在槽位 8 上给出的替代词（与 demo.ts 的 MISS 同源） */
const MISS_ID = WORDS.indexOf('完成');
/** 训练时 MTP 损失权重：λ / D */
const LAMBDA = 0.3;
const DEPTH = 2;

const r3 = (v: number) => Number(v.toFixed(3));
const argmax = (v: Vec) => v.reduce((b, x, i) => (x > v[b] ? i : b), 0);
const ce = (p: number) => -Math.log(Math.max(p, 1e-6));
/** 单行 RMSNorm：`rmsNorm` 收的是矩阵，这里给向量用 */
const nrm = (v: Vec): Vec => rmsNorm([v])[0];

/** 一份完整的演示样本：所有矩阵、所有中间量 */
export interface MtpSample {
	seed: number;
	E: Mat;
	Whead: Mat;
	Wm1: Mat;
	Wm2: Mat;
	ids: number[];
	x: Mat;
	h: Mat;
	hLast: Vec;
	nh: Vec;
	eMain: Vec;
	nEmb: Vec;
	c1: Vec;
	t1: Vec;
	h1: Vec;
	p0: Vec;
	p1: Vec;
	nH1: Vec;
	e2: Vec;
	nE2: Vec;
	c2: Vec;
	t2: Vec;
	h2: Vec;
	p2: Vec;
	/** 验证用的三个位置：真值 + 两个草稿 */
	vIds: number[];
	vx: Mat;
	vh: Mat;
	pv: Mat;
	draft1: number;
	draft2: number;
	lossMain: number;
	loss1: number;
	loss2: number;
}

/**
 * 输出层的「锐度」：训练好的 W_head 会把概率推得很尖，这里给随机矩阵乘一个
 * gain，让 top-1 概率落在 0.5~0.7 这种像样的区间（否则 9 类均匀分布下
 * CE 恒在 2.2 附近，讲不了「越深越难」）。
 */
const GAIN = 4;

function build(seed: number, gain = GAIN): MtpSample {
	const rnd = mulberry32(seed);
	const E = randMat(V, D, rnd);
	const Whead = randMat(D, V, rnd);
	const Wm1 = randMat(2 * D, D, rnd, Math.sqrt(3 / (2 * D)));
	const Wm2 = randMat(2 * D, D, rnd, Math.sqrt(3 / (2 * D)));

	const ids = Array.from({ length: 7 }, (_, i) => i);
	const x = ids.map((k) => E[k].slice());
	// 主干 61 层压成的"一层 TRM₀"：这里用 row-RMSNorm 代表"信息被重新混合"
	const h = rmsNorm(x);
	const hLast = h[POS - 1];
	const nh = nrm(hLast);
	const eMain = E[TRUE.main].slice();
	const nEmb = nrm(eMain);

	const c1 = nh.concat(nEmb);
	const t1 = matmul([c1], Wm1)[0];
	const h1 = nrm(t1).map(silu);
	const sharp = (v: Vec) => v.map((x) => x * gain);
	const p0 = softmaxRow(sharp(matmul([hLast], Whead)[0]));
	const p1 = softmaxRow(sharp(matmul([h1], Whead)[0]));

	const nH1 = nrm(h1);
	const e2 = E[TRUE.d1].slice();
	const nE2 = nrm(e2);
	const c2 = nH1.concat(nE2);
	const t2 = matmul([c2], Wm2)[0];
	const h2 = nrm(t2).map(silu);
	const p2 = softmaxRow(sharp(matmul([h2], Whead)[0]));

	const draft1 = argmax(p1);
	const draft2 = argmax(p2);

	// 验证：一次前向算 3 个位置（真值 + 两个草稿），再各看一眼输出分布
	const vIds = [TRUE.main, draft1, draft2];
	const vx = vIds.map((k) => E[k].slice());
	const vh = rmsNorm(vx);
	const pv = softmaxRows(matmul(vh, Whead).map(sharp));

	return {
		seed,
		E,
		Whead,
		Wm1,
		Wm2,
		ids,
		x,
		h,
		hLast,
		nh,
		eMain,
		nEmb,
		c1,
		t1,
		h1,
		p0,
		p1,
		nH1,
		e2,
		nE2,
		c2,
		t2,
		h2,
		p2,
		vIds,
		vx,
		vh,
		pv,
		draft1,
		draft2,
		lossMain: ce(p0[TRUE.main]),
		loss1: ce(p1[TRUE.d1]),
		loss2: ce(p2[TRUE.d2])
	};
}

/**
 * 挑一个"故事讲得通"的 seed。
 *
 * 硬条件（叙事必须成立）：
 *   - 主干在槽位 5 上指向「更快」（槽位 6），且概率别太一枝独秀
 *   - MTP-1 在槽位 6 上指向「生成」（槽位 7）
 *   - MTP-2 在槽位 7 上指向**别的词**「完成」——槽位 8 的真值是「。」，没猜中
 *   - 验证时「生成」被主模型认可（接受），「完成」不被认可（拒绝）
 *
 * 软条件（数值好看）：三个 CE 尽量贴近 0.42 / 0.61 / 1.87 —— 图上、账本上、
 * 矩阵里用的是同一份数，所以这里挑「最像」的那个 seed，而不是写死三个数字。
 */
const CE_TARGET = [0.42, 0.61, 1.87];

/**
 * 离线搜出来的 seed（按上面那串条件在 1..200000 里筛的，`pickSample()` 就是那个搜索器）。
 *
 * 为什么把结果写死：构图是纯函数，但**搜一遍要扫 20 万个 seed、5 秒左右**——
 * 放在模块顶层就等于"点进这一页先卡 5 秒"，路由懒加载时表现为"点了没反应"。
 * 所以搜索只在改矩阵/改词表时离线跑一次，这里直接用结果；
 * 下面的 `checkSample()` 会做一次零成本自检，万一以后改坏了会立刻报错而不是默默讲错故事。
 */
const SEED = 696;

/** 这些条件不成立就说明 SEED 与矩阵/词表不匹配了，得重新跑 pickSample() */
function checkSample(s: MtpSample): MtpSample {
	const bad: string[] = [];
	if (argmax(s.p0) !== TRUE.main) bad.push('主干没指向「' + WORDS[TRUE.main] + '」');
	if (argmax(s.p1) !== TRUE.d1) bad.push('MTP-1 没指向「' + WORDS[TRUE.d1] + '」');
	if (argmax(s.p2) !== MISS_ID) bad.push('MTP-2 没有猜错');
	if (argmax(s.pv[0]) !== s.draft1) bad.push('验证第 1 行不接受草稿 1');
	if (argmax(s.pv[1]) === s.draft2) bad.push('验证第 2 行没拒绝草稿 2');
	if (bad.length > 0) {
		throw new Error(`mtp: seed ${s.seed} 与当前矩阵对不上（${bad.join('；')}），请重跑 pickSample()`);
	}
	return s;
}

/**
 * 搜索器：只在离线调参时用（脚本里 `node -e` 调一次），**不要**在模块顶层调用。
 * 返回满足叙事硬条件、且三个 CE 最贴近 CE_TARGET 的那个样本。
 */
export function pickSample(limit = 200000): MtpSample {
	let best: MtpSample | null = null;
	let bestScore = Infinity;
	for (let seed = 1; seed <= limit; seed++) {
		const s = build(seed);
		if (argmax(s.p0) !== TRUE.main || s.p0[TRUE.main] < 0.5) continue;
		if (argmax(s.p1) !== TRUE.d1 || s.p1[TRUE.d1] < 0.3) continue;
		if (argmax(s.p2) !== MISS_ID) continue;
		if (s.p2[TRUE.d2] > 0.3) continue;
		if (argmax(s.pv[0]) !== s.draft1) continue;
		if (argmax(s.pv[1]) === s.draft2) continue;
		const score =
			Math.abs(s.lossMain - CE_TARGET[0]) +
			Math.abs(s.loss1 - CE_TARGET[1]) * 0.5 +
			Math.abs(s.loss2 - CE_TARGET[2]) * 0.2;
		if (score < bestScore) {
			best = s;
			bestScore = score;
		}
	}
	if (!best) throw new Error('mtp: 找不到满足叙事的 seed');
	return best;
}

/** 全站共用的一份样本（构图一次、纯函数、可复现） */
export const SAMPLE = checkSample(build(SEED));

/** 三个深度的 CE（图上与账本里都用这一份，别处别再写死数字） */
export const LOSS = {
	main: Number(SAMPLE.lossMain.toFixed(2)),
	mtp1: Number(SAMPLE.loss1.toFixed(2)),
	mtp2: Number(SAMPLE.loss2.toFixed(2))
};

/** 深度 2 猜错的那个词（训练图上的「✗ 猜的」） */
export const MISS_WORD = WORDS[SAMPLE.draft2];

/**
 * 验证时主模型自己在第 8 格给出的词。
 * 图上的「草稿「完成」≠ 主模型 X」必须和矩阵动画里的 argmax 是同一个词，
 * 所以这个词从这里派生，不在别处写死。
 */
export const VERIFY_WORD = WORDS[SAMPLE.pv[1].indexOf(Math.max(...SAMPLE.pv[1]))];

function ref(name: string, data: Mat, realShape: number[], extra: Partial<MatRef> = {}): MatRef {
	return { name, shape: [data.length, data[0].length], data, realShape, ...extra };
}

function vec(name: string, v: Vec, realShape: number[], extra: Partial<MatRef> = {}): MatRef {
	return ref(name, [v], realShape, extra);
}

const wordOf = (i: number) => WORDS[i];

// ── 训练：主干这一步 ─────────────────────────────────────────────

function trunkSteps(s: MtpSample): Step[] {
	const eRef = ref('W_E', s.E, [REAL.vocab, REAL.d], {
		label: '词表矩阵：一行 = 一个 token 的输入向量'
	});
	const xRef = ref('x', s.x, [7, REAL.d], {
		label: '槽位 1~7 的输入向量（演示只保留 7 行）',
		rowLabels: s.ids.map((k) => wordOf(k))
	});

	return [
		{
			id: 'trunk-tokens',
			kind: 'LOAD',
			label:
				'先把 7 个槽位的 token id 在词表矩阵 W_E 里各取一行。演示固定看槽位 5（i = 5）：主干在它上面只负责猜槽位 6，往后的槽位留给 MTP 头。',
			formula: 'x_i = W_E[\\mathrm{id}_i]',
			tensors: [
				{
					name: 'trunk-lookup',
					kind: 'lookup',
					shape: [7, D],
					keyName: 'token id',
					table: eRef,
					keys: s.ids,
					rows: s.x,
					result: xRef
				}
			]
		},
		{
			id: 'trunk-trm',
			kind: 'PROJECT',
			label:
				'输入向量进主干：61 个 block 之后，每个槽位一行隐藏态。这里的 TRM₀ 代表"真实模型里那一大坨"，演示只让它做一次 row-RMSNorm。',
			formula: 'h^0 = \\mathrm{TRM}_0(x)',
			tensors: [
				{
					name: 'trunk-trm',
					kind: 'transform',
					shape: [7, D],
					input: xRef,
					op: 'TRM₀',
					opFormula: 'h^0 = \\mathrm{TRM}_0(x)',
					output: ref('h⁰', s.h, [7, REAL.d], { label: '每个槽位一行隐藏态' })
				}
			]
		},
		{
			id: 'trunk-head',
			kind: 'MATMUL',
			label:
				'取槽位 5 那一行 h⁰₅，乘共享的输出头 W_head，得到 129280 个词各一个分数。注意：**只有这一行参与预测**，这是"一次前向只能出一个 token"的原因。',
			formula: 'z = W_{head}\\,h^0_5',
			tensors: [
				{
					name: 'trunk-head',
					kind: 'matmul',
					shape: [1, V],
					a: vec('h⁰₅', s.hLast, [1, REAL.d], { label: '槽位 5 的隐藏态（只有这一行）' }),
					b: ref('W_head', s.Whead, [REAL.d, REAL.vocab], {
						label: `输出头：${REAL.vocab} 个词各一列（画面只画 ${V} 个）`
					}),
					out: vec('logits', matmul([s.hLast], s.Whead)[0], [1, REAL.vocab], {
						label: '每个词的分数，softmax 之前（下一步看 softmax 之后）'
					})
				}
			]
		},
		{
			id: 'trunk-pred',
			kind: 'NARRATE',
			label: `softmax 之后最高的是「${wordOf(TRUE.main)}」——它就是主模型必得的那 1 个 token，占槽位 6。`,
			tensors: [
				{
					name: 'trunk-probs',
					kind: 'bars',
					shape: [V],
					data: s.p0.map(r3),
					labels: WORDS.map((w, i) => (i === TRUE.main ? `${w} ★` : w)),
					animated: true,
					label: '槽位 6 的输出分布'
				}
			]
		}
	];
}

// ── 训练：MTP 深度 1 ────────────────────────────────────────────

function mtp1Steps(s: MtpSample): Step[] {
	const hRef = vec('h⁰₅', s.hLast, [1, REAL.d], { label: '主干在槽位 5 的隐藏态' });
	const nhRef = vec('ĥ⁰', s.nh, [1, REAL.d], { label: '归一化之后' });
	const embRef = vec('Emb(t₆)', s.eMain, [1, REAL.d], { label: `槽位 6 的真值「${wordOf(TRUE.main)}」的输入向量` });
	const nEmbRef = vec('ê₁', s.nEmb, [1, REAL.d], { label: '同样归一化' });
	const cRef = vec('c₁', s.c1, [1, REAL.twoD], { label: '14336 维（真实 2×7168）' });
	const tRef = vec('t₁', s.t1, [1, REAL.d], { label: '投影后的 7168 维' });
	const h1Ref = vec('h₁', s.h1, [1, REAL.d], { label: 'MTP 头的隐藏态' });

	return [
		{
			id: 'd1-norm',
			kind: 'PROJECT',
			label:
				'MTP 头的输入是**两个向量**：主干在槽位 5 的隐藏态（归一化后）＋ 槽位 6 那个词的输入向量（也归一化）。后者就是"把已经确定的 token 喂回去"，让头知道上下文走到哪了。',
			formula: '\\hat h^0_5 = \\mathrm{RMSNorm}(h^0_5),\\quad \\hat e_6 = \\mathrm{RMSNorm}(W_E[t_6])',
			tensors: [
				{
					name: 'd1-norm-h',
					kind: 'transform',
					shape: [1, D],
					row: 0,
					parallel: true,
					input: hRef,
					op: 'RMSNorm',
					output: nhRef,
					label: '主干隐藏态 → 归一化'
				},
				{
					name: 'd1-norm-e',
					kind: 'transform',
					shape: [1, D],
					row: 0,
					parallel: true,
					input: embRef,
					op: 'RMSNorm',
					output: nEmbRef,
					label: '下一个 token 的输入向量 → 归一化'
				}
			]
		},
		{
			id: 'd1-cat',
			kind: 'CONCAT',
			label: '两个 7168 维向量并排拼成 2d = 14336 维。这就是 MTP 头相对主干的唯一额外输入——不加位置编码，也不加别的。',
			formula: 'c_1 = [\\hat h^0_5 \\;\\|\\; \\hat e_6]',
			tensors: [
				{
					name: 'd1-cat',
					kind: 'concat',
					shape: [1, 2 * D],
					parts: [nhRef, nEmbRef],
					result: cRef
				}
			]
		},
		{
			id: 'd1-mul',
			kind: 'MATMUL',
			label:
				'乘一个专用的 2d → d 投影矩阵 M₁，把 14336 维压回 7168 维。V3 里这一层就是 MTP 模块的全部"新增参数"之一。',
			formula: 't_1 = M_1\\,c_1',
			tensors: [
				{
					name: 'd1-mul',
					kind: 'matmul',
					shape: [1, D],
					a: cRef,
					b: ref('M₁', s.Wm1, [REAL.twoD, REAL.d], {
						label: 'MTP-1 专用投影（2d → d）'
					}),
					out: tRef
				}
			]
		},
		{
			id: 'd1-trm',
			kind: 'PROJECT',
			label:
				'过一层 Transformer：真实模型里它是一个完整的 block（注意力 + FFN），演示只走到 RMSNorm + SiLU 这两步。和主干 61 层相比，这点额外计算几乎可以忽略。',
			formula: 'h_1 = \\mathrm{SiLU}(\\mathrm{RMSNorm}(t_1))',
			tensors: [
				{
					name: 'd1-trm',
					kind: 'transform',
					shape: [1, D],
					input: tRef,
					op: 'RMSNorm → SiLU',
					opFormula: 'h_1 = \\mathrm{SiLU}(\\mathrm{RMSNorm}(t_1))',
					output: h1Ref
				}
			]
		},
		{
			id: 'd1-head',
			kind: 'MATMUL',
			label: '再乘**同一个**输出头 W_head（参数共享，不额外占显存），得到槽位 7 的输出分布。',
			formula: 'p_1 = \\mathrm{softmax}(W_{head}\\,h_1)',
			tensors: [
				{
					name: 'd1-head',
					kind: 'matmul',
					shape: [1, V],
					a: h1Ref,
					b: ref('W_head', s.Whead, [REAL.d, REAL.vocab], { label: '与主干共用的输出头' }),
					out: vec('logits₁', matmul([s.h1], s.Whead)[0], [1, REAL.vocab], {
						label: '槽位 7 的分数'
					})
				}
			]
		},
		{
			id: 'd1-pred',
			kind: 'NARRATE',
			label: `深度 1 猜中了：「${wordOf(TRUE.d1)}」，占槽位 7。它和主干是**并行**算出来的（都只用槽位 5 的信息），所以一次前向就多拿到一个 token。`,
			tensors: [
				{
					name: 'd1-probs',
					kind: 'bars',
					shape: [V],
					data: s.p1.map(r3),
					labels: WORDS.map((w, i) => (i === TRUE.d1 ? `${w} ★` : w)),
					animated: true,
					label: '槽位 7 的输出分布'
				}
			]
		}
	];
}

// ── 训练：MTP 深度 2 ────────────────────────────────────────────

function mtp2Steps(s: MtpSample): Step[] {
	const h1Ref = vec('h₁', s.h1, [1, REAL.d], { label: '深度 1 的隐藏态' });
	const nh1Ref = vec('ĥ₁', s.nH1, [1, REAL.d], { label: '归一化之后' });
	const embRef = vec('Emb(t₇)', s.e2, [1, REAL.d], {
		label: `槽位 7 的真值「${wordOf(TRUE.d1)}」的输入向量`
	});
	const nEmbRef = vec('ê₂', s.nE2, [1, REAL.d], { label: '同样归一化' });
	const cRef = vec('c₂', s.c2, [1, REAL.twoD], { label: '又是 14336 维' });
	const tRef = vec('t₂', s.t2, [1, REAL.d], { label: '投影后的 7168 维' });
	const h2Ref = vec('h₂', s.h2, [1, REAL.d], { label: '深度 2 的隐藏态' });

	return [
		{
			id: 'd2-norm',
			kind: 'PROJECT',
			label:
				'深度 2 的输入换成**深度 1 的隐藏态** h₁ ＋ 槽位 7 的输入向量。链条就这样一环扣一环往后推：每一环都只用上一环已经"定下来"的信息。',
			formula: '\\hat h_1 = \\mathrm{RMSNorm}(h_1),\\quad \\hat e_7 = \\mathrm{RMSNorm}(W_E[t_7])',
			tensors: [
				{
					name: 'd2-norm-h',
					kind: 'transform',
					shape: [1, D],
					row: 0,
					parallel: true,
					input: h1Ref,
					op: 'RMSNorm',
					output: nh1Ref,
					label: '深度 1 的隐藏态 → 归一化'
				},
				{
					name: 'd2-norm-e',
					kind: 'transform',
					shape: [1, D],
					row: 0,
					parallel: true,
					input: embRef,
					op: 'RMSNorm',
					output: nEmbRef,
					label: '槽位 7 的输入向量 → 归一化'
				}
			]
		},
		{
			id: 'd2-cat',
			kind: 'CONCAT',
			label: '同样拼成 2d 维。',
			formula: 'c_2 = [\\hat h_1 \\;\\|\\; \\hat e_7]',
			tensors: [
				{
					name: 'd2-cat',
					kind: 'concat',
					shape: [1, 2 * D],
					parts: [nh1Ref, nEmbRef],
					result: cRef
				}
			]
		},
		{
			id: 'd2-mul',
			kind: 'MATMUL',
			label: '乘深度 2 自己的投影矩阵 M₂（每个深度一套，参数不共享）。',
			formula: 't_2 = M_2\\,c_2',
			tensors: [
				{
					name: 'd2-mul',
					kind: 'matmul',
					shape: [1, D],
					a: cRef,
					b: ref('M₂', s.Wm2, [REAL.twoD, REAL.d], { label: 'MTP-2 专用投影（2d → d）' }),
					out: tRef
				}
			]
		},
		{
			id: 'd2-trm',
			kind: 'PROJECT',
			label: '一层 RMSNorm + SiLU。深度越深，误差越容易被放大。',
			formula: 'h_2 = \\mathrm{SiLU}(\\mathrm{RMSNorm}(t_2))',
			tensors: [
				{
					name: 'd2-trm',
					kind: 'transform',
					shape: [1, D],
					input: tRef,
					op: 'RMSNorm → SiLU',
					opFormula: 'h_2 = \\mathrm{SiLU}(\\mathrm{RMSNorm}(t_2))',
					output: h2Ref
				}
			]
		},
		{
			id: 'd2-head',
			kind: 'MATMUL',
			label: '还是那个共享输出头，得到槽位 8 的输出分布。',
			formula: 'p_2 = \\mathrm{softmax}(W_{head}\\,h_2)',
			tensors: [
				{
					name: 'd2-head',
					kind: 'matmul',
					shape: [1, V],
					a: h2Ref,
					b: ref('W_head', s.Whead, [REAL.d, REAL.vocab], { label: '与主干共用的输出头' }),
					out: vec('logits₂', matmul([s.h2], s.Whead)[0], [1, REAL.vocab], {
						label: '槽位 8 的分数'
					})
				}
			]
		},
		{
			id: 'd2-pred',
			kind: 'NARRATE',
			label: `深度 2 没猜中：它给的是「${wordOf(argmax(s.p2))}」，而槽位 8 的真值是「${wordOf(TRUE.d2)}」。训练时照常算损失（不惩罚"猜错"这件事本身），推理时这一枪会落空——这正是后面"逐个验证、首个不匹配就截断"的由来。`,
			tensors: [
				{
					name: 'd2-probs',
					kind: 'bars',
					shape: [V],
					data: s.p2.map(r3),
					labels: WORDS.map((w, i) =>
						i === TRUE.d2 ? `${w} ★真值` : i === argmax(s.p2) ? `${w} ← 猜的` : w
					),
					animated: true,
					label: '槽位 8 的输出分布'
				}
			]
		}
	];
}

// ── 训练：损失 ──────────────────────────────────────────────────

function lossSteps(s: MtpSample): Step[] {
	const pTrue: Vec = [s.p0[TRUE.main], s.p1[TRUE.d1], s.p2[TRUE.d2]];
	const ces: Vec = [s.lossMain, s.loss1, s.loss2];
	const total = s.lossMain + (LAMBDA / DEPTH) * (s.loss1 + s.loss2);

	return [
		{
			id: 'loss-prob',
			kind: 'NARRATE',
			label:
				'每一步都要问一句"给真值的概率是多少"。深度越深，这个数一般越小：预测得越远越难。',
			tensors: [
				{
					name: 'loss-p',
					kind: 'row',
					shape: [3],
					data: pTrue.map(r3),
					labels: ['主·槽位6 p(更快)', '深1·槽位7 p(生成)', '深2·槽位8 p(。)'],
					scaleMax: 1,
					animated: true,
					label: '三处"给真值的概率"'
				}
			]
		},
		{
			id: 'loss-ce',
			kind: 'NARRATE',
			label: '损失就是交叉熵 −ln p：概率越低，损失涨得越快。',
			formula: 'L^k = -\\log p^k(t_{5+k})',
			tensors: [
				{
					name: 'loss-ce',
					kind: 'row',
					shape: [3],
					data: ces.map(r3),
					labels: ['L_main', 'L¹', 'L²'],
					animated: true,
					label: '三处交叉熵（演示数值）'
				}
			]
		},
		{
			id: 'loss-mix',
			kind: 'ADD',
			label: `按 L = L_main + (λ/D)·Σ L^k 加权求和：主干的损失权重 1，两个 MTP 头各 λ/D = ${r3(LAMBDA / DEPTH)}。MTP 只是"辅助任务"，权重小，不能抢主干的戏。`,
			formula: 'L = L_{main} + \\frac{\\lambda}{D}\\sum_k L^k',
			tensors: [
				{
					name: 'loss-mix',
					kind: 'sum',
					shape: [1, 1],
					terms: [
						vec('L_main', [s.lossMain], [1, 1]),
						vec('L¹', [s.loss1], [1, 1]),
						vec('L²', [s.loss2], [1, 1])
					],
					weights: [[1], [LAMBDA / DEPTH], [LAMBDA / DEPTH]],
					result: vec('L', [total], [1, 1], {
						label: `总损失 ≈ ${r3(total)}（λ = ${LAMBDA}，D = ${DEPTH}）`
					})
				}
			]
		}
	];
}

// ── 推理：草稿 ──────────────────────────────────────────────────

function draftSteps(s: MtpSample): Step[] {
	const eRef = ref('W_E', s.E, [REAL.vocab, REAL.d], { label: '词表矩阵' });
	const xRef = ref('x', s.x, [5, REAL.d], { label: '提示 5 个词的输入向量' });
	const hRef = ref('h', s.h.slice(0, 5), [5, REAL.d], { label: '主干前向的隐藏态' });
	const lastRef = vec('h_last', s.hLast, [1, REAL.d], { label: '槽位 5 那一行' });
	const nhRef = vec('ĥ', s.nh, [1, REAL.d]);
	const embRef = vec('Emb(更快)', s.eMain, [1, REAL.d], { label: '主模型刚说出的词的输入向量' });
	const nEmbRef = vec('ê', s.nEmb, [1, REAL.d]);
	const c1Ref = vec('c₁', s.c1, [1, REAL.twoD]);
	const t1Ref = vec('t₁', s.t1, [1, REAL.d]);
	const h1Ref = vec('h₁', s.h1, [1, REAL.d]);
	const z1Ref = vec('logits₁', matmul([s.h1], s.Whead)[0], [1, REAL.vocab]);

	return [
		{
			id: 'inf-prompt',
			kind: 'LOAD',
			label: '推理从 5 个词的提示开始（「投机 解码 让 大模型 推理」）。',
			formula: 'x_i = W_E[\\mathrm{id}_i]',
			tensors: [
				{
					name: 'inf-lookup',
					kind: 'lookup',
					shape: [5, D],
					keyName: 'token id',
					table: eRef,
					keys: [0, 1, 2, 3, 4],
					rows: s.x.slice(0, 5),
					result: xRef,
					keyLabels: WORDS.slice(0, 5)
				}
			]
		},
		{
			id: 'inf-trunk',
			kind: 'PROJECT',
			label: '主干前向一次，拿到每个槽位的隐藏态。',
			formula: 'h = \\mathrm{TRM}_0(x)',
			tensors: [
				{
					name: 'inf-trunk',
					kind: 'transform',
					shape: [5, D],
					input: xRef,
					op: 'TRM₀',
					opFormula: 'h = \\mathrm{TRM}_0(x)',
					output: hRef
				}
			]
		},
		{
			id: 'inf-main',
			kind: 'MATMUL',
			label: '主模型在槽位 5 上给出它的那 1 个 token：**必得**的一个。',
			formula: 'p^0 = \\mathrm{softmax}(W_{head}\\,h_{last})',
			tensors: [
				{
					name: 'inf-main',
					kind: 'matmul',
					shape: [1, V],
					a: lastRef,
					b: ref('W_head', s.Whead, [REAL.d, REAL.vocab], { label: '共享输出头' }),
					out: vec('logits', matmul([s.hLast], s.Whead)[0], [1, REAL.vocab], {
						label: '主模型在槽位 5 上的分数'
					})
				}
			]
		},
		{
			id: 'inf-pred',
			kind: 'NARRATE',
			label: `主模型说「${wordOf(TRUE.main)}」。到此为止和普通自回归没有区别——多出来的活都在下面。`,
			tensors: [
				{
					name: 'inf-probs',
					kind: 'bars',
					shape: [V],
					data: s.p0.map(r3),
					labels: WORDS.map((w, i) => (i === TRUE.main ? `${w} ★` : w)),
					animated: true,
					label: '槽位 6：主模型必得的 token'
				}
			]
		},
		{
			id: 'inf-d1-norm',
			kind: 'PROJECT',
			label:
				'MTP 头接着干活：把 h_last 和「更快」的输入向量分别归一化。注意这一步**没有额外的大前向**——主干的激活值都还在手里。',
			formula: '\\hat h = \\mathrm{RMSNorm}(h_{last}),\\quad \\hat e = \\mathrm{RMSNorm}(W_E[t_6])',
			tensors: [
				{
					name: 'inf-d1-norm-h',
					kind: 'transform',
					shape: [1, D],
					row: 0,
					parallel: true,
					input: lastRef,
					op: 'RMSNorm',
					output: nhRef
				},
				{
					name: 'inf-d1-norm-e',
					kind: 'transform',
					shape: [1, D],
					row: 0,
					parallel: true,
					input: embRef,
					op: 'RMSNorm',
					output: nEmbRef
				}
			]
		},
		{
			id: 'inf-d1-cat',
			kind: 'CONCAT',
			label: '拼成 2d 维，再乘 M₁ 压回 7168 维——这就是第一个草稿头的"一层新增参数"。',
			formula: 't_1 = M_1\\,[\\hat h \\;\\|\\; \\hat e]',
			tensors: [
				{
					name: 'inf-d1-cat',
					kind: 'concat',
					shape: [1, 2 * D],
					parts: [nhRef, nEmbRef],
					result: c1Ref,
					then: {
						op: '× M₁',
						b: ref('M₁', s.Wm1, [REAL.twoD, REAL.d], { label: 'MTP-1 投影' }),
						result: t1Ref
					}
				}
			]
		},
		{
			id: 'inf-d1-trm',
			kind: 'PROJECT',
			label: '一层 RMSNorm + SiLU，得到 MTP-1 的隐藏态。',
			formula: 'h_1 = \\mathrm{SiLU}(\\mathrm{RMSNorm}(t_1))',
			tensors: [
				{
					name: 'inf-d1-trm',
					kind: 'transform',
					shape: [1, D],
					input: t1Ref,
					op: 'RMSNorm → SiLU',
					opFormula: 'h_1 = \\mathrm{SiLU}(\\mathrm{RMSNorm}(t_1))',
					output: h1Ref
				}
			]
		},
		{
			id: 'inf-d1-head',
			kind: 'MATMUL',
			label: `共享输出头给出槽位 7 的草稿：**${wordOf(s.draft1)}**。它只是一个"猜测"，等会儿要交给主模型验。`,
			formula: 'p_1 = \\mathrm{softmax}(W_{head}\\,h_1)',
			tensors: [
				{
					name: 'inf-d1-head',
					kind: 'matmul',
					shape: [1, V],
					row: 0,
					a: h1Ref,
					b: ref('W_head', s.Whead, [REAL.d, REAL.vocab], { label: '共享输出头' }),
					out: z1Ref
				},
				{
					name: 'inf-d1-probs',
					kind: 'bars',
					shape: [V],
					data: s.p1.map(r3),
					labels: WORDS.map((w, i) => (i === s.draft1 ? `${w} ← 草稿` : w)),
					row: 1,
					animated: true
				}
			]
		},
		{
			id: 'inf-d2-cat',
			kind: 'CONCAT',
			label: '深度 2 的输入换成 h₁ 和「生成」的输入向量——串起来往后猜。',
			formula: 'c_2 = [\\mathrm{RMSNorm}(h_1) \\;\\|\\; \\mathrm{RMSNorm}(W_E[t_7])]',
			tensors: [
				{
					name: 'inf-d2-cat',
					kind: 'concat',
					shape: [1, 2 * D],
					parts: [
						vec('ĥ₁', s.nH1, [1, REAL.d]),
						vec('ê₂', s.nE2, [1, REAL.d], { label: `「${wordOf(s.draft1)}」的输入向量` })
					],
					result: vec('c₂', s.c2, [1, REAL.twoD]),
					then: {
						op: '× M₂',
						b: ref('M₂', s.Wm2, [REAL.twoD, REAL.d], { label: 'MTP-2 投影' }),
						result: vec('t₂', s.t2, [1, REAL.d])
					}
				}
			]
		},
		{
			id: 'inf-d2-trm',
			kind: 'PROJECT',
			label: '又一层 RMSNorm + SiLU。',
			formula: 'h_2 = \\mathrm{SiLU}(\\mathrm{RMSNorm}(t_2))',
			tensors: [
				{
					name: 'inf-d2-trm',
					kind: 'transform',
					shape: [1, D],
					input: vec('t₂', s.t2, [1, REAL.d]),
					op: 'RMSNorm → SiLU',
					opFormula: 'h_2 = \\mathrm{SiLU}(\\mathrm{RMSNorm}(t_2))',
					output: vec('h₂', s.h2, [1, REAL.d])
				}
			]
		},
		{
			id: 'inf-d2-head',
			kind: 'MATMUL',
			label: `深度 2 给出第二个草稿：**${wordOf(s.draft2)}**。到这里，一次主干前向 + 两个小头，手里有了 3 个候选。`,
			formula: 'p_2 = \\mathrm{softmax}(W_{head}\\,h_2)',
			tensors: [
				{
					name: 'inf-d2-head',
					kind: 'matmul',
					shape: [1, V],
					row: 0,
					a: vec('h₂', s.h2, [1, REAL.d]),
					b: ref('W_head', s.Whead, [REAL.d, REAL.vocab], { label: '共享输出头' }),
					out: vec('logits₂', matmul([s.h2], s.Whead)[0], [1, REAL.vocab], {
						label: '槽位 8 的分数'
					})
				},
				{
					name: 'inf-d2-probs',
					kind: 'bars',
					shape: [V],
					data: s.p2.map(r3),
					labels: WORDS.map((w, i) => (i === s.draft2 ? `${w} ← 草稿` : w)),
					row: 1,
					animated: true
				}
			]
		}
	];
}

// ── 推理：并行验证 ──────────────────────────────────────────────

function targetSteps(s: MtpSample): Step[] {
	const xRef = ref('x', s.vx, [3, REAL.d], {
		label: '最后一个已落地的 token + 两个草稿',
		rowLabels: s.vIds.map((k) => wordOf(k))
	});
	const hRef = ref('h', s.vh, [3, REAL.d], {
		label: '三个位置的隐藏态（同一批）',
		rowLabels: s.vIds.map((k) => wordOf(k))
	});
	const logits = matmul(s.vh, s.Whead);

	return [
		{
			id: 'tgt-in',
			kind: 'LOAD',
			label: `把「${wordOf(TRUE.main)}」「${wordOf(s.draft1)}」「${wordOf(s.draft2)}」串成一条送进主干：**三个位置排在同一批**，一次前向就能一起算完。这一步只负责算，不判断谁对谁错。`,
			formula: 'x = W_E[\\mathrm{ids}]',
			tensors: [
				{
					name: 'tgt-lookup',
					kind: 'lookup',
					shape: [3, D],
					keyName: 'token id',
					table: ref('W_E', s.E, [REAL.vocab, REAL.d], { label: '词表矩阵' }),
					keys: s.vIds,
					rows: s.vx,
					result: xRef
				}
			]
		},
		{
			id: 'tgt-h',
			kind: 'PROJECT',
			label:
				'一次主干前向，三个位置的隐藏态同时出来。decode 时这一步是 memory-bound：算 1 个位置和算 3 个位置耗时几乎一样——投机的加速全从这儿来。',
			formula: 'h = \\mathrm{TRM}_0(x)',
			tensors: [
				{
					name: 'tgt-trm',
					kind: 'transform',
					shape: [3, D],
					input: xRef,
					op: 'TRM₀',
					opFormula: 'h = \\mathrm{TRM}_0(x)',
					output: hRef
				}
			]
		},
		{
			id: 'tgt-prob',
			kind: 'MATMUL',
			label:
				'每个位置各过一遍输出头，得到 3 行概率。**位置 i 的分布，就是「给定前 i 个 token，下一个会是什么」**——主模型在这个位置已经把后面那格算出来了。',
			formula: 'P = \\mathrm{softmax}(W_{head}\\,h)',
			tensors: [
				{
					name: 'tgt-head',
					kind: 'matmul',
					shape: [3, V],
					a: hRef,
					b: ref('W_head', s.Whead, [REAL.d, REAL.vocab], { label: '共享输出头' }),
					out: ref('logits', logits, [3, REAL.vocab], { label: '3 行分数，还没归一化' })
				},
				{
					name: 'tgt-softmax',
					kind: 'transform',
					shape: [3, V],
					hideInput: true,
					op: 'softmax',
					opFormula: 'P = \\mathrm{softmax}(Z)',
					input: ref('logits', logits, [3, REAL.vocab]),
					output: ref('P', s.pv, [3, REAL.vocab], {
						label: '3 行概率：每行一个位置',
						rowLabels: [
							`已落地·${wordOf(TRUE.main)}`,
							`草稿₁·${wordOf(s.draft1)}`,
							`草稿₂·${wordOf(s.draft2)}`
						]
					})
				}
			]
		},
		{
			id: 'tgt-words',
			kind: 'NARRATE',
			label: `三行各取 argmax，就是 target 在这三个位置自己要说的词：位置 6 的「${wordOf(argmax(s.pv[0]))}」、位置 7 的「${wordOf(argmax(s.pv[1]))}」。这三个词马上要拿去和草稿比——但要记住：这一步只**算**，比是下一段的事。`,
			formula: '\\hat t_{6+k} = \\arg\\max P^0_{6+k}',
			tensors: [
				{
					name: 'tgt-argmax',
					kind: 'bars',
					shape: [3],
					data: [r3(Math.max(...s.pv[0])), r3(Math.max(...s.pv[1])), r3(Math.max(...s.pv[2]))],
					labels: [
						`位置 6 → ${wordOf(argmax(s.pv[0]))}`,
						`位置 7 → ${wordOf(argmax(s.pv[1]))}`,
						`位置 8 → ${wordOf(argmax(s.pv[2]))}`
					],
					animated: true,
					label: '三个位置各自的 top-1 概率'
				}
			]
		}
	];
}

function verifySteps(s: MtpSample): Step[] {
	const d1 = wordOf(s.draft1);
	const d2 = wordOf(s.draft2);
	const t1 = wordOf(argmax(s.pv[0]));
	const t2 = wordOf(argmax(s.pv[1]));

	return [
		{
			id: 'vfy-cmp',
			kind: 'NARRATE',
			label: `错一位再比：target 在位置 6 给的「${t1}」，判的是草稿写在**位置 7** 的「${d1}」→ 对上；target 在位置 7 给的「${t2}」，判的是草稿写在**位置 8** 的「${d2}」→ 没对上。草稿想赌的永远是下一格，所以比的时候要错开一位。`,
			formula: '\\text{accept}_k=\\big[\\tilde t_{6+k}=\\hat t_{6+k}\\big]',
			tensors: [
				{
					name: 'vfy-p',
					kind: 'row',
					shape: [2],
					row: 0,
					data: [r3(s.pv[0][s.draft1]), r3(s.pv[1][s.draft2])],
					labels: [`target@6 给「${t1}」`, `target@7 给「${t2}」`],
					scaleMax: 1,
					animated: true,
					label: '两个待判的草稿'
				},
				{
					name: 'vfy-ok',
					kind: 'row',
					shape: [2],
					row: 1,
					data: [1, 0],
					labels: [`草稿「${d1}」收下`, `草稿「${d2}」作废`],
					scaleMax: 1,
					label: '逐个判决'
				}
			]
		},
		{
			id: 'vfy-cut',
			kind: 'NARRATE',
			label: `第一个 ✗ 一出现就停：位置 8 之后的草稿不再往下看——不是它猜得离谱，而是它的前提（前一格）已经被换掉了。所以这一轮只收下 1 个草稿。`,
			formula: '\\text{收下}=\\tilde t_{7},\\qquad \\text{作废}=\\tilde t_{8}',
			tensors: [
				{
					name: 'vfy-mask',
					kind: 'row',
					shape: [3],
					data: [1, 1, 0],
					labels: [`${wordOf(TRUE.main)} 已落地`, `${d1} 收下`, `${d2} 作废`],
					scaleMax: 1,
					label: '三格的状态'
				}
			]
		},
		{
			id: 'vfy-bonus',
			kind: 'NARRATE',
			label: `被拒那格不白算：target 在位置 7 已经给出「${t2}」了，直接当 bonus 收下。于是这一轮 1 次前向落 2 个 token——tokens/forward = 1 + 接受数。`,
			formula: '\\text{落地}=\\{t_6,\\ \\hat t_7\\}',
			tensors: [
				{
					name: 'vfy-bonus-bar',
					kind: 'bars',
					shape: [2],
					data: [1, 0.5],
					labels: [`bonus「${t2}」`, '草稿接受率 1/2'],
					animated: true,
					label: '这一轮的账'
				}
			]
		}
	];
}

// ── 推理：提交与账本 ────────────────────────────────────────────

function commitSteps(s: MtpSample): Step[] {
	return [
		{
			id: 'com-cut',
			kind: 'STORE',
			label:
				`把接受的草稿接在主模型自己采的那一格后面，遇到第一个不匹配就停：被拒的那格不浪费——主模型在**同一次前向**里已经把那个位置的词算出来了（「${wordOf(argmax(s.pv[1]))}」），直接用它。所以这一轮 1 次前向净赚 2 个 token。`,
			formula: '\\text{commit} = [\\underbrace{t_{6}}_{\\text{必得}},\\ \\underbrace{t_{7}}_{\\text{接受}}]',
			tensors: [
				{
					name: 'com-cut',
					kind: 'row',
					shape: [3],
					data: [1, 1, 0],
					labels: ['必得「更快」', '接受「生成」', '拒绝「' + wordOf(s.draft2) + '」'],
					scaleMax: 1,
					animated: true,
					label: '这一轮的三个候选'
				}
			]
		},
		{
			id: 'com-tokens',
			kind: 'NARRATE',
			label:
				'账本：普通自回归 1 次前向 = 1 个 token；这里同一次前向 = 1 个自己采的 + 接受下来的草稿数 = 2 个 token。**tokens/forward 从 1 涨到 1 + αγ**（γ = 草稿数，α = 接受率），这就是加速比的来源。',
			formula: '\\text{tokens/forward} = 1 + \\alpha\\gamma',
			tensors: [
				{
					name: 'com-tps',
					kind: 'bars',
					shape: [2],
					data: [1, 2],
					labels: ['普通自回归', '这里（接受 1）'],
					animated: true,
					label: '1 次前向交付几个 token'
				}
			]
		},
		{
			id: 'com-batch',
			kind: 'NARRATE',
			label:
				'但要注意：batch 一大，decode 就从 memory-bound 变成 compute-bound，多验几个 token 不再免费，收益趋近 0。所以投机解码主要用在 batch 小、延迟敏感的场景（单用户对话、离线批量生成的尾部）。',
			tensors: [
				{
					name: 'com-batch',
					kind: 'bars',
					shape: [2],
					data: [2, 1.05],
					labels: ['batch = 1', 'batch = 64'],
					animated: true,
					label: '同一个投机解码方案在不同 batch 下的实际加速'
				}
			]
		}
	];
}

// ── 装配 ────────────────────────────────────────────────────────

export interface MtpDrill {
	id: string;
	title: string;
	desc: string;
	steps: Step[];
	/** 每一步的一行短名（图上小卡 + 步骤条用） */
	shorts: Record<string, string>;
}

export function buildTrainDrills(): Record<string, MtpDrill> {
	const s = SAMPLE;
	return {
		trunk: {
			id: 'trunk',
			title: '主干在槽位 5 的这一步',
			desc: '普通的下一个词预测：只取一行隐藏态，乘共享输出头，得到槽位 6。',
			steps: trunkSteps(s),
			shorts: {
				'trunk-tokens': '查表',
				'trunk-trm': '主干前向',
				'trunk-head': '输出头',
				'trunk-pred': '必得 token'
			}
		},
		mtp1: {
			id: 'mtp1',
			title: 'MTP 头（深度 1）',
			desc: '拼接 → 投影 → 一层 TRM → 共享输出头，猜槽位 7。',
			steps: mtp1Steps(s),
			shorts: {
				'd1-norm': '两路归一化',
				'd1-cat': '拼接 2d',
				'd1-mul': '投影 M₁',
				'd1-trm': '一层 TRM',
				'd1-head': '共享输出头',
				'd1-pred': '猜中槽位 7'
			}
		},
		mtp2: {
			id: 'mtp2',
			title: 'MTP 头（深度 2）',
			desc: '把深度 1 的隐藏态再接一轮，猜槽位 8——越深越难。',
			steps: mtp2Steps(s),
			shorts: {
				'd2-norm': '两路归一化',
				'd2-cat': '拼接 2d',
				'd2-mul': '投影 M₂',
				'd2-trm': '一层 TRM',
				'd2-head': '共享输出头',
				'd2-pred': '猜错槽位 8'
			}
		},
		loss: {
			id: 'loss',
			title: '三处损失怎么合',
			desc: '主干的交叉熵 + 两个 MTP 头的交叉熵（按 λ/D 打折）。',
			steps: lossSteps(s),
			shorts: {
				'loss-prob': '给真值的概率',
				'loss-ce': '交叉熵',
				'loss-mix': '加权求和'
			}
		}
	};
}

export function buildInferDrills(): Record<string, MtpDrill> {
	const s = SAMPLE;
	return {
		draft: {
			id: 'draft',
			title: '一次前向，3 个候选',
			desc: '主干给出必得的 token，两个 MTP 头接着各猜一个——都不额外做大前向。',
			steps: draftSteps(s),
			shorts: {
				'inf-prompt': '提示 5 词',
				'inf-trunk': '主干前向',
				'inf-main': '主模型输出',
				'inf-pred': '必得 token',
				'inf-d1-norm': '草稿头 1 归一化',
				'inf-d1-cat': '草稿头 1 投影',
				'inf-d1-trm': '草稿头 1 计算',
				'inf-d1-head': '草稿 d₁',
				'inf-d2-cat': '草稿头 2 输入',
				'inf-d2-trm': '草稿头 2 计算',
				'inf-d2-head': '草稿 d₂'
			}
		},
		target: {
			id: 'target',
			title: 'target：整条再读一遍',
			desc: '3 个位置排成一批，一次前向各出一个分布——只算，不比。',
			steps: targetSteps(s),
			shorts: {
				'tgt-in': '3 个位置入批',
				'tgt-h': '一次前向',
				'tgt-prob': '3 行概率',
				'tgt-words': '各取 argmax'
			}
		},
		verify: {
			id: 'verify',
			title: 'verify：逐个比草稿',
			desc: '错一位对上：target 在位置 k 的词判草稿在位置 k+1 的词。',
			steps: verifySteps(s),
			shorts: {
				'vfy-cmp': '错位对答案',
				'vfy-cut': '第一个 ✗ 就停',
				'vfy-bonus': '被拒那格当 bonus'
			}
		},
		commit: {
			id: 'commit',
			title: '提交与账本',
			desc: '首个不匹配就截断，tokens/forward = 1 + 接受数。',
			steps: commitSteps(s),
			shorts: {
				'com-cut': '截断提交',
				'com-tokens': 'tokens/forward',
				'com-batch': 'batch 的影响'
			}
		}
	};
}

