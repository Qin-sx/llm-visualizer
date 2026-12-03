/**
 * 推理视图的时间轴：7 个阶段，讲的是「训练完之后，这张图怎么拿来加速」。
 *
 * 一轮的节奏是：主模型前向一次（采 1 个）→ MTP 链顺手给 **2 个**草稿
 * → 下一轮的前向把「最后一个已落地的 token + 三个草稿」整条再读一遍（**target**：每个位置各出一个词）
 * → 拿那些词逐个和草稿比（**verify**：第一个 ✗ 就截断）→ 收下被接受的格子。
 *
 * target 和 verify 是两件事，所以各占一段：前者是「算」，后者是「比」。
 * 而且它们**都不额外花前向**：那一次前向反正要跑，验证只是把它的输出摊开逐格看。
 */
import { buildPhases, type MtpPhase, type MtpProgram } from './program';
import { TOTAL_FORWARDS, TOTAL_TOKENS } from './inferDemo';
import { MISS_WORD, VERIFY_WORD } from './flow';

export const INFER_ORDER = ['prefix', 'fwd1', 'target', 'verify', 'commit', 'fwd2', 'speedup'] as const;

const RAW: Omit<MtpPhase, 'startMs'>[] = [
	{
		id: 'prefix',
		title: '0 · 推理时只剩这一条链',
		hint: '三列并排：主模型 → MTP 第 1 轮 → MTP 第 2 轮，同一份权重依次往下跑',
		detail: [
			'训练图上只在训练时存在的部分（Target 行、CE、用真值填的 Emb）这里一个都没有；剩下的只有「前向 → 采样 → 把采出来的 token 喂回下一列」。',
			'每一列顶部都是同一个动作：Pᵏ → 采样。主模型给自己那格采样，MTP 块给后面两格各采一个草稿。'
		],
		formula: ['\\text{prefix}=\\text{投机 解码 让 大模型 推理},\\quad |\\text{prefix}|=5'],
		durationMs: 2000
	},
	{
		id: 'fwd1',
		title: '1 · 一次前向：1 个真 token + 3 个草稿',
		hint: '主模型采「更快」；MTP 链接着给出草稿「生成」「完成」',
		detail: [
			'主模型这次前向本来就要算：主干对整条序列并行，最后一个位置的 h⁰ 经 OutHead 得 P⁰，采出「更快」。',
			'顺手把 h⁰ 交给第 2 列：它要的第二个输入是 Emb(刚采的 token)，于是同一个 MTP 头给出第 7 格的草稿「生成」。',
			'第 3 列把「生成」再嵌一遍，接着给出第 8 格的草稿「完成」。两格草稿都只是候选，还没有经过任何验证。'
		],
		formula: [
			't_6\\sim P^0,\\qquad \\tilde t_7\\sim P^1,\\qquad \\tilde t_8\\sim P^2'
		],
		durationMs: 2200
	},
	{
		id: 'target',
		title: '2 · target：整条再读一遍，每个位置各出一个词',
		hint: '把「更快 · 生成 · 完成」整条塞进主干：位置 6 给出「生成」，位置 7 给出「解码」',
		detail: [
			'这一段只**算**、不**比**：主干对整条序列并行，三个位置同时各出一个分布——位置 i 的分布就是「再往后一个词会是什么」。',
			'decode 时这活是 memory-bound：算 1 个位置和算 3 个位置耗时几乎一样。投机解码的加速，全从「一次前向顺手算完后面几格」来。',
			'它也不是额外开销：下一轮本来就要从最后一个被接受的 token 往后接着算，这次前向反正得跑，验证只是顺手把它的输出拿来对答案。'
		],
		formula: [
			'P^0_6,\ P^0_7,\ P^0_8=\mathrm{softmax}(W_{head}\,h_{6..8})',
			'\text{三个位置并行：一次前向}'
		],
		durationMs: 2600
	},
	{
		id: 'verify',
		title: '3 · verify：拿那些词逐个比草稿',
		hint: `位置 6 的「生成」= 草稿「生成」✓；位置 7 的「${VERIFY_WORD}」≠ 草稿「${MISS_WORD}」✗ → 截断（第 3 个草稿同理，下钻矩阵里只摆 3 个位置）`,
		detail: [
			'比的是**错开的两格**：target 在位置 k 给出的词，判的是草稿写在位置 k+1 的那个词——草稿想赌的正是下一格。',
			`第 1 格对上 → 收下草稿「生成」；第 2 格没对上 → 后面全部作废（第 3 个草稿「结束」连比都不用比）。不是因为它猜得离谱，而是它的前提（前一格）已经被换掉了。`,
			`被拒那格不白算：target 已经在位置 7 给出「${VERIFY_WORD}」，直接当 bonus 收下——所以 1 次前向能落 2 个 token。`
		],
		formula: ['\text{accept}_k=\big[\tilde t_{6+k}=\arg\max P^0_{6+k}\big]'],
		durationMs: 2400
	},
	{
		id: 'commit',
		title: '4 · 落：接受的才算数',
		hint: '✓ 的两格收下，第一个 ✗ 之后一律作废：这一轮落 2 个 token',
		detail: [
			'收货的是第 7 格的草稿「生成」；第 8 格起的草稿全部作废——不是因为它猜得离谱，而是因为它的前提（前一格）已经被换掉了。',
			'被拒的那格不浪费：下一轮就从这个位置重新起猜，草稿链重来一遍。这一轮落地 2 个 token，白赚 1 个。'
		],
		formula: [
			'\\text{落地}=\\{t_6,\\ \\tilde t_7\\},\\qquad \\text{丢弃}=\\{\\tilde t_8\\}'
		],
		durationMs: 2000
	},
	{
		id: 'fwd2',
		title: '5 · 再下一轮：三个草稿全中',
		hint: `主模型采「${VERIFY_WORD}」；草稿「然后」「就」都对 → 一次落 3 个 token`,
		detail: [
			'这一轮运气好：三个草稿都跟主模型一致，于是 1 次前向推进了 4 格。',
			'每一轮的工作量都是**一次主模型前向**，跟草稿猜了几格无关；猜中的格数决定这一轮赚多少。'
		],
		formula: ['\\text{落地}=\\{t_8,\\ \\tilde t_9,\\ \\tilde t_{10}\\}'],
		durationMs: 2200
	},
	{
		id: 'speedup',
		title: '6 · 账：接受率决定加速比',
		hint: `${TOTAL_FORWARDS} 次前向出了 ${TOTAL_TOKENS} 个 token；论文实测接受率 85%–90%，TPS 1.8×`,
		detail: [
			'平均每轮落地的 token 数 = 1 + 期望接受数。这里演示故意放了一次「第二个草稿不过」（3/4 的草稿被接受），所以是 2.5×。',
			'论文 DeepSeek-V3 §5.4.3（arXiv:2412.19437）：第二个 token 接受率 85%–90%，端到端吞吐 1.8×。',
			'不想加速也行：把 MTP 模块整块丢掉，主模型独立照跑，训练没白做——这就是 DeepSeek 说的「训练时加、推理时可选」。'
		],
		formula: [
			'\\text{tokens/forward}=\\tfrac{5}{2}=2.5',
			'\\text{论文：}1+0.85\\ldots0.90\\approx 1.8\\times'
		],
		durationMs: 2000
	}
];

export function buildInferProgram(): MtpProgram {
	const phases = buildPhases(RAW);
	const last = phases[phases.length - 1];
	return { phases, totalMs: last.startMs + last.durationMs };
}

/** 这一帧正在讲哪一次前向（下标进 ROUNDS），没有则 -1 */
export function activeForward(id: string): number {
	const i = (INFER_ORDER as readonly string[]).indexOf(id);
	if (i < 0) return -1;
	return i >= 5 ? 1 : 0;
}

