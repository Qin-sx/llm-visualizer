import { buildPhases, type MtpPhase, type MtpProgram } from './program';

/**
 * 投机解码的谱系：一条「怎么把 γ 个 token 一次想出来」的演化线。
 *
 * 每一站只回答三个问题：
 *   ① 吃什么（输入是 token 还是 target 的特征，几层）
 *   ② 怎么出（串行 γ 步 / 块并行一次 / 扩散去噪）
 *   ③ 怎么算数（target 验证 / 自己就是生成者）
 *
 * 七站的顺序按论文时间排：EAGLE(2024.01) → EAGLE-2(2024.06) → MTP(2024.12)
 * → EAGLE-3(2025.03) → LLaDA2.1(2026.02) → DFlash(2026.02) → DSpark(内部实现，与 DFlash 同期)。
 */

export type RungId = 'eagle' | 'eagle2' | 'mtp' | 'eagle3' | 'llada' | 'dflash' | 'dspark';

/** 起草的四种形态：串行链 / 草稿树 / 块并行 / 扩散去噪 */
export type Mode = 'serial' | 'tree' | 'block' | 'diffusion';

export interface Rung {
	id: RungId;
	/** 谱系条上的短名 */
	short: string;
	name: string;
	year: string;
	paper?: string;
	paperName?: string;
	/** 谱系条下面一行字 */
	tagline: string;
	mode: Mode;
	/** 没有独立 drafter（LLaDA 2.1 是本体自己并行生成） */
	self?: boolean;
	/** 图里三个盒子的标题与副标 */
	input: string;
	inputSub: string;
	draftBox: string;
	draftSub: string;
	verify: string;
	verifySub: string;
	commit: string;
	commitSub: string;
	/** 图右侧的「账」 */
	gain: string;
	gainSub: string;
	/** 一次前向出几个（表头用，短） */
	once: string;
	/** 块内能不能互相看见（表头用，短） */
	dep: string;
	/** 落地方式（表头用，短） */
	land: string;
	/** 谱系条下面的注脚 */
	note: string;
	/** 右卡的三条要点 */
	facts: string[];
	/** 演化矩阵里的五格 */
	tDraft: string;
	tOnce: string;
	tDep: string;
	tLand: string;
	tSpeed: string;
	phases: MtpPhase[];
}

/** 每一步该给多长时间：按「要画多少东西」估，不是一律一样长 */
const DUR: Record<string, number> = {
	in: 2400, // 一列：token → Emb → 主干 → h → OutHead → 采样
	draft: 4600, // 默认：多列/多拍，各站再单独调
	verify: 3000, // 阶梯：第 k 个 batch 多一个 token
	gain: 2600 // 收尾：一段结论 + 数字
};

const S = (
	id: string,
	title: string,
	hint: string,
	detail: string[],
	formula: string[] = [],
	durationMs = DUR[id] ?? 2400
) => ({
	id,
	title,
	hint,
	detail,
	formula,
	durationMs
});

export const RUNGS: Rung[] = [
	{
		id: 'eagle',
		once: '1 个 / 次',
		dep: '看不见（因果链）',
		land: '逐位验，截断即停',
		short: 'EAGLE',
		name: 'EAGLE',
		year: '2024.01',
		paper: 'https://arxiv.org/abs/2401.15077',
		paperName: 'arXiv 2401.15077',
		tagline: '在「特征」上自回归 —— 草稿头只学一层',
		mode: 'serial',
		input: '倒数第二层的 h + 提前一步的 token',
		inputSub: 'feature-level autoregression',
		draftBox: '1 层 decoder（与 target 同构）',
		draftSub: '输出 h → 乘 target 的 lm_head',
		verify: 'target 并行验，第一个 ✗ 截断',
		verifySub: '树/链都可，这里画链',
		commit: '落地 k 个 + 1 个 bonus',
		commitSub: '被拒那一格的分布当 bonus',
		gain: '2.7–3.5×',
		gainSub: 'LLaMA2-Chat 70B，分布无损',
		note: '第一个把「草稿」从 token 级搬到特征级的做法',
		tDraft: '1 层 · 特征输入',
		tOnce: '串行 γ 步',
		tDep: '天然因果，不用补',
		tLand: 'target 验证',
		tSpeed: '2.7–3.5×',
		facts: [
			'草稿头只训 **1 层**，输入是 target 倒数第二层的 h —— 这是「特征级投机」的开端。',
			'把 token 序列整体提前一步当锚，压住了特征自回归的不确定性。',
			'推理形状还是串行链：γ 个草稿 = γ 次前向。'
		],
		phases: buildPhases([
			S(
				'in',
				'① 输入 · 倒数第二层的 h + 提前一步的 token',
				'两个观察：特征级比 token 级直，但特征本身不确定',
				[
					'① 在**特征**（倒数第二层）上做自回归，比在 token 上做更省事：特征里已经含了「下一个词该长什么样」的信息。',
					'② 但特征本身带不确定性，光靠它预测会漂。解法是把 **token 序列整体提前一步** 当锚——draft 头同时看 h 和「当前这个词」的嵌入。'
				],
				['h^{(L-1)}_{t-1}\\ \\|\\ \\mathrm{emb}(t)'],
				2400
			),
			S(
				'draft',
				'② 起草 · 1 层 decoder，串行想 γ 步',
				'与 target 同构的一层，只多这一层',
				[
					'输出 h 之后直接乘 **target 的 lm_head** 采样——不新学词表，分布天然贴着 target。',
					'采出的 token 嵌回去再走一层……第 k 步吃第 k−1 步的草稿，是一条**竖直的链**：γ 个草稿要 γ 次前向。'
				],
				[],
				5400
			),
			S(
				'verify',
				'③ 验证 · target 并行，第一个 ✗ 截断',
				'整条喂一次，逐位置比对',
				[
					'把「已落地 + 草稿」一次送进 target，每个位置各出一个词，逐个和草稿比。',
					'对上的留下；第一个对不上的丢掉，并把**它的分布**当 bonus 直接采一个——这一步保证分布无损。'
				],
				[],
				3200
			),
			S(
				'gain',
				'④ 收益 · 2.7–3.5×，分布无损',
				'drafter 只有一层，换来的加速却接近 3 倍',
				[
					'LLaMA2-Chat 70B 上延迟 2.7–3.5×、吞吐翻倍，输出分布与 target 一致。',
					'代价：链是串行的，γ 越大延迟越高，所以实践里 γ 只取 3–5。'
				],
				['\\text{speedup}\\approx 2.7\\!-\\!3.5\\times'],
				2600
			)
		])
	},
	{
		id: 'eagle2',
		once: '1 个 / 次 × 多条路径',
		dep: '看不见旁支（只看祖先）',
		land: '整棵树验完，取最长接受路径',
		short: 'EAGLE-2',
		name: 'EAGLE-2',
		year: '2024.06',
		paper: 'https://arxiv.org/abs/2406.16858',
		paperName: 'arXiv 2406.16858',
		tagline: '草稿从一条链长成一棵树 —— 扩展 + 重排，一次验多路',
		mode: 'tree',
		input: '同一份 h + 一条正在走的路径',
		inputSub: '喂进去的是一棵「草稿树」',
		draftBox: '还是 1 层 draft 头，但一次算很多个节点',
		draftSub: '树注意力：每个节点只看自己的祖先',
		verify: 'tree attention 一次验完整棵',
		verifySub: '取最长的一条接受路径',
		commit: '只落地那条路径',
		commitSub: '旁支全丢，但没白算——它们买到了命中率',
		gain: '3.05–4.26×',
		gainSub: '比 EAGLE-1 再快 20–40%',
		note: '形状第一次变了：仍是串行，但「一次前向」里装下了一条以上的路',
		tDraft: '1 层 · 特征输入',
		tOnce: '树形：一次验多路',
		tDep: '只看祖先，不看不相关分支',
		tLand: '取最长接受路径',
		tSpeed: '3.05–4.26×',
		facts: [
			'草稿从**一条链**变成**一棵树**：每轮扩展几个候选，再用 target 的特征给节点打分、剪枝。',
			'树注意力保证「每个节点只看自己的祖先」，所以整棵树能在**一次前向**里算完。',
			'验证也是一次：整棵树喂进去，取最长的一条全部对上的路径。'
		],
		phases: buildPhases([
			S(
				'in',
				'① 输入 · 同一份 h，这次要分叉',
				'链只有一个未来，树同时押好几条',
				[
					'前一步和 EAGLE 完全一样：拿 target 倒数第二层的 h、拼上「下一个词的嵌入」。',
					'区别在下一步——链只往前走一格，树要**同时展开几个节点**，每个节点都代表「单词可能是它」。'
				],
				['h^{(L-1)}_{t-1}\\ \\|\\ \\mathrm{emb}(t)'],
				2400
			),
			S(
				'draft',
				'② 起草 · 先扩展，再重排',
				'扩展看草稿头的把握，重排看 target 的脸色',
				[
					'**扩展**：从当前树里挑出几个「草稿头最有把握」的节点往下加深，树宽随预算变，静态树是固定形状，EAGLE-2 是动态的。',
					'**重排**：把每个节点的 token 位置喂给 target，用它的特征给节点打分，分低的直接剪掉——不浪费验证名额。'
				],
				[],
				5400
			),
			S(
				'verify',
				'③ 验证 · 树注意力一次验完整棵',
				'每个节点只看祖先，所以能并行',
				[
					'把整棵树按 **tree attention** 排成一个 batch：节点 i 的注意力只允许落在自己的祖先上（这跟因果掩码长得不一样，是一条条互不交叉的路径）。',
					'一次前向验完，从根往下找**最长的一条全部对上**的路径——这就是这一轮的产出。'
				],
				[],
				3000
			),
			S(
				'gain',
				'④ 收益 · 3.05–4.26×',
				'树越大越省，但每一次前向也更贵',
				[
					'LLaMA-3-Instruct 上 3.05–4.26×，比 EAGLE-1 再快 20–40%，输出分布仍与 target 一致。',
					'代价：树的节点数就是 batch 大小，树太宽会把一次前向的算力吃掉——所以「多宽」是要调的旋钮。'
				],
				['\\text{speedup}\\approx 3.05\\!-\\!4.26\\times'],
				2600
			)
		])
	},
	{
		id: 'mtp',
		once: '1 个 / 次',
		dep: '看不见（因果链）',
		land: '逐位验，截断即停',
		short: 'MTP',
		name: 'MTP（DeepSeek-V3）',
		year: '2024.12',
		paper: 'https://arxiv.org/abs/2412.19437',
		paperName: 'arXiv 2412.19437',
		tagline: '把草稿头做进预训练 —— 模型自带 N 个 nextn 层',
		mode: 'serial',
		input: '上一深度的 h + 真值 token 嵌入',
		inputSub: '训练时 teacher forcing',
		draftBox: '1 层 nextn 头（共享 Emb / OutHead）',
		draftSub: 'e_proj + h_proj → 一层 → 共享 OutHead',
		verify: '推理时当草稿头，验证同 EAGLE',
		verifySub: '一次前向整条验',
		commit: '落地 k 个 + 1 个 bonus',
		commitSub: '与 EAGLE 同一条验证链',
		gain: '不额外训 drafter',
		gainSub: '预训练时顺手长出来，不用另训一个模型',
		note: '草稿能力不再是外挂，而是权重的一部分',
		tDraft: '1 层 nextn · 共享词表',
		tOnce: '串行 γ 步',
		tDep: '天然因果，不用补',
		tLand: 'target 验证',
		tSpeed: '≈2×（EAGLE 式）',
		facts: [
			'把 nextn 头做进 **预训练**：不用单独训 drafter，权重里自带。',
			'与主模型共享 Emb / OutHead，多一个深度只多一个投影 + 一层 Transformer。',
			'形状与 EAGLE 相同 —— 串行，加速上限也在 2× 上下。'
		],
		phases: buildPhases([
			S(
				'in',
				'① 输入 · 上一深度的 h + 真值 token 嵌入',
				'两个输入、一个输出，第 k 层吃第 k−1 层的 h',
				[
					'每个 nextn 模块只做三步：把上一层要预测的那个词的嵌入拼进上一层传来的 h、乘一个 2d→d 的投影、过**一层** Transformer。',
					'训练靠 teacher forcing 喂真值，链才不断；Emb 与 OutHead 都和主模型**共享**。'
				],
				['h^{k-1}_i \\ \\|\\ \\mathrm{Emb}(t_{i+k})'],
				2400
			),
			S(
				'draft',
				'② 起草 · 1 层 nextn 头，串行想 γ 步',
				'结构上就是 EAGLE 的「同一个模型」版本',
				[
					'推理时同样是一步一个 token：第 k 步的输入是第 k−1 步的输出 h 加上刚采出的词的嵌入。',
					'区别在于它**不是后训的 drafter**——这些层在预训练时就和主模型一起训好了，权重里天然带着「多想几步」的能力。'
				],
				[],
				5200
			),
			S(
				'verify',
				'③ 验证 · 当草稿头，验法和 EAGLE 一样',
				'把草稿接在已落地前缀后面，一次验完',
				[
					'验证逻辑与 EAGLE 完全一致：整条喂进 target，逐位置比对，第一个 ✗ 截断。',
					'所以 MTP 与 EAGLE 的差别不在推理侧，而在**草稿头从哪来**：一个是外挂训练，一个是预训练自带。'
				],
				[],
				3000
			),
			S(
				'gain',
				'④ 收益 · 省掉一次 drafter 训练',
				'代价是链仍然是串行的',
				[
					'不需要单独训 drafter、不需要额外存一份权重，部署时只多一层（V3 线上就是 1 层）。',
					'但它的形状和 EAGLE 一样是**竖着的链**：γ 个草稿 = γ 次前向，接受率再高也压不住延迟随 γ 线性涨。'
				],
				[],
				2800
			)
		])
	},
	{
		id: 'eagle3',
		once: '1 个 / 次',
		dep: '看不见（因果链）',
		land: '逐位验，截断即停',
		short: 'EAGLE-3',
		name: 'EAGLE-3',
		year: '2025.03',
		paper: 'https://arxiv.org/abs/2503.01840',
		paperName: 'arXiv 2503.01840',
		tagline: '放弃预测特征，直接预测 token —— 于是吃得下更多数据',
		mode: 'serial',
		input: '多层特征融合（training-time test）',
		inputSub: '不再只喂倒数第二层',
		draftBox: '1 层 · 直接出 token 分布',
		draftSub: 'training-time test 对齐训练与推理',
		verify: 'target 并行验（同一条链）',
		verifySub: '第一个 ✗ 截断',
		commit: '落地 k 个 + 1 个 bonus',
		commitSub: '与 EAGLE 相同',
		gain: '最高 6.5×',
		gainSub: '比 EAGLE-2 再快 1.4×；batch=64 时吞吐 +1.38×',
		note: '数据红利第一次真正吃到草稿头上',
		tDraft: '1 层 · 直接出 token',
		tOnce: '串行 γ 步',
		tDep: '天然因果，不用补',
		tLand: 'target 验证',
		tSpeed: '最高 6.5×',
		facts: [
			'弃掉「预测特征」，改成 **直接预测 token**，于是吃得下更多训练数据。',
			'多层特征融合 + training-time test，抹平训练与推理的输入分布差。',
			'加速上限抬到 6.5×，但仍然是串行链。'
		],
		phases: buildPhases([
			S(
				'in',
				'① 输入 · 多层特征融合 + 提前一步的 token',
				'「特征预测」这个约束被指认为瓶颈',
				[
					'EAGLE 系列发现：**加大训练数据对 EAGLE 收益有限**，因为它的目标被钉死在「预测 target 的顶层特征」上——特征里装不下的信息，数据再多也学不到。',
					'EAGLE-3 换成**多层特征融合**：不只取倒数第二层，把中间几层的 h 拼起来喂给 draft 头。'
				],
				['\\text{fuse}(h^{(l_1)},\\dots,h^{(l_m)})'],
				2600
			),
			S(
				'draft',
				'② 起草 · 直接预测 token，不再预测特征',
				'+ training-time test',
				[
					'目标从「预测 h」改成「预测下一个 token 的分布」，draft 头于是能直接从数据里学语言，而不是学 target 的中间表示。',
					'**training-time test**：训练时就按推理的方式自回归（把自己上一步的输出喂回去），消除训练/推理的分布错位。'
				],
				[],
				4800
			),
			S(
				'verify',
				'③ 验证 · target 并行，同一条链',
				'验证侧没有变',
				[
					'草稿依然是串行想出来的 γ 步，验证依然是一次前向逐位置比对、第一个 ✗ 截断。',
					'所以从谱系上看，EAGLE-3 换的是**草稿的质量上限**，不是草稿的**形状**。'
				],
				[],
				3200
			),
			S(
				'gain',
				'④ 收益 · 最高 6.5×',
				'Qwen/LLaMA 系列上普遍 3–4×',
				[
					'论文报告最高 6.5×，比 EAGLE-2 再快约 1.4×；batch=64 的部署下吞吐提升 1.38×。',
					'瓶颈依旧：串行。要再往上，只能换形状——让 γ 个位置**同时**算出来。'
				],
				['\\text{speedup}\\le 6.5\\times'],
				2600
			)
		])
	},
	{
		id: 'llada',
		once: '整块（先铺 mask）',
		dep: '块内并行',
		land: '整块出 + T2T 改错',
		short: 'LLaDA2.1',
		name: 'LLaDA 2.1',
		year: '2026.02',
		paper: 'https://arxiv.org/abs/2602.08676',
		paperName: 'arXiv 2602.08676',
		tagline: '不玩草稿-验证了：本体就是块并行，还能「改」',
		mode: 'diffusion',
		self: true,
		input: '一整块 [MASK]',
		inputSub: 'M2T：掩码 → token',
		draftBox: 'LLaDA 本体（100B，block diffusion）',
		draftSub: '没有独立 drafter，也没有 target 来验',
		verify: '没有验证这一步',
		verifySub: '它自己就是生成者',
		commit: '去噪 T 步，整块落地',
		commitSub: 'T2T 编辑就地改错',
		gain: '892 TPS',
		gainSub: '100B 模型 · HumanEval+',
		note: '把「并行」从草稿范式推进到本体范式',
		tDraft: '本体（无 drafter）',
		tOnce: '整块并行',
		tDep: '扩散隐式建模 + T2T 编辑',
		tLand: '无需验证',
		tSpeed: '892 TPS（100B）',
		facts: [
			'扩散 LLM：一次铺一整块，**本体就是并行**，不需要 drafter。',
			'M2T（填 mask）与 **T2T（就地编辑）** 联合阈值调度，S / Q 双模式。',
			'代价是要换模型 —— 不是给现有自回归模型加个头就能得到。'
		],
		phases: buildPhases([
			S(
				'in',
				'① 输入 · 一整块 [MASK]',
				'扩散 LLM 的起点不是前缀，是一排空洞',
				[
					'自回归模型一次只能出 1 个 token；扩散语言模型一次铺一整块位置，先全填 [MASK]。',
					'于是「并行」不再需要 drafter 去猜——**本体自己就是并行的**。'
				],
				[],
				2600
			),
			S(
				'draft',
				'② 起草 · 去噪 + 编辑：M2T 与 T2T 联合阈值',
				'LLaDA2.1 的核心改动',
				[
					'**M2T**（mask → token）：每一步把最有把握的几个 mask 定下来，阈值越低填得越多、越快也越险。',
					'**T2T**（token → token 编辑）：已经填好的位置还能**就地改写**——这是自回归模型做不到的动作，错一个不会污染后面整条。'
				],
				['\\text{keep}=\\mathbb{1}[\\,p>\\tau\\,]\\ \\cup\\ \\text{T2T edit}'],
				5200
			),
			S(
				'verify',
				'③ 验证 · 没有这一步：它自己就是生成者',
				'这是谱系上的分水岭',
				[
					'投机解码的整条「草稿 → 验证 → 落地」流水线在这里消失了：没有小模型、没有接受率、没有 KV 回灌。',
					'换来的是两个模式：**S 模式**压低 M2T 阈值、靠 T2T 精修；**Q 模式**阈值保守、质量优先。'
				],
				[],
				2000
			),
			S(
				'gain',
				'④ 收益 · 100B 上 892 TPS',
				'并行度换吞吐，这次换在了本体上',
				[
					'HumanEval+ 892 TPS、BigCodeBench 801 TPS、LiveCodeBench 663 TPS（100B 模型）。',
					'代价：要换模型——不是给现有自回归模型加个草稿头就能得到的。'
				],
				['\\text{892 TPS @ 100B}'],
				2800
			)
		])
	},
	{
		id: 'dflash',
		once: 'γ 个 / 次',
		dep: '块内并行',
		land: '逐位验，截断即停',
		short: 'DFlash',
		name: 'DFlash',
		year: '2026.02',
		paper: 'https://arxiv.org/abs/2602.06036',
		paperName: 'arXiv 2602.06036',
		tagline: '把扩散模型降级成草稿头 —— 一次前向铺一整块',
		mode: 'block',
		input: 'target 的 context features',
		inputSub: '从 target 抽出来的上下文条件',
		draftBox: '轻量 block diffusion drafter',
		draftSub: '一次前向出整块，不串行',
		verify: 'target 并行验（与 EAGLE 同链）',
		verifySub: '接受率靠草稿质量撑住',
		commit: '落地 k 个 + 1 个 bonus',
		commitSub: '标准投机解码落地',
		gain: '>6×',
		gainSub: '比 EAGLE-3 最高再快 2.5×',
		note: '扩散模型的问题（质量）用「只当 drafter」绕过去了',
		tDraft: 'block diffusion · 轻量',
		tOnce: '一次前向整块',
		tDep: '扩散去噪隐式补',
		tLand: 'target 验证',
		tSpeed: '>6×（≈2.5× EAGLE-3）',
		facts: [
			'把 block diffusion 模型 **只当 drafter**，绕开「扩散质量差」的老问题。',
			'条件在 target 的 context features 上，一次前向出整块草稿。',
			'验证链路完全复用：换起草器、不换验证器。'
		],
		phases: buildPhases([
			S(
				'in',
				'① 输入 · target 的 context features',
				'草稿不是凭空的，先看 target 怎么理解上下文',
				[
					'DFlash 从 target 里抽出一层（或多层）上下文特征，当成扩散 drafter 的**条件**。',
					'这一步决定了它和「自己训一个小扩散模型」的区别：条件来自 target，分布才贴得上。'
				],
				[],
				2400
			),
			S(
				'draft',
				'② 起草 · 轻量 block diffusion，一次前向出整块',
				'γ 个草稿 = 1 次前向，不是 γ 次',
				[
					'整块位置同时去噪：第 0 步全是 mask，几步之后整块变成 token。',
					'于是「起草」的延迟与 γ 基本无关——这是与 EAGLE / MTP 最本质的差别。'
				],
				['\\gamma\\ \\text{tokens}\\ \\leftarrow\\ 1\\ \\text{forward}'],
				3400
			),
			S(
				'verify',
				'③ 验证 · target 并行，同一条链',
				'草稿变便宜了，验证还是那一次',
				[
					'验证逻辑原封不动：整条喂给 target，逐位置比对，第一个 ✗ 截断，被拒格当 bonus。',
					'所以 DFlash 是「换掉起草器、保留验证器」——工程上最容易插进现有推理栈。'
				],
				[],
				2800
			),
			S(
				'gain',
				'3 · 账：>6×，比 EAGLE-3 再快 2.5×',
				'并行起草第一次在自回归 target 上跑通',
				[
					'论文报告跨模型、跨任务 >6× 无损加速，最高比 EAGLE-3 再快 2.5×。',
					'留下的问题：块内互相看不见，靠扩散隐式补；后面 DSpark 换成了显式的 **Markov 头** + confidence 截断。'
				],
				['\\text{speedup}>6\\times'],
				2600
			)
		])
	},
	{
		id: 'dspark',
		once: 'γ 个 / 次',
		dep: 'Markov 头补',
		land: 'confidence 截断',
		short: 'DSpark',
		name: 'DSpark',
		year: '2026',
		tagline: '块并行 + 显式修正：Markov 补位、confidence 砍尾',
		mode: 'block',
		input: '多层 target hidden（main_proj 融合）',
		inputSub: '7/22/38/54/69 层拼接后投影',
		draftBox: '3 层半自回归 drafter',
		draftSub: 'block_full_attn：块内一次算完',
		verify: 'target 整条验 + confidence 再砍一刀',
		verifySub: '接受长度取两者较小',
		commit: '只回灌 committed 前缀的 KV',
		commitSub: 'kv_from_hidden',
		gain: '63.15% / 3.16',
		gainSub: '块 5 实测接受率 / 平均接受长度',
		note: '把 DFlash 的「隐式补」换成两个显式头',
		tDraft: '3 层 · 半自回归',
		tOnce: '一次前向铺满块',
		tDep: 'Markov 低秩头显式补',
		tLand: '验证 + confidence',
		tSpeed: '3.16 tok/前向（块 5）',
		facts: [
			'块并行 + 两个显式头：**Markov** 补块内依赖、**confidence** 砍尾巴。',
			'draft KV 只回灌已落地前缀，输入是 target 多层 hidden 融合。',
			'实测块 5：接受率 63.15%、平均接受 3.16 个 token。'
		],
		phases: buildPhases([
			S(
				'in',
				'① 输入 · 多层 target hidden 融合',
				'main_proj 把好几层的 h 拼起来再投影',
				[
					'不只取最后一层：把第 7/22/38/54/69 层的 h 拼起来，过 **main_proj** 投到 drafter 的宽度。',
					'好处是草稿头能同时看到「浅层的词形」和「深层的语义」。'
				],
				[],
				2400
			),
			S(
				'draft',
				'② 起草 · 3 层半自回归，一次铺满块',
				'块内并行，块与块之间仍按前缀走',
				[
					'块首放上一步的 bonus token，其余位置放 noise token，一次前向算完 γ+1 个位置。',
					'**block_full_attn** 让块内每个位置都能看完整前缀——并行的是「位置」，不是「序列」。'
				],
				[],
				4400
			),
			S(
				'verify',
				'③ 验证 · 整条并行验 + confidence 砍尾',
				'两道闸：先对答案，再看把握',
				[
					'先在 target 里整条验一遍（与 DFlash / EAGLE 同一条链），得到 verify 接受长度。',
					'再叠一刀 **confidence 头**：逐位自评，累积把握跌破阈值就截断；最终 **len = min(len_verify, len_conf)**。'
				],
				['\\text{len}=\\min(\\text{len}_{\\text{verify}},\\text{len}_{\\text{conf}})'],
				3200
			),
			S(
				'gain',
				'④ 收益 · 63.15% / 3.16',
				'块 5，开 PCP 后 58.85% / 2.94',
				[
					'块大小 5 时接受率 63.15%、平均接受长度 3.16；开 PCP 后降到 58.85% / 2.94。',
					'比纯扩散草稿多花的只有两个低秩头与一次 confidence 截断——没有多一次前向。'
				],
				['\\text{tokens/forward}=1+\\mathbb{E}[\\text{accept}]'],
				2800
			)
		])
	}
];

/**
 * 图上用的是缩小的示意数字（词表 8 个词、隐宽 8、rank 3…），
 * 这里写清楚每一项在真实模型里是多少，免得把示意当成配置。
 */
export const REAL: Record<RungId, string> = {
	eagle: '图里画 4 个草稿、8 个候选词。真实：γ = 4，词表 32k（LLaMA-2 系），d = 4096，起草头 1 层、只训两个投影。',
	eagle2:
		'图里画 4 个节点的小树、8 个候选词。真实：树深 6，每步按 top-k 扩展、按预算剪到几十个节点；词表 32k，d = 4096。',
	mtp: '图里画 2 轮、每轮 3 个草稿、8 个候选词。真实：DeepSeek-V3 只训了 1 个 nextn 模块（1 层），d = 7168，词表 129280；线上按 num-steps 3 连跑 3 次取 3 个草稿。',
	eagle3:
		'图里画 4 个草稿、8 个候选词、三层特征。真实：树同 EAGLE-2（深度 6 → 8），多层特征取「浅 / 中 / 深」三层，d = 4096。',
	llada:
		'图里画 5 个格子、T = 4 步、8 个候选词。真实：块大小与步数按采样配置取（块更大、步数更多），模型 100B，词表十万级。',
	dflash:
		'图里画 5 个槽、8 个候选词。真实：块大小 16（LLaMA-3.1 用 10）、drafter 5 层、d = 4096、词表 32k / 128k。',
	dspark:
		'图里画块 5、词表 8、rank 3、隐宽 8，用一条 0.50 的演示线代替预算。真实：块 5（--speculative-dspark-block-size，验窗 = 块 + 1）、词表约 13 万、rank 256、隐宽 5120、drafter 3 层；送验几个不靠阈值 —— 逐位 sigmoid 连乘成存活概率，调度器按存活概率降序取满预算（预算由 SPS 成本表按吞吐最优在线求解），STS 校准与成本表都是离线产物。'
};

export const RUNGS_BY_ID: Record<RungId, Rung> = Object.fromEntries(
	RUNGS.map((r) => [r.id, r])
) as Record<RungId, Rung>;

/** 每一站都是一条 4 段的时间轴：输入 → 起草 → 验证 → 账 */
export function buildLineageProgram(rung: Rung): MtpProgram {
	const totalMs = rung.phases.reduce((s, p) => s + p.durationMs, 0);
	return { phases: rung.phases, totalMs };
}

/**
 * 对照视图要的两个数：这一段要串几次起草前向、几次验证前向。
 *
 * 用「段数」而不是「前向次数」来量，是因为七站的起草前向并不等价：
 * EAGLE 一次算 1 个 token，DFlash 一次算一整块。段数只数「谁必须等谁」，
 * 这是它们的形状真正决定的东西。
 */
export const SEGS: Record<
	RungId,
	{
		/** 时间轨上要排几段「起草」 */
		d: number;
		/** 时间轨上要排几段「验证」 */
		v: number;
		/** 一轮里手里有几个草稿 token */
		gamma: number;
		/** verify 要递交几批（链=草稿数；树=层数；整块=1；扩散=0） */
		b: number;
		t?: boolean;
		note: string;
	}
> = {
	eagle: { d: 4, v: 1, gamma: 4, b: 4, note: '一次起草一个词，链越长越慢' },
	// 树有 4 个节点，但只有 3 层 —— 按层递交，所以是 3 批
	eagle2: { d: 4, v: 1, gamma: 4, b: 3, note: '树宽 4，一次验整棵，仍要一层层长' },
	// 主模型那次前向给的是它自己的词，真正要验的草稿只有 M1、M2 两个
	mtp: { d: 4, v: 1, gamma: 3, b: 3, note: '同一个模块连跑，串行' },
	eagle3: { d: 4, v: 1, gamma: 4, b: 4, note: '形状与 EAGLE 一样，只是特征更多层' },
	llada: { d: 6, v: 0, gamma: 4, b: 0, t: true, note: 'T 步去噪，每步都是本体整块算' },
	dflash: { d: 1, v: 1, gamma: 4, b: 1, note: '一次前向出整块，块内依赖靠扩散隐式补' },
	dspark: { d: 1, v: 1, gamma: 4, b: 1, note: '一次前向出整块，块内依赖靠 Markov 头补' }
};

/** 对照视图自己的一条时间轴：先排时间，再看矩阵，最后读结论 */
export function buildCompareProgram(): MtpProgram {
	const phases = buildPhases([
		S(
			'timeline',
			'① 时间轨：谁必须等谁',
			'块宽 = 一次前向，块与块之间 = 必须等',
			[
				'横轴是同一条时间线：谁在前面、谁必须等谁，一眼看得出来。',
				'串行的站，块一块接一块；块并行的站，起草只有一段，验证紧接着——所以「一次生成 4 个」的总长差了好几倍。'
			],
			[],
			4600
		),
		S(
			'matrix',
			'② 注意力矩阵：谁能看见谁',
			'8×8：前 4 列是已落地的前缀，后 4 列是待生成的槽',
			[
				'深色 = 看得见。三角是「一步只多一格」，方块是「块内互相都看得见」，树叉是「只看祖先，不看旁支」。',
				'形状决定了一切：三角必须一个一个算，方块可以一次算完，所以快的不是模型小，是形状允许并行。'
			],
			[],
			5200
		),
		S(
			'verdict',
			'③ 读法：形状 × 段数',
			'左上一个角是「慢而稳」，右下是「快而糙」，中间是这一行的取舍',
			[
				'真正变的只有两件事：**块内能不能互相看见**，以及**一次能装下几个位置**。其余（验证、截断、bonus）七站一模一样。',
				'所以这些方法能互相替换、甚至叠在一起——它们的接口是同一条：给一批草稿，target 逐位验，第一个错的地方截断。'
			],
			[],
			3600
		)
	]);
	return { phases, totalMs: phases.reduce((s, p) => s + p.durationMs, 0) };
}
