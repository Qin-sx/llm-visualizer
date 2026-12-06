/**
 * 推理演示数据：一条 prompt + 2 次主模型前向的推演。
 *
 * 这里是**推理**，不是训练：没有 target 行、没有 CE loss。
 * 一轮 = 主模型前向一次（采 1 个 token）+ MTP 链顺手给 **3 个草稿**，
 * 下一轮前向把这三个草稿**逐个**验一遍：第一个不匹配就截断，后面的全作废。
 *
 * 所有 token 都是人造的示意，只为把「草稿 → 逐个验证 → 截断」讲清楚。
 */

/** 演示里「被拒的那个草稿」用哪个词 —— 只要和目标分布不同即可 */
export const VERIFY_WORD = '完成';

/** 前缀（prompt），推理时一次给进去，之后只往后长 */
export const PROMPT = ['投机', '解码', '让', '大模型', '推理'];

/** prompt 之后逐个长出来的 token，按槽位顺序（6 个 / 2 次前向） */
export const GENERATED = ['更快', '生成', VERIFY_WORD, '然后', '就', '结束'];

export const P = PROMPT.length; // 5
export const GEN = GENERATED.length; // 6
export const SLOTS = P + GEN; // 11 个 token 槽位（1..11）

/**
 * 每个生成 token 在第几帧点亮（0 基，帧 = 阶段下标）：
 * 更快 → 第 1 轮前向（1 fwd1）；生成 → 第 1 轮落地（4 commit）；
 * 解码 → 第 2 轮主模型自己采（5 fwd2）；然后/就/结束 → 第 2 轮落地（6 speedup）。
 * 在这之前它们以「草稿」的虚框形式浮在槽位里。
 */
export const GEN_APPEARS = [1, 4, 5, 6, 6, 6];

export type Verdict = 'accept' | 'reject';

/**
 * 一次主模型前向：
 *  · 采出当前位置的 token（main）
 *  · MTP 链顺手给出后面 **3 个**位置的草稿（drafts）
 *  · 上一轮给的那 3 个草稿，在这一次前向里**逐个**验证（verdicts）
 */
export interface Round {
	n: number;
	/** 这一列主模型读进去的 token（上一轮落地的那一格） */
	input: string;
	/** 主模型这一次采出来的 token */
	main: string;
	/** MTP 链给出的 3 个草稿 */
	drafts: [string, string, string];
	/** 主模型在同一段上自己会说的 3 个 token（验证就是拿它跟草稿比） */
	mainAt: [string, string, string];
	/** 逐个验证：第一个不对，后面的草稿一律作废（前提错了） */
	verdicts: [Verdict, Verdict, Verdict];
	/** 这一轮最终落地几个 token = 1 + 通过数 */
	commits: number;
}

export const ROUNDS: Round[] = [
	// 第 1 轮：草稿 1 中、草稿 2 不中 → 只前进 2 格
	{
		n: 1,
		input: '推理',
		main: '更快',
		drafts: ['生成', '然后', '结束'],
		mainAt: ['生成', VERIFY_WORD, '就'],
		verdicts: ['accept', 'reject', 'reject'],
		commits: 2
	},
	// 第 2 轮：三个草稿全中 → 一次前进 4 格
	{
		n: 2,
		input: '生成',
		main: VERIFY_WORD,
		drafts: ['然后', '就', '结束'],
		mainAt: ['然后', '就', '结束'],
		verdicts: ['accept', 'accept', 'accept'],
		commits: 4
	}
];

/** 演示里的总计（最后一阶段右下角那张账） */
export const TOTAL_FORWARDS = ROUNDS.length; // 2
export const TOTAL_TOKENS = ROUNDS.reduce((s, r) => s + r.commits, 0); // 6

/**
 * 阶段下标（INFER_ORDER）→ 第几轮。现在是 7 段：
 * [prefix, fwd1, target, verify, commit, fwd2, speedup] → [0, 0, 0, 0, 0, 1, 1]。
 * target / verify 都是第 1 轮那三个草稿的事（先算、后比），所以都还属于第 1 轮。
 */
export const ROUND_AT = [0, 0, 0, 0, 0, 1, 1];

/** 当前帧对应的槽位状态 */
export type SlotState = 'pending' | 'ok' | 'bad';

export interface Ghost {
	slot: number;
	word: string;
	state: SlotState;
}

/**
 * 每一帧（阶段下标 0..6）的示意状态：
 * visible = 已经落定的槽位数；ghosts = 悬浮着的草稿（最多两个）。
 *
 * 0 prefix / 1 fwd1 / 2 target（只算不比）/ 3 verify（比对）/ 4 commit（落地）/ 5 fwd2 / 6 speedup
 */
export interface InferFrame {
	visible: number;
	ghosts: Ghost[];
}

export const FRAMES: InferFrame[] = [
	{ visible: P, ghosts: [] }, // 0 前缀
	{
		visible: P + 1,
		ghosts: [
			{ slot: 7, word: '生成', state: 'pending' },
			{ slot: 8, word: '然后', state: 'pending' },
			{ slot: 9, word: '结束', state: 'pending' }
		]
	}, // 1 前向 1：出 1 个 token + 3 个草稿
	{
		visible: P + 1,
		ghosts: [
			{ slot: 7, word: '生成', state: 'pending' },
			{ slot: 8, word: '然后', state: 'pending' },
			{ slot: 9, word: '结束', state: 'pending' }
		]
	}, // 2 target：整条再读一遍，草稿仍是「待验」——这一段只算不比
	{
		visible: P + 1,
		ghosts: [
			{ slot: 7, word: '生成', state: 'ok' },
			{ slot: 8, word: '然后', state: 'bad' },
			{ slot: 9, word: '结束', state: 'bad' }
		]
	}, // 3 verify：拿 target 给的词逐个比 → ✓ ✗（第一个错，后面全作废）
	{ visible: P + 2, ghosts: [] }, // 4 commit：只收下「更快」「生成」
	{
		visible: P + 3,
		ghosts: [
			{ slot: 9, word: '然后', state: 'ok' },
			{ slot: 10, word: '就', state: 'ok' },
			{ slot: 11, word: '结束', state: 'ok' }
		]
	}, // 5 再下一轮：主模型采「解码」，三个草稿逐个过
	{ visible: SLOTS, ghosts: [] } // 6 前向 2 收尾：三个草稿全过 → 一次落 4 个
];

/** 槽位 j 上的 token（1 基）；超出范围返回 null */
export function tokenAt(j: number): string | null {
	if (j >= 1 && j <= P) return PROMPT[j - 1];
	if (j > P && j <= SLOTS) return GENERATED[j - P - 1];
	return null;
}

/** 生成 token 在第几帧点亮；prompt 恒为 0 */
export function appearAt(j: number): number {
	if (j <= P) return 0;
	const n = j - P - 1;
	return GEN_APPEARS[n] ?? FRAMES.length - 1;
}

/** 这个槽位是不是「被接受下来的草稿」（用来画那个小 ✓ 角标） */
export function fromDraft(j: number): boolean {
	// 7 = 第 1 轮草稿 1（接受）；9、10、11 = 第 2 轮的三个草稿（都接受）
	return j === 7 || j >= 9;
}

/** 验证通过、这一轮一共落地几个 token */
export function acceptedOf(r: Round): number {
	return r.verdicts.filter((v) => v === 'accept').length;
}

const SUBS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];

/** 0 → '₀'，12 → '₁₂'（SVG 里懒得开 MathML，直接写 Unicode 下标） */
export function sub(n: number): string {
	return String(n)
		.split('')
		.map((c) => SUBS[Number(c)] ?? c)
		.join('');
}
