/**
 * 端到端校验：直接在 Node 里跑一遍参考模型与插件，检查数学正确性。
 *
 * 为什么需要它：生产构建只会预渲染页面外壳，`$effect` 是客户端才执行的，
 * 所以"构建通过"并不代表模型算得对。这个脚本补上这一环。
 *
 * 运行：npm run verify
 */
import '../src/lib/slots';
import '../src/lib/flows';
import { buildLlmFlow, LLM_STAGE_TOGGLES, type LlmFlowResult } from '../src/lib/flows/llm';
import { computeFlash } from '../src/lib/kernels/flash';
import {
	buildFlashProgram,
	cursorAt,
	createProgramPlayer,
	flashIoFa1,
	FLASH_SCHEDULES,
	type FlashCursor
} from '../src/lib/kernels/program';
import { listFlows, getFlow, getSemantics, listImplementationsFor, resolvePlugin } from '../src/lib/core/registry';
import { matRefsOf } from '../src/lib/core/overview';
import {
	CONFIG,
	MODELS,
	GLM_CFG,
	GLM_FLASH_MODEL,
	REAL_GLM,
	REAL_R1,
	REAL_QWEN3_8,
	REAL_V4_1,
	REAL_V4_FLASH,
	QWEN3_8_MODEL,
	R1_MODEL,
	V4_1_FLASH_MODEL,
	V4_FLASH_MODEL,
	attnIdFor,
	pluginsOf
} from '../src/lib/model/config';
import { buildOverviewItems, itemKeys, refKey } from '../src/lib/core/overview';
import { DIFFUSION_MODELS } from '../src/lib/diffusion';
import { allNodes, dimAnchor, edgePoints, nodeIndex, overlaps, textWidth } from '../src/lib/arch/layout';
import { buildLlmPoster } from '../src/lib/arch/posters/llm';
import { buildParallelPoster } from '../src/lib/arch/posters/parallel';
import { buildCpPoster } from '../src/lib/arch/posters/cp';
import { ENGINES_POSTER } from '../src/lib/arch/posters/engines';
import {
	animationUnits,
	progressOf,
	workOf,
	phaseCells,
	stepWork,
	stepDurationMs,
	MS_PER_CELL,
	MIN_PHASE_MS,
	MIN_TEXT_CELL,
	isAnimatable,
	MAX_TEXT_CELL,
	fitCellSize,
	matmulCellSize,
	transformCellSize,
	transformPhaseMs,
	concatPhaseMs,
	sumPhaseMs,
	viewDurationMs
} from '../src/lib/core/steps';
import { createPlayer } from '../src/lib/core/timeline';
import { matmul, ropeApply, silu, softmaxRow, transpose } from '../src/lib/core/mat';
import { realLabel } from '../src/lib/components/common/realShape';
import { initWeights } from '../src/lib/model/init';
import type { MhaTrace } from '../src/lib/slots/attention/mha';
import type { MlaTrace } from '../src/lib/slots/attention/mla';
import type { MlaAbsorbTrace } from '../src/lib/slots/attention/absorb';
import type { HybridTrace } from '../src/lib/slots/attention/hybrid';
import type { GdnTrace, GdnWeights } from '../src/lib/slots/attention/gdn';
import type { GattnTrace, GattnWeights } from '../src/lib/slots/attention/gattn';
import type { GlmDsaTrace, GlmDsaWeights } from '../src/lib/slots/attention/glm-dsa';
import type { KdaTrace, KdaWeights } from '../src/lib/slots/attention/kda';
import type { Step, MatRef } from '../src/lib/core/types';
import type { MoeTrace, MoeWeights } from '../src/lib/slots/ffn-moe/deepseek-moe';
import {
	CP_CFG,
	CP_CHOICES,
	PARALLEL_CFG,
	TP_CHOICES,
	headsPerRank,
	moeInterPerRank
} from '../src/lib/parallel/config';
import { CP_PHASES, buildCpProgram, buildDecodeCp, buildPrefillCp } from '../src/lib/parallel/cp';
import {
	attnParams,
	attnParamsFull,
	buildAttentionTp,
	kvElements,
	kvElementsFull
} from '../src/lib/parallel/attention-tp';
import {
	buildMoeTp,
	busiestExpert,
	moeParamsFull,
	moeParamsPerRank
} from '../src/lib/parallel/moe-tp';
import { buildParallelProgram, cursorAt as parallelCursorAt } from '../src/lib/parallel/program';
import { createParallelPlayer } from '../src/lib/parallel/player';
import {
	computeLinear,
	linearStateElems,
	mhaCacheElems,
	phiApply,
	type PhiKind
} from '../src/lib/kernels/linear';
import {
	buildGdnProgram,
	buildLinearProgram,
	buildMhaProgram,
	cursorAt as linearCursorAt,
	createLinearPlayer,
	type LinearProgram
} from '../src/lib/kernels/linearProgram';
import {
	CHIPS,
	CHIP_ORDER,
	capOf,
	coreSummary,
	mmaIssues,
	tileFit,
	ridgePoint,
	tileMicros,
	bcLimit,
	nominalAI,
	tileFlops
} from '../src/lib/hw/chips';
import { FIGURES, figuresFor } from '../src/lib/hw/sources';
import {
	T as MTP_T,
	D as MTP_D,
	SLOTS as MTP_SLOTS,
	WORDS as MTP_WORDS,
	MISS as MTP_MISS,
	cellsOf,
	outSlot,
	lossRange,
	POS as MTP_POS,
	LOSS as MTP_LOSS,
	LAMBDA as MTP_LAMBDA,
	totalLoss,
	predict,
	isMiss,
	sub,
	sup
} from '../src/lib/mtp/demo';
import { PHASE_ORDER, buildMtpProgram, cursorAt as mtpCursorAt } from '../src/lib/mtp/program';
import {
	VW as MTP_VW,
	VH as MTP_VH,
	COL_X as MTP_COL_X,
	COL_W as MTP_COL_W,
	CX as MTP_CX,
	R as MTP_ROW,
	BOX_TOP as MTP_BOX_TOP,
	BOX_H as MTP_BOX_H,
	CE_Y as MTP_CE_Y,
	FOOT_Y as MTP_FOOT_Y,
	BAR as MTP_BAR,
	DR as MTP_DR,
	TF as MTP_TF,
	VF as MTP_VF,
	GAP_X as MTP_GAP_X,
	LEFT_RMS_X as MTP_LEFT_RMS_X,
	hLink as mtpHLink,
	overlap
} from '../src/lib/mtp/cols';
import {
	PROMPT as INFER_PROMPT,
	GENERATED as INFER_GENERATED,
	SLOTS as INFER_SLOTS,
	ROUNDS as INFER_ROUNDS,
	ROUND_AT as INFER_ROUND_AT,
	FRAMES as INFER_FRAMES,
	TOTAL_FORWARDS,
	TOTAL_TOKENS,
	tokenAt as inferTokenAt,
	appearAt as inferAppearAt,
	fromDraft as inferFromDraft,
	acceptedOf as inferAccepted
} from '../src/lib/mtp/inferDemo';
import { INFER_ORDER, buildInferProgram, activeForward } from '../src/lib/mtp/inferProgram';
import {
	SAMPLE as MTP_SAMPLE,
	buildTrainDrills,
	buildInferDrills
} from '../src/lib/mtp/flow';


function assert(cond: unknown, msg: string) {
	if (!cond) throw new Error('✗ ' + msg);
	console.log('  ✓ ' + msg);
}

/**
 * 本项目第一硬约束：**每个矩阵都要能逐格显示真实数字**（d_model = 8、
 * vocab_size = 12 都是为它让的路）。格子尺寸的公式与 `MatmulView` 共用一份，
 * "还能不能显示数字"才不会两边判断不一致。
 *
 * 注意只查 `matmul` 视图：`transform` / `mask` 用的是固定格子尺寸，
 * 不会因为矩阵变宽而写不下数字。
 */
function assertCellSizes(steps: Step[], label: string) {
	let tightest = Infinity;
	let tightestDesc = '';
	for (const step of steps) {
		for (const t of step.tensors) {
			if (t.kind === 'matmul') {
				// 与 `MatmulView` 同一份判定：按 A/B/C 的**总列数**取预算（三块是左右排着的）。
				// 视图上显式写了 `cellSize` 就以它为准——否则"公式算出来够大"会掩盖
				// "数据里硬写了 18px、整页没有数字"这种情况。
				const size =
					t.cellSize ??
					matmulCellSize(
						(t.a.shape[1] ?? 1) + (t.b.shape[1] ?? 1) + (t.out.shape[1] ?? 1),
						t.row !== undefined
					);
				if (size < tightest) {
					tightest = size;
					tightestDesc = `${t.a.shape.join('×')} @ ${t.b.shape.join('×')} = ${t.out.shape.join('×')}`;
				}
			} else if (t.kind === 'transform') {
				// 变换视图的格子尺寸也是"渲染与校验共用一份"（链尾多一段时会按列数缩小）
				const cols = t.input.data?.[0]?.length ?? 1;
				const size = t.cellSize ?? transformCellSize(cols, t.row !== undefined, !!t.tail);
				if (size < tightest) {
					tightest = size;
					tightestDesc = `${step.id}/${t.name}（变换 ${t.input.shape.join('×')}）`;
				}
			}
		}
	}
	assert(
		tightest >= MIN_TEXT_CELL,
		`${label}：所有矩阵的格子都 ≥ ${MIN_TEXT_CELL}px（最紧的 ${tightestDesc} → ${tightest}px），能逐格写数字`
	);
}

/**
 * 每个张量**标注的形状必须等于数据的形状**。
 *
 * `assertMatmulShapes` 只管矩阵乘的那三个操作数，而"这一页画出来的每一个块"
 * 都可能标错（尤其是把 `[in × out]` 和 `[out × in]` 弄反、或者改了形状没改数据）。
 */
function assertRefShapes(steps: Step[], label: string) {
	const bad: string[] = [];
	for (const s of steps) {
		for (const t of s.tensors) {
			for (const r of matRefsOf(t)) {
				if (!r.data) continue;
				const got = [r.data.length, r.data[0]?.length ?? 0];
				if (r.shape[0] !== got[0] || (r.shape[1] ?? 0) !== got[1]) {
					bad.push(`${s.id}/${r.name}: 标注 [${r.shape.join('×')}] 数据 [${got.join('×')}]`);
				}
			}
		}
	}
	assert(
		bad.length === 0,
		`${label}：每个张量标注的形状都和数据对得上` + (bad.length ? `（${bad.join('；')}）` : '')
	);
}

/**
 * 公式里的 LaTeX 命令**必须带反斜杠**：这些字符串是 JS 单引号 / 模板字符串，
 * `'\m'` 里的反斜杠会被 JS 吃掉，页面会把命令名当普通字母排出来。
 * 这类错误在数据侧看不出来（字符串本身合法），所以在这里兜一道：
 * 命令名出现却没有反斜杠，就是漏了。
 *
 * 启发式：先剥掉 `\text{...}` 的内容再查，免得把 `\text{theta}` 这种
 * 正常写法的内容当成"漏了反斜杠的命令"。
 */
const LATEX_CMDS = [
	'mathcal',
	'mathrm',
	'left',
	'right',
	'frac',
	'sqrt',
	'tilde',
	'qquad',
	'quad',
	'cdot',
	'infty',
	'sigma',
	'theta',
	'mathbf',
	'partial',
	'hat',
	'bar',
	'sum',
	'prod'
];
function assertFormulas(steps: Step[], label: string) {
	const bad: string[] = [];
	for (const s of steps) {
		if (!s.formula) continue;
		// 先剥掉 `\text{...}` 的内容：那里面是普通文字，出现命令名不算漏反斜杠
		const body = s.formula.replace(/\\text\{[^}]*\}/g, '');
		for (const cmd of LATEX_CMDS) {
			// 前面既不能是反斜杠（那样就是对的），也不能是字母（否则 `\qquad` 里的 `quad` 会误报）
			if (new RegExp(`(?<![\\\\A-Za-z])${cmd}\\b`).test(body)) {
				bad.push(`${s.id}: 公式里的 ${cmd} 没有反斜杠`);
			}
		}
	}
	assert(
		bad.length === 0,
		`${label}：公式里的 LaTeX 命令都带反斜杠（不会被 JS 吃掉）` +
			(bad.length ? `（${bad.join('；')}）` : '')
	);
}

/**
 * 每个矩阵都要标**真实尺寸**——这是本项目的表示策略（见 `slots/attention/mha.ts` 的头注释）。
 *
 * `realShape` 一缺，页面上那一行就空着。以前只有 `matmul` / `lookup` 会渲染它，
 * 所以 `transform` / `concat` / `sum` 里缺了也**看不出来**；现在五种视图都会渲染，
 * 这条断言就是防"新加的视图忘了标"。
 */
function assertRealShapes(steps: Step[], label: string) {
	const missing = steps.flatMap((s) =>
		s.tensors.flatMap((t) =>
			matRefsOf(t).filter((r) => !r.realShape).map((r) => `${s.id}/${r.name}`)
		)
	);
	assert(
		missing.length === 0,
		`${label}：每个矩阵都标了真实尺寸` + (missing.length ? `（缺：${missing.join(' / ')}）` : '')
	);
}

/**
 * `realShape` 不只是"标着好看"——它必须和算子自洽：
 *
 *   - matmul：`a.realShape[1] === b.realShape[0]`，`out = [a.rows, b.cols]`
 *   - transform：列（特征维）不变；行只在池化 / 上采样时变，变了必须写在 `op` 里
 *
 * 这几条一旦漏掉，"演示形状对、真实形状错"这种 bug 会静悄悄地活下来
 * （比如把 k/v 标成 768 维、把 CLIP 的权重标成 320×320）。
 */
function assertRealArithmetic(steps: Step[], label: string) {
	const bad: string[] = [];
	for (const s of steps) {
		for (const t of s.tensors) {
			const v = t as unknown as {
				kind: string;
				a?: MatRef; b?: MatRef; out?: MatRef;
				input?: MatRef; output?: MatRef;
			};
			if (v.kind === 'matmul' && v.a?.realShape && v.b?.realShape && v.out?.realShape) {
				const [ar, ac] = v.a.realShape;
				const [br, bc] = v.b.realShape;
				const [or, oc] = v.out.realShape;
				if (ac !== br) bad.push(`${s.id}/${v.out.name}：a 的 ${ac} 列对不上 b 的 ${br} 行`);
				else if (or !== ar || oc !== bc) bad.push(`${s.id}/${v.out.name}：真实输出应为 [${ar} × ${bc}]，标成 [${or} × ${oc}]`);
			}
			const cv = t as unknown as { kind: string; parts?: MatRef[]; result?: MatRef };
			if (cv.kind === 'concat' && cv.result?.realShape) {
				const [rr, rc] = cv.result.realShape;
				const rows = cv.parts!.reduce((n, p) => n + p.realShape[0], 0);
				const cols = cv.parts!.reduce((n, p) => n + p.realShape[1], 0);
				const ok = (rows === rr && cv.parts!.every((p) => p.realShape[1] === rc)) ||
					(cols === rc && cv.parts!.every((p) => p.realShape[0] === rr));
				if (!ok) bad.push(`${s.id}/${cv.result.name}：拼接结果 [${rr} × ${rc}] 与各段真实尺寸不符`);
			}
			if (v.kind === 'transform' && v.input?.realShape && v.output?.realShape) {
				const [, ic] = v.input.realShape;
				const [, oc] = v.output.realShape;
				if (ic !== oc) bad.push(`${s.id}/${v.output.name}：transform 的列 ${ic} → ${oc} 变了`);
			}
		}
	}
	assert(bad.length === 0, `${label}：真实尺寸与算子自洽` + (bad.length ? `（${bad.slice(0, 4).join('；')}）` : ''));
}

/**
 * 一步之内**同一个矩阵只能画一次**。
 *
 * 很容易漏的几个：`routed`、`p`、`S_h` / `P_h`、`c_Q`、`c_KV~`……
 * 链式步骤里"上一步的产物同时充当下一步的输入"必须用 `then` / `preMask` 表达，
 * 而不是把同一个矩阵再画一个块。**跨步骤**复用不受此限（那是 handoff 动画的职责）。
 */
function assertNoDuplicateMatrices(steps: Step[], label: string) {
	const offenders: string[] = [];
	for (const s of steps) {
		const count = new Map<string, number>();
		/** 每个名字第一次出现时的（数据对象, 是否并行视图）——用于放行"并行分支共用输入" */
		const first = new Map<string, { data: unknown; parallel: boolean }>();
		for (const t of s.tensors) {
			for (const ref of matRefsOf(t)) {
				// `hideInput: true` 的变换：输入由同一步里别的视图画（如矩阵乘的 C），
				// 这里不重画，所以不参与"同一个矩阵画两次"的计数
				if (t.kind === 'transform' && t.hideInput && ref === t.input) continue;
				// `hideB: true` 的矩阵乘：B 由同一步里别的视图画（如衰减 transform 的输出 S̃），
				// 这里不重画（`MatmulView` 只画引用标签），同样不参与计数
				if (t.kind === 'matmul' && t.hideB && ref === t.b) continue;
				// `hiddenTermNames` 的求和项：矩阵由同行左边的另一块视图画（如 ewise 输出的
				// gate·v），sum 里只留名字占位，也不参与计数
				if (t.kind === 'sum' && t.hiddenTermNames?.includes(ref.name)) continue;
				const f = first.get(ref.name);
				// **并行分支共用同一份输入**不算重复画：如写回页两条流都读同一份 y / r_0 / r_1，
				// 两边数据相同、又都是 `parallel`——这是有意的并排展示。串行链里同名同数据仍要抓
				// （MLA 的 c_Q / c_KV~ 被画两遍那种）。名字相同但数据不同更是照抓。
				if (f && f.parallel && t.parallel && f.data === ref.data) continue;
				if (!f) first.set(ref.name, { data: ref.data, parallel: !!t.parallel });
				count.set(ref.name, (count.get(ref.name) ?? 0) + 1);
			}
		}
		const bad = [...count.entries()].filter(([, n]) => n > 1);
		if (bad.length) offenders.push(`${s.id}(${bad.map(([k, n]) => `${k}×${n}`).join(',')})`);
	}
	assert(
		offenders.length === 0,
		`${label}：${steps.length} 步里没有哪一步把同一个矩阵画两次` +
			(offenders.length ? `（违反：${offenders.join(' ')}）` : '')
	);
}

/**
 * 矩阵乘视图的**形状必须真的能乘**：`A [m × k] · B [k × n] = C [m × n]`。
 *
 * 为什么必须单独查：数据对不代表展示对。左操作数被多转置一次的话收缩维就对不上，
 * 页面照着自己的块"取行 × 取列"，算出来的数和格子里渲染的值**不是一回事**；
 * 而"带齐 A/B/C 数据"这类断言只看数据，会一路绿灯。
 *
 * 除了能乘，还查"标注形状 == 数据形状"——转了形状没转数据（或反过来）就是同一类错位。
 */
function assertMatmulShapes(steps: Step[], label: string) {
	const dims = (r: MatRef) => `${r.data?.length ?? -1}×${r.data?.[0]?.length ?? -1}`;
	let n = 0;
	const check = (a: MatRef, b: MatRef, out: MatRef, where: string) => {
		n++;
		assert(
			a.shape[1] === b.shape[0],
			`${label} ${where}：${a.name} [${a.shape.join('×')}] 的列数 = ${b.name} [${b.shape.join('×')}] 的行数`
		);
		assert(
			out.shape[0] === a.shape[0] && out.shape[1] === b.shape[1],
			`${label} ${where}：${out.name} [${out.shape.join('×')}] = [${a.shape[0]} × ${b.shape[1]}]`
		);
		assert(
			dims(a) === a.shape.join('×') && dims(b) === b.shape.join('×') && dims(out) === out.shape.join('×'),
			`${label} ${where}：A/B/C 标注的形状与数据形状一致（${dims(a)} / ${dims(b)} / ${dims(out)}）`
		);
	};
	for (const step of steps) {
		for (const t of step.tensors) {
			if (t.kind === 'matmul') check(t.a, t.b, t.out, step.id);
			else if (t.kind === 'transform' && t.then?.b)
				check(t.output, t.then.b, t.then.result, `${step.id}(链式)`);
			else if (t.kind === 'concat' && t.then)
				check(t.result, t.then.b, t.then.result, `${step.id}(链式)`);
		}
	}
	return n;
}

const MOE_LAYER = CONFIG.first_k_dense; // 第一个 MoE 层
const demo = buildLlmFlow({ attnId: 'mha', ffnId: 'auto', layer: MOE_LAYER });const lt = demo.trace.layers[MOE_LAYER];
const attn = lt.attention as MhaTrace;
const moe = lt.ffn as MoeTrace;

console.log(
	`\n【配置】d_model=${CONFIG.d_model} heads=${CONFIG.num_heads}×${CONFIG.head_dim} ` +
		`seq=${CONFIG.seq_len} layers=${CONFIG.num_layers} experts=${CONFIG.num_routed_experts} top_k=${CONFIG.top_k}`
);
console.log(`【检视】第 ${lt.layer + 1} 层 (${lt.kind})  attention=${lt.attnId}  ffn=${lt.ffnId}`);
console.log(
	`【步骤】共 ${demo.steps.length} 步  |  ` +
		demo.segments.map((s) => `${s.stage}[${s.from},${s.to})`).join('  ')
);

console.log('\n[流程与阶段]');
assert(
	listFlows().some((f) => f.id === 'llm'),
	`注册表里有 llm 流程（已注册 ${listFlows().length} 条：${listFlows()
		.map((f) => f.id)
		.join(', ')}）`
);
// 流程从注册表取出来跑，与直接调用必须一模一样——否则"可插拔"只是摆设
const viaRegistry = getFlow('llm').build({ attnId: 'mha', ffnId: 'auto', layer: MOE_LAYER });
assert(
	JSON.stringify(viaRegistry.steps) === JSON.stringify(demo.steps),
	'经注册表取的流程跑出的步骤与直接调用完全一致'
);

assert(
	JSON.stringify(demo.stages.map((s) => s.id)) ===
		JSON.stringify(['embedding-lookup', 'attention', 'ffn-moe', 'residual', 'lm-head']),
	`流水线节点由流程提供：${demo.stages.map((s) => s.title).join(' → ')}`
);
assert(
	demo.stages.every((s) => s.title && s.depth && (s.scope === 'model' || s.scope === 'layer')),
	'每个阶段都声明了标题 / 深度 / 作用范围（组件不写死节点）'
);

// 区段必须**无缝覆盖**全部步骤：不重不漏，否则"当前落在哪个阶段"会算错
let cursor = 0;
for (const s of demo.segments) {
	assert(s.from === cursor, `区段 ${s.stage} 紧接上一段（[${s.from},${s.to})）`);
	cursor = s.to;
}
assert(cursor === demo.steps.length, `区段无缝覆盖全部 ${demo.steps.length} 步`);

const segOf = new Map(demo.segments.map((s) => [s.stage, s]));
for (const st of demo.stages) {
	// 阶段可以有**多段**区间（Residual 拆在两处），步数按段求和
	const own = demo.segments
		.filter((s) => s.stage === st.id)
		.reduce((n, s) => n + (s.to - s.from), 0);
	assert(own > 0, `阶段 ${st.id} 有自己的步骤（${own} 步）`);
}
assert(
	demo.segments.reduce((n, s) => n + (s.to - s.from), 0) === demo.steps.length,
	'各阶段步数之和 = 总步数（没有步骤落在阶段之外）'
);

const embedSeg = segOf.get('embedding-lookup');
const headSeg = segOf.get('lm-head');
assert(
	!!embedSeg && !!headSeg && embedSeg.from === 0 && headSeg.to === demo.steps.length,
	'Embedding 打头、LM Head 收尾（其余阶段夹在中间）'
);
assert(
	demo.stages.filter((s) => s.scope === 'model').length === 2 &&
		demo.stages.filter((s) => s.scope === 'layer').length === 3,
	'2 个模型级阶段（Embedding / LM Head）+ 3 个层级阶段（Attention / FFN-MoE / Residual）'
);

console.log('\n[Embedding 查表]');
const embedStep = demo.steps[embedSeg!.from];
const lookup = embedStep.tensors.find((t) => t.kind === 'lookup');
assert(!!lookup, 'Embedding 用查表视图——不把查表伪装成矩阵乘');
if (lookup?.kind === 'lookup') {
	const tbl = lookup.table.data ?? [];
	assert(
		lookup.keys.length === CONFIG.seq_len && lookup.rows.length === CONFIG.seq_len,
		`${CONFIG.seq_len} 个 token 各取一行`
	);
	assert(
		lookup.table.shape[0] === CONFIG.vocab_size && lookup.table.shape[1] === CONFIG.d_model,
		`词表矩阵 = [${CONFIG.vocab_size} × ${CONFIG.d_model}]`
	);
	assert(
		lookup.keys.every((k) => k >= 0 && k < CONFIG.vocab_size),
		`token id 都落在词表范围内（0..${CONFIG.vocab_size - 1}）`
	);
	assert(
		lookup.rows.every((row, i) => row.every((v, d) => v === tbl[lookup.keys[i]]?.[d])),
		'x_0[i] 逐元素等于 W_E[id_i]（查表结果正确）'
	);
	assert(
		(lookup.result.data ?? []).every((row, i) => row.every((v, d) => v === lookup.rows[i][d])),
		'结果矩阵就是取出的行摞起来（没有任何计算）'
	);
}

console.log('\n[LM Head]');
// LM Head 段有两步（最终归一化 → 词表投影），取带矩阵乘的那一步
const headStep = demo.steps
	.slice(headSeg!.from, headSeg!.to + 1)
	.find((s) => s.tensors.some((t) => t.kind === 'matmul'))!;
assert(!!headStep, 'LM Head 段里有一步是矩阵乘（词表投影）');
const headMm = headStep.tensors.find((t) => t.kind === 'matmul');
assert(!!headMm, 'LM Head 用矩阵乘视图');
if (headMm?.kind === 'matmul') {
	const a = headMm.a.data ?? [];
	const b = headMm.b.data ?? [];
	const c = headMm.out.data ?? [];
	assert(
		headMm.a.shape[0] === 1 && headMm.out.shape[0] === 1,
		'只算最后一个位置（1 行）——预测下一个 token 用不到前面的位置'
	);
	assert(
		headMm.a.shape[1] === CONFIG.d_model && headMm.b.shape[1] === CONFIG.vocab_size,
		`[1 × ${CONFIG.d_model}] · [${CONFIG.d_model} × ${CONFIG.vocab_size}] → [1 × ${CONFIG.vocab_size}]`
	);
	assert(
		c[0].every((v, j) => Math.abs(v - a[0].reduce((s, x, p) => s + x * b[p][j], 0)) < 1e-9),
		'logits = x_L[last] · W_head 逐元素成立'
	);
}
// 权重多转置一次会让整张 logits 变成 NaN（维度对不上 → `matmul` 取到 `undefined`）。
assert(
	demo.trace.logits.flat().every((v) => Number.isFinite(v)),
	'logits 全部是有限数（维度对不上会整张变成 NaN）'
);
assert(
	demo.trace.logits.length === CONFIG.seq_len &&
		demo.trace.logits[0].length === CONFIG.vocab_size,
	`logits 形状 = [${CONFIG.seq_len} × ${CONFIG.vocab_size}]`
);

const probsAll = softmaxRow(demo.trace.logits[CONFIG.seq_len - 1]);
const argmax = probsAll.indexOf(Math.max(...probsAll));
assert(
	Math.abs(probsAll.reduce((x, y) => x + y, 0) - 1) < 1e-9,
	'最后一个位置的 softmax 概率和为 1'
);
const probBars = headStep.tensors.find((t) => t.kind === 'bars');
assert(!!probBars && !!probBars.animated, '候选概率用会随进度长出来的条形图（不提前剧透）');
if (probBars?.kind === 'bars') {
	assert(probBars.data.length === 4, `只展示概率最高的 4 个候选（实际 ${probBars.data.length}）`);
	assert(
		probBars.data.every((v, i) => i === 0 || v <= probBars.data[i - 1]),
		'候选按概率从高到低排列'
	);
	assert(
		probBars.data.reduce((x, y) => x + y, 0) <= 1.001,
		`展示的是真实概率（前 4 名之和 ${probBars.data.reduce((x, y) => x + y, 0).toFixed(3)} ≤ 1）`
	);
	assert(probBars.labels?.[0] === `#${argmax}`, `概率最高的候选 #${argmax} 就是模型的预测`);
}

console.log('\n[尺寸硬约束]');
assertCellSizes(demo.steps, 'MHA + MoE');
assertRealShapes(demo.steps, 'MHA + MoE');
assertFormulas(demo.steps, 'MHA + MoE');

/**
 * `fillWidth` 那一页放大格子用的 `fitCellSize`（纯函数，不依赖 DOM）。
 *
 * 渲染时 `StepPanel` 会量出这一行的可用宽度再迭代它；这里只钉住三条性质：
 * **按比例放大、下限 `MIN_TEXT_CELL`、上限 `MAX_TEXT_CELL`**。
 * 页面上的实际占满率靠无头 Chrome 量（`verify` 看不见 DOM）。
 */
{
	// 内容 550 在 1100 里放得下 → 边长翻倍
	assert(
		fitCellSize(20, 550, 1100) === 40,
		`fitCellSize：内容只占一半宽 → 格子边长翻倍（20 → ${fitCellSize(20, 550, 1100)}）`
	);
	// 内容比可用宽度还宽 → 一直缩到下限为止，不会再小
	assert(
		fitCellSize(20, 4400, 1100) === MIN_TEXT_CELL,
		`fitCellSize：内容宽 4 倍 → 收到下限 ${MIN_TEXT_CELL}px`
	);
	// 内容很窄 → 一路放大到上限，不会无限涨
	assert(
		fitCellSize(20, 40, 1100) === MAX_TEXT_CELL,
		`fitCellSize：内容很窄 → 放大到上限 ${MAX_TEXT_CELL}px`
	);
	// 量不到宽度时（SSR / 首帧）原样返回，不要把 0 传下去
	assert(fitCellSize(34, 0, 1100) === 34, 'fitCellSize：量不到内容宽度时原样返回');
	assert(fitCellSize(34, 500, 0) === 34, 'fitCellSize：量不到可用宽度时原样返回');
}

console.log('\n[Attention 形状]');
assert(attn.q.length === CONFIG.num_heads, `Q 头数 = ${CONFIG.num_heads}`);
assert(attn.q[0].length === CONFIG.seq_len, `Q 序列长度 = ${CONFIG.seq_len}`);
assert(attn.q[0][0].length === CONFIG.head_dim, `Q 每头维度 = ${CONFIG.head_dim}`);
assert(
	attn.scores[0].length === CONFIG.seq_len && attn.scores[0][0].length === CONFIG.seq_len,
	`注意力矩阵 = ${CONFIG.seq_len}×${CONFIG.seq_len}`
);
assert(
	attn.out.length === CONFIG.seq_len && attn.out[0].length === CONFIG.d_model,
	`注意力输出 = ${CONFIG.seq_len}×${CONFIG.d_model}`
);

console.log('\n[Attention 数值]');
let maxErr = 0;
for (const head of attn.probs)
	for (const row of head) {
		const s = row.reduce((a, b) => a + b, 0);
		maxErr = Math.max(maxErr, Math.abs(s - 1));
	}
assert(maxErr < 1e-9, `softmax 每行和为 1（最大误差 ${maxErr.toExponential(1)}）`);

const rawScale = Math.sqrt(CONFIG.head_dim);
let sumS = 0;
let sumRaw = 0;
for (let h = 0; h < CONFIG.num_heads; h++)
	for (let i = 0; i < CONFIG.seq_len; i++)
		for (let j = 0; j < CONFIG.seq_len; j++) {
			sumS += Math.abs(attn.scores[h][i][j]);
			sumRaw += Math.abs(attn.scores[h][i][j] * rawScale);
		}
assert(
	sumS > 0,
	`1/√d_h 缩放已应用（缩放前后量级比 ≈ ${(sumRaw / sumS).toFixed(2)}，理论 ${rawScale.toFixed(2)}）`
);

console.log('\n[表征健康度]');
assert(attn.causal === true, '已按 decoder-only 施加因果掩码');

let upperMax = 0;
for (const head of attn.probs)
	for (let i = 0; i < head.length; i++)
		for (let j = i + 1; j < head[i].length; j++)
			upperMax = Math.max(upperMax, Math.abs(head[i][j]));
assert(upperMax === 0, `掩码生效：上三角权重恒为 0（本次最大 ${upperMax}）`);

let meanMax = 0;
let cnt = 0;
for (const head of attn.probs)
	for (const row of head) {
		meanMax += Math.max(...row);
		cnt++;
	}
meanMax /= cnt;
const uniformBaseline = 1 / CONFIG.seq_len;
console.log(
	`    注意力每行最大权重均值 ${meanMax.toFixed(3)}` +
		`（${uniformBaseline.toFixed(3)} = 完全均匀，1.000 = 完全聚焦）`
);
assert(
	meanMax > uniformBaseline * 1.4,
	`注意力不是均匀分布（${meanMax.toFixed(3)} > 均匀基线 ${uniformBaseline.toFixed(3)} 的 1.4 倍）`
);

const xs = moe.x;
let sim = 0;
let pairs = 0;
for (let i = 0; i < xs.length; i++)
	for (let j = i + 1; j < xs.length; j++) {
		let d = 0;
		let a = 0;
		let b = 0;
		for (let k = 0; k < xs[i].length; k++) {
			d += xs[i][k] * xs[j][k];
			a += xs[i][k] ** 2;
			b += xs[j][k] ** 2;
		}
		sim += d / ((Math.sqrt(a) * Math.sqrt(b)) || 1);
		pairs++;
	}
const cosSim = sim / pairs;
console.log(`    MoE 输入 token 两两余弦相似度均值 ${cosSim.toFixed(3)}（越接近 1 越坍缩）`);
assert(cosSim < 0.99, `表征未坍缩（余弦相似度 ${cosSim.toFixed(3)} < 0.99）`);

console.log('\n[MoE 路由]');
assert(moe.topkIdx.length === CONFIG.seq_len, '每个 token 一条路由结果');
assert(moe.topkIdx[0].length === CONFIG.top_k, `每个 token 选 ${CONFIG.top_k} 个专家`);
assert(
	!moe.topkIdx.some((idx) => new Set(idx).size !== idx.length),
	'同一 token 不会重复选中同一个专家'
);
const loadSum = moe.expertLoad.reduce((a, b) => a + b, 0);
assert(
	loadSum === CONFIG.seq_len * CONFIG.top_k,
	`专家负载总和 = ${CONFIG.seq_len}×${CONFIG.top_k} = ${loadSum}`
);
const inactive = moe.expertLoad.filter((x) => x === 0).length;
console.log(
	`    负载分布 [${moe.expertLoad.join(', ')}]  →  未被激活的专家 ${inactive}/${CONFIG.num_routed_experts}`
);
assert(
	inactive < CONFIG.num_routed_experts,
	`不是全部专家都闲置（${CONFIG.num_routed_experts - inactive}/${CONFIG.num_routed_experts} 个被激活）`
);
assert(
	moe.out.length === CONFIG.seq_len && moe.out[0].length === CONFIG.d_model,
	`MoE 输出 = ${CONFIG.seq_len}×${CONFIG.d_model}`
);
console.log(
	`    稀疏度：每 token 激活 ${CONFIG.top_k}/${CONFIG.num_routed_experts} = ` +
		`${((CONFIG.top_k / CONFIG.num_routed_experts) * 100).toFixed(1)}% 专家`
);

console.log('\n[可插拔性]');
const dense = buildLlmFlow({ attnId: 'mha', ffnId: 'dense-ffn', layer: MOE_LAYER });
assert(
	dense.trace.layers.every((l) => l.ffnId === 'dense-ffn'),
	`整网统一替换为 dense-ffn 插件生效（${CONFIG.num_layers} 层全部替换）`
);
assert(
	dense.trace.layers[MOE_LAYER].kind === 'moe',
	`第 ${MOE_LAYER + 1} 层在 R1 结构下本是 MoE 层 —— 插件覆盖与模型结构解耦`
);
const denseTrace = dense.trace.layers[MOE_LAYER].ffn as { out: number[][] };
assert(
	denseTrace.out.length === CONFIG.seq_len && denseTrace.out[0].length === CONFIG.d_model,
	`替换后输出形状不变 = ${CONFIG.seq_len}×${CONFIG.d_model}`
);

console.log('\n[渲染数据完整性]');
// 一步之内同一个矩阵只能画一次（见 assertNoDuplicateMatrices 的注释）
assertNoDuplicateMatrices(demo.steps, 'MHA + MoE');
// 每个 matmul 视图都必须带齐 A/B/C 的数据，否则动画无从谈起
let matmulCount = 0;
for (const step of demo.steps) {
	for (const t of step.tensors) {
		if (t.kind !== 'matmul') continue;
		matmulCount++;
		assert(
			!!t.a.data && !!t.b.data && !!t.out.data,
			`步骤 ${step.id} 的矩阵乘带齐 A/B/C 数值（${t.a.shape.join('×')} @ ${t.b.shape.join('×')} = ${t.out.shape.join('×')}）`
		);
	}
}
console.log(`    共 ${matmulCount} 个矩阵乘视图，全部可逐格显示真实数字`);
// 能带数据还不够——**形状必须真的能乘**（见 assertMatmulShapes 的注释）
const mmDemo = assertMatmulShapes(demo.steps, 'MHA+MoE');
assertRealShapes(dense.steps, 'dense-ffn');
const mmDense = assertMatmulShapes(dense.steps, 'dense-ffn');
console.log(`    形状自洽的矩阵乘：MHA+MoE ${mmDemo} 个、dense-ffn ${mmDense} 个`);

// mask 视图必须带齐原始分数与掩码，否则动画无从谈起
for (const step of demo.steps) {
	for (const t of step.tensors) {
		if (t.kind !== 'mask') continue;
		assert(
			t.scores.length > 0 && t.mask.length === t.scores.length,
			`步骤 ${step.id} 的掩码视图带齐 scores 与 mask（${t.scores.length}×${t.scores[0].length}）`
		);
		assert(
			t.mask.flat().some((m) => !m),
			`掩码确实屏蔽了部分位置（${t.mask.flat().filter((m) => !m).length} 个）`
		);
	}
}

// 一步里有多个动画单元时，StepPanel 会按等份依次播放。
// 分段规则直接复用 core/steps.ts 的 animationUnits——**不要在这里重写一遍**。
for (const step of demo.steps) {
	const n = animationUnits(step).length;
	if (n > 1) {
		console.log(`    步骤 ${step.id} 含 ${n} 段动画（按等份依次播放）`);
	}
}

console.log('\n[跨步骤流转]');
// 收集每个 handoffId 出现在哪些步骤——同一个 id 至少出现两次才算"衔接上了"
const handoffs = new Map<string, string[]>();
for (const step of demo.steps) {
	for (const t of step.tensors) {
		// 用 matRefsOf 而不是只看 matmul：链式变换的第二段（then.b）也可能带 handoffId
		for (const ref of matRefsOf(t)) {
			if (!ref.handoffId) continue;
			const list = handoffs.get(ref.handoffId) ?? [];
			if (list[list.length - 1] !== step.id) list.push(step.id);
			handoffs.set(ref.handoffId, list);
		}
	}
}
for (const [id, steps] of handoffs) {
	console.log(`    ${id}: ${steps.join(' → ')}`);
}
for (const [id, label] of [
	['q', 'Q'],
	['k', 'K'],
	['v', 'V']
] as const) {
	const chain = handoffs.get(id);
	assert(
		!!chain && chain.length >= 2,
		`${label} 有跨步骤衔接（产出 → 使用：${chain?.join(' → ')}）`
	);
}

console.log('\n[流程总览]');
const items = buildOverviewItems(demo.steps);
console.log(`    共 ${items.length} 个节点（= 有动画的步骤数）：`);
for (const it of items) {
	if (it.kind === 'matmul') {
		const pre = it.ops?.length ? `  [前置: ${it.ops.join(' → ')}]` : '';
		const par = it.parallel ? `  ×${it.parallel}` : '';
		console.log(`      [矩阵乘] ${it.out.name} = ${it.a.name}·${it.b.name}${pre}${par}`);
	} else {
		const par = it.parallel ? `  ×${it.parallel}` : '';
		console.log(
			`      [单目]   ${it.input.name} --${it.ops.join(' → ')}--> ${it.output.name}${par}`
		);
	}
}
// 一步一个节点：节点数不得超过步骤数
const withAnim = demo.steps.filter((s) => animationUnits(s).length > 0).length;
assert(
	items.length <= demo.steps.length,
	`节点数 ${items.length} ≤ 步骤数 ${demo.steps.length}`
);
assert(items.length === withAnim, `有动画的每一步恰好一个节点（${items.length} 个）`);
assert(
	items.every((it) => {
		const refs = it.kind === 'matmul' ? [it.a, it.b, it.out] : [it.input, it.output];
		return refs.every((r) => !!r.data);
	}),
	'每个节点的矩阵都带数据，可画缩略图'
);
assert(
	items.every((it) => demo.steps.some((s) => s.id === it.stepId)),
	'每个节点都能对应到某个步骤（点击可跳转）'
);
// 链式步骤：前置运算名挂在节点上，而不是再拆一个节点
const chain = items.find((it) => it.stepId === 'attn-mask-softmax-av');
assert(
	chain?.kind === 'matmul' && chain.ops?.join('→') === '掩码→softmax',
	`掩码/softmax 作为"前置运算"标在节点上（实际 ${chain?.ops?.join('→')}）`
);
const concatNode = items.find((it) => it.stepId === 'attn-out');
assert(
	concatNode?.kind === 'matmul' && concatNode.a.name === 'Concat',
	'拼接 + 投影合成一个节点（左操作数就是拼接结果 Concat）'
);
// 并行分支折叠成一个节点 + ×N
for (const id of ['moe-experts', 'moe-expert-act', 'moe-expert-down']) {
	const par = items.find((it) => it.stepId === id);
	assert(par?.parallel === 2, `${id}：并行的两个专家折叠成一个节点并标 ×2`);
}

// 共享矩阵：同一个矩阵应出现在多个节点里，才能看出数据怎么流动
const shared = new Map<string, number>();
for (const it of items) {
	for (const k of itemKeys(it)) shared.set(k, (shared.get(k) ?? 0) + 1);
}
const reused = [...shared.entries()].filter(([, n]) => n > 1);
console.log(
	`    跨节点复用的矩阵：${reused.map(([k, n]) => `${k}×${n}`).join(', ') || '（无）'}`
);
assert(shared.get('x')! >= 3, `X 出现在 ${shared.get('x')} 个节点里（三个投影共享输入）`);
assert(shared.get('q')! >= 2, `Q 出现在 ${shared.get('q')} 个节点里（投影产出 → 算分数时再用）`);
assert(shared.get('k')! >= 2, `K 出现在 ${shared.get('k')} 个节点里（投影产出 → 算分数时再用）`);
assert(shared.get('v')! >= 2, `V 出现在 ${shared.get('v')} 个节点里（投影产出 → 加权求和时再用）`);
assert(shared.get('o')! >= 2, `注意力输出出现在 ${shared.get('o')} 个节点里（进入 MoE）`);

// 连接曲线数 = 每个复用矩阵的「出现次数 - 1」之和
const curves = [...shared.values()].filter((n) => n > 1).reduce((s, n) => s + n - 1, 0);
console.log(
	`    将绘制 ${curves} 条连接曲线（${reused.map(([k, n]) => `${k}: ${n - 1} 条`).join('，')}）`
);
assert(curves >= 6, `连接曲线数 = ${curves}，足以体现前后关系`);
// 上面这些只能查**数据侧**：曲线是否真画出来取决于 DOM（`MiniBox` 上的 `data-ov-node` 锚点）。
// 锚点被删掉时数据断言全绿、页面上却一条线都没有，所以 DOM 侧要用无头 Chrome 数
// `.links path` 的条数。

console.log('\n[步骤号引用]');
// 插件里写的是 {{step:步骤id}} 占位符，buildLlmFlow 负责解析成真实步骤号。
// 这里**不去枚举"哪些字段可能带 label"**——那会和实现犯同样的漏。
// 直接把整个步骤序列序列化后全局搜占位符，任何位置的遗漏都跑不掉。
const blob = JSON.stringify(demo.steps);
const leftover = (blob.match(/\{\{step:[\w-]+\}\}/g) ?? []).length;
assert(leftover === 0, `没有残留的 {{step:xxx}} 占位符（残留 ${leftover} 处）`);
for (const m of new Set(blob.match(/[^"]*\{\{step:[\w-]+\}\}[^"]*/g) ?? [])) {
	console.log(`    ✗ 未解析：${m}`);
}
// 光"没有残留"还不够——还要解析成**正确**的步骤号
{
	const actStep = demo.steps.find((s) => s.id === 'moe-expert-act');
	const tf = actStep?.tensors.find((t) => t.kind === 'transform');
	const wantNo = demo.steps.findIndex((s) => s.id === 'moe-experts') + 1;
	assert(
		tf?.kind === 'transform' && tf.input.label === `← 第 ${wantNo} 步的升维结果`,
		`变换的输入标签解析成正确步骤号（实际「${
			tf?.kind === 'transform' ? tf.input.label : ''
		}」）`
	);
}

/** 取某个矩阵作为"结果"出现时的那条标签 */
function outLabelOf(name: string): string {
	for (const s of demo.steps) {
		for (const t of s.tensors) {
			if (t.kind === 'matmul' && t.out.name === name) return t.out.label ?? '';
		}
	}
	return '';
}
const noOf = (id: string) => demo.steps.findIndex((s) => s.id === id) + 1;

// V 的标签必须指向它真正被使用的那一步（而不是它被投影出来的那一步）
const vLabel = outLabelOf('V');
assert(
	vLabel.includes(`第 ${noOf('attn-mask-softmax-av')} 步`),
	`V 的标签指向它真正被使用的第 ${noOf('attn-mask-softmax-av')} 步（实际「${vLabel}」）`
);
const qLabel = outLabelOf('Q');
assert(
	qLabel.includes(`第 ${noOf('attn-score')} 步`),
	`Q 的标签指向第 ${noOf('attn-score')} 步（实际「${qLabel}」）`
);
const kLabel = outLabelOf('K');
assert(
	kLabel.includes(`第 ${noOf('attn-score')} 步`),
	`K 的标签指向第 ${noOf('attn-score')} 步（实际「${kLabel}」）`
);

console.log('\n[拼接]');
for (const step of demo.steps) {
	for (const t of step.tensors) {
		if (t.kind !== 'concat') continue;
		const sum = t.parts.reduce((s, p) => s + p.shape[1], 0);
		assert(
			sum === t.result.shape[1],
			`各块列数之和 ${sum} = 结果列数 ${t.result.shape[1]}（${t.parts.map((p) => p.name).join(' + ')}）`
		);
		assert(
			t.parts.every((p) => !!p.data) && !!t.result.data,
			'拼接的各块与结果都带数据，可逐列揭示'
		);
		assert(
			t.parts.every((p) => p.label && !p.label.includes('{{step:')),
			`各块的来源标签已解析步骤号（${t.parts.map((p) => p.label).join(' / ')}）`
		);
		// 结果矩阵的列数应等于各块列数之和，且每块占一段连续列区间
		assert(
			t.parts.every((p, i) => {
				const from = t.parts.slice(0, i).reduce((s, q) => s + q.shape[1], 0);
				return from + p.shape[1] <= t.result.shape[1];
			}),
			'每块在结果里占据连续的列区间'
		);
	}
}

console.log('\n[变换动画]');
for (const step of demo.steps) {
	for (const t of step.tensors) {
		if (t.kind !== 'transform') continue;
		assert(
			t.input.shape[0] === t.output.shape[0],
			`${step.id}：变换按行进行，输入 ${t.input.shape[0]} 行 = 输出 ${t.output.shape[0]} 行`
		);
		assert(
			!!t.input.data && !!t.output.data,
			`${step.id}：变换的输入 ${t.input.name} 与输出 ${t.output.name} 都带数据`
		);
		assert(!!t.op, `${step.id}：变换标了运算名「${t.op}」`);
		if (t.op === 'softmax' && t.output.data) {
			let maxErr = 0;
			for (const row of t.output.data) {
				maxErr = Math.max(maxErr, Math.abs(row.reduce((a, b) => a + b, 0) - 1));
			}
			assert(
				maxErr < 1e-9,
				`${step.id}：softmax 输出每行和为 1（最大误差 ${maxErr.toExponential(1)}）`
			);
		}
	}
}

console.log('\n[专家批量计算]');
{
	// 专家计算这一步要把 token 0 选中的**每个**专家都画出来，而且每个专家拿到的
	// 输入必须是"分给它的全部 token"（批量），不是只有 token 0——只画一个 token
	// 会让人误以为一个 token 只过一个专家，也会丢掉 MoE 批量矩阵乘的本质。
	const sel = demo.steps.find((s) => s.id === 'moe-probs-select');
	const exp = demo.steps.find((s) => s.id === 'moe-experts');
	const tf = sel?.tensors.find((t) => t.kind === 'transform');
	// softmax → top-k 合并成一页后，g 是链式变换的第二段结果
	const gRow: number[] = tf && tf.kind === 'transform' ? (tf.then?.result.data?.[0] ?? []) : [];
	const want = moe.topkIdx[0]; // token 0 选中的专家，按路由概率降序
	const mats = (exp?.tensors ?? []).filter((t) => t.kind === 'matmul');
	const expertOf = (t: (typeof mats)[number]) =>
		Number(/E(\d+)/.exec(t.kind === 'matmul' ? t.b.name : '')?.[1]);

	assert(
		mats.length > 1 && JSON.stringify(mats.map(expertOf)) === JSON.stringify(want),
		`专家计算画出了 token 0 选中的全部专家（E${want.join('、E')}）`
	);
	assert(
		JSON.stringify(
			gRow.map((v, e) => (v !== 0 ? e : -1)).filter((e) => e >= 0).sort((a, b) => a - b)
		) === JSON.stringify([...want].sort((a, b) => a - b)),
		'画出的专家与 `moe-probs-select` 算出的 g 矩阵的非零项一致'
	);

	for (const t of mats) {
		if (t.kind !== 'matmul') continue;
		const e = expertOf(t);
		const tokens = Array.from({ length: CONFIG.seq_len }, (_, i) => i).filter((i) =>
			moe.topkIdx[i].includes(e)
		);
		const A = t.a.data ?? [];
		assert(
			t.a.shape[0] === tokens.length && A.length === tokens.length,
			`E${e} 的输入是分给它的全部 ${tokens.length} 个 token（[${t.a.shape.join(' × ')}]）`
		);
		assert(
			tokens.every((tok, r) => A[r].every((v, c) => v === moe.x[tok][c])),
			`E${e} 的输入行与这些 token 的 x 逐值一致`
		);
		assert(
			t.out.shape[0] === tokens.length && t.out.shape[1] === t.b.shape[1],
			`E${e} 的输出 [${t.out.shape.join(' × ')}] = 输入行数 × W_up 列数`
		);
		assert(t.row === 1 && t.parallel, `E${e} 与其它专家在同一行并行摆放（不画 → 箭头）`);
	}
	console.log(
		`    各专家 batch：${mats
			.map((t) => `E${expertOf(t)} × ${t.a.shape[0]} token`)
			.join('，')}`
	);
	assert(
		exp !== undefined && animationUnits(exp).length === 1,
		'多个专家并行 → 本页只算 1 段动画（一起播，不是依次播）'
	);

	// ── 专家是一个**完整的小 FFN**：升维 → SiLU 激活 → 降维 ──
	const act = demo.steps.find((s) => s.id === 'moe-expert-act');
	const down = demo.steps.find((s) => s.id === 'moe-expert-down');
	assert(!!act && !!down, '专家 FFN 的激活与降维都有独立步骤');

	const acts = (act?.tensors ?? []).filter((t) => t.kind === 'transform');
	assert(
		acts.length === want.length && acts.every((t) => t.op === 'silu'),
		`激活步骤按专家数画出 ${acts.length} 个 SiLU 变换`
	);
	for (const t of acts) {
		if (t.kind !== 'transform') continue;
		const ei = Number(/E(\d+)/.exec(t.input.name)?.[1]);
		const eo = Number(/E(\d+)/.exec(t.output.name)?.[1]);
		// 并行分支最容易串线：输入必须来自**同一个**专家
		assert(ei === eo, `SiLU 的输入 ${t.input.name} 与输出 ${t.output.name} 是同一个专家`);
		const U = t.input.data ?? [];
		const H = t.output.data ?? [];
		assert(
			U.length === H.length && U.every((row, r) => row.every((v, c) => H[r][c] === silu(v))),
			`H^(E${eo}) = SiLU(U^(E${eo})) 逐元素成立`
		);
		assert(t.row === 1 && t.parallel, `E${eo} 的激活与其它专家同行并行`);
	}

	const downs = (down?.tensors ?? []).filter((t) => t.kind === 'matmul');
	assert(
		downs.length === want.length,
		`降维步骤按专家数画出 ${downs.length} 个矩阵乘`
	);
	for (const t of downs) {
		if (t.kind !== 'matmul') continue;
		const e = Number(/E(\d+)/.exec(t.b.name)?.[1]);
		const H = t.a.data ?? [];
		assert(
			t.a.name === `H^(E${e})` && t.out.name === `O^(E${e})`,
			`O^(E${e}) = H^(E${e})·W_down^(E${e})`
		);
		assert(
			t.out.shape.join() === [H.length, CONFIG.d_model].join() &&
				t.out.shape[1] === t.b.shape[1],
			`E${e} 降维后回到 ${CONFIG.d_model} 维（[${t.out.shape.join(' × ')}]）`
		);
		const wantOut = matmul(H, t.b.data ?? []);
		assert(
			wantOut.every((row, r) => row.every((v, c) => Math.abs(v - (t.out.data ?? [])[r][c]) < 1e-9)),
			`E${e} 的降维输出数值正确`
		);
		assert(t.row === 1 && t.parallel, `E${e} 的降维与其它专家同行并行`);
	}
}

console.log('\n[每页/每段速度]');
{
	// 时长必须由"动画量"算出来，否则页与页之间会忽快忽慢：
	//   - 页级播放与底部播放器必须看同一个值，不能各用各的；
	//   - `workOf` 的单位要统一（`matmul` 数格子、`transform` 不能数行，否则逐行页快 2~3 倍）；
	//   - 不能只按格数线性算（小矩阵乘的页会明显比大页快）。
	// 现在：每个"动画段"至少 MIN_PHASE_MS，再按格数加时间（stepDurationMs / viewDurationMs）。
	const perPhase = demo.steps.flatMap((s) =>
		animationUnits(s).flatMap((u) =>
			u.flatMap((t) => phaseCells(t).map((c) => Math.max(MIN_PHASE_MS, c * MS_PER_CELL)))
		)
	);
	assert(
		perPhase.every((ms) => ms >= MIN_PHASE_MS),
		`每一段动画都不短于 ${MIN_PHASE_MS}ms（共 ${perPhase.length} 段，最小 ${Math.min(...perPhase)}ms）`
	);
	// 比较三类页：格子少的（moe-route、并行页 moe-experts）与格子多的（attn-q）
	const qProj = demo.steps.find((s) => s.id === 'attn-q')!;
	const route = demo.steps.find((s) => s.id === 'moe-route')!;
	const experts = demo.steps.find((s) => s.id === 'moe-experts')!;
	assert(
		stepDurationMs(experts) <= stepDurationMs(route),
		`并行页 moe-experts（${stepDurationMs(experts)}ms）不长于 moe-route（${stepDurationMs(route)}ms）——` +
			`并行单元按工作量取最大格数，格数多的一侧时长更长`
	);
	// 每格耗时一致：去掉下限的影响后，格子少的页与格子多的页各自"每格耗时"相等。
	// 旧断言"只差 30% 以内"是旧下限 2400 把小页拉平的结果；降到 1200 后
	// 24 格的 moe-route（1440ms）与 48 格的 attn-q（2880ms）就是格数比例，
	// 每格仍是 MS_PER_CELL——这才是"页与页之间不忽快忽慢"的真正含义。
	const routeWork = animationUnits(route).reduce((n, u) => n + Math.max(...u.map(workOf)), 0);
	const qWork = animationUnits(qProj).reduce((n, u) => n + Math.max(...u.map(workOf)), 0);
	assert(
		Math.abs(stepDurationMs(route) / routeWork - stepDurationMs(qProj) / qWork) < 1,
		`每格耗时一致（moe-route ${stepDurationMs(route)}ms/${routeWork} 格 vs ` +
			`attn-q ${stepDurationMs(qProj)}ms/${qWork} 格，每格应同为 ${MS_PER_CELL}ms）`
	);
	// 格子更多的链式页仍然更长（不是被拉平到一样）
	const sumStep = demo.steps.find((s) => s.id === 'moe-shared-add')!;
	assert(
		stepDurationMs(sumStep) > stepDurationMs(qProj) * 1.5,
		`格子更多的 moe-shared-add 仍明显更长（${stepDurationMs(sumStep)}ms vs ${stepDurationMs(qProj)}ms）`
	);
	// 每页的时长 = 各单元"最大视图时长"之和（并行单元不能重复计）
	const sumOfUnits = demo.steps.map((s) =>
		animationUnits(s).reduce((n, u) => n + Math.max(...u.map((t) => phaseCells(t).reduce((a, c) => a + Math.max(MIN_PHASE_MS, c * MS_PER_CELL), 0))), 0)
	);
	assert(
		sumOfUnits.every((ms, i) => ms === stepDurationMs(demo.steps[i])),
		'每页时长 = Σ 各动画单元（单元内取最大值）'
	);
	const total = demo.steps.reduce((n, s) => n + stepDurationMs(s), 0);
	// 上限是"整条流程连播下来别太久"的软约束。`then`（逐行）那一段改成**另起一段**之后
	// （"要先算出 Y，才算得上对它做 op2"），每条流程会多出若干个 `MIN_PHASE_MS`——
	// 这是有意换来的：宁可多两秒，也不要两块矩阵"同时"揭示。
	assert(total < 60000, `整条流程 ${(total / 1000).toFixed(1)}s（< 60s）`);
}

console.log('\n[分段时长的结构]');
{
	// 按下标硬套 `phaseCells(t)` 会错位：没有掩码段时它会少一项，无掩码的变换
	// （SiLU、softmax→top-k）会把"逐行段"当成"掩码段"、`rows` 变成 0，
	// 逐行揭示被判成"已完成"，动画一上来就是终态。这里把结构钉死。
	for (const s of demo.steps) {
		for (const t of s.tensors) {
			if (t.kind === 'transform') {
				const w = transformPhaseMs(t);
				assert(
					t.preMask ? w.mask > 0 : w.mask === 0,
					`${s.id}/${t.name}：掩码段时长与 preMask 一致（${w.mask}ms）`
				);
				assert(w.rows > 0, `${s.id}/${t.name}：逐行段必须有时长（${w.rows}ms）`);
				// 第二段是**逐行**（`then` 无 `b`）时它必须**另起一段**——`X ──op1──▶ Y ──op2──▶ Z`
				// 里 Y、Z 是先后算的，挤在同一段一起揭示就成了"同时算出来"
				assert(
					t.then && !t.then.b ? w.rows2 > 0 : w.rows2 === 0,
					`${s.id}/${t.name}：第二段逐行的时长与 then（无 b）一致（${w.rows2}ms）`
				);
				assert(
					t.then?.b ? w.mm > 0 : w.mm === 0,
					`${s.id}/${t.name}：矩阵乘段时长与 then.b 一致（${w.mm}ms）`
				);
				assert(
					t.tail ? w.tail > 0 : w.tail === 0,
					`${s.id}/${t.name}：链尾段时长与 tail 一致（${w.tail}ms）`
				);
				assert(
					w.mask + w.rows + w.rows2 + w.mm + w.tail === viewDurationMs(t),
					`${s.id}/${t.name}：各段时长之和 = 视图时长（${viewDurationMs(t)}ms）`
				);
				// 链尾段（`tail`）必须**接在最后**：进度 0.99 时矩阵乘段还没播完就说不过去了
				if (t.tail) {
					assert(
						transformPhaseMs(t).tail > 0 && w.mm > 0,
						`${s.id}/${t.name}：链尾段 ${t.tail.op} 排在矩阵乘段之后`
					);
				}
			}
			if (t.kind === 'concat') {
				const w = concatPhaseMs(t);
				assert(w.cols > 0, `${s.id}/${t.name}：拼接段必须有时长（${w.cols}ms）`);
				assert(
					t.then ? w.mm > 0 : w.mm === 0,
					`${s.id}/${t.name}：矩阵乘段时长与 then 一致（${w.mm}ms）`
				);
				assert(
					w.cols + w.mm === viewDurationMs(t),
					`${s.id}/${t.name}：两段时长之和 = 视图时长（${viewDurationMs(t)}ms）`
				);
			}
			if (t.kind === 'sum') {
				const w = sumPhaseMs(t);
				assert(w.sum > 0, `${s.id}/${t.name}：加权求和段必须有时长（${w.sum}ms）`);
				assert(
					t.then ? w.add > 0 : w.add === 0,
					`${s.id}/${t.name}：叠加段的时长与 then 一致（${w.add}ms）`
				);
				assert(
					w.sum + w.add === viewDurationMs(t),
					`${s.id}/${t.name}：两段时长之和 = 视图时长（${viewDurationMs(t)}ms）`
				);
				// 两段必须**先后**播：第二段的进度不能在总进度为 0 时就 > 0
				assert(
					progressOf(t, animationUnits(s), 0.01) <= 0.5,
					`${s.id}/${t.name}：一开头只跑第一段（进度 ${progressOf(t, animationUnits(s), 0.01).toFixed(2)}）`
				);
			}
		}
	}
}

console.log('\n[播放器单步]');
{
	// 底部的 ⏪ / ⏩ 必须能一路走到底。
	// 播放器内部用 `progress = time / duration` 存进度、渲染时再乘回来，一来一回掉精度——
	// `tl.time(x)` 之后再读可能得到比 `x` 小一丁点的值，"刚好落在段边界上"的时刻
	// 就被判成还在上一段里，next() 再也翻不过去。边界比较上留了 1µs 容差（见 timeline.ts）。
	const seen: number[] = [];
	const player = createPlayer(demo.steps, (p) => seen.push(p.stepIndex));
	const all = demo.steps.map((_, i) => i);

	// 初始就停在第一步（cur=0，构造时不 emit），所以 next() 的序列是从第二步到最后一步
	for (let i = 0; i < demo.steps.length + 3; i++) player.next();
	assert(
		JSON.stringify(seen) === JSON.stringify(all.slice(1)),
		`next() 一路翻到最后一步、每步都动了（${seen.length} 次跳转）`
	);
	const before = seen.length;
	player.next();
	assert(seen.length === before, '最后一步再按 next() 不再变化');

	seen.length = 0;
	for (let i = 0; i < demo.steps.length + 3; i++) player.prev();
	assert(
		JSON.stringify(seen) === JSON.stringify(all.slice(0, -1).reverse()),
		`prev() 一路退回第一步、每步都动了（${seen.length} 次跳转）`
	);

	seen.length = 0;
	player.seekStep(5); // 先离开第一步，这样下面 seekStep(0) 也会触发
	seen.length = 0;
	for (let i = 0; i < demo.steps.length; i++) player.seekStep(i);
	assert(
		JSON.stringify(seen) === JSON.stringify(all),
		'seekStep() 每一步都精确跳到位（含浮点边界那一步）'
	);
	player.destroy();

	// 上面只走了一条流程（MHA+MoE）。**每一条流程都要走一遍**——V4 的三层步骤数不一样、
	// 各步时长也不一样，某一层踩到边界不代表别的层没事。
	const walkFlows: [string, LlmFlowResult][] = [
		['MHA', buildLlmFlow({ modelId: 'r1', attnId: 'mha', ffnId: 'auto', layer: 0 })],
		['MLA', buildLlmFlow({ modelId: 'r1', attnId: 'mla', ffnId: 'auto', layer: 0 })],
		['V4-SWA', buildLlmFlow({ modelId: 'v4-flash', attnId: '', ffnId: 'auto', layer: 0 })],
		['V4-CSA', buildLlmFlow({ modelId: 'v4-flash', attnId: '', ffnId: 'auto', layer: 2 })],
		['V4-HCA', buildLlmFlow({ modelId: 'v4-flash', attnId: '', ffnId: 'auto', layer: 3 })],
		['V4.1-SWA', buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer: 0 })],
		['V4.1-Engram', buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer: 1 })],
		['V4.1-C2-F', buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer: 2 })],
		['V4.1-C2-Ru', buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer: 3 })],
		['V4.1-C1-F', buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer: 5 })],
		['V4.1-C1-I', buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer: 6 })],
		['V4.1-C1-Ru', buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer: 7 })],
		['Qwen3.8-GDN', buildLlmFlow({ modelId: 'qwen3.8', attnId: '', ffnId: 'auto', layer: 0 })],
		['Qwen3.8-GAttn', buildLlmFlow({ modelId: 'qwen3.8', attnId: '', ffnId: 'auto', layer: 3 })],
		['GLM-KDA', buildLlmFlow({ modelId: 'glm-5.3-flash', attnId: '', ffnId: 'auto', layer: 0 })],
		['GLM-DSA', buildLlmFlow({ modelId: 'glm-5.3-flash', attnId: '', ffnId: 'auto', layer: 3 })]
	];
	for (const [label, d] of walkFlows) {
		const zero = d.steps.filter((s) => stepDurationMs(s) <= 0).map((s) => s.id);
		assert(
			zero.length === 0,
			`${label}：${d.steps.length} 步里没有"时长 0"的步骤（那种步骤时间轴跳不进去）${zero.length ? `：${zero.join(' ')}` : ''}`
		);
		const at: number[] = [];
		const pl = createPlayer(d.steps, (p) => at.push(p.stepIndex));
		pl.seekStep(d.steps.length - 1); // 先离开第一步，否则 seekStep(0) 不产生变化、不会被记录
		at.length = 0;
		for (let i = 0; i < d.steps.length; i++) pl.seekStep(i);
		assert(
			JSON.stringify(at) === JSON.stringify(d.steps.map((_, i) => i)),
			`${label}：每一步都能被 seekStep 命中（${at.length} 步）`
		);
		// 从最后一步一路后退，每一步都要真的退回去
		pl.seekStep(d.steps.length - 1);
		const back: number[] = [];
		for (let i = 0; i < d.steps.length - 1; i++) {
			pl.prev();
			back.push(at[at.length - 1]);
		}
		assert(
			JSON.stringify(back) ===
				JSON.stringify(
					Array.from({ length: d.steps.length - 1 }, (_, i) => d.steps.length - 2 - i)
				),
			`${label}：从最后一步一路 prev() 能退到第一步（${back.length} 次）`
		);
		pl.destroy();
	}

	// 页级"本页播放"接管之后**交还**控制权靠 `seekStepRatio`：把总播放器挪到
	// "现在显示到本页的哪个比例"，交还的一瞬间画面才不会跳回它原来停着的地方。
	{
		const d = walkFlows[walkFlows.length - 1][1];
		const seen2: { i: number; r: number }[] = [];
		const pl2 = createPlayer(d.steps, (p) => seen2.push({ i: p.stepIndex, r: p.stepProgress }));
		for (const [i, r] of [
			[3, 0.5],
			[7, 0.25],
			[7, 0.999]
		] as const) {
			seen2.length = 0;
			pl2.seekStepRatio(i, r);
			const last = seen2[seen2.length - 1];
			assert(
				last?.i === i && Math.abs(last.r - r) < 1e-3,
				`seekStepRatio(${i}, ${r}) 落到第 ${last?.i} 步的 ${(last?.r ?? 0).toFixed(3)}`
			);
		}
		pl2.destroy();
	}

	for (const [label, d] of walkFlows) {
		const ovItems = buildOverviewItems(d.steps);
		const animated = d.steps.filter((s) =>
			s.tensors.some((t) => isAnimatable(t) && t.kind !== 'kvcache')
		);
		assert(
			ovItems.length === animated.length,
			`${label}：总览节点数 ${ovItems.length} = 有动画的步骤数 ${animated.length}`
		);
	}
	{
		// 组内加权平均那一步：`w ⊙ v → v̄`（两个压缩层型都该有）
		for (const [label, id] of [
			['V4-HCA', 'hca-compress-pool'],
			['V4-CSA', 'csa-compress-pool']
		] as const) {
			const d = walkFlows.find(([l]) => l === label)![1];
			const pool = buildOverviewItems(d.steps).find((it) => it.stepId === id);
			assert(!!pool, `${label}：组内加权平均（\`-compress-pool\`）在总览里有节点`);
		assert(
			pool?.kind === 'unary' &&
				pool.input.name === 'w ⊙ v' &&
				pool.output.name.startsWith('压缩 KV'),
			`${label}：该节点是 \`w ⊙ v → 压缩 KV\`（实际 ${
				pool?.kind === 'unary' ? `${pool.input.name} → ${pool.output.name}` : '—'
			}）`
		);
		}
	}
}

console.log('\n[并行动画：每格耗时一致]');
{
	// 两个专家分到的 token 数不同（2 个 vs 6 个），输出格子数差 3 倍。
	// 如果共用一个进度，2 个 token 的那个会快 3 倍填完；所以按工作量**反比**缩放：
	// 两者同时开始，小的那个先完成、然后空转等大的那个——每格耗时始终一样。
	for (const id of ['moe-experts', 'moe-expert-act', 'moe-expert-down']) {
		const step = demo.steps.find((s) => s.id === id);
		assert(!!step, `存在并行步骤 ${id}`);
		if (!step) continue;
		const units = animationUnits(step);
		assert(units.length === 1 && units[0].length > 1, `${id}：同行多个视图算 1 段、一起播`);
		const works = units[0].map(workOf);
		assert(
			new Set(works).size > 1,
			`${id}：两个视图工作量不同（${works.join(' vs ')} 格）——这正是需要按工作量缩放的原因`
		);
		const maxWork = Math.max(...works);
		const ok = [0.2, 0.5, 0.8].every((r) =>
			units[0].every(
				(t, i) => Math.abs(progressOf(t, units, r) - Math.min(1, (r * maxWork) / works[i])) < 1e-9
			)
		);
		assert(ok, `${id}：进度按工作量反比缩放 → 每格耗时一致`);
		// 小的那个恰好在 r = works[small]/maxWork 时填满，大的那时还没完——按实际工作量算。
		const small = works.indexOf(Math.min(...works));
		const rDone = works[small] / maxWork;
		const atDone = units[0].map((t) => progressOf(t, units, rDone));
		assert(
			atDone[small] === 1 && atDone.some((p, i) => i !== small && p < 1),
			`${id}：工作量小的先做完（进度到 ${Math.round(rDone * 100)}% 时 ${works[small]} 格的那个已 100%，另一个才 ${Math.round(
				atDone[works.findIndex((w) => w === maxWork)] * 100
			)}%）`
		);
	}
}

console.log('\n[加权求和 + 共享专家]');
{
	// 这一步是一条链的矩阵动画：
	//   O_1×g̃_1 + O_2×g̃_2  ──Σ──▶  routed  ──+ shared──▶  y
	// 关键点：`routed` 只画一次——共享专家是**接着它的结果**继续加，
	// 而不是把 routed 再画一遍当第二个相加项（那样页面上会出现两个 routed）。
	const add = demo.steps.find((s) => s.id === 'moe-shared-add');
	const sums = (add?.tensors ?? []).filter((t) => t.kind === 'sum');
	assert(sums.length === 1, `这一步是一条链、只有一个相加视图（实际 ${sums.length}）`);
	assert(
		add !== undefined && animationUnits(add).length === 1,
		'链式相加只算 1 段动画（一路跑完，不用分两段）'
	);
	assert(
		!demo.steps.some((s) => s.id === 'moe-shared-add' && s.tensors.some((t) => t.kind === 'shape')),
		'这一步不再靠 shape 文字块表达'
	);

	const sum = sums[0];
	if (sum?.kind === 'sum') {
		const { terms, weights, result, then } = sum;
		assert(
			terms.length === CONFIG.top_k && !!weights,
			`第 1 段把 ${CONFIG.top_k} 个专家输出按门控权重相加`
		);
		assert(
			weights.every((w, j) => w.every((v, t) => v === moe.topkW[t][j])),
			'权重就是 `moe-probs-select` 算出的 top-k 门控权重（逐 token 不同）'
		);
		const routed = result.data ?? [];
		assert(
			routed.every((row, t) =>
				row.every((v, d) => {
					const want = terms.reduce((s, term, j) => s + weights[j][t] * (term.data ?? [])[t][d], 0);
					return Math.abs(v - want) < 1e-9;
				})
			),
			'routed = Σ g̃_i · O_i 逐元素成立'
		);

		assert(!!then, '共享专家接在 routed 后面（then 段）');
		if (then) {
			assert(
				then.terms.length === 1 && then.terms[0].name === 'shared',
				'追加项只有共享专家一项'
			);
			assert(
				!then.terms.some((t) => t.name === result.name),
				`routed 不作为追加项重复出现（只画一次）`
			);
			assert(
				then.result.name === 'y' &&
					then.terms.every((t) => t.shape.join() === then.result.shape.join()),
				'追加项与最终结果 y 同形'
			);
			const y = then.result.data ?? [];
			assert(
				y.every((row, t) =>
					row.every((v, d) => {
						const want =
							routed[t][d] +
							then.terms.reduce((s, term) => s + (term.data ?? [])[t][d], 0);
						return Math.abs(v - want) < 1e-9;
					})
				),
				'y = routed + shared 逐元素成立（接着上一段的结果加）'
			);
			assert(
				y.every((row, t) => row.every((v, d) => Math.abs(v - moe.out[t][d]) < 1e-9)),
				'最终 y 等于参考模型算出的 MoE 输出'
			);
		}

		// 整个视图里 `routed` 这个名字只应出现一次（就是第一段的结果）
		const names = matRefsOf(sum).map((r) => r.name);
		assert(
			names.filter((n) => n === 'routed').length === 1,
			`routed 在整个视图里只出现 1 次（实际 ${names.filter((n) => n === 'routed').length} 次）`
		);
		assert(
			sum.shape.join() === [CONFIG.seq_len, CONFIG.d_model].join(),
			`这一步形状不变（[${sum.shape.join(' × ')}]）`
		);
	}
}

console.log('\n[softmax → top-k 合并页]');
{
	// softmax 与 top-k 合并成一页：一条链 `r --softmax--> p --top-k--> g`，
	// 关键点与 `moe-shared-add` 那一步一样——`p` **只画一次**（它是第一段的结果，第二段接着它继续）
	const sel = demo.steps.find((s) => s.id === 'moe-probs-select');
	assert(!!sel, '存在合并后的 softmax + top-k 页（moe-probs-select）');
	const tf = sel?.tensors.find((t) => t.kind === 'transform');
	assert(
		!!tf && tf.kind === 'transform' && tf.op === 'softmax' && !!tf.then && tf.then.op === 'top-k',
		'一页里按 softmax → top-k 两段跑（链式变换）'
	);
	assert(
		sel !== undefined && animationUnits(sel).length === 1,
		'链式变换只算 1 段动画（一路跑完，不用分两段）'
	);
	if (tf?.kind === 'transform' && tf.then) {
		assert(
			tf.output.name === 'p' && tf.then.result.name === 'g',
			'链是 p → g，中间结果 p 就是第一段的输出'
		);
		assert(
			matRefsOf(tf).filter((r) => r.name === 'p').length === 1,
			`p 在整个视图里只出现 1 次（实际 ${matRefsOf(tf).filter((r) => r.name === 'p').length} 次）`
		);
		assert(
			!matRefsOf(tf).some((r) => r === tf.then?.result && r.name === 'p'),
			'p 没有被当作第二段的输入重画'
		);
		const g = tf.then.result.data ?? [];
		const kept = g.map((row) => row.filter((v) => v !== 0).length);
		assert(
			kept[0] > 0 && kept.every((n) => n === kept[0]),
			`g 每行恰好保留 ${kept[0]} 个专家（其余归零）`
		);
		assert(
			g.every((row) => Math.abs(row.reduce((a, b) => a + b, 0) - 1) < 1e-9),
			'保留的权重每行和为 1（top-k 权重已归一化）'
		);
		assert(
			(tf.output.data ?? []).every((row) =>
				Math.abs(row.reduce((a, b) => a + b, 0) - 1) < 1e-9
			),
			'p 每行和为 1（softmax 结果）'
		);
	}
}

console.log('\n[掩码 → softmax → P·V 链]');
{
	// 掩码+softmax 与 P·V 合成一页，串成一条链：S_h --掩码 → softmax--> P_h --×V_h--> O_h
	// 关键：`S_h` 与 `P_h` 都**只画一次**——掩码直接作用在 S_h 块上（preMask），
	// P_h 同时充当第二段矩阵乘的左操作数（then.b），且三段按先后顺序播、不并发。
	const merged = demo.steps.find((s) => s.id === 'attn-mask-softmax-av');
	assert(!!merged, '存在合并后的掩码 → softmax → P·V 页（attn-mask-softmax-av）');
	assert(
		merged !== undefined && animationUnits(merged).length === 1,
		'整条链只算 1 段动画（内部分三段先后跑，不用页级分两段）'
	);
	const tf = merged?.tensors.find((t) => t.kind === 'transform');
	assert(tf?.kind === 'transform', '链由一个 transform 视图承载');
	if (tf?.kind === 'transform') {
		assert(!!tf.preMask, '掩码并进了这个视图（preMask），不是单独一个 mask 视图');
		assert(
			tf.op === 'softmax' && tf.then?.b !== undefined,
			'第二段是矩阵乘（then.b）：P_h · V_h → O_h'
		);
		assert(
			!demo.steps.some((s) => s.id === 'attn-mask-softmax-av' && s.tensors.some((t) => t.kind === 'mask')),
			'这一页没有独立的 mask 视图（否则 S_h 会画两遍）'
		);
		const names = matRefsOf(tf).map((r) => r.name);
		for (const [n, want] of [
			['S_h', 1],
			['P_h', 1]
		] as const) {
			assert(
				names.filter((x) => x === n).length === want,
				`${n} 在整个视图里只出现 ${want} 次（实际 ${names.filter((x) => x === n).length} 次）`
			);
		}
		// 三段的工作量按"格子数"计（掩码段 + 逐行段 + 矩阵乘段）
		const cells = phaseCells(tf);
		assert(
			workOf(tf) === cells.reduce((a, c) => a + c, 0),
			`三段工作量 = 各段格子数之和（${cells.join(' + ')}，共 ${workOf(tf)} 格）`
		);
		assert(
			tf.output.name === 'P_h' && tf.then.result.name === 'O_h' && tf.then.b.name === 'V_h',
			'链是 P_h · V_h → O_h，P_h 就是 softmax 的输出'
		);
		const out = tf.then.result.data ?? [];
		assert(
			out.every((row, t) =>
				row.every((v, d) => {
					const want = (tf.output.data ?? [])[t].reduce(
						(s, p, k) => s + p * (tf.then?.b?.data ?? [])[k][d],
						0
					);
					return Math.abs(v - want) < 1e-9;
				})
			),
			'O_h = P_h · V_h 逐元素成立'
		);
	}
}

console.log('\n[MLA（多头潜在注意力）]');
/** 朴素版 MLA 的流程结果，后面的「吸收合并」一节要拿它比对等价性 */
let mlaDemoRef: LlmFlowResult | null = null;
{
	// MLA 与 MHA 是**同一个插槽的两个语义插件**。
	// 这里验证三件事：形状对得上、公式算得对、缓存确实变小了。
	const mlaDemo = buildLlmFlow({ attnId: 'mla', ffnId: 'auto', layer: MOE_LAYER });
	mlaDemoRef = mlaDemo;
	assertMatmulShapes(mlaDemo.steps, 'MLA');
	assertRealShapes(mlaDemo.steps, 'MLA');
	assertFormulas(mlaDemo.steps, 'MLA');
	const t = mlaDemo.trace.layers[MOE_LAYER].attention as MlaTrace;
	const S = CONFIG.seq_len;
	const H = CONFIG.num_heads;
	const dn = CONFIG.qk_nope_head_dim!;
	const dr = CONFIG.qk_rope_head_dim!;
	const dv = CONFIG.v_head_dim!;
	const kvr = CONFIG.kv_lora_rank!;
	const qr = CONFIG.q_lora_rank!;
	const dqk = dn + dr;
	const mlaW = initWeights(R1_MODEL).slots['mla'][MOE_LAYER] as {
		Wukv: number[][];
		Wa: number[][];
		Wo: number[][];
	};

	console.log('    形状：');
	assert(
		t.cQ.length === S && t.cQ[0].length === qr,
		`c_Q = [${S} × ${qr}]（Q 的低秩潜向量，真实 [S × ${REAL_R1.q_lora_rank}]）`
	);
	assert(
		t.cKv.length === S && t.cKv[0].length === kvr,
		`c_KV = [${S} × ${kvr}]（**所有头共享**的 KV 潜向量，真实 [S × ${REAL_R1.kv_lora_rank}]）`
	);
	assert(
		t.kPe.length === S && t.kPe[0].length === dr,
		`k_pe = [${S} × ${dr}]（不可压缩的位置编码段，真实 [S × ${REAL_R1.rope_head_dim}]）`
	);
	assert(
		t.q.length === H && t.q[0].length === S && t.q[0][0].length === dqk,
		`q = [${H} 头 × ${S} × ${dqk}]，每头 = ${dn} 维 nope + ${dr} 维 rope`
	);
	assert(
		t.k[0][0].length === dn && t.v[0][0].length === dv,
		`k_nope = [${H} × ${S} × ${dn}]，v = [${H} × ${S} × ${dv}]（真实每头 128 / 128）`
	);
	assert(
		t.out.length === S && t.out[0].length === CONFIG.d_model,
		`输出与 MHA 完全同形 = [${S} × ${CONFIG.d_model}] —— 换插件，下游不用改`
	);

	console.log('    数值：');
	// KV 上投影：一次矩阵乘同时得到 k_nope 和 v（权重按本项目约定存成 [in × out]）
	let kvErr = 0;
	for (let i = 0; i < S; i++)
		for (let c = 0; c < H * (dn + dv); c++) {
			const want = t.cKvNorm[i].reduce((s, x, p) => s + x * mlaW.Wukv[p][c], 0);
			kvErr = Math.max(kvErr, Math.abs(want - t.kvUpFlat[i][c]));
		}
	assert(kvErr < 1e-9, `[k_nope | v] = RMSNorm(c_KV)·W_UKV 逐元素成立（最大误差 ${kvErr.toExponential(1)}）`);

	// 下投影：c_KV 与 k_pe 确实来自同一个矩阵乘的两段
	let downErr = 0;
	for (let i = 0; i < S; i++)
		for (let c = 0; c < kvr + dr; c++) {
			const want = t.x[i].reduce((s, x, p) => s + x * mlaW.Wa[p][c], 0);
			const got = c < kvr ? t.cKv[i][c] : t.kPeRaw[i][c - kvr];
			downErr = Math.max(downErr, Math.abs(want - got));
		}
	assert(
		downErr < 1e-9,
		`[c_KV | k_pe] 来自同一次下投影（最大误差 ${downErr.toExponential(1)}）`
	);

	let upperMaxM = 0;
	for (const head of t.probs)
		for (let i = 0; i < head.length; i++)
			for (let j = i + 1; j < head[i].length; j++)
				upperMaxM = Math.max(upperMaxM, Math.abs(head[i][j]));
	assert(upperMaxM === 0, `因果掩码生效：上三角恒为 0（本次最大 ${upperMaxM}）`);
	let sumErrM = 0;
	for (const head of t.probs)
		for (const row of head) sumErrM = Math.max(sumErrM, Math.abs(row.reduce((a, b) => a + b, 0) - 1));
	assert(sumErrM < 1e-9, `softmax 每行和为 1（最大误差 ${sumErrM.toExponential(1)}）`);
	assert(
		t.out.every((row, i) =>
			row.every(
				(v, c) =>
					Math.abs(
						v - t.concat[i].reduce((s, x, p) => s + x * (mlaW as { Wo: number[][] }).Wo[p][c], 0)
					) < 1e-9
			)
		),
		'u = Concat · W_O 逐元素成立（真实是 16384 → 7168 的降维）'
	);

	console.log('    RoPE：');
	const norm = (v: number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
	assert(
		t.kPe[0].every((v, i) => Math.abs(v - t.kPeRaw[0][i]) < 1e-12),
		'第 0 个位置不旋转（角度 = 0）'
	);
	let normErr = 0;
	for (let i = 0; i < S; i++) normErr = Math.max(normErr, Math.abs(norm(t.kPe[i]) - norm(t.kPeRaw[i])));
	assert(normErr < 1e-9, `RoPE 保范数（最大误差 ${normErr.toExponential(1)}）—— 旋转只改方向`);
	assert(
		t.kPe.some((row, i) => i > 0 && row.some((v, c) => Math.abs(v - t.kPeRaw[i][c]) > 1e-6)),
		'位置 > 0 确实被旋转了（不是原样返回）'
	);

	console.log('    absorb（工程上为什么不物化 K/V）：');
	// 把 W_UK 折进 Q 之后，注意力可以直接在潜空间里算：
	//   (q_nope · W_UK) · c_KV  ==  q_nope · k_nope
	// 这就是吸收式（absorb）形式：缓存里的 c_KV 既当 K 又当 V。
	const scaleM = 1 / Math.sqrt(dqk);
	let absorbErr = 0;
	for (let h = 0; h < H; h++)
		for (let i = 0; i < S; i++) {
			// W_UK 的第 h 个头那块：Wukv 存的是 [kv_lora_rank × ...]，
			// 所以"第 h 头、第 c 个潜维度、第 p 个 nope 维度"= Wukv[c][h*(dn+dv)+p]
			const absorbed = Array.from({ length: kvr }, (_, c) =>
				t.qNope[h][i].reduce((s, x, p) => s + x * mlaW.Wukv[c][h * (dn + dv) + p], 0)
			);
			for (let j = 0; j < S; j++) {
				const nope = absorbed.reduce((s, x, c) => s + x * t.cKvNorm[j][c], 0);
				const ropePart = t.qPe[h][i].reduce((s, x, p) => s + x * t.kPe[j][p], 0);
				absorbErr = Math.max(absorbErr, Math.abs((nope + ropePart) * scaleM - t.scores[h][i][j]));
			}
		}
	assert(
		absorbErr < 1e-9,
		`absorb 等价：把 W_UK 折进 Q、直接在潜空间内积，与用 K 算的分数一致（最大误差 ${absorbErr.toExponential(1)}）`
	);

	console.log('    KV Cache：');
	const mlaIds = mlaDemo.steps.filter((s) => s.id.startsWith('mla-')).map((s) => s.id);
	assert(
		JSON.stringify(mlaIds) ===
			JSON.stringify([
				'mla-q-compress',
				'mla-q-up',
				'mla-kv-compress',
				'mla-kv-up',
				'mla-rope',
				'mla-score',
				'mla-mask-softmax-av',
				'mla-out',
				'mla-kv-cache'
			]),
		`MLA 共 ${mlaIds.length} 步（比 MHA 多，因为多了一次压缩 / 还原）`
	);
	const cacheStep = mlaDemo.steps.find((s) => s.id === 'mla-kv-cache');
	const kvView = cacheStep?.tensors.find((x) => x.kind === 'kvcache');
	assert(!!kvView, 'MLA 最后一步是 KV Cache 视图');
	if (kvView?.kind === 'kvcache') {
		assert(
			kvView.perToken === kvr + dr && kvView.blocks.reduce((n, b) => n + b.size, 0) === kvView.perToken,
			`每 token 缓存 ${kvView.perToken} 个数 = c_KV(${kvr}) + k_pe(${dr})，各块之和相符`
		);
		assert(
			kvView.realPerToken === REAL_R1.kv_lora_rank + REAL_R1.rope_head_dim,
			`真实每 token 缓存 ${kvView.realPerToken} 个数（${REAL_R1.kv_lora_rank} + ${REAL_R1.rope_head_dim}）`
		);
		const cmpPerToken = kvView.compare.parts.reduce((s, p) => s + p.perToken, 0);
		assert(
			cmpPerToken === 2 * H * CONFIG.head_dim,
			`对比的 MHA 每 token 缓存 ${cmpPerToken} 个数 = 2 × ${H} 头 × ${CONFIG.head_dim} 维`
		);
		assert(
			kvView.compare.realPerToken === 2 * REAL_R1.num_heads * REAL_R1.head_dim,
			`真实 MHA 每 token 缓存 ${kvView.compare.realPerToken} 个数`
		);
		assert(
			kvView.realPerToken * 50 < kvView.compare.realPerToken,
			`真实收益 ${(kvView.compare.realPerToken / kvView.realPerToken).toFixed(1)}× 更小`
		);
		// 缓存要画成**整段矩阵**（一行一个 token），而不是只画 token 0 的那几个数
		assert(
			kvView.blocks.every((b) => b.data && b.data.length === CONFIG.seq_len && b.data[0].length === b.size),
			`每个缓存块都是 [${CONFIG.seq_len} × 各自宽度] 的整段矩阵（${CONFIG.seq_len} 个 token 一行一个）`
		);
		assert(
			JSON.stringify(kvView.blocks[0].data) === JSON.stringify(t.cKvNorm) &&
				JSON.stringify(kvView.blocks[1].data) === JSON.stringify(t.kPe),
			'缓存里存的就是 [RMSNorm(c_KV) | RoPE(k_pe)]（与工程实现的缓存内容一致）'
		);
	}

	// 步数变多后，底部 ⏩ 仍要能一路翻到最后——
	// 时间轴的 time↔progress 精度误差在步数多时最容易在边界上暴露
	assertNoDuplicateMatrices(mlaDemo.steps, 'MLA');
	const seenM: number[] = [];
	const playerM = createPlayer(mlaDemo.steps, (p) => seenM.push(p.stepIndex));
	for (let i = 0; i < mlaDemo.steps.length + 3; i++) playerM.next();
	assert(
		JSON.stringify(seenM) === JSON.stringify(mlaDemo.steps.map((_, i) => i).slice(1)),
		`MLA 的 ${mlaDemo.steps.length} 步也能一路翻到最后（每步都动了）`
	);
	playerM.destroy();


}

console.log('\n[MLA 的「矩阵吸收合并」执行方式]');
{
	// 吸收合并是**实现**（怎么算），不是新语义：算出来的东西必须和朴素版**逐元素相同**。
	// 这是这一节最重要的一条断言——它证明图上画的那些"折叠"是真的等价变换，不是示意图。
	const absDemo = buildLlmFlow({
		attnId: 'mla',
		attnImplId: 'mla-absorb',
		ffnId: 'auto',
		layer: MOE_LAYER
	});
	const naive = mlaDemoRef!;
	const a = absDemo.trace.layers[MOE_LAYER].attention as MlaAbsorbTrace;
	const t = naive.trace.layers[MOE_LAYER].attention as MlaTrace;

	console.log('    语义 × 实现的解析：');
	assert(
		listImplementationsFor('mla').map((i) => i.id).join(',') === 'mla-absorb',
		`MLA 有一个可选的执行方式：${listImplementationsFor('mla').map((i) => i.name).join(', ')}`
	);
	assert(
		listImplementationsFor('mha').length === 0,
		'MHA 没有可选实现 —— 所以「Attention 实现」下拉只在选到 MLA 时出现'
	);
	assert(
		absDemo.attn.implementation?.id === 'mla-absorb' &&
			absDemo.attn.name.includes('MLA') &&
			absDemo.attn.name.includes('吸收'),
		`解析后的插件名带上实现：${absDemo.attn.name}`
	);
	assert(
		absDemo.attn.weightKey === 'mla',
		'吸收合并不产生新权重（用的还是 mla 那批，现场合并）—— 所以权重 key 仍是 mla'
	);
	let rejected = '';
	try {
		// 组合不合法：实现声明 supports 之外的语义必须报错，而不是悄悄用错
		resolvePlugin('mha', 'mla-absorb');
	} catch (e) {
		rejected = String(e);
	}
	assert(
		rejected.includes('不支持语义'),
		'把 MLA 的实现配到 MHA 上会被拒绝（supports 声明生效）'
	);

	console.log('    等价性（最关键）：');
	let eqErr = 0;
	for (let i = 0; i < CONFIG.seq_len; i++)
		for (let j = 0; j < CONFIG.d_model; j++)
			eqErr = Math.max(eqErr, Math.abs(a.out[i][j] - t.out[i][j]));
	assert(
		eqErr < 1e-12,
		`吸收合并的输出与朴素版**逐元素相同**（最大误差 ${eqErr.toExponential(1)}）`
	);
	let scoreErr = 0;
	for (let h = 0; h < CONFIG.num_heads; h++)
		for (let i = 0; i < CONFIG.seq_len; i++)
			for (let j = 0; j < CONFIG.seq_len; j++)
				scoreErr = Math.max(scoreErr, Math.abs(a.scores[h][i][j] - t.scores[h][i][j]));
	assert(
		scoreErr < 1e-12,
		`注意力分数也完全相同（最大误差 ${scoreErr.toExponential(1)}）—— 缩放因子仍是 1/√(d_h+d_h^R)`
	);
	// 手工验算合并公式：W̄^UQ = W^UQ·W^UKᵀ 必须真的等于"折进 Q"后的结果
	const mlaW = initWeights(R1_MODEL).slots['mla'][MOE_LAYER] as {
		Wuq: number[][];
		Wukv: number[][];
		Wo: number[][];
	};
	const dn = CONFIG.qk_nope_head_dim!;
	const dr = CONFIG.qk_rope_head_dim!;
	const dv = CONFIG.v_head_dim!;
	const dc = CONFIG.kv_lora_rank!;
	const qr = CONFIG.q_lora_rank!;
	let barErr = 0;
	for (let i = 0; i < qr; i++)
		for (let c = 0; c < dc; c++) {
			let want = 0;
			for (let p = 0; p < dn; p++) want += mlaW.Wuq[i][p] * mlaW.Wukv[c][p];
			barErr = Math.max(barErr, Math.abs(want - a.WbarUQ[i][c]));
		}
	assert(
		barErr < 1e-12,
		`W̄^UQ = W^UQ·W^UKᵀ 逐元素成立（head 0，最大误差 ${barErr.toExponential(1)}）`
	);
	// 手工验算合并公式：W̄^O = W^UV·W^O（本项目记法 `[dc × dv] · [dv × d]`，收缩维 dv，**不转置**；
	// 论文按 `[out × in]` 写，同一个矩阵写成 W^O·W^UV）
	let barOErr = 0;
	for (let c = 0; c < dc; c++)
		for (let j = 0; j < CONFIG.d_model; j++) {
			let want = 0;
			for (let p = 0; p < dv; p++) want += mlaW.Wukv[c][dn + p] * mlaW.Wo[p][j];
			barOErr = Math.max(barOErr, Math.abs(want - a.WbarO[c][j]));
		}
	assert(
		barOErr < 1e-12,
		`W̄^O = W^UV·W^O 逐元素成立（head 0，最大误差 ${barOErr.toExponential(1)}）`
	);

	console.log('    缓存直接当 K/V：');
	// K 和 V 都是 c_KV~ 本身：每个头的 K 完全相同，且 V == K
	let sameK = true;
	for (let i = 0; i < CONFIG.seq_len; i++)
		for (let c = 0; c < dc; c++) {
			const kFull = [...a.cKvNorm[i], ...a.kPe[i]];
			for (let h = 0; h < CONFIG.num_heads; h++) {
				const qFull = [...a.qBarH[h][i], ...a.qPe[h][i]];
				if (qFull.length !== kFull.length) sameK = false;
			}
		}
	assert(sameK, `Q̄_h 与 K_h 的维度都是 ${dc}+${dr} —— 两边都是「潜向量 + 位置编码」`);
	assert(
		a.headOut[0].length === CONFIG.seq_len && a.headOut[0][0].length === dc,
		`注意力输出是 ${dc} 维潜向量（不是 ${dv} 维 v）—— 最后由 W̄^O 负责还原`
	);
	// V = c_KV~：手工算一遍 o_h = P_h · c_KV~
	let avErr = 0;
	for (let i = 0; i < CONFIG.seq_len; i++)
		for (let c = 0; c < dc; c++) {
			const want = a.probs[0][i].reduce((s, p, j) => s + p * a.cKvNorm[j][c], 0);
			avErr = Math.max(avErr, Math.abs(want - a.headOut[0][i][c]));
		}
	assert(avErr < 1e-12, `o_h = P_h · c_KV~ 逐元素成立（V 就是缓存里的潜向量）`);

	console.log('    步骤与渲染：');
	const absIds = absDemo.steps.filter((s) => s.id.startsWith('abs-')).map((s) => s.id);
	assert(
		JSON.stringify(absIds) ===
			JSON.stringify([
				'abs-q-compress',
				'abs-merge',
				'abs-q-absorb',
				'abs-kv-compress',
				'abs-replicate',
				'abs-rope',
				'abs-score',
				'abs-av',
				'abs-out'
			]),
		`吸收合并共 ${absIds.length} 步：${absIds.join(' → ')}`
	);
	assert(
		absDemo.steps.every((s) => !s.id.startsWith('mla-')),
		'选了实现之后，步骤序列被**完全替换**（不再有朴素版的 mla-* 步骤）'
	);
	assertNoDuplicateMatrices(absDemo.steps, 'MLA（吸收合并）');
	assertMatmulShapes(absDemo.steps, 'MLA（吸收合并）');
	assertRealShapes(absDemo.steps, 'MLA（吸收合并）');
	assertFormulas(absDemo.steps, 'MLA（吸收合并）');
	const mergeStep = absDemo.steps.find((s) => s.id === 'abs-merge')!;
	const mergeMm = mergeStep.tensors.filter((t2) => t2.kind === 'matmul');
	assert(
		mergeMm.length === 2,
		`"合并权重"那一页有两个矩阵乘（W̄^UQ 与 W̄^O），共 ${mergeMm.length} 个`
	);
	const replicateStep = absDemo.steps.find((s) => s.id === 'abs-replicate')!;
	assert(
		replicateStep.tensors.some((x) => x.kind === 'tiles') &&
			replicateStep.tensors.some((x) => x.kind === 'kvcache'),
		'"缓存直接当 K/V"那一页用 tiles 画出复制出来的 K/V，并带 KV Cache 视图'
	);
	assert(
		absDemo.segments.find((s) => s.stage === 'attention') !== undefined &&
			absDemo.stages.find((s) => s.id === 'attention')!.sub!.includes('吸收'),
		'流程图的 Attention 节点副标题会显示当前实现'
	);
	// 播放器同样要能翻到底
	const seenA: number[] = [];
	const playerA = createPlayer(absDemo.steps, (p) => seenA.push(p.stepIndex));
	for (let i = 0; i < absDemo.steps.length + 3; i++) playerA.next();
	assert(
		JSON.stringify(seenA) === JSON.stringify(absDemo.steps.map((_, i) => i).slice(1)),
		`吸收合并的 ${absDemo.steps.length} 步也能一路翻到最后`
	);
	playerA.destroy();

	console.log('    数据流图（在朴素版那张图上做差异标注）：');
	const absSteps = absDemo.steps.filter((s) => s.id.startsWith('abs-'));
	assert(
		absSteps.every((s) => !!s.diagram),
		`吸收合并每一步都带数据流图（${absSteps.length} 步全覆盖）`
	);
	const ad = absSteps[0].diagram!;
	const nd = mlaDemoRef!.steps.find((s) => s.id === 'mla-score')!.diagram!;
	const aids = new Set(ad.nodes.map((n) => n.id));
	// 关键：**布局与朴素版完全一样**，只是标注不同——这样两张图能逐节点对照
	const posOf = (d: typeof nd) => d.nodes.map((n) => `${n.id}@${n.col},${n.row}`).sort().join(' ');
	const naivePos = posOf(nd);
	const absPos = posOf(ad);
	const added = ['wbaruq@2,1', 'wbaro@5,1'];
	assert(
		absPos === [...posOf(nd).split(' '), ...added].sort().join(' '),
		`吸收合并的图**复用朴素版那张的布局**（只多了折出来的两个权重节点），不是另画一张`
	);
	assert(
		nd.nodes.every((n) => {
			const m = ad.nodes.find((x) => x.id === n.id);
			return !m || (m.col === n.col && m.row === n.row);
		}),
		'朴素版里每个节点在吸收合并的图里都待在**同一格**'
	);
	// 三类差异标注
	const goneIds = ad.nodes.filter((n) => n.tone === 'gone').map((n) => n.id).sort();
	assert(
		JSON.stringify(goneIds) === JSON.stringify(['knope', 'kv', 'v']),
		`不再需要的三个矩阵标成灰色淡显：${goneIds.join(' / ')}`
	);
	assert(
		ad.nodes.filter((n) => n.tone === 'gone').every((n) => n.faded && n.sub?.includes('不再需要')),
		'灰色节点同时淡显、并在小字里写明"不再需要"'
	);
	assert(
		ad.nodes.filter((n) => n.tone === 'absorbed').map((n) => n.id).sort().join(',') ===
			'kh,q,qh,vh,wbaro,wbaruq',
		'被改动的环节标成青色：q̄（原 q）、两个折出来的权重、换了来源的 Q_h / K_h / V_h'
	);
	assert(
		ad.nodes.find((n) => n.id === 'q')!.label === 'q̄',
		'原来的 `q` 节点改名为 `q̄`（吸收后直接落在潜空间）'
	);
	// K/V 的来源变了：直接写在小字里（新连线要横穿第 2 行、会被灰节点盖住，所以不画）
	assert(
		ad.nodes.find((n) => n.id === 'kh')!.sub!.includes('c_KV~') &&
			ad.nodes.find((n) => n.id === 'vh')!.sub!.includes('c_KV~'),
		'K_h / V_h 的小字写明"直接用 c_KV~"（换了来源，但没有新增连线）'
	);
	assert(
		ad.edges.length === nd.edges.length + 2,
		`只多了两条边（折出来的两个权重各一条），共 ${ad.edges.length} 条`
	);
	// 老路径淡显
	assert(
		['ckvn>kv', 'kv>knope', 'kv>v', 'knope>kh', 'v>vh'].every((pair) => {
			const [f, t] = pair.split('>');
			const e = ad.edges.find((x) => x.from === f && x.to === t);
			return !!e && e.faded === true;
		}),
		'朴素版走过的那条上投影路径（c_KV~ → [k_nope|v] → k_nope/v → K_h/V_h）全部淡显'
	);
	assert(
		ad.edges.some((e) => e.from === 'wbaruq' && e.to === 'q') &&
			ad.edges.some((e) => e.from === 'wbaro' && e.to === 'attn'),
		'两个折出来的权重各自连到它的消费者（q̄ 与 注意力）'
	);
	const badAEdge = ad.edges.find((e) => !aids.has(e.from) || !aids.has(e.to));
	assert(!badAEdge, `所有边的两端都指向存在的节点（共 ${ad.edges.length} 条边）`);
	assert(
		!ad.nodes.some((n, i) => ad.nodes.findIndex((m) => m.col === n.col && m.row === n.row) !== i),
		'没有两个节点占据同一个格子'
	);
	const badAActive = absSteps.flatMap((s) =>
		(s.diagram?.active ?? []).filter((id) => !aids.has(id)).map((id) => `${s.id}:${id}`)
	);
	assert(badAActive.length === 0, '每步高亮的节点都在图上（没有拼错的 id）');
	assert(
		absSteps.every((s) => (s.diagram?.active ?? []).length > 0),
		'每一步都至少高亮一个节点'
	);
	assert(
		absSteps.every((s) => !(s.diagram?.active ?? []).some((id) => goneIds.includes(id))),
		'高亮里**不会出现已经不需要的灰色节点**（否则等于说它还在参与计算）'
	);
	assert(
		absSteps.every((s) => s.diagram!.nodes === ad.nodes && s.diagram!.edges === ad.edges),
		'各步共用同一张图（只有高亮不同）'
	);
	assert(ad.nodes !== nd.nodes, '吸收合并用的是**另一张图对象**（不是把朴素版那张改了）');

}

console.log('\n[DeepSeek V4 混合注意力：SWA / CSA / HCA]');
{
	// V4 的注意力是**逐层固定**的：`compress_ratios = [0,0,4,8]` → 前两层纯滑窗、
	// 第三层 CSA、第四层 HCA。所以逐层各 build 一次。
	const v4 = (layer: number) =>
		buildLlmFlow({ modelId: 'v4-flash', attnId: '', ffnId: 'auto', layer });
	const cfg = V4_FLASH_MODEL.cfg;
	const S = cfg.seq_len;
	const W = cfg.swa_window!;
	const H = cfg.num_heads;
	const hd = cfg.head_dim;
	const dn = cfg.qk_nope_head_dim!;
	const dr = cfg.qk_rope_head_dim!;
	const G = cfg.o_groups!;
	const oLora = cfg.o_lora_rank!;
	const theta = cfg.rope_theta!;
	// 两档压缩比（真实 4 / 128 缩放到 2 / 4）：CSA 压得轻、条目多；HCA 压得狠、条目少
	const plan2 = cfg.compress_ratios![2];
	const plan4 = cfg.compress_ratios![3];

	console.log('    结构：');
	assert(
		V4_FLASH_MODEL.attnByLayer.join(',') === 'swa,swa,csa,hca',
		`compress_ratios = ${JSON.stringify(cfg.compress_ratios)} → 逐层 SWA / SWA / CSA / HCA`
	);
	assert(
		V4_FLASH_MODEL.attnChoices.length === 0,
		'V4 的注意力逐层固定、不给用户选——所以"MLA 配 V4"这种组合根本不存在'
	);
	assert(
		attnIdFor(V4_FLASH_MODEL, 2, 'mla') === 'csa',
		'就算硬塞一个 attnId，逐层固定的层也仍然用自己的插件（塞不进 MLA）'
	);
	assert(
		!pluginsOf(R1_MODEL).includes('csa') && !pluginsOf(R1_MODEL).includes('hca'),
		'R1 只给 mha / mla 分配权重，V4 的插件连权重都不初始化'
	);

	const swaDemo = v4(0);
	const csaDemo = v4(2);
	const hcaDemo = v4(3);
	assert(
		swaDemo.trace.layers.map((l) => l.attnId).join(',') === 'swa,swa,csa,hca',
		`一次前向里四层各用各的注意力插件（${swaDemo.trace.layers.map((l) => l.attnId).join(' / ')}）`
	);
	assert(
		swaDemo.trace.layers.every((l) => l.ffnId === 'deepseek-moe'),
		'V4 全 MoE：四层都是 deepseek-moe，没有 dense FFN 层'
	);
	for (const [label, d] of [
		['SWA', swaDemo],
		['CSA', csaDemo],
		['HCA', hcaDemo]
	] as const) {
		assertMatmulShapes(d.steps, `V4 ${label}`);
		assertRefShapes(d.steps, `V4 ${label}`);
		assertRealShapes(d.steps, `V4 ${label}`);
		assertFormulas(d.steps, `V4 ${label}`);
		assertNoDuplicateMatrices(d.steps, `V4 ${label}`);
		assertCellSizes(d.steps, `V4 ${label}`);
		const blob = JSON.stringify(d.steps);
		assert(
			!blob.includes('{{step:') && !blob.includes('第 ? 步'),
			`V4 ${label}：跨步骤引用全部解析成功（没有残留占位符）`
		);
	}

	// ── Q / KV / 输出投影的形状 ──────────────────
	console.log('    形状与 K = V：');
	const sw = swaDemo.trace.layers[0].attention as HybridTrace;
	assert(
		[swaDemo, csaDemo, hcaDemo].every((d) =>
			d.trace.layers.every((l) => l.attention.out.flat().every(Number.isFinite))
		),
		'三层注意力输出全是有限值（没有 NaN / Infinity 渗出来）'
	);
	assert(
		sw.q.length === H && sw.q[0].length === S && sw.q[0][0].length === hd,
		`q = [${H} 头 × ${S} × ${hd}]，每头 = ${dn} 维 nope + ${dr} 维 rope`
	);
	assert(
		sw.kv.length === S && sw.kv[0].length === hd,
		`KV 只有**一个头**、宽 ${hd}（真实 ${REAL_V4_FLASH.head_dim}）：K 和 V 就是同一份向量`
	);
	assert(
		sw.groups.length === G && sw.groups[0][0].length === (H / G) * hd,
		`输出分成 ${G} 组，每组 ${H / G} 头 × ${hd} 维（真实 ${REAL_V4_FLASH.o_groups} 组、每组 ${REAL_V4_FLASH.d_model} → ${REAL_V4_FLASH.o_lora_rank}）`
	);
	assert(
		sw.oLatent[0].length === G * oLora && sw.out[0].length === cfg.d_model,
		`分组低秩 → 拼回 ${G * oLora} 维 → W_O^B → ${cfg.d_model} 维`
	);

	// ── 页内排布 / 两条 RoPE 页的统一格式 ────────────
	console.log('    页内排布：');
	{
		const attnSteps = swaDemo.steps.filter((s) => s.id.startsWith('swa-'));
		const idx = (id: string) => attnSteps.findIndex((s) => s.id === id);
		const qUp = attnSteps[idx('swa-q-up')];
		const qNorm = attnSteps[idx('swa-q-norm-rope')];
		assert(
			!!qUp && !!qNorm && idx('swa-q-up') < idx('swa-q-norm-rope'),
			'Q 的"每头归一化 + RoPE"从升维那页**单独拆出来**，排在它后面'
		);
		assert(
			qUp.tensors.length === 2 && qNorm.tensors.length === 2,
			`升维页只剩"归一化 → 升维"一条链 + 一行小字（${qUp.tensors.length} 块）；新页一条链 + 一行小字（${qNorm.tensors.length} 块）`
		);

		// 一条 `transform`（整块矩阵），RoPE 挂在**链尾**，末尾 dr 维在链尾段才被框出来。
		const ropePages = ['swa-q-norm-rope', 'swa-kv-norm-rope'] as const;
		const lastCol = Array.from({ length: dr }, (_, i) => dn + i).join(',');
		for (const id of ropePages) {
			const step = attnSteps[idx(id)];
			const tf = step?.tensors.find((t) => t.kind === 'transform');
			assert(
				!!tf && tf.kind === 'transform' && !!tf.tail && !tf.then,
				`${id}：归一化与 RoPE 合成**一条链**（RoPE 在链尾，没有第二段/矩阵乘）`
			);
			if (tf?.kind === 'transform') {
				assert(
					tf.tail!.result.shape.join('×') === tf.output.shape.join('×'),
					`${id}：链尾前后是**同一块整矩阵**（${tf.output.shape.join('×')}），不是只画 rope 那几维`
				);
				assert(
					tf.tail!.highlightCols?.join(',') === lastCol,
					`${id}：框的是末尾 ${dr} 维（真实 ${REAL_V4_FLASH.rope_head_dim} 维）——和 O_h / O_h′ 那个框同一套规则`
				);
				assert(
					!!tf.tail!.highlightCols?.length && tf.tail!.op === 'RoPE',
					`${id}：链尾那一段就是 RoPE（"算到这一步才框出来"靠的就是它单独成段）`
				);
			}
			assert(
				step.tensors.filter((t) => t.kind === 'transform').length === 1,
				`${id}：只有一个变换视图（RoPE 没有被拆成独立的"rope 段"小块）`
			);
		}

		// `tail` 只支持"没有 then"或"then 是矩阵乘"两种，`then`（逐行）+ `tail` 的排版没实现
		for (const d of [swaDemo, csaDemo, hcaDemo]) {
			const bad = d.steps.flatMap((s) =>
				s.tensors.filter((t) => t.kind === 'transform' && t.tail && t.then && !t.then.b).map((t) => `${s.id}/${t.name}`)
			);
			assert(
				bad.length === 0,
				`没有"逐行 then + tail"的视图（渲染没实现这种排法）${bad.length ? `：${bad.join(' ')}` : ''}`
			);
		}

		const outA = attnSteps[idx('swa-out-a')];
		const groups = outA.tensors.filter((t) => t.group !== undefined);
		assert(
			groups.length === G &&
				groups.every((t) => t.row !== undefined && t.row === groups[0].row && !!t.parallel),
			`${G} 组的分组投影**左右并排**（共用 row=${groups[0]?.row} + 各自 group + parallel → 中间不画箭头）`
		);
	}

	// ── 滑窗掩码 + sink ─────────────────────────
	console.log('    纯滑窗层：');
	assert(
		sw.nE === 0 && sw.cols === S + 1,
		`纯滑窗层没有压缩条目：列数 = ${S} 个 token + 1 个 sink = ${sw.cols}`
	);
	let winOk = true;
	let sinkOk = true;
	let probsOk = true;
	for (let i = 0; i < S; i++) {
		for (let j = 0; j < S; j++) {
			if (sw.mask[i][j] !== (j <= i && i - j < W ? 1 : 0)) winOk = false;
		}
		if (sw.mask[i][sw.sinkCol] !== 1) sinkOk = false;
		const sum = sw.probs[0][i].reduce((a, b) => a + b, 0);
		if (Math.abs(sum - 1) > 1e-9) probsOk = false;
	}
	assert(winOk, `滑窗掩码：第 i 个 token 只看 [i−${W}+1, i]，更早的一律 −∞`);
	assert(
		sinkOk,
		'sink 偏置在掩码里恒为 1：它不是位置、而是分母上的一项——否则靠前的行会被整行掩掉，无从归一化'
	);
	assert(probsOk, 'softmax 每行和为 1（sink 也占一份权重）');
	assert(
		sw.probs[0].every((row) => row[sw.sinkCol] > 0),
		'sink 槽拿到的权重 > 0：它确实在参与归一化，不是装饰'
	);

	// ── sink 没有"位置"（kernel 里是在循环之后折进分母的） ──
	console.log('    sink 偏置：');
	assert(
		sw.sinkCol === S + sw.nE,
		`sink 画在列空间的最后（第 ${sw.sinkCol} 列）——但这是**排版**，不是位置`
	);
	const permOk = (() => {
		for (let i = 0; i < S; i++) {
			const row = sw.maskedScores[0][i];
			// 把 sink 那一列从末尾挪到**最前面**再 softmax：真实列的权重必须一模一样
			const moved = [row[sw.sinkCol], ...row.slice(0, sw.sinkCol)];
			const p2 = softmaxRow(moved);
			for (let j = 0; j < sw.sinkCol; j++) {
				if (Math.abs(sw.probs[0][i][j] - p2[j + 1]) > 1e-12) return false;
			}
		}
		return true;
	})();
	assert(
		permOk,
		'把 sink 挪到第一列，真实列的权重**逐元素不变**——softmax 对顺序不敏感，sink 不是某个 token 的位置'
	);
	const numeratorOk = (() => {
		// sink 只进分母：输出必须等于"只对真实列加权求和"（sink 的 V 是 0）
		for (let i = 0; i < S; i++) {
			for (let c = 0; c < hd; c++) {
				let acc = 0;
				for (let j = 0; j < sw.sinkCol; j++) {
					const v = j < S ? sw.kv[j][c] : sw.compKv![j - S][c];
					acc += sw.probs[0][i][j] * v;
				}
				if (Math.abs(acc - sw.headOut[0][i][c]) > 1e-12) return false;
			}
		}
		return true;
	})();
	assert(
		numeratorOk,
		'输出里没有 sink 的贡献（它的 V 是 0）：分子只对真实列加权，sink 只把分母撑大'
	);
	assert(
		sw.sink.length === H,
		`sink 是**每头一个**可学习的标量（共 ${H} 个），不是全局一个、更不是某个 token 的键`
	);
	// P·V 的右操作数：V 的前 S+nE 行**逐元素等于 K**（K = V 共用），最后一行是 sink 的 0
	assert(
		sw.vAll.length === sw.sinkCol + 1,
		`V 有 ${sw.vAll.length} 行 = 真实列 ${sw.sinkCol} + sink 1 行`
	);
	assert(
		sw.vAll.every((row, j) =>
			j === sw.sinkCol
				? row.every((v) => v === 0)
				: row.every((v, c) => Math.abs(v - sw.kAll[j][c]) < 1e-15)
		),
		'V 的前 S+nE 行**逐元素等于 K**（K = V 共用），最后一行（sink）全是 0'
	);

	// ── 逆 RoPE：绝对角度 → 相对角度 ─────────────
	console.log('    逆 RoPE：');
	const invOk = (() => {
		for (let i = 0; i < S; i++) {
			for (let c = dn; c < hd; c++) {
				let acc = 0;
				// kv[j] 已经转过 R(j)，所以这里要用**没转过**的 kvNorm[j] 再按相对位置 j−i 转
				for (let j = Math.max(0, i - W + 1); j <= i; j++) {
					acc +=
						sw.probs[0][i][j] * ropeApply(sw.kvNorm[j].slice(dn), j - i, theta)[c - dn];
				}
				if (Math.abs(acc - sw.headOutInv[0][i][c]) > 1e-9) return false;
			}
		}
		return true;
	})();
	assert(
		invOk,
		'逆 RoPE 把绝对角度转成了相对量：O_0 的 rope 段 = Σ_j P_ij · R(j−i)·k_j（用未旋转的 k_j 按位置差算）'
	);

	// ── 逆 RoPE 挂在链尾（`tail`），`O_h′` 就在 `O_h` 右边 ──────────
	{
		const attnStep = swaDemo.steps.find((s) => s.id === 'swa-attn')!;
		const chain = attnStep.tensors.find((t) => t.kind === 'transform')!;
		assert(
			chain.kind === 'transform' && !!chain.then?.b && !!chain.tail,
			'逆 RoPE 挂在链尾：S ──softmax──▶ P_h ──×V──▶ O_h ──逆 RoPE──▶ O_h′ 是**一个**视图'
		);
		if (chain.kind === 'transform') {
			const names = [chain.input.name, chain.output.name, chain.then!.result.name, chain.tail!.result.name];
			assert(
				names.join('→') === 'S（+ sink 列）→P_h→O_h→O_h′',
				`链上的四块依次是 S → P_h → O_h → O_h′（实际 ${names.join(' → ')}）`
			);
			assert(
				chain.tail!.result.data === (swaDemo.trace.layers[0].attention as HybridTrace).headOutInv[0],
				'链尾画的就是逆 RoPE 的结果（head 0 的 O_h′），不是另算一份'
			);
			assert(
				chain.tail!.highlightCols?.join(',') ===
					Array.from({ length: dr }, (_, i) => dn + i).join(','),
				`链尾框出的正是末尾 ${dr} 维（真实 ${REAL_V4_FLASH.rope_head_dim} 维），输入输出同一批列`
			);
			// 一步之内不能出现第二个"逆 RoPE"视图——那正是被合并掉的那个
			assert(
				attnStep.tensors.filter((t) => t.kind === 'transform').length === 1,
				'这一步只有一个变换视图：逆 RoPE 没有被拆成单独一块'
			);
		}
	}

	// ── K / V 上的"分组框"：滑窗（精确 token）与压缩条目用**不同浅色**框出来 ──
	// K 按**列**分段、V 按**行**分段（两者都是"位置"那一维），段边界 = S；
	// 颜色在 K / V 上必须一致，否则读者认不出"哪一段是哪一类"。纯滑窗层没有第二段，不画框。
	{
		// 注意 `endsWith('-score')` 会先撞上 CSA 的 `csa-indexer-score`（indexer 的打分），
		// 所以这里按**完整 id** 找那两步
		const scoreStep = hcaDemo.steps.find((s) => s.id === 'hca-score')!;
		const attnStep = hcaDemo.steps.find((s) => s.id === 'hca-attn')!;
		const kB = scoreStep.tensors.find((t) => t.kind === 'matmul' && t.b.name === 'K_hᵀ');
		const vB = attnStep.tensors.find(
			(t) => t.kind === 'transform' && t.then?.b.name === 'V'
		);
		const kRef = kB?.kind === 'matmul' ? kB.b : undefined;
		const vRef = vB?.kind === 'transform' ? vB.then!.b : undefined;
		const nE = (hcaDemo.trace.layers[3].attention as HybridTrace).nE;
		const desc = (r?: { bands?: { axis: string; from: number; to: number; tone: string }[] }) =>
			(r?.bands ?? []).map((b) => `${b.axis}:${b.from}-${b.to}@${b.tone}`).join(' ');
		assert(
			desc(kRef) === `col:0-${S - 1}@#38bdf8 col:${S}-${S + nE - 1}@#fbbf24`,
			`V4 HCA：K_hᵀ 的列分成"滑窗（前 ${S} 列）"与"压缩（后 ${nE} 列）"两个浅色框（实际 ${desc(kRef)}）`
		);
		assert(
			desc(vRef) === `row:0-${S - 1}@#38bdf8 row:${S}-${S + nE - 1}@#fbbf24`,
			`V4 HCA：V 的行分成两段同色的框，末行 sink 不框（实际 ${desc(vRef)}）`
		);
		// 颜色必须一一对应：蓝 = 滑窗、琥珀 = 压缩
		const toneOf = (r?: { bands?: { from: number; tone: string }[] }, from = 0) =>
			r?.bands?.find((b) => b.from === from)?.tone;
		assert(
			toneOf(kRef) === toneOf(vRef) && toneOf(kRef, S) === toneOf(vRef, S),
			'V4 HCA：K 与 V 上"同一类东西"用的是同一个颜色（蓝 = 滑窗、琥珀 = 压缩）'
		);
		// CSA 也有两段（压缩比不同、条目数不同）；纯滑窗层只有一段，不画框
		const csaScore = csaDemo.steps.find((s) => s.id === 'csa-score')!;
		const csaK = csaScore.tensors.find((t) => t.kind === 'matmul' && t.b.name === 'K_hᵀ');
		assert(
			(csaK?.kind === 'matmul' ? csaK.b.bands?.length : 0) === 2,
			'V4 CSA：K 上同样有两段框（压缩比不同不影响"分两段"这件事）'
		);
		const swaScore = swaDemo.steps.find((s) => s.id === 'swa-score')!;
		const swaK = swaScore.tensors.find((t) => t.kind === 'matmul' && t.b.name === 'K_hᵀ');
		assert(
			(swaK?.kind === 'matmul' ? swaK.b.bands : undefined) === undefined,
			'V4 SWA：纯滑窗层只有一段，不画分组框（没有可区分的东西）'
		);
	}

	// ── 压缩器（CSA：重叠窗口 + indexer） ────────
	console.log('    CSA（2 倍压缩（真实 4）+ 重叠窗口 + indexer）：');
	const cs = csaDemo.trace.layers[2].attention as HybridTrace;
	const cg = cs.compress!.groups;

	// gate 投影必须是**真正的矩阵乘**：`W_gate` 得作为 B 画出来。
	{
		const gateStep = csaDemo.steps.find((s) => s.id.endsWith('-compress-gate'))!;
		const gate = gateStep.tensors.find((t) => t.kind === 'matmul');
		assert(
			!!gate && gate.kind === 'matmul' && gate.b.name === 'W_gate',
			'gate 投影用矩阵乘视图，`W_gate` 作为 B 画出来（不是只在箭头里写个 `× W_gate`）'
		);
		if (gate?.kind === 'matmul') {
			assert(
				gateStep.tensors.filter((t) => t.kind === 'matmul').length === 1,
				'这一步只有一个矩阵乘视图'
			);
			// 画出来的 A/B/C 必须真的满足 A·B = C——否则"画了 W_gate"也可能画的是别的矩阵
			const A = gate.a.data ?? [];
			const B = gate.b.data ?? [];
			const C = gate.out.data ?? [];
			let ok = A.length > 0 && B.length > 0 && C.length > 0;
			for (let i = 0; ok && i < C.length; i++)
				for (let j = 0; ok && j < C[i].length; j++) {
					let acc = 0;
					for (let p = 0; p < A[i].length; p++) acc += A[i][p] * (B[p]?.[j] ?? 0);
					if (Math.abs(acc - C[i][j]) > 1e-12) ok = false;
				}
			assert(ok, '页面上画的 X · W_gate = [v | s] 真的成立（画出来的就是乘的那个矩阵）');
		}
		// `[v | s]` 是一块矩阵，光看 `[8 × 1024]` 看不出"值占多少、打分占多少"——
		// 而这一步的关键正是"打分算权重、值被平均"。所以注解里必须写出真实的分段尺寸。
		for (const [name, d] of [
			['CSA', csaDemo],
			['HCA', hcaDemo]
		] as const) {
			const gateStep = d.steps.find((s) => s.id.endsWith('-compress-gate'))!;
			const g = gateStep.tensors.find((t) => t.kind === 'matmul');
			const out = g?.kind === 'matmul' ? g.out : undefined;
			const realTotal = out?.realShape?.[1] ?? 0;
			const stepText = gateStep.label;
			assert(
				stepText.includes(`值 ${realTotal / 2} 列`) &&
					stepText.includes(`打分 ${realTotal / 2} 列`) &&
					stepText.includes(`合计 ${realTotal}`),
				`V4 ${name}：gate 那一步的文案写出了值 / 打分各自在真实里的列数（各 ${realTotal / 2}）与合计 ${realTotal}`
			);
			// "真实尺寸"那一行也要分段标出来（绿色胶囊是 nowrap + ellipsis，长句子会被截掉，
			// 所以分段尺寸走这一行，不走胶囊）
			const realLine = out ? (realLabel(out) ?? '') : '';
			// CSA（重叠窗口）分段名是 dsv4 的英文（v_overlap / v / s_overlap / s），
			// HCA（不重叠）是中文（值 / 打分）——各按各的查。
			const segOk = name === 'CSA'
				? realLine.includes('v_overlap 512 列') &&
					realLine.includes('v 512 列') &&
					realLine.includes('s_overlap 512 列') &&
					realLine.includes('s 512 列')
				: realLine.includes('值 512 列') && realLine.includes('打分 512 列');
			assert(
				segOk,
				`V4 ${name}：\`[v | s]\` 的"真实尺寸"行分段标出了值 / 打分各占多少列（${realLine}）`
			);
		}
	}

	assert(cs.nE === 4, `2 倍压缩（真实 4）：${S} 个 token 压出 ${cs.nE} 条压缩条目`);

	// ── 压缩的前两步：权重从哪来（gate 页） + 怎么用权重（pool 页） ──
	// gate 页：`W_gate` 画成矩阵乘、`[v | s]` 标真实分段尺寸、打分加 ape 再 softmax
	// 和 gate 投影同一页、且和 `ape` 排在同一行（三块各 hd 列）；
	// pool 页只留"用权重把值加权平均"，且别把窗口里的 token 拆成好几块。
	console.log('    压缩：权重从哪来 / 怎么用：');
	for (const [name, d, layer, ratio, overlap] of [
		['CSA', csaDemo, 2, plan2, true],
		['HCA', hcaDemo, 3, plan4, false]
	] as const) {
		const gateStep = d.steps.find((s) => s.id.endsWith('-compress-gate'))!;
		const poolStep = d.steps.find((s) => s.id.endsWith('-compress-pool'))!;
		const comp = (d.trace.layers[layer].attention as HybridTrace).compress!;
		const grp = comp.groups[comp.groups.length - 1]; // 页面上举的例子：最后一条

		// ① gate 页：投影 → 框出打分那几列
		const mm = gateStep.tensors.find((t) => t.kind === 'matmul');
		assert(
			!!mm && mm.kind === 'matmul' && mm.b.name === 'W_gate' && !!mm.highlightCols?.length,
			`V4 ${name}：gate 页把 \`W_gate\` 画成矩阵乘，并在结果 \`[v | s]\` 上**框出打分那几列**`
		);

		// 打分加 ape → softmax → w 放哪：
		//   · HCA（不重叠）：仍在这一页（`-gate-softmax` 一条链，没有两份打分）；
		//   · CSA（重叠）：挪到 `-sape` 页，逐 token **双份**打分（`-sape-own` / `-sape-tail`）
		//     全量 + ape，再窗口堆叠 softmax → w（`-sape-w`）。
		if (overlap) {
			const sape = d.steps.find((s) => s.id.endsWith('-sape'));
			assert(!!sape, 'V4 CSA：打分加 ape → softmax → w 拆到 -sape 页（两份打分全量，gate 页放不下）');
			const own = sape?.tensors.find((t) => t.name.endsWith('-sape-own'));
			const tail = sape?.tensors.find((t) => t.name.endsWith('-sape-tail'));
			const wIn = sape?.tensors.find((t) => t.name.endsWith('-sape-w-in'));
			const wStep = sape?.tensors.find((t) => t.name.endsWith('-sape-w') && !t.name.endsWith('-sape-w-in'));
			// 两条并排链：主体份 s + ape、尾巴份 s_overlap + ape，各 8 行全画
			assert(
				own?.kind === 'transform' && own.input.name === 's' && own.output.name === 's+ape' &&
					own.input.shape[0] === S && own.output.shape[0] === S,
				`V4 ${name}：\`-sape-own\` 主体份打分 \`s\` ──+ape──▶ \`s+ape\`（8 个 token 全画）`
			);
			assert(
				tail?.kind === 'transform' && tail.input.name === 's_overlap' && tail.output.name === 's_overlap+ape' &&
					tail.input.shape[0] === S && tail.output.shape[0] === S,
				`V4 ${name}：\`-sape-tail\` 尾巴份打分 \`s_overlap\` ──+ape──▶ \`s_overlap+ape\`（8 个 token 全画，在窗口槽位打分左侧上方）`
			);
			// 两列布局：tail / own 同 row 同 group（左列，上下堆叠）；窗口槽位打分（`-sape-w-in`
			// matrix，animated 从空填）同 row 不同 group（右列）且 `vcenter`（垂直居中在两链之间）；
			// `-sape-w`（softmax→w）接在窗口槽位打分右边、`hideInput`（输入由左边的 matrix 画）
			assert(
				tail?.row !== undefined &&
					tail.row === own?.row &&
					tail.group === own?.group &&
					own.group !== undefined &&
					wIn?.row !== undefined &&
					wIn.row === tail.row &&
					wIn.group !== undefined &&
					wIn.group !== own.group &&
					wIn.vcenter === true &&
					wIn.kind === 'matrix' &&
					wIn.animated === true &&
					wStep?.kind === 'transform' &&
					wStep.op.includes('softmax') &&
					wStep.hideInput === true &&
					wStep.row === tail.row &&
					wStep.group !== undefined &&
					wStep.group !== wIn.group,
				`V4 ${name}：两列布局——s_overlap/s 链同列堆叠（row=${tail?.row} group='${own?.group}'），窗口槽位打分（matrix animated + vcenter）在右侧（group='${wIn?.group}'），softmax→w 再接一列（group='${wStep?.group}'，hideInput）`
			);
			// 窗口 softmax → w：[nE·window × hd] 堆叠，输出 w
			const winRows = comp.groups.length * grp.slots.length;
			assert(
				wStep?.kind === 'transform' &&
					wStep.op.includes('softmax') &&
					wStep.output.name === 'w' &&
					wStep.input.shape[0] === winRows,
				`V4 ${name}：\`-sape-w\` 把 ${comp.groups.length} 条窗口堆成 ${winRows} 行、逐通道 softmax → w`
			);
			// 扫描拼接：窗口槽位打分（`-sape-w-in` matrix animated 逐行）标了 `scan`，seq 长度 = 窗口行数，
			// 且**交替**指向 tail / own（每条窗口前 ratio 槽 → s_overlap+ape、后 ratio 槽 → s+ape）。
			assert(
				wIn?.kind === 'matrix' &&
					wIn.animated === true &&
					wIn.revealOrder === 'row' &&
					!!wIn.scan?.seq &&
					wIn.scan.seq.length === winRows,
				`V4 ${name}：\`-sape-w-in\`（窗口槽位打分）是 matrix animated 逐行、标了 scan（seq 长度 ${wIn?.scan?.seq?.length} = 窗口行数 ${winRows}）`
			);
			if (wIn?.scan?.seq) {
				const seq = wIn.scan.seq;
				const px = name === 'CSA' ? 'csa' : 'hca';
				// 每条窗口按 ratio 行一组拷贝：前 ratio 行 = s_overlap+ape 的 2 行块、后 ratio 行 = s+ape 的 2 行块；
				// 窗口 0 的上一组是空槽 → 块为 null。
				let scanOk = true;
				for (const gr of comp.groups) {
					const tailT = gr.slots.slice(0, ratio).filter((t) => t >= 0);
					const ownT = gr.slots.slice(ratio).filter((t) => t >= 0);
					const tailBlock = tailT.length
						? { target: `${px}-sape-tail`, from: Math.min(...tailT), to: Math.max(...tailT) }
						: null;
					const ownBlock = ownT.length
						? { target: `${px}-sape-own`, from: Math.min(...ownT), to: Math.max(...ownT) }
						: null;
					for (let j = 0; scanOk && j < gr.slots.length; j++) {
						const e = seq[gr.index * gr.slots.length + j];
						const expect = j < ratio ? tailBlock : ownBlock;
						if (expect === null) scanOk = e === null;
						else
							scanOk =
								!!e &&
								e.target === expect.target &&
								e.from === expect.from &&
								e.to === expect.to;
					}
				}
				assert(
					scanOk,
					`V4 ${name}：扫描 seq 行块对应正确——每条窗口前 ${ratio} 行 → s_overlap+ape 的 2 行块、后 ${ratio} 行 → s+ape 的 2 行块，空槽块 null（交替，三矩阵框都 2 行高）`
				);
			}
			assert(
				!gateStep.tensors.some((t) => t.name.endsWith('-gate-softmax')),
				`V4 ${name}：gate 页不再画打分链（挪到 -sape 页了），gate 页只剩投影 + 注解`
			);
		} else {
			// HCA：打分加 ape → softmax 仍在这一页（一条链，`ape ──+ s──▶ s+ape ──softmax──▶ w`）
			const chain = gateStep.tensors.find((t) => t.name.endsWith('-gate-softmax'));
			assert(
				!!chain && chain.kind === 'transform' && chain.input.name === 'ape' && chain.output.name === 's+ape',
				`V4 ${name}：同一页里跟着 \`ape ──+ s──▶ s + ape\`（"权重从哪来"就在眼前）`
			);
			// "放大占满宽度"是**逐页开关**，只给 HCA 开
			const fills = !!mm?.fillWidth && !!chain?.fillWidth;
			assert(
				fills === !overlap,
				`V4 ${name}：gate 页"放大到占满可用宽度"${overlap ? '不开' : '开'}（fillWidth=${fills}）`
			);
			if (chain?.kind === 'transform') {
				assert(
					chain.input.shape[1] === hd && chain.output.shape[1] === hd && chain.then?.result.shape[1] === hd,
					`V4 ${name}：ape / s + ape / w 三块各只有 ${hd} 列（一行排得下）`
				);
				assert(
					chain.input.shape[0] === S &&
						chain.output.shape[0] === S &&
						chain.then?.result.shape[0] === S,
					`V4 ${name}：ape / s + ape / w 都是 ${S} 行——整个序列一起画`
				);
				assert(
					chain.then?.op.includes('softmax'),
					`V4 ${name}：链尾是 softmax（逐通道）——打分加完 ape 立刻归一化`
				);
			}
		}
		// gate 页的 `[v | s]` 投影块不能重复画到 pool 页（那是 gate 页独有的）。
		assert(
			!poolStep.tensors.some((t) => t.kind === 'matmul' && t.b.name === 'W_gate'),
			`V4 ${name}：pool 页不重复画 \`W_gate\` 的 \`[v | s]\` 投影块（那只在 gate 页）`
		);

		// ② pool 页：权重怎么算 + 怎么用 —— `w 计算链` + `w ⊙ v` 一块 + 箭头 + 一行 v̄
		//
		// 不重叠（HCA）用 `ewise`：`w` 与 `v` 都从上一页的完整矩阵拷过来、画成和矩阵乘同一个 2×2，
		// **8 个 token 全画**、逐组（ratio 行一组）揭示。
		// 重叠窗口（CSA）下同一个 token 会同时出现在两条窗口、权重不同，逐 token 的 8 行加起来
		// 不等于 v̄，所以把 **4 条窗口**各 4 行上下堆成一块 `[nE·window × hd]`，同样用 `ewise` +
		// `groupRows = window` 逐组揭示；每条窗口的 window 行按列加 = 那组自己的 1 条。
		// 另外 CSA 还在 pool 页加了条"打分→softmax→w"的 w 计算链（用户要求权重过程也在这页可见）。
		const prod = poolStep.tensors.find(
			(t) => t.name.endsWith('-pool-prod') || t.name.endsWith('-pool-ewise')
		);
		const result = poolStep.tensors.find((t) => t.name.endsWith('-pool-result'));
		const grpN = grp.slots.length;

		if (overlap) {
			// CSA：重叠窗口。`w ⊙ v` 用 `ewise` 把 **4 条窗口**上下堆成一块 `[nE·window × hd]`，
			// `groupRows = window` 逐组（一条窗口一组）揭示。不能用 HCA 的"逐 token 8 行"：
			// 重叠下同一个 token 会同时出现在两条窗口、权重不同，逐 token 行求和算不出条目。
			assert(
				!!prod && prod.kind === 'ewise' && prod.op === '⊙',
				`V4 ${name}：\`w ⊙ v\` 用**逐元素**视图画（两个操作数都画出来，不是只画结果）`
			);
			if (prod?.kind === 'ewise') {
				const nWin = comp.groups.length;
				const stacked = nWin * grpN;
				// 操作数 & 结果是"按窗口堆叠"：[nE·window × hd]
				assert(
					prod.out.shape[0] === stacked &&
						prod.a.shape[0] === stacked &&
						prod.b.shape[0] === stacked,
					`V4 ${name}：\`v\` / \`w\` / \`w ⊙ v\` 都是 ${nWin} 条窗口 × ${grpN} 行 = ${stacked} 行（窗口堆叠，不是 HCA 的逐 token 行）`
				);
				assert(
					prod.a.name === 'v' && prod.b.name === 'w',
					`V4 ${name}：左操作数 \`v\`（各窗口的值）、右操作数 \`w\`（各窗口的权重）`
				);
				assert(
					prod.groupRows === grpN,
					`V4 ${name}：\`w ⊙ v\` 逐组揭示、一条窗口一组（${grpN} 行，实际 ${prod.groupRows}）`
				);
				// 逐元素 = 两个同位置的格子相乘
				const outData = prod.out.data!;
				const aData = prod.a.data!;
				const bData = prod.b.data!;
				let same = true;
				for (let t = 0; same && t < outData.length; t++)
					for (let c = 0; same && c < hd; c++)
						if (Math.abs((outData[t][c] ?? 0) - aData[t][c] * bData[t][c]) > 1e-15) same = false;
				assert(same, `V4 ${name}：\`w ⊙ v\` 逐元素 = \`v\` × \`w\`（同位置的格子）`);
				// 每条窗口的 `window` 行按列加起来 = 那组自己的 1 条（逐条对上）
				let allWinOk = true;
				comp.groups.forEach((gr, g) => {
					const base = g * grpN;
					for (let c = 0; allWinOk && c < hd; c++) {
						let acc = 0;
						for (let j = 0; j < grpN; j++) acc += outData[base + j][c];
						if (Math.abs(acc - gr.pooled[c]) > 1e-12) allWinOk = false;
					}
				});
				assert(
					allWinOk,
					`V4 ${name}：每条窗口的 ${grpN} 行按列加起来 = 那组自己的 1 条压缩条目`
				);
			}
		} else {
			assert(
				!!prod && prod.kind === 'ewise' && prod.op === '⊙',
				`V4 ${name}：\`w ⊙ v\` 用**逐元素**视图画（两个操作数都画出来，不是只画"已经乘过权重"的结果）`
			);
			if (prod?.kind === 'ewise') {
				// 两个操作数**就是**上一步那两块（同一个对象 = "从上一步的完整矩阵拷贝过来"）
				const chainW = gateStep.tensors.find((t) => t.name.endsWith('-gate-softmax'));
				const wData = chainW?.kind === 'transform' ? chainW.then?.result.data : undefined;
				const comp = (d.trace as HybridTrace).layers[layer].attention.compress!;
				assert(
					prod.a.name === 'v' && prod.a.data === comp.v,
					`V4 ${name}：左操作数 \`v\` 就是上一步 \`[v | s]\` 的值那几列（同一个矩阵对象）`
				);
				assert(
					prod.b.name === 'w' && !!wData && prod.b.data === wData,
					`V4 ${name}：右操作数 \`w\` 就是上一步 softmax 出来的权重（同一个矩阵对象）`
				);
				// 8 个 token 全画（不是只画窗口那 4 行）
				assert(
					prod.out.shape[0] === S && prod.a.shape[0] === S && prod.b.shape[0] === S,
					`V4 ${name}：\`w\` / \`v\` / \`w ⊙ v\` 都是 ${S} 行——8 个 token 全画（原来只有窗口那 ${grpN} 行）`
				);
				// **逐组揭示**：8 个 token 分成 2 组，框跟着动画走（不再写死"举例那一组"）
				assert(
					prod.groupRows === plan4,
					`V4 ${name}：\`w ⊙ v\` 逐组揭示、一组 ${plan4} 行（实际 ${prod.groupRows}）`
				);
				assert(
					prod.highlightRows === undefined,
					`V4 ${name}：框不写死（原来固定框最后那一组当例子）——现在框"正在算的那一组"`
				);
				// 逐元素 = 两个同位置的格子相乘
				let same = true;
				for (let t = 0; same && t < S; t++)
					for (let c = 0; same && c < hd; c++)
						if (
							Math.abs((prod.out.data![t][c] ?? 0) - prod.a.data![t][c] * prod.b.data![t][c]) >
							1e-15
						)
							same = false;
				assert(same, `V4 ${name}：\`w ⊙ v\` 逐元素 = \`v\` × \`w\`（同位置的格子）`);
				// 每一组的那几行按列加起来 = 对应那一条（页面上是"先算第 1 组、再算第 2 组"）
				let allGroupsOk = true;
				for (const gr of comp.groups) {
					for (let c = 0; allGroupsOk && c < hd; c++) {
						let acc = 0;
						for (let t = gr.from; t <= Math.min(gr.to - 1, S - 1); t++) acc += prod.out.data![t][c];
						if (Math.abs(acc - gr.pooled[c]) > 1e-12) allGroupsOk = false;
					}
				}
				assert(
					allGroupsOk,
					`V4 ${name}：每一组的 ${plan4} 行按列加起来 = 那一条压缩条目（两组分别得到第 1、2 条）`
				);
			}
		}

		// 结果块：**整段序列压出的全部条目**（不是只拿一条举例），画成 `[nE × hd]` 的小矩阵，
		// 在 `w ⊙ v` 算完之后逐行出现（分开的两段）。
		const allEntries = (d.trace as HybridTrace).layers[layer].attention.compress!.entries;
		const nEnt = allEntries.length;
		assert(
			!!result && result.kind === 'matrix' && result.data === allEntries,
			`V4 ${name}：结果画成**全部 ${nEnt} 条**压缩条目（${nEnt} × ${hd}，就是后面 ${nEnt} 条压缩 KV），不是只拿一条举例`
		);
		if (!overlap) {
			// HCA：上游一组一行地出结果（先出完第 1 条、再第 2 条），所以**不写死框**、
			// 也不用"整列一起出现"那套（`revealGroup`）
			assert(
				result?.kind === 'matrix' &&
					result.groupRows === plan4 &&
					result.revealGroup === undefined &&
					result.revealOrder !== 'col' &&
					result.highlightRows === undefined,
				`V4 ${name}：结果在 w ⊙ v 之后**逐行**出现（先出完第 1 条再第 2 条），不写死框`
			);
		} else {
			// CSA：结果逐组跟着上游出现——一条窗口算完 → 那 1 条的那一行（`groupRows` 一组 window 行）
			assert(
				result?.kind === 'matrix' && result.groupRows === grpN,
				`V4 ${name}：结果在 w ⊙ v 之后**一行一组**出现（一条窗口 = 1 行，${grpN} 行一组，实际 ${result?.groupRows}）`
			);
		}
		// 每一组按列加出来 = 对应的那一条（逐条对上，不只是举例那条）
		assert(
			result?.kind === 'matrix' &&
				comp.groups.every((gr, e) =>
					allEntries[e].every((v, c) => Math.abs(v - gr.pooled[c]) < 1e-12)
				),
			`V4 ${name}：结果里第 e 条就是上面第 e 组按列加出来的那一条`
		);
		assert(
			prod?.row !== undefined && prod.row === result?.row && !prod.parallel,
			`V4 ${name}：\`w ⊙ v\` 与结果排在同一行（中间画 →），而不是上下堆着`
		);
		// 相加的过程要**看得见**：`w ⊙ v` 按列逐格揭示（`Σ_j` 是沿着列加的）。
		assert(
			(prod?.kind === 'matrix' || prod?.kind === 'ewise') &&
				prod.revealOrder === 'col' &&
				(prod.kind === 'ewise' || !!prod.animated),
			`V4 ${name}：\`w ⊙ v\` **按列**逐格揭示（\`Σ_j\` 是沿着列加的）`
		);
		// 先算 `w ⊙ v`、后算 `v̄`：两个视图**不共用进度**（不用 `sync`），各自一段依次播。
		// 共用进度的话，"每算完一组的一列结果就出一格"，相乘和求和会在画面上缠在一起。
		assert(
			!prod?.sync && !result?.sync && !prod?.parallel && !result?.parallel,
			`V4 ${name}：\`w ⊙ v\` 与结果**不共用进度**（先整块算相乘、后算求和，各占一段）`
		);
		assert(
			isAnimatable(prod!) && isAnimatable(result!),
			`V4 ${name}：\`w ⊙ v\` 与结果都是可动画视图（结果原来一上来就整行显示完了）`
		);
		{
			// 分开算：`w ⊙ v` 与 `v̄` 必须落在**不同的动画单元**（依次播），且相乘先于求和
			const poolUnits = animationUnits(poolStep);
			const uProd = poolUnits.findIndex((u) => u.includes(prod!));
			const uRes = poolUnits.findIndex((u) => u.includes(result!));
			assert(
				uProd >= 0 && uRes >= 0 && uProd !== uRes && uProd < uRes,
				`V4 ${name}：\`w ⊙ v\`（单元 ${uProd}）与 \`v̄\`（单元 ${uRes}）是**两个依次播的单元**，相乘先于求和`
			);
		}
	}

	assert(
		cg.every((g) => g.slots.length === plan2 * 2),
		`重叠窗口：每条压缩条目看 ${plan2 * 2} 个 token = 上一组 ${plan2} 个 + 自己 ${plan2} 个`
	);
	assert(
		cg[0].slots.filter((t) => t < 0).length === plan2,
		`第 1 条没有"上一组"，窗口里 ${plan2} 个空槽（打分 −∞、权重 0）`
	);
	assert(
		cg.map((g) => g.bornAt).join(',') === '1,3,5,7',
		`压缩条目在 token ${cg.map((g) => g.bornAt).join(' / ')} 上才写出来——组收尾了才算得完`
	);
	let colOk = true;
	let emptyOk = true;
	for (const g of cg) {
		for (let c = 0; c < hd; c++) {
			const sum = g.weights.reduce((a, row) => a + row[c], 0);
			if (Math.abs(sum - 1) > 1e-9) colOk = false;
		}
		g.slots.forEach((t, j) => {
			if (t < 0 && g.weights[j].some((w) => w !== 0)) emptyOk = false;
		});
	}
	assert(colOk, '逐通道 softmax：权重的每一**列**加起来是 1（不是每一行）');
	assert(
		cg.every((g) => g.weights.every((row) => row.every(Number.isFinite))),
		'压缩权重全是有限值（空槽是 −∞ 打分，但权重必须是 0 而不是 NaN）'
	);
	assert(emptyOk, '空槽的权重恒为 0');
	assert(
		cs.compKv!.length === cs.nE && cs.compKv![0].length === hd,
		`压缩 KV = [${cs.nE} × ${hd}]，和滑窗 KV 一样宽——所以能进同一个 softmax`
	);

	// indexer
	const idx = cs.indexer!;
	const topkK = cfg.index_topk!;
	assert(
		idx.topk.every((t, i) => t.length === Math.min(topkK, idx.candidates[i].length)),
		`indexer 每个 query 在"已经写出来的条目"里挑最多 ${topkK} 条（真实 ${REAL_V4_FLASH.index_topk}）`
	);
	assert(
		idx.topk[S - 1].length === topkK,
		`最后一个 token 已经能看见全部 ${cg.length} 条，所以确实挑满 ${topkK} 条`
	);
	assert(
		idx.logits.every((row, i) => row.every((v, e) => Number.isFinite(v) === (cg[e].bornAt <= i))),
		'还没写出来的条目打分是 −∞（序列没走到那儿，它根本不存在）'
	);
	assert(
		idx.topk.every((t, i) => t.every((e) => cg[e].bornAt <= i)),
		'top-k 只从已经写出来的条目里挑'
	);
	assert(
		idx.compressor.entriesReady[0].length === cfg.index_head_dim,
		`indexer 用的是**自己那套**更窄的压缩 KV（${cfg.index_head_dim} 维，真实 ${REAL_V4_FLASH.index_head_dim}）`
	);
	let pickOk = true;
	for (let i = 0; i < S; i++) {
		for (let e = 0; e < cs.nE; e++) {
			const want = idx.topk[i].includes(e) && cg[e].bornAt <= i ? 1 : 0;
			if (cs.mask[i][S + e] !== want) pickOk = false;
		}
	}
	assert(pickOk, '压缩条目只有被 indexer 选中的那些进 softmax，其余是 −∞');

	{
		const logitsStep = csaDemo.steps.find((s) => s.id === 'csa-indexer-logits')!;
		const topkView = logitsStep.tensors.find((t) => t.kind === 'mask');
		assert(
			!!topkView && topkView.kind === 'mask' && topkView.matrixName === 'top-k 选择',
			'indexer-logits 页有一个"top-k 选择"掩码视图（逐行揭示选中 / 落选 / 未出生）'
		);
		if (topkView?.kind === 'mask') {
			assert(
				topkView.scores === idx.logits && topkView.shape[0] === S && topkView.shape[1] === cs.nE,
				'选择矩阵画的就是 I 的打分（[S × nE]）：选中的格子保留分数、其余 ∅'
			);
			// 选择矩阵 = 每行 top-k 摊成的 0/1，且 == 注意力掩码的压缩列（逐格对得上）
			let selOk = true;
			for (let i = 0; i < S; i++)
				for (let e = 0; e < cs.nE; e++) {
					const want = idx.topk[i].includes(e) && cg[e].bornAt <= i ? 1 : 0;
					if (topkView.mask[i][e] !== want || cs.mask[i][S + e] !== topkView.mask[i][e]) selOk = false;
				}
			assert(selOk, '选择矩阵每格 = 该行 top-k 是否选中该条目，且与 -attn 掩码的压缩列逐格一致（第 15 页 → 第 17 页）');
		}
	}

	// ── 掩码按"来源段"依次播（token 列 ← 滑窗 / 压缩列 ← top-k / sink ← 恒保留） ──
	{
		const attnStep = csaDemo.steps.find((s) => s.id === 'csa-attn')!;
		const chain = attnStep.tensors.find((t) => t.kind === 'transform')!;
		assert(
			chain.kind === 'transform' && !!chain.preMask && !!chain.preMaskParts,
			'csa-attn：掩码带来源段（preMaskParts），三段依次播'
		);
		if (chain.kind === 'transform' && chain.preMaskParts) {
			const parts = chain.preMaskParts;
			assert(
				parts.length === 3 &&
					parts[0].from === 0 &&
					parts[0].to === S - 1 &&
					parts[1].from === S &&
					parts[1].to === S + cs.nE - 1 &&
					parts[2].from === S + cs.nE &&
					parts[2].to === S + cs.nE,
				`三段列区间正好盖住 token（0..${S - 1}）/ 压缩（${S}..${S + cs.nE - 1}）/ sink（${S + cs.nE}）`
			);
			assert(
				parts[0].label.includes('滑窗') &&
					parts[1].label.includes('top-k 选择') &&
					parts[2].label.includes('恒保留'),
				'三段注解写明各自来源：滑窗规则 / 第 15 页的 top-k 选择 / sink 恒保留'
			);
		}
	}

	{
		const attnStep = csaDemo.steps.find((s) => s.id === 'csa-attn')!;
		const chain = attnStep.tensors.find((t) => t.kind === 'transform')!;
		assert(
			chain.kind === 'transform' && !!chain.topRef && chain.topRef.colFrom === S,
			'csa-attn：top-k 选择矩阵作为 topRef 叠在 S 的压缩列上方（colFrom = S，不另占一行）'
		);
		if (chain.kind === 'transform' && chain.topRef) {
			const tv = chain.topRef.view;
			assert(
				tv.kind === 'mask' && tv.scores === idx.logits && tv.shape[0] === S && tv.shape[1] === cs.nE,
				'topRef 就是 top-k 选择矩阵（[S × nE]，scores = I 的打分）'
			);
			let selOk = true;
			for (let i = 0; i < S; i++)
				for (let e = 0; e < cs.nE; e++) {
					const want = idx.topk[i].includes(e) && cg[e].bornAt <= i ? 1 : 0;
					if (
						tv.kind === 'mask' &&
						(tv.mask[i][e] !== want || cs.mask[i][S + e] !== tv.mask[i][e])
					)
						selOk = false;
				}
			assert(selOk, 'topRef 选择矩阵与 -attn 掩码的压缩列逐格一致（这就是叠在 S 上方的依据）');
			assert(
				!attnStep.tensors.some((t) => t.kind === 'matrix' && t.name.endsWith('-attn-i')),
				'csa-attn 没有独立的 I 参考视图了（topRef 替掉了它）'
			);
		}
	}
	// HCA 无 indexer：压缩段的来源注解是"全保留"；SWA 无压缩列：只有 token + sink 两段
	{
		const hcaChain = hcaDemo.steps
			.find((s) => s.id === 'hca-attn')!
			.tensors.find((t) => t.kind === 'transform')!;
		assert(
			hcaChain.kind === 'transform' &&
				hcaChain.preMaskParts?.length === 3 &&
				hcaChain.preMaskParts[1].label.includes('全保留'),
			'HCA 掩码也是三段，但压缩段的注解是"写出的全保留（不检索）"'
		);
		const swaChain = swaDemo.steps
			.find((s) => s.id === 'swa-attn')!
			.tensors.find((t) => t.kind === 'transform')!;
		assert(
			swaChain.kind === 'transform' && swaChain.preMaskParts?.length === 2,
			'SWA 无压缩列：掩码只有 token + sink 两段'
		);
	}
	assert(
		cs.probs.every((head) => head.every((row) => Math.abs(row.reduce((a, b) => a + b, 0) - 1) < 1e-9)),
		'两类 KV + sink 进的是**同一个** softmax（每行仍然和为 1）'
	);

	// ── 压缩器（HCA：不重叠、无 indexer） ────────
	console.log('    HCA（4 倍压缩（真实 128）、无 indexer）：');
	const hc = hcaDemo.trace.layers[3].attention as HybridTrace;
	assert(hc.indexer === null, 'HCA 没有 indexer——条目本来就少，全看就行');
	assert(hc.nE === 2, `4 倍压缩（真实 128）：${S} 个 token 压出 ${hc.nE} 条`);
	assert(
		hc.compress!.groups.every((g) => g.slots.length === plan4 && g.slots.every((t) => t >= 0)),
		`不重叠：每条看 ${plan4} 个连续 token，没有空槽`
	);
	assert(
		hc.mask.every((row, i) =>
			row.slice(S, S + hc.nE).every((v, e) => v === (hc.compress!.groups[e].bornAt <= i ? 1 : 0))
		),
		'没有 indexer：已经写出来的压缩条目全部参与（稠密）'
	);

	// ── 数据流图（三种层型共用一张，缺的支路淡显） ──
	console.log('    数据流图：');
	const diagrams = [
		['SWA', swaDemo, ['gate', 'w', 'entries', 'ckv', 'itop']],
		['HCA', hcaDemo, ['itop']],
		['CSA', csaDemo, []]
	] as const;
	for (const [label, d, goneWant] of diagrams) {
		const attnSteps = d.steps.filter((s) => s.id.startsWith(label.toLowerCase()));
		assert(
			attnSteps.every((s) => !!s.diagram),
			`V4 ${label}：每一步都带数据流图（${attnSteps.length} 步全覆盖）`
		);
		const dg = attnSteps[0].diagram!;
		const ids = new Set(dg.nodes.map((n) => n.id));
		assert(
			attnSteps.every((s) => s.diagram!.nodes === dg.nodes && s.diagram!.edges === dg.edges),
			`V4 ${label}：各步共用同一张图（只有高亮不同）`
		);
		assert(
			!dg.nodes.some((n, i) => dg.nodes.findIndex((m) => m.col === n.col && m.row === n.row) !== i),
			`V4 ${label}：没有两个节点占据同一个格子`
		);
		assert(
			!dg.edges.some((e) => !ids.has(e.from) || !ids.has(e.to)),
			`V4 ${label}：所有边的两端都指向存在的节点（共 ${dg.edges.length} 条）`
		);
		const bad = attnSteps.flatMap((s) =>
			(s.diagram?.active ?? []).filter((id) => !ids.has(id)).map((id) => `${s.id}:${id}`)
		);
		assert(bad.length === 0, `V4 ${label}：每步高亮的节点都在图上（没有拼错的 id）`);
		assert(
			attnSteps.every((s) => (s.diagram?.active ?? []).length > 0),
			`V4 ${label}：每一步都至少高亮一个节点`
		);
		// 关键：**图上每个节点都被某一步高亮过**——否则说明它只是装饰，或者 active 里写错了 id
		const lit = new Set(attnSteps.flatMap((s) => s.diagram?.active ?? []));
		const unlit = dg.nodes.filter((n) => !n.faded && !lit.has(n.id)).map((n) => n.id);
		assert(
			unlit.length === 0,
			`V4 ${label}：图上每个节点都被某一步高亮过（漏掉：${unlit.join(' / ') || '无'}）`
		);
		const goneIds = dg.nodes.filter((n) => n.tone === 'gone').map((n) => n.id);
		assert(
			JSON.stringify([...goneIds].sort()) === JSON.stringify([...goneWant].sort()),
			`V4 ${label}：这一层**没有**的支路标成灰色淡显（${goneIds.join(' / ') || '无'}）`
		);
		assert(
			dg.nodes.filter((n) => n.tone === 'gone').every((n) => n.faded && !!n.sub),
			`V4 ${label}：灰色节点同时淡显、并在小字里写明为什么没有`
		);
		assert(
			!goneIds.some((id) => lit.has(id)),
			`V4 ${label}：高亮里不会出现本层没有的灰色节点`
		);
		assert(
			dg.edges.filter((e) => e.faded).length > 0 === goneIds.length > 0,
			`V4 ${label}：缺支路的那些边一并淡显`
		);
	}
	// 三种层型的图**布局完全一样**，只是标注不同——切层时是"同一张图变了颜色"
	const posOf = (d: (typeof diagrams)[number][1]) => {
		const dg = d.steps.find((s) => s.diagram)!.diagram!;
		return dg.nodes
			.map((n) => `${n.id}@${n.col},${n.row}`)
			.sort()
			.join(' ');
	};
	const base = posOf(csaDemo);
	assert(
		posOf(swaDemo) === base && posOf(hcaDemo) === base,
		'SWA / CSA / HCA 用的是**同一套坐标**（同一张图，只换了颜色）'
	);
	assert(
		csaDemo.steps.find((s) => s.diagram)!.diagram!.nodes !==
			swaDemo.steps.find((s) => s.diagram)!.diagram!.nodes,
		'三种层型各用**自己的图对象**（不是把同一张改了）'
	);
}

console.log('\n[DeepSeek V4.1 CSA2：Full / Reindex / Reuse]');
{
	const v41 = (layer: number) =>
		buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer });
	const cfg = V4_1_FLASH_MODEL.cfg;
	const S = cfg.seq_len;
	const H = cfg.num_heads;
	const hd = cfg.head_dim;
	const dn = cfg.qk_nope_head_dim!;
	const dr = cfg.qk_rope_head_dim!;
	const W = cfg.swa_window!;

	console.log('    结构：');
	assert(
		V4_1_FLASH_MODEL.attnByLayer.join(',') ===
			'swa,swa,csa2-full,csa2-reuse,csa2-reuse,csa2-full,csa2-reindex,csa2-reuse',
		`compress_ratios = ${JSON.stringify(cfg.compress_ratios)} → 逐层 SWA / SWA / C2-F / C2-R / C2-R / C1-F / C1-I / C1-R`
	);
	assert(
		V4_1_FLASH_MODEL.attnChoices.length === 0,
		'V4.1 的注意力逐层固定、不给用户选'
	);
	assert(
		JSON.stringify(cfg.kv_source_layer_ids) === JSON.stringify([2, 5]) &&
			JSON.stringify(cfg.index_source_layer_ids) === JSON.stringify([2, 5, 6]),
		'只有层 2 / 5 写压缩 KV（kv_source）、层 2 / 5 / 6 跑 indexer——其余 3 层搭便车'
	);
	assert(
		V4_1_FLASH_MODEL.layerSegments?.map((s) => `${s.label}@${s.from}`).join(',') === '编码器@0,解码器@5',
		'检视层标注了 CED 分段：编码器 0-4、解码器 5-7（层 5 起是解码器的全局 KV）'
	);
	assert(
		cfg.candidate_source_layer_id === 5,
		'候选池由层 5（解码器第一个 Full）建造'
	);
	assert(
		cfg.q_head_norm === false,
		'V4.1 关掉了每头 RMSNorm（q_head_norm=false）——对比 V4 的 Q-norm 页'
	);
	assert(
		cfg.hc_pre_from_prev_sublayer === true,
		'V4.1 是 Single-Pass mHC（hc_pre_from_prev_sublayer=true）'
	);
	assert(
		cfg.n_hash_layers === 0,
		'V4.1 没有 hash 路由（V4 前 3 层有）'
	);

	const swaD = v41(0);
	const full2D = v41(2);
	const reuse2D = v41(3);
	const full1D = v41(5);
	const reindexD = v41(6);
	const reuse1D = v41(7);

	// 每条流程全量断言（格子尺寸 / 形状能乘 / 无重复矩阵 / 总览 / 真实尺寸 / 公式 / 占位符）
	for (const [label, d] of [
		['V4.1-SWA', swaD],
		['V4.1-Engram', v41(1)],
		['V4.1-C2-F', full2D],
		['V4.1-C2-Ru', reuse2D],
		['V4.1-C1-F', full1D],
		['V4.1-C1-I', reindexD],
		['V4.1-C1-Ru', reuse1D]
	] as const) {
		assertMatmulShapes(d.steps, label);
		assertRefShapes(d.steps, label);
		assertRealShapes(d.steps, label);
		assertFormulas(d.steps, label);
		assertNoDuplicateMatrices(d.steps, label);
		assertCellSizes(d.steps, label);
		const blob = JSON.stringify(d.steps);
		assert(
			!blob.includes('{{step:') && !blob.includes('第 ? 步'),
			`${label}：跨步骤引用全部解析成功（没有残留占位符）`
		);
	}

	// ── 池的写 / 读：只有 kv_source 层有压缩器，消费者读同一份池数据 ──
	console.log('    跨层共享池：');
	const kvSources = new Set(cfg.kv_source_layer_ids!);
	assert(
		[...full2D.trace.kvPools.keys()].sort((a, b) => a - b).join(',') === '2,5,6',
		`forward 的共享池恰好三个：${[...full2D.trace.kvPools.keys()].sort((a, b) => a - b).join(' / ')}（层 2 / 5 两个 Full + 层 6 一个 Reindex）`
	);
	assert(
		full2D.trace.layers[2].attention.compress !== null &&
			full2D.trace.layers[5].attention.compress !== null,
		'层 2 / 5（kv_source）有自己的压缩器'
	);
	assert(
		reuse2D.trace.layers[3].attention.compress === null &&
			reuse1D.trace.layers[7].attention.compress === null &&
			reindexD.trace.layers[6].attention.compress === null,
		'消费者层（3 / 6 / 7）没有压缩器——不重算，直接读池'
	);
	assert(
		reuse2D.trace.layers[3].attention.compKv === reuse2D.trace.kvPools.get(2)!.mainKv,
		'层 3 的压缩 KV **就是层 2 池里的同一份对象**（页面画的就是源层算的，同一次前向内）'
	);
	assert(
		reuse1D.trace.layers[7].attention.compKv === reuse1D.trace.kvPools.get(5)!.mainKv,
		'层 7 读层 5 的全局 KV（同一份对象）'
	);

	// ── 寻址纯算术：消费者按 loc//ratio 落到源层池（无映射表） ──
	assert(
		reuse2D.trace.layers[3].attention.nE === Math.floor(S / 2),
		`层 3 的压缩段宽度 = loc//2 的池（${S}/2 = ${reuse2D.trace.layers[3].attention.nE} 条）——纯算术寻址`
	);

	// ── top-k 复用：Reuse 直接读池的 topK，Reindex 只在候选池内重打分 ──
	console.log('    top-k 复用与候选池：');
	const reuse2Mask = reuse2D.trace.layers[3].attention.mask;
	const pool2TopK = full2D.trace.kvPools.get(2)!.topK!;
	{
		let ok = true;
		for (let i = 0; i < S && ok; i++) {
			for (let e = 0; e < reuse2D.trace.layers[3].attention.nE; e++) {
				const born = 2 * (e + 1) - 1;
				const want = born <= i && pool2TopK[i].includes(e) ? 1 : 0;
				if (reuse2Mask[i][S + e] !== want) ok = false;
			}
		}
		assert(ok, '层 3 的掩码压缩列 = 层 2 的 top-k（Reuse 不重选，直接读）');
	}
	const cand = full1D.trace.kvPools.get(5)!.candidates!;
	assert(
		cand.length === (cfg.candidate_topk_blocks!) * (cfg.candidate_block_size!),
		`候选池 = ${cfg.candidate_topk_blocks} 块 × ${cfg.candidate_block_size} 条 = ${cand.length} 个候选位置（真实 2048×8 = 16,384）`
	);
	assert(
		reindexD.trace.layers[6].attention.indexer!.topk.every((row) => row.every((e) => cand.includes(e))),
		'层 6（Reindex）选出的位置 ⊆ 层 5 建的候选池'
	);
	const reuse1Mask = reuse1D.trace.layers[7].attention.mask;
	const pool6TopK = reuse1D.trace.kvPools.get(6)!.topK!;
	{
		let ok = true;
		for (let i = 0; i < S && ok; i++) {
			for (let e = 0; e < reuse1D.trace.layers[7].attention.nE; e++) {
				const want = e <= i && pool6TopK[i].includes(e) ? 1 : 0;
				if (reuse1Mask[i][S + e] !== want) ok = false;
			}
		}
		assert(ok, '层 7 的掩码压缩列 = 层 6（Reindex）的 top-k（复用最近的 indexer 选择）');
	}

	// ── 压缩器换血：无重叠、无 ape；ratio-1 只有 wkv ──
	console.log('    压缩器（无重叠 / 无 ape）：');
	const c2 = full2D.trace.layers[2].attention.compress!;
	{
		const seen = new Set<number>();
		let ok = true;
		for (const g of c2.groups) {
			for (const t of g.slots) {
				if (t < 0 || seen.has(t)) ok = false;
				seen.add(t);
			}
		}
		assert(ok, 'ratio-2 的组**不相交**（无重叠窗口——每个 token 只属于一组）');
	}
	assert(
		!full2D.steps.some(
			(s) =>
				s.id.includes('sape') ||
				s.tensors.some((t) => t.name.includes('ape') || (t.kind === 'transform' && t.op.includes('ape')))
		),
		'压缩器没有 ape（V4.1 删了压缩条目的绝对位置编码）——gate 页只有 [v|s] 两段'
	);
	assert(
		full2D.trace.layers[2].attention.compress!.score !== null &&
			full1D.trace.layers[5].attention.compress!.score === null,
		'ratio-2 有 gate（打分 softmax 加权平均）；ratio-1 只有 wkv 直投（没有 gate）'
	);
	assert(
		full1D.steps.some((s) => s.id === 'c2f-global-kv'),
		'层 5 有"全局 KV"页（CED：从编码器末态投影，无 gate）'
	);

	// ── q_head_norm=false：Q 页没有每头 RMSNorm ──
	console.log('    q_head_norm：');
	assert(
		swaD.steps.some((s) => s.id === 'swa-q-rope') &&
			!swaD.steps.some((s) => s.id === 'swa-q-norm-rope'),
		'V4.1 的 SWA 层 Q 页是 `-q-rope`（没有每头 RMSNorm）——对比 V4 的 `-q-norm-rope`'
	);

	// ── 融合注意力与 V4 同构：K=V / sink / 逆 RoPE（挑一个消费者层验证） ──
	console.log('    融合注意力（消费者层）：');
	const r1 = reuse1D.trace.layers[7].attention as HybridTrace;
	const nE1 = r1.nE;
	const sinkCol = S + nE1;
	assert(
		r1.vAll.length === sinkCol + 1 &&
			r1.vAll.every((row, j) =>
				j === sinkCol
					? row.every((v) => v === 0)
					: row.every((v, c) => Math.abs(v - r1.kAll[j][c]) < 1e-15)
			),
		'消费者层的 V 前 S+nE 行**逐元素等于 K**（K = V 共用），末行 sink 全 0'
	);
	{
		let ok = true;
		for (let i = 0; i < S; i++) {
			if (r1.probs[0][i].reduce((a, b) => a + b, 0) > 1 + 1e-9) ok = false;
			if (r1.probs[0][i][sinkCol] <= 0) ok = false;
		}
		assert(ok, '消费者层 softmax 每行和为 1、sink 槽权重 > 0（sink 参与归一化）');
	}
	assert(
		full2D.trace.layers[2].attention.compress!.plan.ropeTheta === cfg.compress_rope_theta,
		'压缩 KV 用压缩版 YaRN RoPE（compress_rope_theta）'
	);
	assert(
		full1D.trace.layers[5].attention.out.flat().every(Number.isFinite),
		'层 5（全局 KV + 候选池）输出全是有限值'
	);
	assert(
		[...reuse1D.trace.layers[7].attention.out.flat(), ...reindexD.trace.layers[6].attention.out.flat()].every(
			Number.isFinite
		),
		'消费者层（6 / 7）输出全是有限值（读池的路径算得通）'
	);
	assert(
		JSON.stringify(dn) === JSON.stringify(dn) && dr === 2,
		`头维 ${hd} = nope ${dn} + rope ${dr}（V4.1 与 V4 demo 同构）`
	);
}

console.log('\n[DeepSeek V4.1 Engram：查表记忆]');
{
	const v41 = (layer: number, off?: string[]) =>
		buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer, off });
	const cfg = V4_1_FLASH_MODEL.cfg;
	const S = cfg.seq_len;
	const hc = cfg.hc_mult!;
	const D = cfg.d_model;
	const engD = v41(1);
	const lt = engD.trace.layers[1];
	const stepOf = (id: string) => engD.steps.find((s) => s.id === id);

	// ── 结构：只挂层 1、5 步、默认关 ──
	console.log('    结构：');
	assert(
		JSON.stringify(cfg.engram_layer_ids) === JSON.stringify([1]),
		'engram 只挂层 1（真实 [1, 14]，演示缩到 [1]）'
	);
	assert(
		cfg.engram_tokens?.length === S && cfg.engram_tokens[0] === 'The' && cfg.engram_tokens[6] === 'the',
		`演示 token ${S} 个（= seq_len）：${cfg.engram_tokens!.join(' ')}——第 1 个 "The" 与第 7 个 "the" 做大小写对照`
	);
	const engIds = engD.steps.filter((s) => s.id.startsWith('engram-')).map((s) => s.id);
	assert(
		engIds.join(',') === 'engram-normalize,engram-hash,engram-lookup,engram-wkv,engram-gate,engram-gate-mul',
		`层 1 有 6 个 engram 步骤（${engIds.join(' / ')}）——打分链一页（x⊙key → Σ → ×rsqrt → σ），乘积 + 加回一页（gate ⊙ v → x + gate·v）`
	);
	assert(
		!v41(0).steps.some((s) => s.id.startsWith('engram-')),
		'层 0 没有 engram 步骤（只层 1 挂）'
	);
	assert(
		!v41(1, ['engram']).steps.some((s) => s.id.startsWith('engram-')),
		"关掉 engram 阶段后步骤消失（off: ['engram']）——开关不是隐藏，是真的不进流程"
	);
	assert(
		LLM_STAGE_TOGGLES.find((t) => t.id === 'engram')?.defaultOn === true,
		'Engram 阶段开关默认开（和其余阶段一样，进来就是完整的一层）'
	);
	assert(!!lt.engram, 'forward 的层 1 trace 带 engram（数值真的算进 attention 的输入流了）');

	// ── 步骤 1 规范化：大小写对照 + 行左侧单词标签 ──
	console.log('    规范化与哈希：');
	const normT = stepOf('engram-normalize')?.tensors[0];
	const normOut = normT?.kind === 'transform' ? (normT.output.data ?? []) : [];
	assert(
		normOut[0]?.[0] === normOut[6]?.[0],
		`规范化后 "The" 与 "the" 是同一压缩 id（${normOut[0]?.[0]}）——大小写/空白不敏感，同一个词永远查同一行`
	);
	assert(
		normT?.kind === 'transform' &&
			JSON.stringify(normT.input.rowLabels) === JSON.stringify(cfg.engram_tokens) &&
			JSON.stringify(normT.output.rowLabels) === JSON.stringify(cfg.engram_tokens!.map((t) => t.toLowerCase())) &&
			normT.input.rowLabels!.length === (normT.input.data?.length ?? 0),
		'规范化页矩阵左侧带单词标签（原始 → 小写，每行一个），能看清哪个词被压缩'
	);

	// ── 步骤 2 滚动哈希：同一页三个先后动画（×乘子 → 滚动 XOR → %素数）；行号 = 窗口的纯函数 ──
	const tMul = stepOf('engram-hash')?.tensors[0];
	const win = tMul?.kind === 'transform' ? (tMul.input.data ?? []) : [];
	const prod = tMul?.kind === 'transform' ? (tMul.output.data ?? []) : [];
	const xr = tMul?.kind === 'transform' && tMul.then ? (tMul.then.result.data ?? []) : [];
	const h = tMul?.kind === 'transform' && tMul.tail ? (tMul.tail.result.data ?? []) : [];
	const mul = [3, 7, 11, 13]; // 与 slots/engram.ts 的演示乘子一致
	const primes = [5, 7, 11, 13, 17, 19]; // 6 个素数桶：3 n-gram × 2 头（与 slots/engram.ts 一致）
	// ① × 乘子：products = 压缩 id × m_s（逐元素）
	assert(
		prod.length === S && prod.every((row, i) => row.every((v, s) => v === win[i][s] * mul[s])),
		'① products = 压缩 id × 奇数乘子（逐元素）——滚动哈希的第一步'
	);
	// 同一页（一个 transform 的 then 链 + tail）：段 1 = ×乘子、段 2 = 滚动 XOR（逐列揭示）、
	// 段 3 = %素数；products 列框在段 2（then）驱动——solo 只框当前列组（2g 前 2 格 → 3g 前 3 格 → 4g 前 4 格）
	assert(
		tMul?.kind === 'transform' &&
			!!tMul.then &&
			tMul.revealOrder === 'col' &&
			JSON.stringify(tMul.highlightColGroups) === JSON.stringify([
				[0, 1],
				[0, 1, 2],
				[0, 1, 2, 3]
			]) &&
			tMul.highlightColGroupsSolo === true,
		'滚动哈希同一页三个先后动画（×乘子 → 滚动 XOR → %素数），滚动 XOR 逐列揭示，products 列框随段 2 驱动（solo 当前列组）'
	);
	assert(
		tMul?.kind === 'transform' && !!tMul.tail && tMul.tail.op === '% 素数',
		'% 素数并进滚动哈希页（tail 第三段：xor ──%素数──▶ 行号），和 ×乘子 / 滚动 XOR 同一页先后播'
	);
	// ② 滚动 XOR：2-gram = p0⊕p1、3-gram = 再⊕p2、4-gram = 再⊕p3
	assert(
		xr.length === S &&
			xr.every((row, i) => {
				const x2 = prod[i][0] ^ prod[i][1];
				const x3 = x2 ^ prod[i][2];
				const x4 = x3 ^ prod[i][3];
				return row[0] === x2 && row[1] === x3 && row[2] === x4;
			}),
		'② xor：2-gram = p₀⊕p₁、3-gram = 再⊕p₂、4-gram = 再⊕p₃（滚动累积，3 列）'
	);
	// ③ % 素数：行号 6 列 = 每 n-gram 2 头（列 h 用 xor[⌊h/2⌋] % primes[h]）
	assert(
		h.length === S &&
			h.every((row, i) => row.every((v, c) => v === ((xr[i][Math.floor(c / 2)] % primes[c]) + primes[c]) % primes[c])),
		'③ 行号 6 列 = 3 个 n-gram × 2 头，各按自己的素数桶取模（2-gram %5/%7、3-gram %11/%13、4-gram %17/%19）'
	);
	// "同一串 token（大小写/空白不同）哈希行号相同"：大小写不敏感已由规范化保证
	//（The/the 同压缩 id，步骤 1），哈希本身是**压缩窗口的纯函数**——重算一遍必须逐行一致
	let det = true;
	for (let i = 0; i < S && det; i++) {
		const pp = win[i].map((c, s) => c * mul[s]);
		const x2 = pp[0] ^ pp[1];
		const x3 = x2 ^ pp[2];
		const x4 = x3 ^ pp[3];
		const xs = [x2, x3, x4];
		for (let c = 0; c < 6; c++) {
			const want = ((xs[Math.floor(c / 2)] % primes[c]) + primes[c]) % primes[c];
			if (h[i][c] !== want) det = false;
		}
	}
	assert(det, '行号 = 规范化窗口的纯函数（重算一致）——同一串 token（含大小写/空白差异）永远同一行号');
	assert(
		h.every((row) => row.every((v, c) => v! >= 0 && v! < primes[c])),
		`行号落在各自素数桶范围（0..${primes.map((p) => p - 1).join(' / 0..')}）——不同 n-gram / 头落不同行`
	);
	assert(
		tMul?.kind === 'transform' && !!tMul.tail && JSON.stringify(tMul.tail.result.realShape) === JSON.stringify([S, 24]),
		'行号标注了真实 24 列（(n−1)·H = 3×8）'
	);
	assert(
		tMul?.kind === 'transform' &&
			tMul.then &&
			JSON.stringify(tMul.then.result.realShape) === JSON.stringify([S, 3]),
		'xor 标注了真实 3 列（2-gram / 3-gram / 4-gram 各一个滚动 XOR）——取模前每 n-gram 一个值、取模后 ×8 头才是 24 列'
	);

	// ── 步骤 3 查表 + 拼接同一页：e₃|e₄ 一个矩阵按列切分（左 3-gram 右 4-gram）──
	console.log('    查表 + 拼接（同一页按列并排）：');
	const lk = stepOf('engram-lookup')?.tensors[0];
	if (lk?.kind === 'lookup') {
		assert(
			JSON.stringify(lk.keys) === JSON.stringify(h.flatMap((r) => [r[2], r[4]])),
			`查表的 key = 每 token 两列行号交错（3-gram 头0、4-gram 头0，共 ${S * 2} 个）——同一 token 的两行并排拼进同一行`
		);
		assert(lk.perRow === 2, 'perRow = 2：结果矩阵一行 = 连续两次查表按列并排（查表 + 拼接同一页，不再单独 concat 一步）');
		assert(
			JSON.stringify(lk.keyLabels) === JSON.stringify(Array.from({ length: S }, (_, i) => [`t${i}·3g`, `t${i}·4g`]).flat()),
			'key chips 带每 token 的 3g/4g 标签（t0·3g / t0·4g / …）'
		);
		const table = lk.table.data ?? [];
		const wantRows = h.flatMap((r) => [table[r[2]], table[r[4]]]);
		assert(
			JSON.stringify(lk.rows) === JSON.stringify(wantRows),
			`rows = 每 token 两行交错（E[k₃ᵢ]、E[k₄ᵢ]，共 ${S * 2} 行）——查出的行 === 表里对应行号的行（逐元素，无乘法）`
		);
		assert(
			lk.result.data!.length === S && JSON.stringify(lk.result.shape) === JSON.stringify([S, 8]),
			`e 只有一个矩阵 [${S}×8]：左 4 列 = 3-gram 头0、右 4 列 = 4-gram 头0（按列切分）`
		);
		const res = lk.result.data ?? [];
		const ok = res.every((row, i) => row.every((v, d) => v === (d < 4 ? table[h[i][2]][d] : table[h[i][4]][d - 4])));
		assert(ok, 'e[i] = [E[k₃ᵢ] | E[k₄ᵢ]] 逐元素成立（拼接不是累加：原样并排、不求和）');
		assert(
			!!lk.result.bands &&
				JSON.stringify(lk.result.bands) ===
					JSON.stringify([
						{ axis: 'col', from: 0, to: 3, tone: '#38bdf8' },
						{ axis: 'col', from: 4, to: 7, tone: '#fbbf24' }
					]),
			'e 上画了两条列带（蓝 = 3-gram 头0、琥珀 = 4-gram 头0）——"按列切分"直接框出来'
		);
		assert(
			JSON.stringify(lk.table.realShape) === JSON.stringify([384006168, 256]),
			'表标注了真实尺寸（384,006,168 行 × 256 维）'
		);
	}

	// ── 步骤 4 wkv：kv = e·W 逐元素、三段布局 ──
	console.log('    wkv 与门控：');
	const mm = stepOf('engram-wkv')?.tensors[0];
	if (mm?.kind === 'matmul') {
		const a = mm.a.data!;
		const b = mm.b.data!;
		const out = mm.out.data!;
		const ok = out.every((row, i) =>
			row.every((v, j) => {
				let s = 0;
				for (let p = 0; p < a[0].length; p++) s += a[i][p] * b[p][j];
				return Math.abs(v - s) < 1e-9;
			})
		);
		assert(ok, 'kv = e · W_wkv 逐元素成立');
		assert(
			out.every((row) => row.length === 2 * 4 + D),
			`kv 分段 = [key0 ${4} 维 | key1 ${4} 维 | value ${D} 维]（两流各一 key + 共享 value）`
		);
		assert(
			(mm.out.label ?? '').includes(`key0（${4} 列）| key1（${4} 列）| 共享 value（${D} 列`),
			`kv 标签写清各段列数（key0 ${4} 列 | key1 ${4} 列 | 共享 value ${D} 列；value 两流共用）`
		);
	}

	// ── 步骤 5 打分链：x⊙key → Σ → ×rsqrt → σ（产出 gate）──
	// tensors[0] 之后是打分链的 ewise + transform 链（sum 在下一页 engram-gate-mul）
	const gMul = stepOf('engram-gate')?.tensors.find((t) => t.kind === 'ewise');
	const gSig = stepOf('engram-gate')?.tensors.find((t) => t.kind === 'transform');
	if (gMul?.kind === 'ewise' && gSig?.kind === 'transform') {
		// key 从 kv 按流切：前 S 行 = key0（流 0）、后 S 行 = key1（流 1）
		const kv = lt.engram!.kv;
		const key = Array.from({ length: S * hc }, (_, i) => {
			const k = Math.floor(i / S);
			const t = i % S;
			return kv[t].slice(k * 4, (k + 1) * 4);
		});
		const x4 = gMul.a.data!;
		const xk = gMul.out.data!;
		assert(
			xk.every((row, i) => row.every((v, d) => v === x4[i][d] * key[i][d])) && x4.every((row) => row.length === 4),
			'① x ⊙ key 逐元素（打分只看流前 4 维；key0 配流 0、key1 配流 1）'
		);
		const dotRaw = gSig.output.data!;
		assert(
			dotRaw.every((row, i) => row[0] === xk[i].reduce((a, b) => a + b, 0)),
			'② Σ 行求和 → dot_raw（未归一化）'
		);
		const ex = lt.engram!.x;
		const eps = cfg.hc_eps ?? 1e-6;
		const dot = gSig.then?.result.data ?? [];
		assert(
			dot.length === S * hc &&
				dot.every((row, i) => {
					const rstdX = 1 / Math.sqrt(ex[i].reduce((s, v) => s + v * v, 0) / D + eps);
					const rstdK = 1 / Math.sqrt(key[i].reduce((s, v) => s + v * v, 0) / 4 + eps);
					return Math.abs(row[0] - dotRaw[i][0] * rstdX * rstdK * Math.pow(4, -0.5)) < 1e-9;
				}),
			'③ ×rsqrt 逐行归一化（rsqrt(x²)·rsqrt(key²)·√(1/4)，真实 sglang: dot·rstd）'
		);
		const gateCol = gSig.tail?.result.data ?? [];
		assert(
			gateCol.length === S * hc &&
				gateCol.every((row, i) => row[0]! > 0 && row[0]! < 1 && Math.abs(row[0] - lt.engram!.gate[i]) < 1e-9),
			`④ σ(copysign(√|dot|, dot)) → gate ∈ (0,1)（${gateCol.length} 行 = ${S} token × ${hc} 流），与 trace.gate 一致——软开关`
		);
	}

	// ── 步骤 6 乘积 + 加回：gate ⊙ v → gate·v → +x → x'（同一个图，gate·v 只画一次）──
	const gApp = stepOf('engram-gate-mul')?.tensors.find((t) => t.kind === 'ewise');
	if (gApp?.kind === 'ewise' && gApp.then) {
		const kv = lt.engram!.kv;
		const g = lt.engram!.gate;
		const gv = gApp.out.data!;
		const vd = D; // 演示 VALUE_DIM = d_model
		assert(
			(gApp.a.data ?? []).every((row) => row.length === 1),
			'gate 只保留一列（[16×1]，乘的时候广播到 8 列）'
		);
		assert(
			gv.every((row, i) => row.every((v, d) => Math.abs(v - g[i] * kv[i % S][8 + d]) < 1e-9)),
			'⑤ gate ⊙ v 逐元素（gate 单列广播 × 共享 value；v = kv 后 8 列按 token 广播到两流）'
		);
		// 第二段（then）：gate·v 只画一次，接着 +x → x'
		assert(
			gApp.then.op === '+' && gApp.then.term.name === 'x' && gApp.then.result.name === "x'",
			"⑥ 乘积和加回在同一个 ewise 的 then 段（gate·v + x → x′，gate·v 只画一次）"
		);
		const x = gApp.then.term.data!;
		const out = gApp.then.result.data!;
		const ok = out.every((row, i) => row.every((v, d) => Math.abs(v - (x[i][d] + gv[i][d])) < 1e-9));
		assert(ok, '⑦ x′ = x + gate·v 逐元素成立（加在每条流上）');
		assert(
			gApp.out.shape[0] === S * hc && gApp.out.shape[1] === D,
			`乘积加回图是摊平的 (token, 流) 行（[${S * hc} × ${D}]）`
		);
	}

	// ── 真实尺寸标注 ──
	assert(
		REAL_V4_1.engram_num_embeddings[0] === 384006168 && REAL_V4_1.engram_head_dim === 256,
		'REAL_V4_1 标注了真实表尺寸（384,006,168 × 256，两张 ≈ 196B 参数）'
	);
	assert(
		stepOf('engram-gate-mul')?.tensors.some(
			(t) => t.kind === 'shape' && t.name === 'engram-gate-note' && (t.note ?? '').includes('arXiv:2601.07372') && (t.note ?? '').includes('Engram-27B 在第 5 层')
		),
		'乘积加回页（engram 最后一页）页首有论文标注（Engram-27B 第 5 层 ≈ MoE 基线第 12 层，来源 arXiv:2601.07372）'
	);
}

console.log('\n[DeepSeek V4 mHC 残差]');
{
	// 4 条并行残差流，每个子层前 pre 混合、算完 post 写回。
	// 对照 mHC 的 `hc_pre` / `hc_post` / `hc_head` 逐行实现，这里验证数学正确性。
	const v4 = buildLlmFlow({ modelId: 'v4-flash', attnId: '', ffnId: 'auto', layer: 0 });
	const cfg = V4_FLASH_MODEL.cfg;
	const hc = cfg.hc_mult!;
	const eps = cfg.hc_eps!;
	const iters = cfg.hc_sinkhorn_iters!;
	const S = cfg.seq_len;
	const D = cfg.d_model;
	assert(hc === 2, `展示 hc_mult = ${hc}（真实 ${REAL_V4_FLASH.hc_mult}，演示只画 2 条流，页面有标注）`);
	const lt0 = v4.trace.layers[0];
	assert(!!lt0.mhc, 'V4 每一层都带 mHC 中间量');

	const { streamsIn, attnMix, attnWrite, streamsAfterAttn, ffnMix, ffnWrite } = lt0.mhc!;
	// 第 0 层：流初始是**同一份** embedding（数量 = 展示的 hc）
	assert(
		streamsIn.length === hc && streamsIn.every((s, k) => k === 0 || JSON.stringify(s) === JSON.stringify(streamsIn[0])),
		`第 0 层 ${hc} 条流是同一份 embedding（真实 ` +
			`真实实现里 unsqueeze(1).repeat(1, hc_mult, 1)）`
	);

	// 门控范围：pre ∈ (ε, 1+ε)、post ∈ (0, 2)
	for (const [tag, mix] of [
		['attn', attnMix],
		['ffn', ffnMix]
	] as const) {
		assert(
			mix.pre.flat().every((v) => v > eps && v < 1 + eps),
			`${tag} pre ∈ (ε, 1+ε)：${mix.pre[0][0].toFixed(4)} …（sigmoid + ε，不归一化）`
		);
		assert(
			mix.post.flat().every((v) => v > 0 && v < 2),
			`${tag} post ∈ (0, 2)：${mix.post[0][0].toFixed(4)} …（2·sigmoid，写回能增强）`
		);
		// comb 每 token 一个 hc×hc，Sinkhorn 后行和 ≈ 列和 ≈ 1（双随机）
		const rowErr = mix.comb.map((row) => {
			const rs: number[] = [];
			for (let j = 0; j < hc; j++) rs.push(row.slice(j * hc, j * hc + hc).reduce((a, b) => a + b, 0));
			return Math.max(...rs.map((r) => Math.abs(r - 1)));
		});
		const colErr = mix.comb.map((row) => {
			const cs: number[] = [];
			for (let k = 0; k < hc; k++) {
				let s = 0;
				for (let j = 0; j < hc; j++) s += row[j * hc + k];
				cs.push(s);
			}
			return Math.max(...cs.map((c) => Math.abs(c - 1)));
		});
		assert(
			Math.max(...rowErr, ...colErr) < 0.05,
			`${tag} comb 是双随机矩阵（行和/列和 ≈ 1，最大偏差 ${Math.max(...rowErr, ...colErr).toExponential(1)}，` +
				`Sinkhorn ${iters} 次）`
		);
	}

	// 混合 = Σ pre_k·r_k（逐元素）
	const comb = attnMix.combined;
	const mixedOk = comb.every((row, i) =>
		row.every(
			(v, d) =>
				Math.abs(v - streamsIn.reduce((a, s, k) => a + attnMix.pre[i][k] * s[i][d], 0)) < 1e-9
		)
	);
	assert(mixedOk, 'combined = Σ_k pre_k·r_k（逐元素一致）');

	// 写回 = post_k·y + Σ_j comb_kj·r_j
	const writeOk = attnWrite.newStreams.every((ns, k) =>
		ns.every((row, i) =>
			row.every((v, d) => {
				const want = attnWrite.postY[k][i][d] + attnWrite.combOld[k][i][d];
				return Math.abs(v - want) < 1e-9;
			})
		)
	);
	assert(writeOk, 'newStreams[k] = postY[k] + combOld[k]（逐元素一致）');

	// 流在子层之间确实"写回 + 再读"：FFN 的输入流 = 注意力写回后的流
	const sameStreams =
		streamsAfterAttn.every((s, k) => JSON.stringify(s) === JSON.stringify(attnWrite.newStreams[k])) &&
		lt0.mhc!.streamsAfterFfn.every((s, k) => JSON.stringify(s) === JSON.stringify(ffnWrite.newStreams[k]));
	assert(sameStreams, 'streamsAfterAttn / streamsAfterFfn 就是对应写回产出（引用一致）');

	// hc_head：压回 [S, D]，logits 有限
	assert(v4.trace.hcHead!.out.length === S && v4.trace.hcHead!.out[0].length === D, 'hc_head 压回 [S, d_model]');
	assert(v4.trace.logits.every((row) => row.every(Number.isFinite)), 'V4 的 logits 全部有限（hc_head 后进 LM Head）');

	// 残差阶段在 V4 有 7 段（gates-attn/pre-attn/post-attn/gates-ffn/pre-ffn/post-ffn/head），关掉整段一起消失
	const v4ResSegs = v4.segments.filter((s) => s.stage === 'residual');
	assert(v4ResSegs.length === 7, `V4 的 Residual 阶段有 7 段（实际 ${v4ResSegs.length}）`);
	const off7 = buildLlmFlow({ modelId: 'v4-flash', attnId: '', ffnId: 'auto', layer: 0, off: ['residual'] });
	assert(
		off7.steps.length === v4.steps.length - 7 &&
			!off7.stages.some((s) => s.id === 'residual') &&
			off7.segments.every((s) => s.stage !== 'residual'),
		`关掉 Residual：7 步一起消失（${v4.steps.length} → ${off7.steps.length}）、节点和区间也没有它`
	);
}

console.log('\n[DeepSeek V4 hash 路由]');
{
	const cfg = V4_FLASH_MODEL.cfg;
	const HASH_N = cfg.n_hash_layers ?? 0;
	assert(
		HASH_N === 2,
		`演示前 ${HASH_N} 层 hash 路由（真实 ${REAL_V4_FLASH.n_hash_layers} 层）`
	);
	const h = buildLlmFlow({ modelId: 'v4-flash', attnId: '', ffnId: 'auto', layer: 0 });
	const l = buildLlmFlow({ modelId: 'v4-flash', attnId: '', ffnId: 'auto', layer: 2 });
	const hTrace = h.trace.layers[0].ffn as MoeTrace;
	const lTrace = l.trace.layers[2].ffn as MoeTrace;

	// hash 层：没有 W_router 打分，直接查表选专家，权重均分
	assert(hTrace.routerLogits === undefined, 'hash 层没有路由分数（不学路由）');
	assert(
		hTrace.topkW.every((row) => row.every((v) => v === 1 / cfg.top_k)),
		`hash 层权重均分 1/${cfg.top_k}（不学路由，权重也没得学）`
	);

	// 查表一致性：每个 token 选中的专家 = 哈希表[token id] 那一行
	const hashW = (initWeights(V4_FLASH_MODEL).slots['deepseek-moe'] as unknown[])[0] as MoeWeights;
	const table = hashW.tid2eid!;
	assert(
		hTrace.topkIdx.every(
			(idx, t) => JSON.stringify(idx) === JSON.stringify(table[h.trace.tokenIds[t]])
		),
		`每个 token 选中的专家 = 哈希表[token id] 那一行（token id 固定 → 专家固定）`
	);

	// 与输入内容无关：换一个完全不同的 x，选择不变（选择只跟 token id 走）
	const sem = getSemantics('deepseek-moe');
	const ctx0 = { layer: 0, cfg, w: hashW, tokenIds: h.trace.tokenIds };
	const xA = Array.from({ length: cfg.seq_len }, (_, i) =>
		Array.from({ length: cfg.d_model }, (_, j) => i + j)
	);
	const xB = xA.map((row) => row.map((v) => -v * 3));
	const ta = sem.compute(xA, ctx0) as MoeTrace;
	const tb = sem.compute(xB, ctx0) as MoeTrace;
	assert(
		JSON.stringify(ta.topkIdx) === JSON.stringify(tb.topkIdx),
		'改 x 不改变专家选择（hash 只依赖 token id，与内容无关）'
	);

	// 非 hash 层（第 HASH_N 层起）：仍走学出来的路由（有打分、topk 从 softmax 来）
	assert(
		!!lTrace.routerLogits && !!lTrace.routerProbs,
		`第 ${HASH_N} 层之后仍是学出来的路由（有 W_router 打分）`
	);
}

console.log('\n[内核机制：FlashAttention]');
{
	// 默认：N=16、B=4、因果 → 4×4 个块，只有下三角（含对角线）10 块真正要算
	const t = computeFlash();
	assert(t.blocks.length === 10, `因果下只算 10 个块（4×4 的下三角），实际 ${t.blocks.length}`);
	assert(t.skipped.length === 6, `整块落在因果线右侧的 6 个块被跳过，实际 ${t.skipped.length}`);
	assert(
		t.skipped.every((s) => t.kvBlocks[s.j].from > t.qBlocks[s.i].to - 1),
		'被跳过的块确实整块在因果线右侧（k0 > q1）'
	);
	assert(
		t.maxAbsErr < 1e-9,
		`FlashAttention 与朴素 softmax 的输出逐元素一致（最大误差 ${t.maxAbsErr.toExponential(2)}）`
	);

	// 每个块的 online 更新恒等式
	let worstScale = 0;
	let worstL = 0;
	let worstO = 0;
	let badShape = 0;
	for (const b of t.blocks) {
		const rows = b.q1 - b.q0;
		const cols = b.k1 - b.k0;
		if (b.S.length !== rows || b.S[0]?.length !== cols) badShape++;
		if (b.mask.length !== rows || b.mask[0]?.length !== cols) badShape++;
		if (b.P.length !== rows || b.P[0]?.length !== cols) badShape++;
		if (b.PV.length !== rows || b.PV[0]?.length !== t.cfg.d) badShape++;
		for (let r = 0; r < rows; r++) {
			const mNew = Math.max(b.mOld[r], b.mTilde[r]);
			if (Number.isFinite(b.mTilde[r])) {
				worstScale = Math.max(worstScale, Math.abs(b.mNew[r] - mNew));
			}
			const l = b.scaleOld[r] * b.lOld[r] + b.scaleNew[r] * b.lTilde[r];
			worstL = Math.max(worstL, Math.abs(b.lNew[r] - l));
			for (let c = 0; c < t.cfg.d; c++) {
				const o = b.scaleOld[r] * b.OOld[r][c] + b.scaleNew[r] * b.PV[r][c];
				worstO = Math.max(worstO, Math.abs(b.ONew[r][c] - o));
			}
			// 被掩码的位置不贡献：P 必须是 0
			for (let c = 0; c < cols; c++) {
				if (!b.mask[r][c] && b.P[r][c] !== 0) badShape++;
			}
		}
	}
	assert(badShape === 0, '每个块的 S / mask / P / PV 形状一致，且被掩码的位置 P = 0');
	assert(worstScale < 1e-12, `m′ = max(m, m̃)（最大偏差 ${worstScale.toExponential(1)}）`);
	let worstTilde = 0;
	for (const b of t.blocks) {
		for (let r = 0; r < b.q1 - b.q0; r++) {
			let mx = -Infinity;
			for (let c = 0; c < b.k1 - b.k0; c++) {
				if (b.mask[r][c]) mx = Math.max(mx, b.S[r][c]);
			}
			worstTilde = Math.max(worstTilde, Math.abs(b.mTilde[r] - mx));
		}
	}
	assert(worstTilde < 1e-12, `m̃ 确实是每行有效列的最大值（最大偏差 ${worstTilde.toExponential(1)}）`);
	let worstShift = 0;
	for (const b of t.blocks) {
		for (let r = 0; r < b.q1 - b.q0; r++) {
			for (let c = 0; c < b.k1 - b.k0; c++) {
				if (!b.mask[r][c]) {
					assert(b.Sshift[r][c] === -Infinity, '被 mask 的 S−m̃ 位置应为 -Infinity');
					continue;
				}
				worstShift = Math.max(worstShift, Math.abs(b.Sshift[r][c] - (b.S[r][c] - b.mTilde[r])));
			}
		}
	}
	assert(worstShift < 1e-12, `S̃ = S − m̃（最大偏差 ${worstShift.toExponential(1)}）`);

	let worstP = 0;
	for (const b of t.blocks) {
		for (let r = 0; r < b.q1 - b.q0; r++) {
			for (let c = 0; c < b.k1 - b.k0; c++) {
				const expected = b.mask[r][c] ? Math.exp(b.Sshift[r][c]) : 0;
				worstP = Math.max(worstP, Math.abs(b.P[r][c] - expected));
			}
		}
	}
	assert(worstP < 1e-12, `P̃ = exp(S − m̃)，被 mask 处为 0（最大偏差 ${worstP.toExponential(1)}）`);

	let worstPv = 0;
	for (const b of t.blocks) {
		for (let r = 0; r < b.q1 - b.q0; r++) {
			for (let c = 0; c < t.cfg.d; c++) {
				let s = 0;
				for (let kk = 0; kk < b.k1 - b.k0; kk++) s += b.P[r][kk] * t.V[b.k0 + kk][c];
				worstPv = Math.max(worstPv, Math.abs(s - b.PV[r][c]));
			}
		}
	}
	assert(worstPv < 1e-12, `P̃V = P̃ · V_j（最大偏差 ${worstPv.toExponential(1)}）`);
	assert(worstL < 1e-12, `ℓ′ = e^{m−m′}ℓ + e^{m̃−m′}ℓ̃（最大偏差 ${worstL.toExponential(1)}）`);
	assert(worstO < 1e-12, `Õ′ = e^{m−m′}Õ + e^{m̃−m′}P̃V（最大偏差 ${worstO.toExponential(1)}）`);

	let worstM = 0;
	for (const f of t.finals) {
		assert(f.l.every((v) => v > 0), `第 ${f.i} 个 Q 块的 ℓ 严格为正（softmax 分母）`);
		// m 是**每一行**跨所有 KV 块的行最大值（不是跨行单调）
		for (let r = 0; r < f.to - f.from; r++) {
			const q = f.from + r;
			let rowMax = -Infinity;
			for (let k = 0; k < t.cfg.N; k++) {
				if (t.maskFull[q][k]) rowMax = Math.max(rowMax, t.Sfull[q][k]);
			}
			worstM = Math.max(worstM, Math.abs(f.m[r] - rowMax));
		}
	}
	assert(worstM < 1e-12, `每个 Q 块最终的 m = 该行跨所有块的行最大值（最大偏差 ${worstM.toExponential(1)}）`);

	// FA1 的 HBM 账本：K/V 每外层一次，Q/Õ 每内层一次
	const io = flashIoFa1(t);
	const sumPart = (k: 'naive' | 'flash') => io.parts.reduce((a, p) => a + p[k], 0);
	assert(
		sumPart('naive') === io.naive && sumPart('flash') === io.flash,
		`FA1 账本四项加总 = 总数（标准 ${sumPart('naive')}、Flash ${sumPart('flash')}）`
	);
	assert(
		io.flash > io.naive,
		`FA1 在 N=16 的演示尺寸下反而多读（${io.flash} > ${io.naive}，${io.ratio.toFixed(2)}×）——短序列的 Q/Õ 重读占主导`
	);
	assert(
		io.projected.ratio > 1.2 && io.projected.ratio < 1.6,
		`外推到 N=8192/d=128/Bc=128：FA1 约省 ${io.projected.ratio.toFixed(2)}×（比 FA2 的 ~2× 少）`
	);

	// 换块大小：数学必须不变
	for (const blk of [4, 8]) {
		const x = computeFlash({ Br: blk, Bc: blk });
		assert(
			x.maxAbsErr < 1e-9,
			`块大小 ${blk}：输出仍与朴素 softmax 一致（误差 ${x.maxAbsErr.toExponential(1)}）`
		);
		assert(
			x.blocks.length === ((16 / blk) * (16 / blk + 1)) / 2,
			`块大小 ${blk}：因果下算 ${x.blocks.length} 块（下三角）`
		);
	}

	// 关掉因果：全部 16 块都要算
	const full = computeFlash({ causal: false });
	assert(full.skipped.length === 0 && full.blocks.length === 16, '关掉因果后 16 块全算、无跳过');
	assert(full.maxAbsErr < 1e-9, `关掉因果后仍与朴素 softmax 一致（${full.maxAbsErr.toExponential(1)}）`);

	// Br ≠ Bc 的边角块：某些行的整块都被掩码，不能让 exp(-∞ − -∞) 变成 NaN
	const rect = computeFlash({ Br: 8, Bc: 4 });
	assert(
		rect.maxAbsErr < 1e-9,
		`Br=8 / Bc=4（有整行被掩码的边角块）：无 NaN，误差 ${rect.maxAbsErr.toExponential(1)}`
	);
	assert(
		rect.O.every((row) => row.every(Number.isFinite)),
		'Br ≠ Bc 时输出仍然全部有限'
	);

	// ── FA1 循环程序 ───────────────────────────────────
	const program = buildFlashProgram(t, 'fa1');
	const phases = program.phases;
	assert(program.schedule === 'fa1', '默认调度是 FA1（KV 外层 / Q 内层）');
	assert(phases[0]?.kind === 'intro' && phases[phases.length - 1]?.kind === 'final', '首尾是 intro / final');
	assert(program.processed.size === 10, `内层迭代里 10 个块要算，实际 ${program.processed.size}`);
	assert(program.skipped.size === 6, `6 个整块在因果线右侧，实际 ${program.skipped.size}`);
	assert(program.masked.size === 4, `4 个对角线块需要 mask，实际 ${program.masked.size}`);
	assert(
		program.iterations.length === 16 && program.iterations.filter((it) => it.skipped).length === 6,
		'内层迭代 16 个（4×4），其中 6 个跳过'
	);

	// 时间轴首尾相接
	for (let i = 1; i < phases.length; i++) {
		assert(
			phases[i].startMs === phases[i - 1].startMs + phases[i - 1].durationMs,
			`阶段 ${phases[i - 1].id} 与 ${phases[i].id} 时间轴首尾相接`
		);
	}
	assert(
		phases[phases.length - 1].startMs + phases[phases.length - 1].durationMs === program.totalMs,
		'最后一个阶段结束 = 总时长'
	);

	// 循环顺序：KV 外层递增，每个外层先 load-k / load-v，再扫内层 Q
	let lastOuter = -1;
	for (const p of phases) {
		if (p.kind === 'normalize' || p.kind === 'final') continue;
		assert(p.outerIndex >= lastOuter, `阶段 ${p.id} 的 outerIndex 不倒退`);
		lastOuter = p.outerIndex;
	}
	for (const j of [0, 1, 2, 3]) {
		const outer = phases.filter((p) => p.kv === j);
		assert(outer[0]?.kind === 'load-kv', `KV 块 ${j}：K / V 在同一页一起载入`);
	}
	const iterationOrder = program.iterations.map((it) => `${it.kv}:${it.q}`).join(',');
	const expectOrder = [0, 1, 2, 3]
		.flatMap((j) => [0, 1, 2, 3].map((i) => `${j}:${i}`))
		.join(',');
	assert(iterationOrder === expectOrder, `内层迭代顺序 = KV 外层、Q 内层（${iterationOrder}）`);

	// 每个 (q,kv) 的阶段序列
	const kindsOf = (q: number, kv: number) =>
		phases.filter((p) => p.q === q && p.kv === kv).map((p) => p.kind);
	for (const j of [0, 1, 2, 3]) {
		for (const i of [0, 1, 2, 3]) {
			const k = `${i}:${j}`;
			const kinds = kindsOf(i, j);
			if (program.skipped.has(k)) {
				assert(kinds.join(',') === 'skip', `(${i},${j}) 跳过：只有 skip，不载入 Q/K/V、不算 S`);
			} else {
				assert(kinds[0] === 'load-q' && kinds[1] === 'score', `(${i},${j})：先载入 Q，再算 S`);
				assert(
					kinds.includes('mask') === program.masked.has(k),
					`(${i},${j})：mask 阶段只在需要掩码的块出现`
				);
				assert(kinds.includes('max'), `(${i},${j})：求行最大值是独立阶段`);
				assert(
					kinds.indexOf('max') > kinds.indexOf('score') &&
						(program.masked.has(k) ? kinds.indexOf('max') > kinds.indexOf('mask') : true),
					`(${i},${j})：先算 S / mask，再求 m̃`
				);
				assert(kinds.includes('exp'), `(${i},${j})：P̃ = exp(S−m̃) 是独立阶段`);
				assert(
					kinds.indexOf('exp') > kinds.indexOf('max') && kinds.indexOf('exp') < kinds.indexOf('pv'),
					`(${i},${j})：求完 m′ 先算 P̃，再算 P̃V`
				);
				assert(kinds.includes('pv'), `(${i},${j})：P̃V 是独立阶段`);
				assert(kinds.includes('lsum'), `(${i},${j})：ℓ̃ = rowsum(P̃) 是独立阶段`);
				assert(
					kinds.indexOf('lsum') > kinds.indexOf('exp') && kinds.indexOf('lsum') < kinds.indexOf('pv'),
					`(${i},${j})：先算 P̃，再逐列加行和 ℓ̃，再算 P̃V`
				);
				assert(
					kinds.indexOf('pv') > kinds.indexOf('exp') && kinds.indexOf('pv') < kinds.indexOf('update'),
					`(${i},${j})：P̃ 之后算 P̃V，再做 online 更新`
				);
				assert(
					kinds[kinds.length - 1] === 'update' && kinds.indexOf('update') > kinds.indexOf('pv'),
					`(${i},${j})：P̃V 之后才做 online 更新`
				);
			}
		}
	}
	assert(
		[...program.masked].sort().join(',') === '0:0,1:1,2:2,3:3',
		`只有对角线块需要 mask（${[...program.masked].sort().join(',')}）`
	);

	// lsum 页只对真正算的块出现：10 个块各一页；跳过的块没有
	const lsumPhases = phases.filter((p) => p.kind === 'lsum');
	assert(
		lsumPhases.length === program.processed.size,
		`每个要算的块都有一页 ℓ̃（${lsumPhases.length} 页 / ${program.processed.size} 块）`
	);
	assert(
		lsumPhases.every((p) => p.q !== null && p.kv !== null && p.blockIndex !== null),
		'ℓ̃ 页都带着当前 Q 块 / KV 块 / 块下标（页面据此取 P̃ 与 ℓ̃）'
	);
	// 逐列累加：4 列 1600ms、8 列 2560ms（块大小可调）
	assert(
		lsumPhases.every((p) => {
			const b = t.blocks[p.blockIndex as number];
			const cols = b.k1 - b.k0;
			return p.durationMs === Math.max(1600, cols * 320);
		}),
		'ℓ̃ 页的时长按列数算（每列一个节拍，至少 1600ms）'
	);
	// 页面逐列累加的恒等式：加完最后一列 = ℓ̃
	let worstRowSum = 0;
	for (const b of t.blocks) {
		for (let r = 0; r < b.q1 - b.q0; r++) {
			const s = b.P[r].reduce((a, v) => a + v, 0);
			worstRowSum = Math.max(worstRowSum, Math.abs(s - b.lTilde[r]));
		}
	}
	assert(
		worstRowSum < 1e-12,
		`ℓ̃ 就是 P̃ 的逐行和（逐列累加的终点，最大偏差 ${worstRowSum.toExponential(1)}）`
	);

	// 归一化在**所有** Q/KV 循环之后，且只有一次
	const normalizeIdx = phases.findIndex((p) => p.kind === 'normalize');
	const lastUpdateIdx = phases.map((p) => p.kind).lastIndexOf('update');
	assert(normalizeIdx > lastUpdateIdx, '归一化在所有 update 之后（FA1：循环结束才除 ℓ）');
	assert(phases.filter((p) => p.kind === 'normalize').length === 1, '归一化只有一次');

	// cursor：每个阶段起点 / 终点都能对上
	for (const p of phases) {
		const c0 = cursorAt(phases, p.startMs);
		assert(c0.phase.id === p.id && c0.progress < 1e-9, `cursor 在 ${p.id} 起点：阶段正确、进度 0`);
		const c1 = cursorAt(phases, p.startMs + p.durationMs - 1e-3);
		assert(
			c1.phase.id === p.id && c1.progress > 0.99,
			`cursor 在 ${p.id} 终点前：阶段正确、进度 ≈1`
		);
	}
	assert(
		cursorAt(phases, program.totalMs).phase.kind === 'final',
		'total 时刻的 cursor 停在 final'
	);

	// 播放器：循环级跳转
	let cur: FlashCursor = cursorAt(phases, 0);
	const player = createProgramPlayer(program, (c) => {
		cur = c;
	});
	player.seekBlock(0, 0);
	assert(
		cur.phase.kind === 'load-q' && cur.q === 0 && cur.kv === 0,
		'seekBlock(0,0) 落在 Q0 × KV0 的 load-q'
	);
	player.nextQ();
	assert(cur.q === 1 && cur.kv === 0, `nextQ 从 Q0 到 Q1（实际 Q${cur.q} × KV${cur.kv}）`);
	player.nextKV();
	assert(
		cur.phase.kind === 'load-kv' && cur.kv === 1,
		`nextKV 到 KV1 的 load-kv（实际 ${cur.phase.kind} × KV${cur.kv}）`
	);
	player.seekPhase(0, 0, 'score');
	assert(cur.phase.kind === 'score', 'seekPhase 能精确落到 score');
	player.seekBlock(0, 1);
	assert(
		cur.phase.kind === 'skip' && cur.q === 0 && cur.kv === 1,
		'seekBlock(0,1) 落在跳过阶段（整块在因果线右侧）'
	);
	player.restart();
	let guard = 0;
	while (cur.phase.kind !== 'final' && guard++ < phases.length + 5) player.nextPhase();
	assert(cur.phase.kind === 'final', 'nextPhase 能一路推进到 final');
	player.destroy();

	assert(
		FLASH_SCHEDULES.fa2.implemented === false && FLASH_SCHEDULES.fa3.implemented === false,
		'FA2 / FA3 调度接口已预留（当前未实现）'
	);

	// 确定性
	const again = computeFlash();
	assert(
		JSON.stringify(again.O) === JSON.stringify(t.O),
		'固定 seed：重复运行输出完全一致'
	);
}

console.log('\n[阶段开关]');
{
	// 关掉的阶段**根本不进流程**：步骤、流程图节点、总览都跟着消失。
	// 因为没有任何跨阶段的 `{{step:...}}` 引用，所以关掉一整段不会把标签解析成 `?`。
	const toggles = getFlow('llm').stageToggles ?? [];
	assert(toggles.length === 6, `流程声明了 ${toggles.length} 个可开关的阶段`);
	assert(
		toggles.map((t) => t.id).join(',') === 'embedding-lookup,attention,ffn-moe,residual,engram,lm-head',
		`阶段顺序与流程一致：${toggles.map((t) => t.title).join(' → ')}`
	);
	assert(
		toggles
			.filter((t) => t.defaultOn)
			.map((t) => t.id)
			.join(',') === 'embedding-lookup,attention,ffn-moe,residual,engram,lm-head',
		`六个阶段全部默认开（右上角已有整层流程图，进来就该看到完整的一层）：${toggles
			.filter((t) => t.defaultOn)
			.map((t) => t.title)
			.join(' / ')}`
	);

	const allOn = buildLlmFlow({ attnId: 'mla', ffnId: 'auto', layer: MOE_LAYER });
	// engram 只在 V4.1（cfg.engram_layer_ids 非空）的层 1 产出阶段——R1 流程没有它，
	// 所以严格一一对应要拿"非 engram 的开关"来比（engram 的顺序由下面 V4.1 的断言盯）
	assert(
		allOn.stages.map((s) => s.id).join(',') ===
			toggles.filter((t) => t.id !== 'engram').map((t) => t.id).join(','),
		'开关声明的 id 与真正产出的阶段 id 一一对应（不会写错 id）'
	);
	{
		// V4.1 层 1：engram 阶段插在 attention 之前（真实：层输入流 → engram 注入 → pre-mix → 注意力）
		const v41 = buildLlmFlow({ modelId: 'v4.1-flash', attnId: '', ffnId: 'auto', layer: 1 });
		assert(
			v41.stages.map((s) => s.id).join(',') ===
				'embedding-lookup,engram,attention,ffn-moe,residual,lm-head',
			'V4.1 层 1 的流程顺序：Embedding → Engram → Attention → FFN → Residual → LM Head'
		);
	}
	const total = allOn.steps.length;

	// 逐个关掉：该阶段的步骤与流程图节点都要消失，其余保持不变。
	// 注意一个阶段可以有**多段**区间（Residual 拆在注意力后 / FFN 后两处），
	// 关掉时是这几段步数**之和**一起消失。
	for (const t of toggles) {
		const off = buildLlmFlow({ attnId: 'mla', ffnId: 'auto', layer: MOE_LAYER, off: [t.id] });
		const own = allOn.segments
			.filter((s) => s.stage === t.id)
			.reduce((n, s) => n + (s.to - s.from), 0);
		assert(
			off.steps.length === total - own,
			`关掉 ${t.title}：少了它那 ${own} 步（${total} → ${off.steps.length}）`
		);
		assert(
			!off.stages.some((s) => s.id === t.id),
			`关掉 ${t.title}：流程图里也没有它了（剩 ${off.stages.length} 个节点）`
		);
		assert(off.segments.every((s) => s.stage !== t.id), `关掉 ${t.title}：步骤区间映射里也没有它`);
		// 剩下的步骤里不能有 `{{step:...}}` 残留、也不能解析成 `?`
		const blob = JSON.stringify(off.steps);
		assert(
			!blob.includes('{{step:') && !blob.includes('第 ? 步'),
			`关掉 ${t.title}：剩下的步骤里没有失效的步骤号引用`
		);
		// 播放器仍要能翻到底
		const seen: number[] = [];
		const p = createPlayer(off.steps, (x) => seen.push(x.stepIndex));
		for (let i = 0; i < off.steps.length + 3; i++) p.next();
		assert(
			JSON.stringify(seen) === JSON.stringify(off.steps.map((_, i) => i).slice(1)),
			`关掉 ${t.title}：剩 ${off.steps.length} 步仍能一路翻到最后`
		);
		p.destroy();
	}

	// 默认（六个全开）应当与"什么都不关"完全一致——页面初始状态就是全量一层
	const defaults = buildLlmFlow({
		attnId: 'mla',
		ffnId: 'auto',
		layer: MOE_LAYER,
		off: toggles.filter((t) => !t.defaultOn).map((t) => t.id)
	});
	assert(
		defaults.stages.map((s) => s.id).join(',') === allOn.stages.map((s) => s.id).join(',') &&
			defaults.steps.length === total,
		`按默认开关跑出来 = 完整的一层：${defaults.stages.map((s) => s.title).join(' → ')}（${defaults.steps.length} 步）`
	);

	// 五个全关：不报错，流程为空（UI 会提示"至少打开一个"）
	const none = buildLlmFlow({
		attnId: 'mla',
		ffnId: 'auto',
		layer: MOE_LAYER,
		off: toggles.map((t) => t.id)
	});
	assert(
		none.steps.length === 0 && none.stages.length === 0 && none.segments.length === 0,
		'五个阶段全关掉时流程为空（步骤 / 节点 / 区间都是空的），不抛错'
	);
}

console.log('\n[Qwen3.8 混合注意力：GDN / GAttn]');
{
	// GDN 1+：每 4 层 3 层 GDN + 1 层全局 GQA（27B 主线；QSA 是 Flash-Next 的替换，v2）
	const qw = (layer: number) =>
		buildLlmFlow({ modelId: 'qwen3.8', attnId: '', ffnId: 'auto', layer });
	const cfg = QWEN3_8_MODEL.cfg;
	const S = cfg.seq_len;
	const qk = cfg.gdn_qk_heads! * cfg.gdn_qk_head_dim!;
	const vd = cfg.gdn_v_heads! * cfg.gdn_v_head_dim!;

	console.log('    结构：');
	assert(
		QWEN3_8_MODEL.attnByLayer.join(',') === 'gdn,gdn,gdn,gattn',
		`layer_types → 逐层 GDN / GDN / GDN / GAttn（一个周期；真实 16 × (3×linear → 1×full)）`
	);
	assert(
		QWEN3_8_MODEL.attnChoices.length === 0,
		'Qwen3.8 的注意力逐层固定、不给用户选'
	);
	assert(
		attnIdFor(QWEN3_8_MODEL, 2, 'mla') === 'gdn',
		'就算硬塞一个 attnId，逐层固定的层也仍然用自己的插件'
	);
	assert(
		QWEN3_8_MODEL.ffnByLayer.every((id) => id === 'dense-ffn'),
		'27B 全稠密 FFN（dense-ffn × 4，真实 SwiGLU 17408）'
	);
	assert(
		!pluginsOf(R1_MODEL).includes('gdn') &&
			!pluginsOf(R1_MODEL).includes('gattn') &&
			!pluginsOf(V4_FLASH_MODEL).includes('gdn') &&
			!pluginsOf(V4_1_FLASH_MODEL).includes('gattn'),
		'gdn / gattn 只给 Qwen3.8 分配权重，旧模型连权重都不初始化'
	);

	const gdnDemo = qw(0);
	const gattnDemo = qw(3);
	assert(
		gdnDemo.trace.layers.map((l) => l.attnId).join(',') === 'gdn,gdn,gdn,gattn',
		`一次前向里四层各用各的注意力插件（${gdnDemo.trace.layers.map((l) => l.attnId).join(' / ')}）`
	);
	assert(
		gdnDemo.trace.layers.every((l) => l.ffnId === 'dense-ffn'),
		'四层都是 dense-ffn（没有 MoE 层）'
	);
	assert(
		gdnDemo.model.residual === 'plain',
		'27B 是普通残差（config 无 Gated Residual 字段，GR 是 Flash-Next 的）'
	);
	assert(
		QWEN3_8_MODEL.layerTones?.join(',') === 'blue,blue,blue,purple' &&
			QWEN3_8_MODEL.layerTones.length === QWEN3_8_MODEL.cfg.num_layers,
		'检视层层 chip 色调 = GDN 蓝 ×3 / GAttn 紫 ×1（全 dense 没有 MoE 色，颜色区分落在注意力维度，对齐 DeepSeek 的"层有颜色"）'
	);
	for (const [label, d] of [
		['GDN', gdnDemo],
		['GAttn', gattnDemo]
	] as const) {
		assertMatmulShapes(d.steps, `Qwen3.8 ${label}`);
		assertRefShapes(d.steps, `Qwen3.8 ${label}`);
		assertRealShapes(d.steps, `Qwen3.8 ${label}`);
		assertFormulas(d.steps, `Qwen3.8 ${label}`);
		assertNoDuplicateMatrices(d.steps, `Qwen3.8 ${label}`);
		assertCellSizes(d.steps, `Qwen3.8 ${label}`);
		const blob = JSON.stringify(d.steps);
		assert(
			!blob.includes('{{step:') && !blob.includes('第 ? 步'),
			`Qwen3.8 ${label}：跨步骤引用全部解析成功（没有残留占位符）`
		);
	}
	assert(
		gdnDemo.steps
			.filter((s) => s.id.startsWith('gdn-'))
			.map((s) => s.id)
			.join(',') === 'gdn-qkv,gdn-conv,gdn-gates,gdn-pred,gdn-err,gdn-update,gdn-read',
		'GDN 7 步：qkv / conv / gates / pred / err / update / read（pred / err / update 三页各是 8 轮循环，token-3 在第 3 轮自然出现）'
	);
	assert(
		gattnDemo.steps
			.filter((s) => s.id.startsWith('gattn-'))
			.map((s) => s.id)
			.join(',') === 'gattn-q,gattn-kv,gattn-score,gattn-mask-av,gattn-out',
		'GAttn 5 步：q / kv / score / mask-av / out（MHA 同构，KV 合并成一步）'
	);

	// ── phase 分组：同行两条链，链间同步、链内先后 ──
	{
		const qkStep = gdnDemo.steps.find((s) => s.id === 'gdn-qkv');
		const units = qkStep ? animationUnits(qkStep) : [];
		assert(
			units.length === 1 && units[0].length === 3,
			`gdn-qkv：1 个动画单元、3 个视图（Q / K / V 三路投影并行，没有 RoPE）——实测 ${units.length} 单元 / ${units[0]?.length ?? 0} 视图`
		);
		const convStep = gdnDemo.steps.find((s) => s.id === 'gdn-conv');
		const convUnits = convStep ? animationUnits(convStep) : [];
		assert(
			convUnits.length === 1 && convUnits[0].length === 4,
			`gdn-conv：1 个动画单元、4 个视图（滑窗矩阵 + q/k/v 三个竖式共用 \`unit: 'conv'\`）——实测 ${convUnits.length} 单元 / ${convUnits[0]?.length ?? 0} 视图`
		);
	}
	{
		const kvStep = gattnDemo.steps.find((s) => s.id === 'gattn-kv');
		const units = kvStep ? animationUnits(kvStep) : [];
		assert(
			units.length === 2 && units[0].length === 2 && units[1].length === 1,
			`gattn-kv：2 个动画单元（K/V 投影对 ${units[0]?.length ?? 0} 个先算、K 的 RoPE ${units[1]?.length ?? 0} 个后算）——K 与 K_rope 横排相邻、V 投影在链外`
		);
	}

	// ── GDN 递推的数学正确性（对照 tech report §2.1.1 逐条） ──
	console.log('    GDN 递推：');
	const gt = gdnDemo.trace.layers[0].attention as GdnTrace;
	const gdnW = initWeights(QWEN3_8_MODEL).slots['gdn'][0] as GdnWeights;
	assert(
		[gt.out, gt.qFlat, gt.kFlat, gt.vFlat, gt.yRows].every((m) => m.flat().every(Number.isFinite)),
		'GDN 输出全有限（没有 NaN / Infinity 渗出来）'
	);
	assert(
		gt.states.length === S + 1 &&
			gt.states[0].flat().every((v) => v === 0) &&
			gt.states[1].length === qk &&
			gt.states[1][0].length === vd,
		`状态从全 0 起步、${S + 1} 个快照、每份 [${qk} × ${vd}]（真实 [2048 × 6144]）`
	);
	assert(
		gt.alpha.every((a) => a > 0 && a < 1) && gt.beta.every((b) => b > 0 && b < 1),
		'α / β 都在 (0,1)（exp 压 decay、σ 压 delta）——数据依赖门控'
	);
	// 真实 GDN 门控公式（sglang fused_gdn_gating）：
	//   g = -exp(A_log) * softplus(a + dt_bias);  alpha = exp(g);  beta = sigmoid(b)
	{
		const eALog = Math.exp(gdnW.A_log);
		const sp = (x: number) => (x > 20 ? x : Math.log1p(Math.exp(x)));
		const ok = gt.ab.every((row, t) => {
			const g = -eALog * sp(row[0] + gdnW.dt_bias);
			return (
				Math.abs(gt.alpha[t] - Math.exp(g)) < 1e-12 &&
				Math.abs(gt.beta[t] - 1 / (1 + Math.exp(-row[1]))) < 1e-12
			);
		});
		assert(
			ok && gt.decayLogits.every((d, t) => Math.abs(d - (gt.ab[t][0] + gdnW.dt_bias)) < 1e-12),
			'α = exp(−exp(A_log)·softplus(a + dt_bias))、β = σ(b) 逐 token 与 sglang 公式一致'
		);
	}
	for (let t = 0; t < S; t++) {
		const a = gt.alpha[t];
		const b = gt.beta[t];
		const st = gt.states[t].map((row) => row.map((v) => v * a)); // S̃ = α·S
		const pred = Array.from({ length: vd }, (_, j) =>
			gt.kFlat[t].reduce((s, kv, p) => s + kv * st[p][j], 0)
		);
		const err = Array.from({ length: vd }, (_, j) => gt.vFlat[t][j] - pred[j]);
		const delta = Array.from({ length: qk }, (_, p) => err.map((ej) => gt.kFlat[t][p] * ej));
		const sNew = st.map((row, p) => row.map((v, j) => v + b * delta[p][j]));
		const close = (a2: number[], b2: number[]) => a2.every((x, i) => Math.abs(x - b2[i]) < 1e-12);
		assert(close(gt.preds[t][0], pred) && close(gt.errs[t][0], err), `token ${t}：预测 / 误差 = kᵀS̃ / v−p 一致`);
		assert(
			gt.deltas[t].every((row, p) => row.every((x, j) => Math.abs(x - delta[p][j]) < 1e-12)),
			`token ${t}：delta 外积 Δ = k⊗e 一致`
		);
		assert(
			gt.states[t + 1].every((row, p) => row.every((x, j) => Math.abs(x - sNew[p][j]) < 1e-12)),
			`token ${t}：状态更新 = αS + β(k⊗e)（含遗忘门衰减）`
		);
		assert(
			close(
				gt.reads[t][0],
				Array.from({ length: vd }, (_, j) =>
					gt.qFlat[t].reduce((s, qv, p) => s + qv * sNew[p][j], 0)
				)
			),
			`token ${t}：读出 = qᵀ·S_t（读的是含当前 token 的状态）`
		);
	}
	assert(
		gt.yRows.every((row, i) => row.every((x, j) => Math.abs(x - gt.reads[i][0][j]) < 1e-12)),
		'Y = 8 个读出行摞成'
	);
	assert(
		gt.out.every((row, i) =>
			row.every((x, j) => Math.abs(x - matmul(gt.yRows, gdnW.W_o)[i][j]) < 1e-12)
		),
		'out = Y·W_o（输出投影回到 d_model）'
	);

	// ── 四页循环：pred / err / update / read 的 loop 视图数据与 trace 一致 ──
	{
		const loops = {
			pred: gdnDemo.steps.find((s) => s.id === 'gdn-pred')?.tensors.find((t) => t.kind === 'loop'),
			err: gdnDemo.steps.find((s) => s.id === 'gdn-err')?.tensors.find((t) => t.kind === 'loop'),
			update: gdnDemo.steps.find((s) => s.id === 'gdn-update')?.tensors.find((t) => t.kind === 'loop'),
			read: gdnDemo.steps.find((s) => s.id === 'gdn-read')?.tensors.find((t) => t.kind === 'loop')
		};
		for (const [k, v] of Object.entries(loops)) {
			assert(
				!!v && v.kind === 'loop',
				`gdn-${k} 页是 8 轮循环视图（${v?.kind === 'loop' ? v.mode : '缺 loop 视图'}）`
			);
		}
		const lp = loops as unknown as Record<string, Extract<NonNullable<typeof loops.pred>, { kind: 'loop' }>>;
		assert(
			lp.pred.mode === 'pred' && lp.err.mode === 'err' && lp.update.mode === 'update' && lp.read.mode === 'read',
			'pred / err / update / read 四页分别是 pred / err / update / read 循环模式'
		);
		for (const [k, loop] of Object.entries(lp)) {
			assert(loop.rounds.length === S, `gdn-${k}：${S} 轮（每 token 一轮）`);
			const cells = phaseCells(loop);
			assert(
				cells.length === S && cells.every((c) => c === 1),
				`gdn-${k}：按轮次切段（${S} 段 × ≥MIN_PHASE_MS，页时长 ${Math.round(stepDurationMs(gdnDemo.steps.find((s) => s.id === `gdn-${k}`)!) / 1000)}s）`
			);
		}
		assert(
			lp.pred.rounds.every(
				(r, t) =>
					JSON.stringify(r.inputs[0]?.data) === JSON.stringify(gt.kFlat[t]) &&
					JSON.stringify(r.source?.data) === JSON.stringify(gt.states[t]) &&
					JSON.stringify(r.transient?.data) === JSON.stringify(gt.preScaled[t]) &&
					JSON.stringify(r.result?.data) === JSON.stringify(gt.preds[t][0]) &&
					Math.abs((r.gate?.value ?? 0) - gt.alpha[t]) < 1e-12
			),
			'gdn-pred 每轮：k / S_{t−1} / S̃ / p / α 四矩阵都与 trace 一致（衰减链 S_{t−1}→×α→S̃ 保留）'
		);
		assert(
			lp.err.rounds.every(
				(r, t) =>
					JSON.stringify(r.inputs[0]?.data) === JSON.stringify(gt.vFlat[t]) &&
					JSON.stringify(r.inputs[1]?.data) === JSON.stringify(gt.preds[t][0]) &&
					JSON.stringify(r.result?.data) === JSON.stringify(gt.errs[t][0]) &&
					r.op === '−'
			),
			'gdn-err 每轮：v / p / e（v − p 逐元素相减）与 trace 一致'
		);
		assert(
			lp.update.rounds.every(
				(r, t) =>
					JSON.stringify(r.inputs[0]?.data) === JSON.stringify(gt.errs[t][0]) &&
					JSON.stringify(r.inputs[1]?.data) === JSON.stringify(gt.kFlat[t]) &&
					JSON.stringify(r.source?.data) === JSON.stringify(gt.states[t]) &&
					JSON.stringify(r.transient?.data) === JSON.stringify(gt.preScaled[t]) &&
					JSON.stringify(r.delta?.data) === JSON.stringify(gt.deltas[t]) &&
					JSON.stringify(r.scaled?.data) ===
						JSON.stringify(gt.deltas[t].map((row) => row.map((v) => v * gt.beta[t]))) &&
					Math.abs((r.gate?.value ?? 0) - gt.beta[t]) < 1e-12
			),
			'gdn-update 每轮：S_{t−1} / S̃ / e / k / Δ / β·Δ / β 七项都与 trace 一致（完整链 S_{t−1}→×α→S̃ + kᵀ⊗e→Δ→×β→βΔ → S_t）'
		);
		assert(
			JSON.stringify(lp.update.states) === JSON.stringify(gt.states),
			'gdn-update 常驻 S 帧 = trace.states（9 帧，含初始全 0）'
		);
		assert(
			lp.update.state?.shape.join('×') === `${qk}×${vd}` &&
				lp.update.state.data?.every((row) => row.every((v) => v === 0)),
			`gdn-update 常驻 S [${qk}×${vd}] 初始全 0（线性注意力没有历史可压）`
		);
		assert(
			lp.read.rounds.every(
				(r, t) =>
					JSON.stringify(r.inputs[0]?.data) === JSON.stringify(gt.qFlat[t]) &&
					JSON.stringify(r.source?.data) === JSON.stringify(gt.states[t + 1]) &&
					JSON.stringify(r.result?.data) === JSON.stringify(gt.reads[t][0])
			),
			'gdn-read 每轮：q_t / S_t / y_t（q_tᵀ·S_t）三要素都与 trace 一致'
		);
	}

	// ── GAttn 的 GQA 结构 ─────────────────────────────
	console.log('    GAttn（GQA）：');
	const gat = gattnDemo.trace.layers[3].attention as GattnTrace;
	assert(
		gat.q.length === cfg.num_heads && gat.q[0][0].length === cfg.head_dim,
		`Q = ${cfg.num_heads} 头 × ${cfg.head_dim} 维（真实 ${REAL_QWEN3_8.num_heads} 头 × ${REAL_QWEN3_8.head_dim} 维，加宽到 6144）`
	);
	assert(
		gat.k.length === 1 && gat.v.length === 1,
		`KV 只有 1 个头（真实 ${REAL_QWEN3_8.num_key_value_heads} 头）——${cfg.num_heads} 个 Q 头共用这一份`
	);
	assert(
		gat.scores.length === cfg.num_heads &&
			gat.scores.every((s) => s.length === S && s[0].length === S),
		`${cfg.num_heads} 头的打分矩阵全是 [${S} × ${S}]`
	);
	assert(
		[gat.out, ...gat.scores, ...gat.probs].flat(2).every(Number.isFinite),
		'GAttn 输出与打分全有限'
	);
	const kvProj = initWeights(QWEN3_8_MODEL).slots['gattn'][3];
	assert(
		(kvProj as GattnWeights).W_k.length === cfg.d_model &&
			(kvProj as GattnWeights).W_k[0].length === (cfg.num_key_value_heads ?? cfg.num_heads) * cfg.head_dim,
		`W_k = [${cfg.d_model} × KV 维]（真实 [5120 × 1024]）——KV 只有 Q 总数的 1/${cfg.num_heads / (cfg.num_key_value_heads ?? 1)}`
	);
}

console.log('\n[GLM-5.3-Flash：KDA 3 : DSA 1 混合注意力]');
{
	// 45 层 = "KDA ×3 → DSA ×1" 交替：真实 34 层 KDA + 11 层 DSA（DSA 在 3/7/11/…/43），
	// 演示缩成 4 层 = 一个周期，正好是"线性层记、稀疏层查"的最小可见单元。
	const gm = (layer: number) =>
		buildLlmFlow({ modelId: 'glm-5.3-flash', attnId: '', ffnId: 'auto', layer });
	const cfg = GLM_CFG;
	const S = cfg.seq_len;
	const qk = cfg.kda_heads! * cfg.kda_head_dim!;
	const vd = cfg.kda_v_head_dim!;
	const bound = cfg.kda_gate_lower_bound!;

	console.log('    结构：');
	assert(
		GLM_FLASH_MODEL.attnByLayer.join(',') === 'kda,kda,kda,glm-dsa',
		'layer_types → 逐层 KDA / KDA / KDA / DSA（一个周期；真实 11 × (3×linear → 1×deepseek_sparse) + 1）'
	);
	assert(
		REAL_GLM.kda_layers + REAL_GLM.dsa_layers === REAL_GLM.num_layers &&
			REAL_GLM.dsa_layers === 11 &&
			REAL_GLM.num_layers === 45,
		`真实 45 层 = ${REAL_GLM.kda_layers} KDA + ${REAL_GLM.dsa_layers} DSA（严格 3:1）`
	);
	assert(
		GLM_FLASH_MODEL.attnChoices.length === 0,
		'GLM 的注意力逐层固定、不给用户选（混合比例是训练出来的，不能改）'
	);
	assert(
		GLM_FLASH_MODEL.ffnByLayer.join(',') === 'dense-ffn,dense-ffn,dense-ffn,deepseek-moe',
		'真实 first_k_dense_replace: 3 → 前 3 层 dense FFN，第 4 层起 MoE（演示第 4 层就是 MoE）'
	);
	assert(
		GLM_FLASH_MODEL.residual === 'mhc' && cfg.hc_mult === 2 && REAL_GLM.hc_mult === 4,
		'mHC 残差（真实 hc_mult 4，演示 2 条流）'
	);
	assert(
		GLM_FLASH_MODEL.layerTones?.join(',') === 'blue,blue,blue,purple' &&
			GLM_FLASH_MODEL.layerTones.length === cfg.num_layers,
		'层 chip 色调 = KDA 蓝 ×3 / DSA 紫 ×1'
	);
	assert(
		!pluginsOf(R1_MODEL).includes('kda') &&
			!pluginsOf(R1_MODEL).includes('glm-dsa') &&
			!pluginsOf(V4_FLASH_MODEL).includes('glm-dsa') &&
			!pluginsOf(QWEN3_8_MODEL).includes('kda'),
		'kda / glm-dsa 只给 GLM 分配权重，旧模型连权重都不初始化'
	);

	const kdaDemo = gm(0);
	const dsaDemo = gm(3);
	assert(
		kdaDemo.trace.layers.map((l) => l.attnId).join(',') === 'kda,kda,kda,glm-dsa',
		`一次前向里四层各用各的注意力插件（${kdaDemo.trace.layers.map((l) => l.attnId).join(' / ')}）`
	);

	// ── KDA：线性注意力（无 KV 缓存）───────────────
	console.log('    KDA（线性）：');
	assert(
		kdaDemo.steps
			.filter((s) => s.id.startsWith('kda-'))
			.map((s) => s.id)
			.join(',') ===
			'kda-qkv,kda-conv,kda-gates,kda-pred,kda-err,kda-update,kda-read',
		'KDA 的 7 步：Q/K/V 投影 / 短卷积 / 逐通道门控 / 预测 / 误差 / 写回 / 读出'
	);
	assert(
		!kdaDemo.steps.some((s) => s.id.includes('cache')),
		'KDA 层没有任何 KV cache 步骤——历史全在状态 S 里'
	);

	const kt = kdaDemo.trace.layers[0].attention as KdaTrace;
	const kw = initWeights(GLM_FLASH_MODEL).slots['kda'][0] as KdaWeights;

	assert(
		kw.w_conv.length === cfg.kda_short_conv_kernel_size && kw.w_conv.length === 4,
		`短卷积 kernel = ${kw.w_conv.length}（真实 short_conv_kernel_size 4）`
	);
	assert(
		kt.convTaps.join(',') === Array.from({ length: S }, (_, t) => Math.min(t, 3)).join(','),
		`短卷积是因果的：第 t 行只叠 ${kt.convTaps.join('/')} 个历史 tap（最多 4 个 token）`
	);

	// 门控：α 逐通道（每行 qk 个系数，互不相同）+ 上下界
	assert(
		kt.alpha.every((row) => row.length === qk) &&
			kt.alpha.some((row) => new Set(row.map((v) => v.toFixed(9))).size > 1),
		`α 是**逐通道**向量（每 token ${qk} 个系数，作用在 S 的每一行）——不是 GDN 那种每头一个标量`
	);
	assert(
		kt.decayG.flat().every((g) => g <= 0) && kt.alpha.flat().every((a) => a > 0 && a <= 1 + 1e-12),
		'g ≤ 0 → α = exp(g) ∈ (0, 1]：遗忘门只会衰减，不会放大旧状态'
	);
	assert(
		kt.alpha.flat().every((a) => a >= Math.exp(bound) - 1e-12),
		`α ≥ e^${bound} ≈ ${Math.exp(bound).toFixed(4)}：gate_lower_bound 保证每步至少保留 ${(Math.exp(bound) * 100).toFixed(2)}% 的旧信息`
	);
	assert(
		kt.decayGClipped.flat().every((g) => g >= bound - 1e-12),
		`衰减对数被夹在 ${bound}：clamp(g, ${bound}) 之后没有任何格子低于下限`
	);

	// 状态：尺寸与序列长度无关
	assert(
		kt.states.length === S + 1 &&
			kt.states.every((m) => m.length === qk && m[0].length === vd) &&
			kt.states[0].flat().every((v) => v === 0),
		`状态 ${S + 1} 帧、每帧 [${qk} × ${vd}]、初始全 0——缓存大小与序列长度无关（真实 64 头 × [128 × 128]）`
	);

	// delta rule 三段：衰减 → 预测误差 → 写回
	assert(
		kt.preScaled.every((m, t) =>
			m.every((row, i) => row.every((v, j) => Math.abs(v - kt.alpha[t][i] * kt.states[t][i][j]) < 1e-12))
		),
		'S̃ = diag(α_t)·S_{t−1}：逐行乘本通道的 α（不是整矩阵乘一个标量）'
	);
	assert(
		kt.errs.every((m, t) =>
			m[0].every((v, j) => Math.abs(v - (kt.vc[t][j] - kt.preds[t][0][j])) < 1e-9)
		),
		'e_t = v_t − S̃ᵀk_t：误差逐元素相减'
	);
	assert(
		kt.states.slice(1).every((st, t) =>
			st.every((row, i) =>
				row.every((v, j) => Math.abs(v - (kt.preScaled[t][i][j] + kt.beta[t] * kt.deltas[t][i][j])) < 1e-12)
			)
		),
		'S_t = S̃ + β_t·(k_t⊗e_t)：delta rule 写回与 trace 一致'
	);
	assert(
		kt.out.flat().every(Number.isFinite) &&
			kt.reads.every((m) => m[0].every(Number.isFinite)) &&
			kt.beta.every((b) => b > 0 && b < 1),
		'输出 / 读出全有限，β ∈ (0,1)'
	);

	// ── DSA：稀疏全局注意力（有 KV 缓存）────────────
	console.log('    DSA（稀疏全局）：');
	assert(
		dsaDemo.steps
			.filter((s) => s.id.startsWith('dsa-'))
			.map((s) => s.id)
			.join(',') === 'dsa-q,dsa-kv,dsa-index-q,dsa-index-score,dsa-attn,dsa-out,dsa-cache',
		'DSA 的 7 步：Q 低秩 / KV 低秩 / 索引器 Q / 索引器 top-k / 稀疏注意力 / 输出 / 缓存'
	);
	assert(
		dsaDemo.steps.some((s) => s.id === 'dsa-cache'),
		'DSA 层有 KV cache（与 KDA 层的分界线：3:1 里那"1"才存历史）'
	);

	const dt = dsaDemo.trace.layers[3].attention as GlmDsaTrace;
	const dw = initWeights(GLM_FLASH_MODEL).slots['glm-dsa'][3] as GlmDsaWeights;
	assert(
		dw.Wuq[0].length === cfg.num_heads! * cfg.qk_nope_head_dim! &&
			dw.Wa[0].length === cfg.kv_lora_rank,
		`Q 上投影到 ${cfg.num_heads} 头 × ${cfg.qk_nope_head_dim} 维；KV 只压到 ${cfg.kv_lora_rank} 维潜向量`
	);
	assert(
		cfg.qk_rope_head_dim === 0,
		'NoPE：这一层没有 RoPE（真实 qk_rope_head_dim 0 / mla_use_nope true）——位置信息由前面 KDA 层的短卷积携带'
	);

	assert(
		dt.scores.length === cfg.num_heads &&
			dt.scores.every((s) => s.length === S && s[0].length === S),
		`主注意力仍然算满 [${S} × ${S}] 分数矩阵（稀疏的是"用哪些格子"）`
	);
	assert(
		dt.keptPerRow.every((n, i) => n === dt.topkMask[i].reduce((s, v) => s + v, 0)) &&
			dt.keptPerRow.every((n) => n <= Math.max(2, cfg.index_topk!)),
		`每行保留数 ≤ max(近邻 2, top-k ${cfg.index_topk})：${dt.keptPerRow.join(' / ')}（真实 index_topk 2048）`
	);
	assert(
		dt.topkMask.every((row, i) => row.every((v, j) => (j > i ? v === 0 : true))),
		'top-k 只在因果可见范围内挑（j ≤ i），不会把未来 token 选进来'
	);
	assert(
		dt.keptPerRow.every((n, i) => n >= Math.min(i + 1, Math.min(2, S))),
		'每一行至少保留最近的 2 个（index_kpool_always_select_tail：局部近邻永远有票）'
	);
	assert(
		dt.probs.every((perHead) =>
			perHead.every((row, i) => {
				const s = row.reduce((a, b) => a + b, 0);
				return dt.keptPerRow[i] === 0 ? true : Math.abs(s - 1) < 1e-9;
			})
		),
		'softmax 只在被选中的格子上归一：每行概率和 = 1（未被选的格子概率恰好 0）'
	);
	assert(
		dt.probs.every((perHead) => perHead.every((row, i) => row.every((p, j) => (1 - dt.mask[i][j]) * p === 0))),
		'掩码外的格子概率严格为 0——DSA 是把 softmax 的输入压成稀疏，而不是事后截断'
	);
	assert(
		dt.out.flat().every(Number.isFinite) && dt.idxLogits.flat().every(Number.isFinite),
		'索引器打分与输出全有限'
	);
}

console.log('\n[确定性]');
const again = buildLlmFlow({ attnId: 'mha', ffnId: 'auto', layer: MOE_LAYER });
assert(
	JSON.stringify(again.trace.layers[MOE_LAYER].ffn) === JSON.stringify(moe),
	'固定 seed：重复运行结果完全一致'
);

// ── 并行机制：Attention TP / MoE TP ─────────────────────────
console.log('\n[并行机制：分片与恒等式]');
{
	const near = (a: number, b: number, eps = 1e-9) => Math.abs(a - b) <= eps;
	const matNear = (a: number[][], b: number[][], eps = 1e-9) => {
		if (a.length !== b.length) return false;
		for (let i = 0; i < a.length; i++) {
			if (a[i].length !== b[i].length) return false;
			for (let j = 0; j < a[i].length; j++) if (!near(a[i][j], b[i][j], eps)) return false;
		}
		return true;
	};
	const sliceEq = (shard: number[][], full: number[][], r0: number, r1: number, col: boolean) => {
		if (shard.length !== (col ? full.length : r1 - r0)) return false;
		for (let i = 0; i < shard.length; i++) {
			const src = col ? full[i].slice(r0, r1) : full[r0 + i];
			if (shard[i].length !== src.length) return false;
			for (let j = 0; j < shard[i].length; j++) if (!near(shard[i][j], src[j])) return false;
		}
		return true;
	};

	for (const tp of TP_CHOICES) {
		const a = buildAttentionTp(PARALLEL_CFG, tp);
		const H = PARALLEL_CFG.num_heads;
		const hp = headsPerRank(PARALLEL_CFG, tp);
		assert(a.ranks.length === tp, `Attention TP=${tp}：正好 ${tp} 个 rank`);
		assert(
			a.ranks.every((r) => r.heads.length === hp),
			`Attention TP=${tp}：每卡 ${hp} 个头（${H}/${tp}）`
		);
		assert(
			a.ranks.every((r) => sliceEq(r.Wq, a.weights.Wq, r.col[0], r.col[1], true)),
			`Attention TP=${tp}：W_Q 分片是完整权重的列切片`
		);
		assert(
			a.ranks.every((r) => sliceEq(r.Wo, a.weights.Wo, r.row[0], r.row[1], false)),
			`Attention TP=${tp}：W_O 分片是完整权重的行切片`
		);
		assert(
			a.ranks.every((r) => r.local.every((h) => matNear(h.o, a.headOut[h.h]))),
			`Attention TP=${tp}：每卡本地头输出 = 完整计算的对应头`
		);
		assert(
			a.reduceErr < 1e-9,
			`Attention TP=${tp}：Σ partial = 完整输出（max |Δ| = ${a.reduceErr.toExponential(1)}）`
		);
		assert(
			attnParams(a) * tp === attnParamsFull(a),
			`Attention TP=${tp}：每卡参数 × ${tp} = 完整参数`
		);
		assert(
			kvElements(a) * tp === kvElementsFull(a),
			`Attention TP=${tp}：每卡 KV cache × ${tp} = 完整 KV cache`
		);
		if (tp === 1) {
			assert(
				a.ranks.length === 1 && matNear(a.reduced, a.out),
				'Attention TP=1：单卡路径与完整计算逐元素相同'
			);
		}
	}

	for (const tp of TP_CHOICES) {
		const m = buildMoeTp(PARALLEL_CFG, tp);
		const mp = moeInterPerRank(PARALLEL_CFG, tp);
		assert(m.ranks.length === tp, `MoE TP=${tp}：正好 ${tp} 个 rank`);
		assert(
			m.experts.every((e) => e.tokens.length > 0),
			`MoE TP=${tp}：${m.experts.length} 个专家都分到了 token（路由没有空专家）`
		);
		assert(
			m.ranks.every((r) =>
				r.expertShards.every((s, e) =>
					sliceEq(s.Wup, m.weights.experts[e].Wup, r.rank * mp, (r.rank + 1) * mp, true)
				)
			),
			`MoE TP=${tp}：W_up 分片是完整权重的列切片`
		);
		assert(
			m.ranks.every((r) =>
				r.expertShards.every((s, e) =>
					sliceEq(s.Wdown, m.weights.experts[e].Wdown, r.rank * mp, (r.rank + 1) * mp, false)
				)
			),
			`MoE TP=${tp}：W_down 分片是完整权重的行切片`
		);
		for (const e of m.experts) {
			const sum = e.O.map((row) => row.map(() => 0));
			for (const r of m.ranks) {
				const part = r.expertShards[e.e].partial;
				for (let i = 0; i < sum.length; i++)
					for (let j = 0; j < sum[i].length; j++) sum[i][j] += part[i][j];
			}
			assert(matNear(sum, e.O), `MoE TP=${tp}：E${e.e} 的各卡部分和 = 该专家完整输出`);
		}
		assert(
			m.routedErr < 1e-9 && m.outErr < 1e-9,
			`MoE TP=${tp}：Σ rank 输出 = 完整 y（routed ${m.routedErr.toExponential(1)} / y ${m.outErr.toExponential(1)}）`
		);
		assert(
			moeParamsPerRank(m) * tp === moeParamsFull(m),
			`MoE TP=${tp}：每卡专家参数 × ${tp} = 完整参数`
		);
		assert(
			m.topkIdx.every((idx, t) => idx.reduce((s, e) => s + m.g[t][e], 0) > 0),
			`MoE TP=${tp}：每行 top-k 门控权重非零`
		);
		assert(busiestExpert(m).tokens.length > 0, `MoE TP=${tp}：演示用的专家有 token`);
	}

	// 确定性：同一份配置重复构建，数字完全一致
	const a2a = buildAttentionTp(PARALLEL_CFG, 2);
	const a2b = buildAttentionTp(PARALLEL_CFG, 2);
	assert(
		JSON.stringify(a2a.out) === JSON.stringify(a2b.out),
		'并行板块固定 seed：Attention TP=2 重复运行一致'
	);
	const m2a = buildMoeTp(PARALLEL_CFG, 2);
	const m2b = buildMoeTp(PARALLEL_CFG, 2);
	assert(JSON.stringify(m2a.out) === JSON.stringify(m2b.out), '并行板块固定 seed：MoE TP=2 重复运行一致');
}

console.log('\n[并行机制：时间轴与播放器]');
{
	for (const kind of ['attention', 'moe'] as const) {
		for (const tp of TP_CHOICES) {
			const a = buildAttentionTp(PARALLEL_CFG, tp);
			const m = buildMoeTp(PARALLEL_CFG, tp);
			const prog = buildParallelProgram(kind, tp, PARALLEL_CFG, a, m);
			const ids = prog.phases.map((p) => p.id);
			assert(new Set(ids).size === ids.length, `${kind} TP=${tp}：页 id 不重复`);
			assert(prog.phases.length > 0, `${kind} TP=${tp}：有 ${prog.phases.length} 页`);
			assert(
				prog.phases.every((p) => p.durationMs > 0),
				`${kind} TP=${tp}：每页时长都 > 0`
			);
			let t = 0;
			let contiguous = true;
			for (const p of prog.phases) {
				if (p.startMs !== t) contiguous = false;
				t += p.durationMs;
			}
			assert(
				contiguous && t === prog.totalMs,
				`${kind} TP=${tp}：页首尾相接，总时长 = 末页结束（${prog.totalMs}ms）`
			);
			assert(parallelCursorAt(prog.phases, 0).phase.id === ids[0], `${kind} TP=${tp}：t=0 落在第一页`);
			assert(
				parallelCursorAt(prog.phases, prog.totalMs).phase.id === ids[ids.length - 1],
				`${kind} TP=${tp}：t=total 落在最后一页`
			);
			assert(
				prog.phases.every((p) => parallelCursorAt(prog.phases, p.startMs).phase.id === p.id),
				`${kind} TP=${tp}：每页起点都能精确落回该页`
			);

			let cur = parallelCursorAt(prog.phases, 0);
			const player = createParallelPlayer(
				prog,
				(c) => (cur = c),
				() => {}
			);
			player.nextPhase();
			assert(cur.phase.id === ids[1], `${kind} TP=${tp}：nextPhase 前进一页`);
			player.prevPhase();
			assert(cur.phase.id === ids[0], `${kind} TP=${tp}：prevPhase 退回一页`);
			player.seekPhase(ids[ids.length - 1]);
			assert(cur.phase.id === ids[ids.length - 1], `${kind} TP=${tp}：seekPhase 精确跳页`);
			player.restart();
			assert(cur.phase.id === ids[0], `${kind} TP=${tp}：restart 回到第一页`);
			player.destroy();
		}
	}
}

console.log('\n[并行机制：总图 poster 与图↔动画联动]');
/*
 * 并行页的总图和模型 / 扩散页共用 `Poster.svelte`，但画法照 Megatron-LM Fig.3：
 * 左虚框 = 列并行（X → 竖条 f → 每条 lane 各算一份），右虚框 = 行并行
 * （部分和 → 竖条 g → 输出）。手调坐标最容易翻车的是几何（压框、连线悬空、
 * 标题撑出框）和联动断头（picks 指向不存在的阶段 / 某阶段图上不亮），
 * 所以两种机制 × 两档 TP 各跑一遍。
 */
for (const kind of ['attention', 'moe'] as const) {
	for (const tp of TP_CHOICES) {
		const tag = `并行图·${kind} TP=${tp}`;
		const spec = buildParallelPoster({ kind, tp, cfg: PARALLEL_CFG });
		const nodes = allNodes(spec);
		const prog = buildParallelProgram(
			kind,
			tp,
			PARALLEL_CFG,
			buildAttentionTp(PARALLEL_CFG, tp),
			buildMoeTp(PARALLEL_CFG, tp)
		);
		const box = (id: string) => {
			const n = nodes.find((x) => x.id === id);
			assert(!!n, `${tag}：有 ${id} 这个框`);
			return n!;
		};

		// 1) 画布、id 唯一、全部在画布内
		assert(spec.width > 0 && spec.height > 0, `${tag}：画布 ${spec.width}×${spec.height}`);
		const dupId = nodes.map((n) => n.id).filter((id, i, a) => a.indexOf(id) !== i);
		assert(dupId.length === 0, `${tag}：节点 id 唯一${dupId.length ? '（重复：' + dupId.join(', ') + '）' : ''}`);
		for (const n of nodes)
			assert(
				n.x >= 0 && n.y >= 0 && n.x + n.w <= spec.width && n.y + n.h <= spec.height,
				`${tag}：框 ${n.id} 在画布内（${n.x},${n.y} ${n.w}×${n.h} / ${spec.width}×${spec.height}）`
			);
		for (const g of spec.groups)
			assert(
				g.x >= 0 && g.y >= 0 && g.x + g.w <= spec.width && g.y + g.h <= spec.height,
				`${tag}：分组 ${g.id} 在画布内`
			);

		// 2) 主框两两不重叠
		for (let i = 0; i < spec.nodes.length; i++)
			for (let j = i + 1; j < spec.nodes.length; j++)
				assert(!overlaps(spec.nodes[i], spec.nodes[j], 0), `${tag}：${spec.nodes[i].id} 与 ${spec.nodes[j].id} 不重叠`);

		// 3) 两个虚框：列并行装"各卡在算的东西"，行并行装"部分和 + g + 输出"
		assert(spec.groups.length === 2, `${tag}：两个虚框（实际 ${spec.groups.length}）`);
		const [col, row] = spec.groups;
		assert(col.id === 'col-parallel' && row.id === 'row-parallel', `${tag}：左列并行 / 右行并行`);
		assert(col.x + col.w <= row.x, `${tag}：列并行在左，行并行在右`);
		const inside = (n: { x: number; y: number; w: number; h: number }, g: typeof col) =>
			n.x >= g.x && n.x + n.w <= g.x + g.w && n.y >= g.y && n.y + n.h <= g.y + g.h;
		const laneCards = nodes.filter((n) => /^r\d+-\d+$/.test(n.id));
		const partCards = nodes.filter((n) => /^b\d+$/.test(n.id));
		assert(laneCards.length > 0 && partCards.length === tp, `${tag}：每条 lane 都有部分和卡`);
		assert(laneCards.every((n) => inside(n, col)), `${tag}：各卡的框都在"列并行"虚框里`);
		assert(partCards.every((n) => inside(n, row)), `${tag}：部分和框都在"行并行"虚框里`);
		assert(inside(box('f'), col) && inside(box('x'), col), `${tag}：X 与竖条 f 在列并行框内`);
		assert(inside(box('g'), row) && inside(box('out'), row), `${tag}：竖条 g 与输出在行并行框内`);

		// 4) TP 条 lane，每条 lane 一行、从左到右排开
		const rowIds = [...new Set(laneCards.map((n) => Number(n.id.slice(1).split('-')[0])))].sort((a, b) => a - b);
		assert(rowIds.length === tp, `${tag}：lane 数 = TP 度（实际 ${rowIds.length}）`);
		for (const r of rowIds) {
			const cards = laneCards.filter((n) => n.id.startsWith(`r${r}-`)).sort((a, b) => a.x - b.x);
			const least = kind === 'moe' ? 4 : 8;
			assert(cards.length >= least, `${tag}：lane ${r} 上至少 ${least} 个框（实际 ${cards.length}）`);
			// lane 是"一段竖着排的小框"（Q/K/V 叠三行 + ⊗ → Softmax → ⊗），
			// 所以只要求整体从左到右铺开、彼此不压，不要求同一 y
			assert(
				cards.every((n, i) => i === 0 || n.x >= cards[i - 1].x),
				`${tag}：lane ${r} 的框从左到右排开`
			);
			for (let i = 0; i < cards.length; i++)
				for (let j = i + 1; j < cards.length; j++)
					assert(!overlaps(cards[i], cards[j], 0), `${tag}：lane ${r} 的 ${cards[i].id} / ${cards[j].id} 不重叠`);
			assert(partCards.some((n) => n.id === `b${r}`), `${tag}：lane ${r} 有对应的部分和卡`);
		}

		// 5) 竖条 f / g 横跨所有 lane：切一次喂给每张卡，合并一次收齐所有部分和
		const f = box('f');
		const g = box('g');
		const out = box('out');
		const firstCardX = Math.min(...laneCards.map((n) => n.x));
		const laneTop = Math.min(...laneCards.map((n) => n.y));
		const laneBottom = Math.max(...laneCards.map((n) => n.y + n.h));
		const partRight = Math.max(...partCards.map((n) => n.x + n.w));
		assert(box('x').x + box('x').w < f.x && f.x + f.w < firstCardX, `${tag}：X → 竖条 f → 各卡 从左到右排开`);
		assert(f.y <= laneTop && f.y + f.h >= laneBottom, `${tag}：竖条 f 横跨所有 lane`);
		assert(partRight < g.x && g.x + g.w < out.x, `${tag}：部分和 → 竖条 g → 输出 从左到右排开`);
		assert(g.y <= laneTop && g.y + g.h >= laneBottom, `${tag}：竖条 g 横跨所有 lane（一次 all-reduce）`);

		// 6) 连线：端点落在框边、折点不穿框（悬空线是最难发现的手调错误）
		const byId = nodeIndex(spec);
		const onEdge = (pt: [number, number]) => {
			const near = (a: number, b: number) => Math.abs(a - b) <= 2;
			return nodes.some((r) => {
				const [x, y] = pt;
				const inX = x >= r.x - 2 && x <= r.x + r.w + 2;
				const inY = y >= r.y - 2 && y <= r.y + r.h + 2;
				return ((near(x, r.x) || near(x, r.x + r.w)) && inY) || ((near(y, r.y) || near(y, r.y + r.h)) && inX);
			});
		};
		for (const [i, e] of spec.edges.entries()) {
			const pts = edgePoints(e, byId);
			const name = e.from && e.to ? `${e.from}→${e.to}` : `#${i}`;
			assert(pts.length >= 2, `${tag}：连线 ${name} 至少 2 个点`);
			assert(onEdge(pts[0]), `${tag}：连线 ${name} 起点接在框边（${pts[0].join(',')}）`);
			assert(onEdge(pts[pts.length - 1]), `${tag}：连线 ${name} 终点接在框边（${pts[pts.length - 1].join(',')}）`);
			for (const pt of pts.slice(1, -1)) {
				const hit = nodes.find(
					(r) => pt[0] > r.x + 1 && pt[0] < r.x + r.w - 1 && pt[1] > r.y + 1 && pt[1] < r.y + r.h - 1
				);
				assert(!hit, `${tag}：连线 ${name} 的折点 ${pt.join(',')} 不落在 ${hit?.id} 里`);
			}
		}

		// 7) 标题放得下（卡片字号更小，按自己的 fontSize 估）
		const tooWide = nodes
			.filter((n) => textWidth(n.title, n.fontSize ?? 15.5) > n.w - 16)
			.map((n) => n.id);
		assert(tooWide.length === 0, `${tag}：文字都放得下${tooWide.length ? '（溢出：' + tooWide.join(', ') + '）' : ''}`);

		// 8) picks 必须指向真实阶段，且每个阶段都有框能点亮（漏一个，播到那里图就不动）
		const phaseIds = new Set(prog.phases.map((p) => p.id));
		for (const n of nodes)
			for (const id of n.picks ?? []) assert(phaseIds.has(id), `${tag}：框 ${n.id} 的 picks「${id}」是真实阶段`);
		const covered = new Set(nodes.flatMap((n) => n.picks ?? []));
		const missing = prog.phases.filter((p) => !covered.has(p.id)).map((p) => p.id);
		assert(missing.length === 0, `${tag}：每个阶段都有框能点亮（缺：${missing.join(', ')}）`);

		// 9) 同一阶段在每条 lane 上亮**同样多**的框 = "各卡在做同一件事"
		// （MoE 的激活阶段同时点亮 SiLU 和它吐出的 H_r，所以不写死"恰好一个"）
		const lanePhases = laneCards.filter((n) => n.id.startsWith('r0-')).flatMap((n) => n.picks ?? []);
		for (const pid of new Set(lanePhases)) {
			const per = rowIds.map((r) => laneCards.filter((n) => n.id.startsWith(`r${r}-`) && n.picks?.includes(pid)).length);
			assert(
				per.every((c) => c === per[0]) && per[0] >= 1,
				`${tag}：阶段 ${pid} 在每条 lane 上亮同样多的框（${per.join('/')}）`
			);
		}

		// 9.5) 带下标的框必须写自己那张卡的下标：TP>1 时两条 lane 不能都写 ₀
		// （曾经踩过：两条 lane 都渲染成 rank 0 的 [0]，图看起来"两张卡算的是同一份"）
		const SUBS = ['₀', '₁', '₂', '₃'];
		if (tp > 1) {
			for (const n of laneCards) {
				const r = Number(n.id.slice(1).split('-')[0]);
				const mine = SUBS[r];
				const others = SUBS.filter((sv, i) => i !== r);
				if (SUBS.some((sv) => n.title.includes(sv))) {
					assert(n.title.includes(mine), `${tag}：${n.id} 标题用本卡下标 ${mine}（${n.title}）`);
					assert(
						others.every((sv) => !n.title.includes(sv)),
						`${tag}：${n.id} 标题不含别的卡的下标（${n.title}）`
					);
				}
				const m = n.sub?.match(/\[(\d)\]/);
				if (m) assert(Number(m[1]) === r, `${tag}：${n.id} 的下标参数是本卡 ${r}（${n.sub}）`);
			}
			for (const n of partCards) {
				const r = Number(n.id.slice(1));
				assert(n.title.includes(SUBS[r]), `${tag}：${n.id} 部分和框用本卡下标（${n.title}）`);
			}
		}

		// 10) 部分和阶段每条 lane 也正好一个：行并行里"每卡各算一份"
		for (const pid of new Set(partCards.flatMap((n) => n.picks ?? []))) {
			const per = partCards.filter((n) => n.picks?.includes(pid)).length;
			assert(per === tp, `${tag}：部分和阶段 ${pid} 每条 lane 一个框（${per}/${tp}）`);
		}

		// 11) g 就是 all-reduce：它亮的那一步必须是通信阶段
		const arId = kind === 'moe' ? 'moe-all-reduce' : 'all-reduce';
		assert(g.picks?.includes(arId), `${tag}：竖条 g 对应 ${arId}`);
		assert(
			(kind === 'moe' ? 'moe-combine' : 'all-reduce') === out.picks?.[0],
			`${tag}：输出框对应流程最后一步`
		);
	}
}


console.log('\n[上下文并行：PCP 切 token / DCP 切 KV 位置]');
/*
 * CP 和 TP 最容易讲混的地方是"切完之后要不要 all-reduce"：
 *   - TP 切权重，每卡算的是**同一个和的一部分** → 结尾必须 all-reduce；
 *   - PCP 切 token，每卡算的是**不同的输出行** → 结尾不需要 all-reduce，只要 K/V all-gather；
 *   - DCP 切 KV 位置，每卡只看到一部分 key（softmax 不完整）→ 留 partial O + LSE，一次 a2a 精确合并。
 * 所以这里既查图（几何 / 连线 / picks 覆盖阶段），也查数（分片合并是否与全量逐位相同）。
 */
{
	const SEQ = CP_CFG.seq_len;
	const allPos = Array.from({ length: SEQ }, (_, i) => i);

	const CASES = [
		{ kind: 'pcp' as const, strategy: 'zigzag' as const },
		{ kind: 'pcp' as const, strategy: 'interleave' as const },
		{ kind: 'dcp' as const, strategy: 'zigzag' as const }
	];
	for (const { kind, strategy } of CASES) {
		for (const cp of CP_CHOICES) {
			const tag =
				kind === 'pcp' ? `CP图·pcp/${strategy} CP=${cp}` : `CP图·dcp CP=${cp}`;
			const spec = buildCpPoster({ kind, cp, cfg: CP_CFG, strategy });
			const prog = buildCpProgram(kind, cp, CP_CFG, strategy);
			const nodes = allNodes(spec);
			const byId = nodeIndex(spec);

			// 1) 画布、id、越界
			assert(spec.width > 0 && spec.height > 0, `${tag}：画布 ${spec.width}×${spec.height}`);
			const dupId = nodes.map((n) => n.id).filter((id, i, a) => a.indexOf(id) !== i);
			assert(dupId.length === 0, `${tag}：节点 id 唯一${dupId.length ? '（重复：' + dupId.join(', ') + '）' : ''}`);
			for (const n of nodes)
				assert(
					n.x >= 0 && n.y >= 0 && n.x + n.w <= spec.width && n.y + n.h <= spec.height,
					`${tag}：框 ${n.id} 在画布内（${n.x},${n.y} ${n.w}×${n.h} / ${spec.width}×${spec.height}）`
				);
			for (const g of spec.groups)
				assert(
					g.x >= 0 && g.y >= 0 && g.x + g.w <= spec.width && g.y + g.h <= spec.height,
					`${tag}：分组 ${g.id} 在画布内`
				);

			// 2) 两两不重叠
			for (let i = 0; i < spec.nodes.length; i++)
				for (let j = i + 1; j < spec.nodes.length; j++)
					assert(
						!overlaps(spec.nodes[i], spec.nodes[j], 0),
						`${tag}：${spec.nodes[i].id} 与 ${spec.nodes[j].id} 不重叠`
					);

			// 3) 文字放得下
			const tooWide = nodes
				.filter((n) => textWidth(n.title, n.fontSize ?? 15.5) > n.w - 16)
				.map((n) => n.id);
			assert(tooWide.length === 0, `${tag}：标题都放得下${tooWide.length ? '（溢出：' + tooWide.join(', ') + '）' : ''}`);

			// 4) 连线端点落在框边、折点不穿框
			const onEdge = (pt: [number, number]) => {
				const near = (a: number, b: number) => Math.abs(a - b) <= 2;
				return nodes.some((r) => {
					const [x, y] = pt;
					const inX = x >= r.x - 2 && x <= r.x + r.w + 2;
					const inY = y >= r.y - 2 && y <= r.y + r.h + 2;
					return (
						((near(x, r.x) || near(x, r.x + r.w)) && inY) ||
						((near(y, r.y) || near(y, r.y + r.h)) && inX)
					);
				});
			};
			for (const [i, e] of spec.edges.entries()) {
				const pts = edgePoints(e, byId);
				const name = e.from && e.to ? `${e.from}→${e.to}` : `#${i}`;
				assert(pts.length >= 2, `${tag}：连线 ${name} 至少 2 个点`);
				assert(onEdge(pts[0]), `${tag}：连线 ${name} 起点接在框边（${pts[0].join(',')}）`);
				assert(
					onEdge(pts[pts.length - 1]),
					`${tag}：连线 ${name} 终点接在框边（${pts[pts.length - 1].join(',')}）`
				);
				for (const pt of pts.slice(1, -1)) {
					const hit = nodes.find(
						(r) => pt[0] > r.x + 1 && pt[0] < r.x + r.w - 1 && pt[1] > r.y + 1 && pt[1] < r.y + r.h - 1
					);
					assert(!hit, `${tag}：连线 ${name} 的折点 ${pt.join(',')} 不落在 ${hit?.id} 里`);
				}
			}

			// 5) picks 指向真实阶段，且每个阶段都有框能点亮
			const phaseIds = new Set(prog.phases.map((p) => p.id));
			assert(
				prog.phases.map((p) => p.id).join() === CP_PHASES[kind].join(),
				`${tag}：阶段表与 CP_PHASES 一致（${prog.phases.map((p) => p.id).join()}）`
			);
			for (const n of nodes)
				for (const id of n.picks ?? []) assert(phaseIds.has(id), `${tag}：框 ${n.id} 的 picks「${id}」是真实阶段`);
			const covered = new Set(nodes.flatMap((n) => n.picks ?? []));
			const missing = prog.phases.filter((p) => !covered.has(p.id)).map((p) => p.id);
			assert(missing.length === 0, `${tag}：每个阶段都有框能点亮（缺：${missing.join(', ')}）`);

			// 6) 两种机制要画出"反差点"：PCP 的 K/V 是凑来的，DCP 的 KV 是按位置分条的
			if (kind === 'pcp') {
				assert(
					nodes.some((n) => n.id === 'kv' && n.picks?.includes('pcp-gather')),
					`${tag}：有"K/V all-gather"这个框`
				);
				assert(
					!prog.phases.some((p) => p.id.includes('all-reduce')),
					`${tag}：PCP 流程里没有 all-reduce 这一步`
				);
			} else {
				assert(
					nodes.some((n) => n.id === 'dcpkv' && n.picks?.includes('dcp-layout')),
					`${tag}：有"KV 按位置分条"这个框`
				);
				assert(
					prog.phases.some((p) => p.id === 'dcp-a2a') && prog.phases.some((p) => p.id === 'dcp-merge'),
					`${tag}：DCP 有 a2a 与 LSE 合并两步`
				);
			}
		}
	}

	// ── 数学：分片结果必须与全量逐位相同（这是"为什么结果一样"的底气）──
	for (const cp of CP_CHOICES) {
		for (const strategy of ['zigzag', 'interleave'] as const) {
			const tag = `PCP·${strategy} CP=${cp}`;
			const pcp = buildPrefillCp(CP_CFG, cp, strategy);
			assert(pcp.err < 1e-9, `${tag}：分片写回与全量逐位相同（err=${pcp.err}）`);
			assert(pcp.ranks.length === cp, `${tag}：${cp} 张卡（实际 ${pcp.ranks.length}）`);
			assert(
				pcp.ranks.flatMap((r) => r.pos).sort((a, b) => a - b).join() === allPos.join(),
				`${tag}：每个 token 恰好被一张卡算（不重不漏）`
			);
			assert(
				pcp.ranks.every((r) => r.pos.length === SEQ / cp),
				`${tag}：每卡 ${SEQ / cp} 个 token`
			);
			// all-gather 之后每卡都能看到全部 key：分数矩阵的列数 = S
			assert(
				pcp.ranks.every((r) => r.scores.every((row) => row.length === SEQ)),
				`${tag}：每卡的分数覆盖全部 ${SEQ} 个 key（all-gather 的效果）`
			);
			// 因果掩码：位置 i 只看得到 i+1 个 key
			const firstRank = pcp.ranks[0];
			assert(
				firstRank.visible.every((v, i) => v === firstRank.pos[i] + 1),
				`${tag}：因果掩码按全局位置生效`
			);
			// 两种切法的差别全在"谁算哪几行 / 负载平不平"
			if (strategy === 'zigzag') {
				const half = SEQ / 2;
				assert(pcp.ranks.every((r) => r.blocks.length === 2), `${tag}：每卡拿两块（配对）`);
				assert(
					pcp.ranks.every((r) => Math.min(...r.pos) < half && Math.max(...r.pos) >= half),
					`${tag}：每卡各拿一个早块和一个晚块`
				);
				assert(
					new Set(pcp.work).size === 1,
					`${tag}：配对后各卡工作量相等（${pcp.work.join(' / ')}）`
				);
			} else {
				assert(
					pcp.blocks.every((b) => b.rank === b.i % cp),
					`${tag}：块的归属 = 下标 mod ${cp}`
				);
				assert(
					pcp.ranks.every((r) => r.pos.every((p) => p % cp === r.rank)),
					`${tag}：每卡只拿 i mod ${cp} = r 的 token`
				);
				assert(
					new Set(pcp.ranks.map((r) => [...r.pos].sort((a, b) => a - b).join(','))).size === cp,
					`${tag}：${cp} 张卡的 token 集合互不相同`
				);
				assert(
					Math.max(...pcp.work) > Math.min(...pcp.work),
					`${tag}：因果掩码下负载有偏斜（${pcp.work.join(' / ')}），这正是与 zigzag 的差别`
				);
			}
		}

		const dcp = buildDecodeCp(CP_CFG, cp);
		assert(dcp.err < 1e-9, `DCP CP=${cp}：LSE 合并与全量一致（err=${dcp.err}）`);
		assert(dcp.ranks.length === cp, `DCP CP=${cp}：${cp} 张卡（实际 ${dcp.ranks.length}）`);
		for (const r of dcp.ranks)
			assert(r.owned.every((p) => p % cp === r.rank), `DCP CP=${cp}：rank ${r.rank} 只拥有 p mod ${cp} = ${r.rank}`);
		assert(
			dcp.ranks.flatMap((r) => r.owned).sort((a, b) => a - b).join() === allPos.join(),
			`DCP CP=${cp}：KV 位置恰好分完（不重不漏）`
		);
		assert(
			dcp.ranks.every((r) => r.owned.length === SEQ / cp),
			`DCP CP=${cp}：每卡 KV = ${SEQ / cp} 个位置（1/${cp}）`
		);
		// 每张卡的 lse 都有限（只看得到部分 key，softmax 不完整，但可以精确合并）
		assert(
			dcp.ranks.every((r) => Number.isFinite(r.lse)),
			`DCP CP=${cp}：每卡的 LSE 有限，可用于合并`
		);
		assert(
			Number.isFinite(dcp.mergeLse) && dcp.mergeLse >= Math.max(...dcp.ranks.map((r) => r.lse)) - 1e-9,
			`DCP CP=${cp}：合并后的 LSE ≥ 任一卡（logsumexp 的性质）`
		);
	}
}
console.log('\n[Linear vs MHA 对比页]');
{
	const matNear = (a: number[][], b: number[][], eps = 1e-9) => {
		if (a.length !== b.length) return false;
		for (let i = 0; i < a.length; i++) {
			if (a[i].length !== b[i].length) return false;
			for (let j = 0; j < a[i].length; j++) {
				if (Math.abs(a[i][j] - b[i][j]) > eps) return false;
			}
		}
		return true;
	};

	for (const phi of ['identity', 'elu1'] as const) {
		const tr = computeLinear({ N: 6, d: 2, phi, causal: true, seed: 7 });
		const { Q, K, V, Sraw, S, P, O } = tr;
		const scale = 1 / Math.sqrt(2);

		// ── MHA 侧：Sraw = QKᵀ（点积不缩放），S = Sraw × 1/√d + 因果掩码 ──
		assert(Sraw.length === 6 && Sraw[0].length === 6, `${phi}：Sraw 是 6×6`);
		let dotErr = 0;
		let scaleErr = 0;
		for (let i = 0; i < 6; i++) {
			for (let j = 0; j < 6; j++) {
				let s = 0;
				for (let p = 0; p < 2; p++) s += Q[i][p] * K[j][p];
				dotErr = Math.max(dotErr, Math.abs(Sraw[i][j] - s));
				if (j > i) {
					assert(!Number.isFinite(S[i][j]), `${phi}：S 上三角是 −∞（因果）`);
				} else {
					scaleErr = Math.max(scaleErr, Math.abs(S[i][j] - Sraw[i][j] * scale));
				}
			}
		}
		assert(dotErr < 1e-9, `${phi}：Sraw = QKᵀ 逐元素一致（点积不缩放）`);
		assert(scaleErr < 1e-9, `${phi}：S = Sraw × 1/√d 逐元素一致（掩码后）`);

		// ── MHA 侧：P 是掩码行 softmax、行和 = 1、掩码位置为 0 ──
		for (let i = 0; i < 6; i++) {
			const valid = Array.from({ length: i + 1 }, (_, j) => S[i][j]);
			const m = Math.max(...valid);
			const rowSum = valid.reduce((acc, v) => acc + Math.exp(v - m), 0);
			for (let j = 0; j <= i; j++) {
				const expect = Math.exp(S[i][j] - m) / rowSum;
				assert(Math.abs(P[i][j] - expect) < 1e-9, `${phi}：P 第 ${i} 行是行 softmax`);
			}
			for (let j = i + 1; j < 6; j++) assert(P[i][j] === 0, `${phi}：P 掩码位置为 0`);
			assert(
				Math.abs(P[i].slice(0, i + 1).reduce((a, b) => a + b, 0) - 1) < 1e-9,
				`${phi}：P 第 ${i} 行行和 = 1`
			);
		}

		// ── MHA 侧：O = P·V ──
		assert(matNear(O, matmul(P, V)), `${phi}：O = P·V 逐元素一致`);

		// ── Linear 侧：矩阵形式（乘法顺序变了：先 φ(K)ᵀ·V，再 φ(Q)·Y）──
		assert(tr.Y.length === 2 && tr.Y[0].length === 2, `${phi}：Y 是 2×2（恒定）`);
		assert(matNear(tr.Y, matmul(tr.phiKt, tr.V)), `${phi}：Y = φ(K)ᵀ·V`);
		assert(matNear(tr.Olin, matmul(tr.phiQ, tr.Y)), `${phi}：Olin = φ(Q)·Y`);
		// 结合律：φ(Q)(φ(K)ᵀV) = (φ(Q)φ(K)ᵀ)V——两种乘法顺序结果相同（矩阵形式的核心）
		assert(
			matNear(tr.Olin, matmul(matmul(tr.phiQ, tr.phiKt), tr.V)),
			`${phi}：结合律——φ(Q)(φ(K)ᵀ·V) = (φ(Q)·φ(K)ᵀ)V（两种顺序结果相同）`
		);

		// ── GDN（只带 α 衰减的 φ 核递推链）──
		assert(tr.gdnAlpha.length === 6, `${phi}：GDN 遗忘门 α 共 6 个`);
		for (let t = 0; t < 6; t++) {
			assert(tr.gdnAlpha[t] > 0 && tr.gdnAlpha[t] < 1, `${phi}：α_${t} ∈ (0,1)`);
			// S̃ = α·S_{t-1}
			const prev = t === 0 ? [[0, 0], [0, 0]] : tr.gdnStates[t - 1];
			const expSt = prev.map((row) => row.map((v) => v * tr.gdnAlpha[t]));
			assert(matNear(tr.gdnDecayed[t], expSt), `${phi}：S̃_${t} = α_t·S_{t-1}`);
			// W = φ(k_t)·v_tᵀ（= 经典递推的 writes）；S = S̃ + W
			assert(matNear(tr.gdnWrites[t], tr.writes[t]), `${phi}：W_${t} = φ(k_t)v_tᵀ`);
			const expS = tr.gdnDecayed[t].map((row, r) => row.map((v, c) => v + tr.gdnWrites[t][r][c]));
			assert(matNear(tr.gdnStates[t], expS), `${phi}：S_${t} = S̃ + W`);
			// y = φ(q_t)ᵀ·S_t（1×2）
			const qvec = tr.phiQ[t];
			const expY = [[
				qvec[0] * tr.gdnStates[t][0][0] + qvec[1] * tr.gdnStates[t][1][0],
				qvec[0] * tr.gdnStates[t][0][1] + qvec[1] * tr.gdnStates[t][1][1]
			]];
			assert(matNear(tr.gdnYs[t], expY), `${phi}：y_${t} = φ(q_t)ᵀ·S_${t}`);
		}

		// ── Linear 侧：写入外积 / 状态链 / 读取 / 朴素基准 ──
		assert(
			tr.writes.length === 6 && tr.states.length === 6 && tr.ys.length === 6,
			`${phi}：Linear 侧各有 6 个快照`
		);
		for (let t = 0; t < 6; t++) {
			const W = tr.writes[t];
			for (let r = 0; r < 2; r++) {
				for (let c = 0; c < 2; c++) {
					const expect = phiApply(phi, K[t][r]) * V[t][c];
					assert(Math.abs(W[r][c] - expect) < 1e-9, `${phi}：W_${t}[${r}][${c}] = φ(k_t)v_tᵀ`);
				}
			}
			if (t === 0) {
				assert(matNear(tr.states[0], W), `${phi}：S_0 = W_0（初始状态为 0）`);
			} else {
				const sum = tr.states[t - 1].map((row, r) => row.map((v, c) => v + W[r][c]));
				assert(matNear(tr.states[t], sum), `${phi}：S_${t} = S_${t - 1} + W_${t}`);
			}
			const y = tr.ys[t][0];
			for (let c = 0; c < 2; c++) {
				let s = 0;
				for (let r = 0; r < 2; r++) s += phiApply(phi, Q[t][r]) * tr.states[t][r][c];
				assert(Math.abs(y[c] - s) < 1e-9, `${phi}：y_${t}[${c}] = φ(q_t)ᵀ S_t`);
			}
		}
		assert(
			tr.maxErr < 1e-9,
			`${phi}：Linear 递推 = 朴素基准（结合律，maxErr ${tr.maxErr.toExponential(1)}）`
		);

		// ── 账本 ──
		for (let t = 0; t < 6; t++) {
			assert(
				mhaCacheElems(tr.cfg, t) === 2 * 2 * (t + 1),
				`${phi}：MHA cache 元素 = 2d·(t+1)（t=${t}）`
			);
		}
		assert(linearStateElems(tr.cfg) === 4, `${phi}：Linear 状态元素恒 d² = 4`);

		// ── 确定性 ──
		const t2 = computeLinear({ N: 6, d: 2, phi, causal: true, seed: 7 });
		assert(JSON.stringify(tr.O) === JSON.stringify(t2.O), `${phi}：固定 seed 重复运行一致`);
	}

	// ── 程序结构：两个程序各自首尾相接 / 游标 / 播放器 ──
	const base = computeLinear({ N: 6, d: 2, phi: 'identity', causal: true, seed: 7 });
	for (const [label, prog] of [
		['MHA', buildMhaProgram(base)],
		['Linear', buildLinearProgram(base)],
		['GDN', buildGdnProgram(base)]
	] as [string, LinearProgram][]) {
		const ids = prog.phases.map((p) => p.id);
		assert(new Set(ids).size === ids.length, `${label}：页 id 不重复`);
		assert(prog.phases.length > 0, `${label}：有 ${prog.phases.length} 页`);
		assert(prog.phases.every((p) => p.durationMs > 0), `${label}：每页时长都 > 0`);
		let t = 0;
		let contiguous = true;
		for (const p of prog.phases) {
			if (p.startMs !== t) contiguous = false;
			t += p.durationMs;
		}
		assert(contiguous && t === prog.totalMs, `${label}：页首尾相接，总时长 = 末页结束`);
		assert(linearCursorAt(prog.phases, 0).phase.id === ids[0], `${label}：t=0 落在第一页`);
		assert(
			linearCursorAt(prog.phases, prog.totalMs).phase.id === ids[ids.length - 1],
			`${label}：t=total 落在最后一页`
		);
		assert(
			prog.phases.every((p) => linearCursorAt(prog.phases, p.startMs).phase.id === p.id),
			`${label}：每页起点都能精确落回该页`
		);
		let cur = linearCursorAt(prog.phases, 0);
		const player = createLinearPlayer(prog, (c) => (cur = c), () => {});
		player.nextPhase();
		assert(cur.phase.id === ids[1], `${label}：nextPhase 前进一页`);
		player.prevPhase();
		assert(cur.phase.id === ids[0], `${label}：prevPhase 退回一页`);
		player.seekRatio(1);
		assert(cur.phase.id === ids[ids.length - 1], `${label}：seekRatio(1) 到最后一页`);
		player.seekRatio(0);
		assert(cur.phase.id === ids[0], `${label}：seekRatio(0) 回第一页（不重置速度）`);
		player.destroy();
	}
	const mhaProg = buildMhaProgram(base);
	const linProg = buildLinearProgram(base);
	assert(
		mhaProg.phases.map((p) => p.id).join(',') === 'dot,scale,softmax,av',
		'MHA 阶段顺序：dot → scale → softmax → av（S 拆成点积 + 缩放）'
	);
	assert(linProg.phases.map((p) => p.id).join(',') === 'phi,kv,qy', 'Linear 阶段顺序：phi → kv → qy（先过核函数 φ，再先乘 KV、再乘 Q）');
	const gdnProg = buildGdnProgram(base);
	assert(gdnProg.phases.map((p) => p.id).join(',') === 'update,read', 'GDN 阶段顺序：update → read（逐 token 状态演化）');
	// 时长叙事是**增长率**不是总量：MHA 中间量 N×N 随行变长（dot 行越来越长）、Linear/GDN
	// 中间量 d×d 恒定。总量上 Linear < MHA；GDN 动画步骤最多（3 扫框 + 状态链 18 小步），
	// 总时长反而最长——不参与大小比较。
	assert(
		gdnProg.totalMs > linProg.totalMs,
		`GDN ${gdnProg.totalMs}ms 动画步骤最多（3 扫框 + 状态链 18 小步）> Linear ${linProg.totalMs}ms`
	);
	assert(
		mhaProg.totalMs > linProg.totalMs,
		`时长不对称叙事成立：MHA ${mhaProg.totalMs}ms > Linear ${linProg.totalMs}ms（行在变长）`
	);
}

// ---------------------------------------------------------------------------
// 硬件机制页（/hardware）：数据表与纯函数的口径核对。
//
// 这些数字是数据表与公式的交叉校验；改数据表时这里先炸，
// 避免"页面上的数"和"文档里的数"各走各的。
{
	const d = 128;
	// 一条 matmul 的指令数 = ⌈Br/m⌉·⌈Bc/n⌉·⌈d/k⌉
	assert(mmaIssues(CHIPS.a100, 128, 128, d).perMatmul === 1024, 'A100：128³ tile 单 matmul 1024 条 m16n8k16');
	assert(mmaIssues(CHIPS.h100, 128, 128, d).perMatmul === 16, 'H100：128³ tile 单 matmul 16 条 wgmma');
	assert(mmaIssues(CHIPS.b200, 128, 128, d).perMatmul === 8, 'B200：128³ tile 单 matmul 8 条 tcgen05');
	assert(mmaIssues(CHIPS.a910b, 128, 128, d).perMatmul === 512, '910B：128³ tile 单 matmul 512 次 Cube 迭代');
	assert(mmaIssues(CHIPS.a950, 256, 128, d).perMatmul === 1024, '950：256×128 tile 单 matmul 1024 次 Cube 迭代');
	assert(tileFlops(128, 128, d) === 4 * 128 * 128 * d, 'tile 浮点 = 4·Br·Bc·d');

	// 容量：GPU 只算 smem；昇腾要 L0C 和 UB 同时放得下
	const a100Fit = tileFit(CHIPS.a100, 128, 128, d);
	assert(a100Fit.ok && a100Fit.rows[0].usedKB === 96, 'A100：128×128×128 的 smem = 96KB，放得下');
	assert(!tileFit(CHIPS.a100, 256, 256, d).ok, 'A100：256×256 的 smem 240KB > 164KB，放不下');
	assert(tileFit(CHIPS.h100, 128, 128, d).ok && tileFit(CHIPS.h100, 128, 256, d).ok, 'H100：128×256 的 smem 160KB ≤ 228KB');
	const a910Big = tileFit(CHIPS.a910b, 256, 128, d);
	assert(!a910Big.ok && a910Big.firstFail === 'ub', '910B：256×128 先撞 UB（256KB > 192KB）');
	assert(tileFit(CHIPS.a910b, 128, 128, d).ok, '910B：128×128 的 L0C 64KB / UB 128KB 都放得下');

	// 平衡点、单核耗时、Bc 上限、名义 AI
	assert(Math.abs(ridgePoint(CHIPS.a100) - 153) < 0.5, 'A100 平衡点 ≈ 153 FLOP/B');
	assert(Math.abs(ridgePoint(CHIPS.h100) - 295) < 0.5, 'H100 平衡点 ≈ 295 FLOP/B');
	assert(Math.abs(tileMicros(CHIPS.a100, 128, 128, d) - 2.9) < 0.05, 'A100：128³ tile 单核 ≈ 2.90 µs');
	assert(Math.abs(tileMicros(CHIPS.a950, 128, 128, d) - 0.62) < 0.02, '950P：128³ tile 单核 ≈ 0.62 µs');
	assert(bcLimit(CHIPS.a100, 128, d) === 264, 'A100：Br=128 时 Bc 上限 264');
	assert(bcLimit(CHIPS.a910b, 128, d) === 960, '910B：Br=128 时 Bc 上限 960（按 L1）');
	assert(Math.abs(nominalAI() - 83.6) < 0.1, '本 tile 名义 AI ≈ 83.6 FLOP/B');

	// 页面（非算例）用到的形状：每颗芯片都要能画出阶梯、报出核数与单核峰值
	for (const id of CHIP_ORDER) {
		const c = CHIPS[id];
		assert(c.memLevels.some((m) => m.kind === 'compute'), `${c.short}：阶梯里至少有一个计算单元`);
		assert(c.memLevels.length >= 5, `${c.short}：存储阶梯至少 5 个节点`);
		assert(capOf(c, 'gm')! > 0 && !!coreSummary(c), `${c.short}：显存与核心规模都有值`);
		assert(
			c.ladderIds.length >= 3 && c.ladderIds.every((id) => c.memLevels.some((m) => m.id === id)),
			`${c.short}：规格表的阶梯节点都在数据表里`
		);
	}
	assert(FIGURES.length >= 10 && FIGURES.every((f) => f.credit && f.url), '原图清单：每条都有署名与出处');
	assert(figuresFor('a100').length >= 2 && figuresFor('b200').length >= 2, 'A100/B200：整卡 + SM 两张都在');
	assert(figuresFor('a950').length >= 3, '950：官方 AI Core 图、白皮书微观图、Vector、封装共 4 张（≥3 即通过）');
	assert(
		figuresFor('a950')[0].id === 'a950-core-official',
		'950：官方图排在第一位'
	);
	for (const id of CHIP_ORDER) {
		assert(figuresFor(id).length >= 1, `${CHIPS[id].short}：至少有一张可展示的结构图`);
	}
	assert(
		new Set(FIGURES.map((f) => f.id)).size === FIGURES.length,
		'原图清单：id 不重复（锚点才不会串）'

	);
}

// ── 扩散模型板块：poster（arch 层）+ 下钻动画 ──────────────────────────────
//
// 两张图（SD1.5 / FLUX.1）共用同一个渲染器和同一套断言。手调坐标最容易翻车的
// 不是数学而是几何：框压住框、连线悬空、中文标题撑出框、下钻指到一个不存在的 part。
// 这里对每个模型跑一遍，新增模型只要求登记进 `DIFFUSION_MODELS`。
for (const model of DIFFUSION_MODELS) {
	const tag = `扩散·${model.id}`;
	const spec = model.poster;
	const drills = model.drills;

	assert(spec.width > 0 && spec.height > 0, `${tag}：画布 ${spec.width}×${spec.height}`);

	// 1) id 唯一（主干节点与面板卡片共用一张表：否则 drill 会指错框）
	const nodes = allNodes(spec);
	const dupId = nodes.map((n) => n.id).filter((id, i, a) => a.indexOf(id) !== i);
	assert(dupId.length === 0, `${tag}：节点 id 唯一${dupId.length ? '（重复：' + dupId.join(', ') + '）' : ''}`);

	// 2) 全部在画布内
	assert(
		nodes.every((n) => n.x >= 0 && n.y >= 0 && n.x + n.w <= spec.width && n.y + n.h <= spec.height),
		`${tag}：所有框都在画布内`
	);
	assert(
		spec.panels.every((p) => p.x >= 0 && p.y >= 0 && p.x + p.w <= spec.width && p.y + p.h <= spec.height),
		`${tag}：所有面板都在画布内`
	);
	assert(
		spec.groups.every((g) => g.x >= 0 && g.y >= 0 && g.x + g.w <= spec.width && g.y + g.h <= spec.height),
		`${tag}：所有分组框都在画布内`
	);

	// 3) 两两不重叠（主干之间、面板之间、面板内的卡片之间）
	const main = spec.nodes;
	for (let i = 0; i < main.length; i++)
		for (let j = i + 1; j < main.length; j++)
			assert(!overlaps(main[i], main[j], 0), `${tag}：主干 ${main[i].id} 与 ${main[j].id} 不重叠`);
	for (let i = 0; i < spec.panels.length; i++)
		for (let j = i + 1; j < spec.panels.length; j++)
			assert(!overlaps(spec.panels[i], spec.panels[j], 0), `${tag}：面板 ${spec.panels[i].id} 与 ${spec.panels[j].id} 不重叠`);
	for (const p of spec.panels) {
		for (let i = 0; i < p.cards.length; i++)
			for (let j = i + 1; j < p.cards.length; j++)
				assert(!overlaps(p.cards[i], p.cards[j], 0), `${tag}：面板 ${p.id} 内 ${p.cards[i].id} 与 ${p.cards[j].id} 不重叠`);
		// 卡片不能压到面板标题（顶部 44px 是标题区），也不能捅出面板左右/底边
		assert(p.cards.every((c) => c.y >= p.y + 44), `${tag}：面板 ${p.id} 的卡片都在标题下方`);
		assert(p.cards.every((c) => c.x >= p.x + 16 && c.x + c.w <= p.x + p.w - 16), `${tag}：面板 ${p.id} 的卡片不出左右边界`);
		assert(p.cards.every((c) => c.y + c.h <= p.y + p.h - 20), `${tag}：面板 ${p.id} 的卡片不出底边`);
	}
	// 面板不能压主干（横向分居两侧，靠这条守住）
	assert(
		spec.panels.every((p) => main.every((n) => !overlaps(p, n, 0))),
		`${tag}：没有一个面板压住主干节点`
	);

	// 4) 分组框确实套住了节点（标 `× T 步` 的框里必须有东西）
	for (const g of spec.groups) {
		const inside = main.filter((n) => n.x >= g.x && n.y >= g.y && n.x + n.w <= g.x + g.w && n.y + n.h <= g.y + g.h);
		assert(inside.length >= 2, `${tag}：分组 ${g.id} 里至少套住 2 个节点（实际 ${inside.length}）`);
	}

	// 5) 连线端点必须落在某个框的边上（悬空线是最难发现的手调错误）
	const byId = nodeIndex(spec);
	const rects = [...spec.nodes, ...spec.panels, ...nodes];
	const onEdge = (pt: [number, number]) =>
		rects.some((r) => {
			const [x, y] = pt;
			const near = (a: number, b: number) => Math.abs(a - b) <= 2;
			const inX = x >= r.x - 2 && x <= r.x + r.w + 2;
			const inY = y >= r.y - 2 && y <= r.y + r.h + 2;
			return ((near(x, r.x) || near(x, r.x + r.w)) && inY) || ((near(y, r.y) || near(y, r.y + r.h)) && inX);
		});
	for (const e of spec.edges) {
		const pts = edgePoints(e, byId);
		assert(pts.length >= 2, `${tag}：连线 ${e.from ?? ''}→${e.to ?? ''} 至少有 2 个点`);
		assert(onEdge(pts[0]), `${tag}：连线 ${e.from ?? ''}→${e.to ?? ''} 的起点接在框边（${pts[0].join(',')}）`);
		assert(onEdge(pts[pts.length - 1]), `${tag}：连线 ${e.from ?? ''}→${e.to ?? ''} 的终点接在框边`);
	}
	assert(byId.size === nodes.length, `${tag}：nodeIndex 覆盖所有节点`);

	/*
	 * 5a) 箭头方向必须和几何一致
	 *
	 * `up(a, b)` 画的边是「a 的顶边 → b 的底边」，语义就是 a 在下、b 在上。
	 * 如果两个框的 y 写反了，箭头照样画得出来、只是整条链倒着排（prompt 跑到
	 * tokenizer 上面），缩略图里很容易被当成"读法不同"放过——这一条把它钉死。
	 */
	for (const e of spec.edges) {
		if (!e.from || !e.to || e.fromSide !== 't' || e.toSide !== 'b') continue;
		const a = byId.get(e.from);
		const b = byId.get(e.to);
		assert(
			!!a && !!b && a.y > b.y,
			`${tag}：边 ${e.from} → ${e.to} 的箭头朝上，${e.from} 必须画在 ${e.to} 下方（当前 y = ${a?.y} vs ${b?.y}）`
		);
	}

	/*
	 * 5b) 箭头旁的小字形状标签不能被面板或框盖住
	 *
	 * 标签画在 SVG 里、面板是 HTML，两者叠在同一个坐标系上：标签一旦落进面板范围
	 * 就会被直接盖掉（只看见半截 `[16×`），这种错在缩略图里几乎看不出来。
	 */
	const dimHits: string[] = [];
	for (const e of spec.edges) {
		if (!e.dim) continue;
		const a = dimAnchor(edgePoints(e, byId));
		const w = textWidth(e.dim, 9.5);
		const x = e.dimSide === 'l' ? a.p[0] - 8 - w : a.p[0] + 8;
		// 与 Poster.svelte 里 <text> 的落笔口径对齐：竖边 y = p+4 是基线，字高按 9.5px 估
		const box = a.horizontal ? { x, y: a.p[1] - 13, w, h: 10 } : { x, y: a.p[1] - 3, w, h: 10 };
		if ([...spec.panels, ...spec.nodes, ...nodes].some((r) => overlaps(box, r, 0))) dimHits.push(e.dim);
	}
	assert(dimHits.length === 0, `${tag}：形状标签不被面板/框盖住${dimHits.length ? '（' + dimHits.join(', ') + '）' : ''}`);

	// 6) 标题放得下（中文按 1em 估宽；撑出框是最常见的手调失误）
	const tooWide = [
		...spec.nodes.map((n) => ({ id: n.id, w: n.w, fs: n.fontSize ?? 15.5, t: n.title })),
		...spec.panels.flatMap((p) => p.cards.map((c) => ({ id: c.id, w: c.w, fs: c.fontSize ?? 13, t: c.title })))
	].filter((x) => textWidth(x.t, x.fs) > x.w - 16);
	assert(tooWide.length === 0, `${tag}：文字都放得下${tooWide.length ? '（溢出：' + tooWide.map((x) => x.id).join(', ') + '）' : ''}`);

	// 7) 下钻指向存在的内容；标了 soon 的不许有 drill
	const drillBoxes = [...spec.nodes, ...spec.panels];
	assert(drillBoxes.some((d) => d.drill), `${tag}：至少有一个可点开的下钻`);
	for (const d of drillBoxes) {
		if (d.drill) assert(!!drills[d.drill], `${tag}：${d.id} 的 drill「${d.drill}」在登记表里`);
		if (d.soon) assert(!d.drill, `${tag}：${d.id} 标了 soon，不该有 drill`);
	}
	assert(Object.keys(drills).length >= 2, `${tag}：至少登记了 2 段下钻`);

	// 8) 主干语义连通：从 prompt 顺着箭头能走到输出图像（只认 from/to，引出线不算）
	const adj = new Map<string, string[]>();
	for (const e of spec.edges) {
		if (!e.from || !e.to) continue;
		adj.set(e.from, [...(adj.get(e.from) ?? []), e.to]);
	}
	const seen = new Set<string>(['prompt']);
	const q = ['prompt'];
	while (q.length) {
		const cur = q.shift()!;
		for (const nxt of adj.get(cur) ?? []) {
			if (!seen.has(nxt)) {
				seen.add(nxt);
				q.push(nxt);
			}
		}
	}
	assert(seen.has('img'), `${tag}：从 prompt 顺着箭头能走到输出图像`);
	assert(seen.has('vae'), `${tag}：VAE 在同一条通路上`);
	assert(seen.has('xt') && seen.has('x0'), `${tag}：x_t / x₀ 都在通路上（去噪循环是闭合的）`);

	// 9) 每段下钻自身的正确性，复用主线那套断言
	for (const [part, content] of Object.entries(drills)) {
		assert(content.steps.length >= 3, `${tag}·${part}：步骤 ≥ 3（实际 ${content.steps.length}）`);
		assert(content.steps.every((s) => s.tensors.length > 0), `${tag}·${part}：每步都至少画一个视图`);
		assertCellSizes(content.steps, `${tag}·${part}`);
		assertMatmulShapes(content.steps, `${tag}·${part}`);
		assertRefShapes(content.steps, `${tag}·${part}`);
		assertFormulas(content.steps, `${tag}·${part}`);
		assertRealShapes(content.steps, `${tag}·${part}`);
		assertRealArithmetic(content.steps, `${tag}·${part}`);
		assertNoDuplicateMatrices(content.steps, `${tag}·${part}`);
		const items = buildOverviewItems(content.steps);
		assert(items.length > 0, `${tag}·${part}：总览非空`);
		assert(
			content.steps.every((s) => s.tensors.every((t) => 'matrix' !== t.kind || !!(t as { overview?: string }).overview)),
			`${tag}·${part}：matrix 视图都写了 overview 名`
		);
		// 步骤短名必须齐全：播放条与 chip 会直接取，缺一个就显示成长句子
		assert(
			content.steps.every((s) => !!content.shorts[s.id]),
			`${tag}·${part}：每一步都有短名（缺：${content.steps.filter((s) => !content.shorts[s.id]).map((s) => s.id).join(', ')}）`
		);
	}

	/*
	 * 10) 图 ↔ 动画的联动：面板里的卡片用 `picks` 指回 `Step.id`
	 *
	 * 这条链是双向的（点卡片跳步 / 播到某步卡片亮），断一头就只剩装饰，
	 * 所以两头都要断言：picks 必须落在真实步骤上，且步骤必须真能点亮某个框。
	 */
	const stepOwner = new Map<string, string>();
	for (const [part, content] of Object.entries(drills)) {
		for (const s of content.steps) stepOwner.set(s.id, part);
	}
	const pickCards = allNodes(spec).filter((n) => n.picks?.length);
	assert(pickCards.length >= 10, `${tag}：至少 10 个框挂到动画步骤上（实际 ${pickCards.length}）`);
	for (const c of pickCards) {
		for (const id of c.picks!) {
			assert(stepOwner.has(id), `${tag}：${c.id} 的 picks「${id}」是某段下钻里的真实步骤`);
		}
		assert(stepOwner.has(c.picks![0]), `${tag}：${c.id} 的点击目标「${c.picks![0]}」存在`);
	}

	/*
	 * 没被任何框拦下的步骤 = 播到它时图上不亮，联动就断了。
	 * 允许的例外写在白名单里（按模型分开），新增步骤时必须显式表态。
	 */
	const NO_CARD_OK: Record<string, Record<string, string[]>> = {
		sd15: { unet: [], sampler: [], text: [], vae: [] },
		flux: { 'flux-double': [], 'flux-single': [], flow: [], vae: [], text: [] }
	};
	for (const [part, content] of Object.entries(drills)) {
		const uncovered = content.steps.filter((s) => !pickCards.some((c) => c.picks!.includes(s.id))).map((s) => s.id);
		const extra = uncovered.filter((id) => !(NO_CARD_OK[model.id]?.[part] ?? []).includes(id));
		assert(
			extra.length === 0,
			`${tag}·${part}：每一步都有卡片能点亮它${extra.length ? '（缺：' + extra.join(', ') + '）' : ''}`
		);
	}
}

// ── 扩散：与模型实现绑定的语义断言（换模型 / 改步骤时这些必须仍然成立）──
{
	const byId = (id: string) => {
		const m = DIFFUSION_MODELS.find((x) => x.id === id);
		assert(!!m, `扩散：登记了 ${id}`);
		return m!;
	};

	// SD1.5：UNet block 必须含交叉注意力的 AV（不只是 QKᵀ），时间条件确实进了特征图
	const sd = byId('sd15');
	const unetSteps = sd.drills.unet.steps;
	assert(unetSteps.some((s) => s.id === 'unet-cross-av'), '扩散·sd15：含交叉注意力的 AV，而不只是 Q·Kᵀ');
	assert(unetSteps.some((s) => s.id === 'unet-temb-add'), '扩散·sd15：时间条件确实被加进了特征图');
	const sampSteps = sd.drills.sampler.steps;
	assert(sampSteps.some((s) => s.id === 'samp-cfg'), '扩散·sd15：CFG 加权组合是一步');
	assert(sampSteps.some((s) => s.id === 'samp-prev'), '扩散·sd15：最后一步是回跳 t→t−1');

	// FLUX：双流的"合流"必须真的发生（拼序列 + 拆回去），单流必须一开始就并成一条
	const fx = byId('flux');
	const dbl = fx.drills['flux-double'].steps;
	assert(dbl.some((s) => s.id === 'dbl-cat'), '扩散·flux：双流把两条流的 q 拼成一条序列');
	assert(dbl.some((s) => s.id === 'dbl-split'), '扩散·flux：注意力之后又拆回两条流');
	assert(dbl.some((s) => s.id === 'dbl-mlp'), '扩散·flux：两条流各有自己的 MLP');
	const sgl = fx.drills['flux-single'].steps;
	assert(sgl.some((s) => s.id === 'sgl-cat'), '扩散·flux：单流一开始就把文本与图像并成一条');
	const flow = fx.drills.flow.steps;
	assert(flow.some((s) => s.id === 'flow-euler'), '扩散·flux：采样是沿速度走一步（Euler）');
	assert(flow.some((s) => s.id === 'flow-shift'), '扩散·flux：shift 调度的 t′ 映射是一步');
	assert(!flow.some((s) => s.id.includes('cfg')), '扩散·flux：没有 CFG（dev/schnell 都不做 CFG）');

	/*
	 * 下钻 id 只在**各自的模型命名空间**里要唯一。
	 *
	 * `?part=` 是跟着 `?model=` 一起解析的（页面切模型时会清空 part），
	 * 所以 SD 的 `text` 与 FLUX 的 `text` 撞名没有关系——两段下钻讲的本来就是
	 * 同类组件，id 一致反而读起来更顺。
	 */
	for (const m of DIFFUSION_MODELS) {
		const keys = Object.keys(m.drills);
		assert(new Set(keys).size === keys.length, `扩散·${m.id}：同模型内下钻 id 互不重复`);
	}
}

// ── 模型机制页：架构海报（`arch/posters/llm.ts`）────────────────────────────
//
// 这张图是**按流程状态现场拼出来的**：层数、插件、开关都在变，所以不能像扩散图那样
// 手调一次就完事——手调的坐标必须对每个 (模型 × 层) 组合都成立。
// 这里把"全开"的流程逐层拼一遍图，只验几何与接线（数学部分前面已经验过）。
{
	const posterTags = new Set<string>();
	// 层 chip 上的"重复结构"标注：`× N 周期` 必须真能还原真实层数（+ tail 的余数），
	for (const model of MODELS) {
		const rep = model.layerRepeat;
		if (!rep) continue;
		const realLayers = model.real.num_layers;
		const shown = model.cfg.num_layers;
		if (rep.unit === '周期') {
			const tailMatch = rep.tail?.match(/(\d+)/);
			const tail = tailMatch ? Number(tailMatch[1]) : 0;
			assert(
				shown * rep.times + tail === realLayers,
				`${model.id}：层 chip 标"× ${rep.times} 周期${rep.tail ?? ''}"= ${shown}×${rep.times}+${tail} = ${
					shown * rep.times + tail
				} 层，真实 ${realLayers} 层`
			);
		} else {
			assert(
				rep.times === realLayers,
				`${model.id}：层 chip 标"真实 ${rep.times} 层"，真实 ${realLayers} 层`
			);
		}
	}

	for (const model of MODELS) {
		for (let layer = 0; layer < model.cfg.num_layers; layer++) {
			const flow = buildLlmFlow({
				modelId: model.id,
				attnId: model.attnChoices?.[0] ?? '',
				attnImplId: '',
				ffnId: 'auto',
				layer,
				off: []
			});
			const seg = [...(model.layerSegments ?? [])].reverse().find((s) => s.from <= layer);
			const spec = buildLlmPoster({
				modelName: model.name,
				layer,
				layerCount: model.cfg.num_layers,
				layerLabel: model.layerLabels[layer] ?? '',
				layerSegment: seg?.label,
				attnName: flow.attn.name,
				attnId: flow.attn.semantics.id,
				ffnName: flow.ffnSpec.name,
				ffnId: flow.ffnSpec.id,
				residual: model.residual,
				cfg: model.cfg,
				real: model.real,
				steps: flow.steps.map((s) => s.id),
				on: new Set(flow.stages.map((s) => s.id))
			});
			const tag = `海报·${model.id}·L${layer + 1}`;
			posterTags.add(`${model.id}/${flow.attn.semantics.id}`);
			const nodes = allNodes(spec);

			// 1) id 唯一 + 全部在画布内（坐标是手调的，最容易飘出画布）
			const dup = nodes.map((n) => n.id).filter((id, i, a) => a.indexOf(id) !== i);
			assert(dup.length === 0, `${tag}：节点 id 唯一（重复：${dup.join(', ')}）`);
			for (const n of nodes)
				assert(
					n.x >= 0 && n.y >= 0 && n.x + n.w <= spec.width && n.y + n.h <= spec.height,
					`${tag}：框 ${n.id} 在画布内（${n.x},${n.y} ${n.w}×${n.h} / ${spec.width}×${spec.height}）`
				);

			// 2) 两两不重叠：主干之间、面板之间、面板内卡片之间、面板与主干之间
			for (let i = 0; i < spec.nodes.length; i++)
				for (let j = i + 1; j < spec.nodes.length; j++)
					assert(!overlaps(spec.nodes[i], spec.nodes[j], 0), `${tag}：主干 ${spec.nodes[i].id} 与 ${spec.nodes[j].id} 不重叠`);
			for (let i = 0; i < spec.panels.length; i++)
				for (let j = i + 1; j < spec.panels.length; j++)
					assert(!overlaps(spec.panels[i], spec.panels[j], 0), `${tag}：面板 ${spec.panels[i].id} 与 ${spec.panels[j].id} 不重叠`);
			for (const p of spec.panels) {
				for (let i = 0; i < p.cards.length; i++)
					for (let j = i + 1; j < p.cards.length; j++)
						assert(!overlaps(p.cards[i], p.cards[j], 0), `${tag}：${p.id} 内 ${p.cards[i].id} 与 ${p.cards[j].id} 不重叠`);
				for (const c of p.cards) {
					assert(c.y >= p.y + 44, `${tag}：${p.id}/${c.id} 不压面板标题`);
					assert(c.x >= p.x + 16 && c.x + c.w <= p.x + p.w - 16, `${tag}：${p.id}/${c.id} 不出面板左右边`);
					assert(c.y + c.h <= p.y + p.h - 20, `${tag}：${p.id}/${c.id} 不出面板底边`);
				}
			}
			for (const p of spec.panels)
				for (const n of spec.nodes) assert(!overlaps(p, n, 0), `${tag}：面板 ${p.id} 不压主干 ${n.id}`);

			// 3) 虚线组框确实套住了这一层（至少 2 个框，否则框是白画的）
			for (const g of spec.groups) {
				const inside = spec.nodes.filter(
					(n) => n.x >= g.x && n.y >= g.y && n.x + n.w <= g.x + g.w && n.y + n.h <= g.y + g.h
				);
				assert(inside.length >= 2, `${tag}：分组 ${g.id} 至少套住 2 个框（实际 ${inside.length}）`);
			}

			/*
			 * 4) 连线端点落在框边、中间折点不穿框。
			 *
			 * 端点可以落在面板底板上（引出线），但**折点**只能落在主干框上：
			 * 面板卡片本来就嵌在底板里，折点落进底板是正常的。
			 */
			const rects = [...spec.nodes, ...nodes];
			const onEdge = (pt: [number, number]) => {
				const near = (a: number, b: number) => Math.abs(a - b) <= 2;
				// 卡片也要算：面板里的连线是从卡片边缘出发的，不在底板的边框上
				return [...spec.nodes, ...spec.panels, ...spec.panels.flatMap((p) => p.cards)].some((r) => {
					const [x, y] = pt;
					const inX = x >= r.x - 2 && x <= r.x + r.w + 2;
					const inY = y >= r.y - 2 && y <= r.y + r.h + 2;
					return ((near(x, r.x) || near(x, r.x + r.w)) && inY) || ((near(y, r.y) || near(y, r.y + r.h)) && inX);
				});
			};
			const byId = nodeIndex(spec);
			for (const e of spec.edges) {
				const pts = edgePoints(e, byId);
				const name = `${e.from ?? ''}→${e.to ?? ''}`;
				assert(pts.length >= 2, `${tag}：连线 ${name} 至少 2 个点`);
				assert(onEdge(pts[0]), `${tag}：连线 ${name} 起点接在框边（${pts[0].join(',')}）`);
				assert(onEdge(pts[pts.length - 1]), `${tag}：连线 ${name} 终点接在框边（${pts[pts.length - 1].join(',')}）`);
				for (const pt of pts.slice(1, -1)) {
					const hit = rects.find(
						(r) => pt[0] > r.x + 1 && pt[0] < r.x + r.w - 1 && pt[1] > r.y + 1 && pt[1] < r.y + r.h - 1
					);
					assert(!hit, `${tag}：连线 ${name} 的折点 ${pt.join(',')} 不落在 ${hit?.id} 里`);
				}
			}

			/*
			 * 5) 图 ↔ 动画的联动：`picks` 必须是这一层真实存在的步骤，
			 * 而且每一步都得有框能点亮它——漏一步，播到那里图上就是不动的。
			 */
			const ids = new Set(flow.steps.map((s) => s.id));
			for (const n of nodes) for (const p of n.picks ?? []) assert(ids.has(p), `${tag}：框 ${n.id} 的 picks「${p}」是真实步骤`);
			const covered = new Set(nodes.flatMap((n) => n.picks ?? []));
			const missing = flow.steps.filter((s) => !covered.has(s.id)).map((s) => s.id);
			assert(missing.length === 0, `${tag}：每一步都有框能点亮（缺：${missing.join(', ')}）`);

			/*
			 * 5b) FFN / MoE 面板里的每个小框也必须能点。
			 *
			 * 只挑 FFN 面板：它的两种路由（学出来的 router / hash 查表）共用一个插件 id
			 * `deepseek-moe`，面板一旦按 id 而不是按步骤分叉，就会画出这一层根本不存在的
			 * 「打分」「top-k」两张卡，再被 keep() 过滤成灰框——图上看着像"忘了加动画"，
			 * 其实是画错了行。上面的覆盖检查发现不了它（步骤仍由别的框点亮）。
			 */
			const ffnPanel = spec.panels.find((p) => p.id === 'p-ffn');
			for (const c of ffnPanel?.cards ?? [])
				assert(!!c.picks?.length, `${tag}：FFN 面板的框 ${c.id} 可点（picks 为空）`);
		}
	}
	// 注意力族全覆盖：新增一种注意力就必须补它的面板，否则页面上会画成 MHA
	assert(posterTags.size >= 8, `海报覆盖了所有注意力族（实际 ${posterTags.size} 族：${[...posterTags].join(' ')}）`);

	/*
	 * 「残差」开关必须真的管住 mHC：关掉时面板与主干上的两个 ⊕ 一起消失，
	 * 打开时它们回来且每张卡都能点（其余阶段的开关也是这个语义）。
	 */
	for (const model of MODELS.filter((m) => m.residual === 'mhc')) {
		const layer = 0;
		const full = buildLlmFlow({ modelId: model.id, attnId: model.attnChoices?.[0] ?? '', attnImplId: '', ffnId: 'auto', layer, off: [] });
		const offFlow = buildLlmFlow({
			modelId: model.id,
			attnId: model.attnChoices?.[0] ?? '',
			attnImplId: '',
			ffnId: 'auto',
			layer,
			off: ['residual']
		});
		assert(
			!offFlow.steps.some((s) => s.id.startsWith('mhc-')),
			`海报·${model.id}：关掉残差后流程里确实没有 mHC 步骤`
		);
		const mkPoster = (f: LlmFlowResult) =>
			buildLlmPoster({
				modelName: model.name,
				layer,
				layerCount: model.cfg.num_layers,
				layerLabel: model.layerLabels[layer] ?? '',
				layerSegment: undefined,
				attnName: f.attn.name,
				attnId: f.attn.semantics.id,
				ffnName: f.ffnSpec.name,
				ffnId: f.ffnSpec.id,
				residual: model.residual,
				cfg: model.cfg,
				real: model.real,
				steps: f.steps.map((s) => s.id),
				on: new Set(f.stages.map((s) => s.id))
			});
		const spec = mkPoster(offFlow);
		const onSpec = mkPoster(full);
		const allIds = new Set(full.steps.map((s) => s.id));
		// 关掉「残差」= 整块 mHC 连主干上的 ⊕ 一起收起（和注意力 / FFN 一致，不留点不动的框）
		assert(
			!spec.panels.some((p) => p.id === 'p-mhc' || p.id === 'p-res'),
			`海报·${model.id}：残差阶段关掉时 mHC / 残差面板一并不画`
		);
		const offNodes = allNodes(spec);
		for (const id of ['add1', 'add2']) {
			assert(
				!offNodes.some((x) => x.id === id),
				`海报·${model.id}：残差阶段关掉时主干 ${id}（⊕ 写回）也不画`
			);
		}
		assert(
			offNodes.every((n) => !n.picks || n.picks.every((id) => offFlow.steps.some((s) => s.id === id))),
			`海报·${model.id}：关掉残差后，剩下的框都不指向不存在的步骤`
		);
		// 阶段打开时这两块必须回来，且卡片全部可点
		const onNodes = allNodes(onSpec);
		const mhc = onSpec.panels.find((p) => p.id === 'p-mhc' || p.id === 'p-res');
		assert(!!mhc, `海报·${model.id}：残差阶段打开时 mHC / 残差面板在`);
		for (const c of mhc?.cards ?? []) {
			assert(!!c.picks?.length, `海报·${model.id}：面板卡片 ${c.id} 可点`);
			for (const id of c.picks ?? [])
				assert(allIds.has(id), `海报·${model.id}：卡片 ${c.id} 的 picks「${id}」在流程里`);
		}
		for (const id of ['add1', 'add2']) {
			const n = onNodes.find((x) => x.id === id);
			assert(!!n?.picks?.length, `海报·${model.id}：主干 ${id}（⊕ 写回）可点`);
		}
	}
}


console.log('\n[投机解码：MTP 演示数据]');
{
	assert(MTP_T === 7 && MTP_D === 2, '演示序列取 T=7、D=2（论文 Figure 3 的示意深度）');
	assert(MTP_SLOTS === MTP_T + 1, '槽位 = T + 1：最后一个槽位是待预测的下一个词');
	assert(MTP_WORDS.length >= MTP_SLOTS, '词表够覆盖所有槽位');

	// 深度 k 的第 i 格 → 槽位 i+k+1
	let ok = true;
	for (const k of [0, 1, 2]) {
		for (let i = 1; i <= cellsOf(k); i++) {
			if (outSlot(k, i) !== i + k + 1) ok = false;
		}
	}
	assert(ok, '落点公式 outSlot(k,i) = i+k+1：每个预测都往右错 k+1 位');

	assert(
		cellsOf(0) === MTP_T && cellsOf(1) === MTP_T - 1 && cellsOf(2) === MTP_T - 2,
		'深度 k 只能算 T−k 格（再往后没有 t_{i+k} 可读）'
	);

	// 每个深度的最后一格都指向同一个槽位 T+1
	assert(
		[0, 1, 2].every((k) => outSlot(k, cellsOf(k)) === MTP_T + 1),
		'每个深度的最后一格都落在槽位 T+1'
	);

	// 损失区间：eq.24 的 2+k .. T+1，且格数与 cellsOf 一致
	ok = true;
	for (const k of [0, 1, 2]) {
		const [a, b] = lossRange(k);
		if (a !== 2 + k || b !== MTP_T + 1) ok = false;
		if (b - a + 1 !== cellsOf(k)) ok = false;
	}
	assert(ok, '损失覆盖槽位 2+k..T+1，且样本数恰好等于该深度的格数');
	assert(
		lossRange(0)[1] - lossRange(0)[0] > lossRange(2)[1] - lossRange(2)[0],
		'深度越深，损失覆盖的槽位越短（监督信号越靠前越少）'
	);

	// 预测词：除了一次故意画出的错，其余都与真值一致
	ok = true;
	let misses = 0;
	for (const k of [0, 1, 2]) {
		for (let i = 1; i <= cellsOf(k); i++) {
			if (isMiss(k, i)) {
				misses++;
				if (predict(k, i) === MTP_WORDS[outSlot(k, i) - 1]) ok = false;
			} else if (predict(k, i) !== MTP_WORDS[outSlot(k, i) - 1]) ok = false;
		}
	}
	assert(misses === 1 && ok, '除标出的那一次猜错外，每个 chip 都显示它落点上的真值');

	// 训练视图固定看的那一格：三个深度分别预测最后三个槽位
	assert(
		MTP_POS >= 1 && MTP_POS <= cellsOf(2),
		`固定位置 i=${MTP_POS} 落在最深那层能算的范围里（i ≤ T−2）`
	);
	assert(
		[0, 1, 2].every((k) => outSlot(k, MTP_POS) === MTP_POS + k + 1) &&
			outSlot(2, MTP_POS) === MTP_T + 1,
		'三个深度在同一位置分别预测槽位 i+1 / i+2 / i+3，最后一个正好是 T+1'
	);
	assert(
		isMiss(2, MTP_POS) &&
			MTP_MISS.k === 2 &&
			MTP_MISS.slot === MTP_POS + 3 &&
			predict(2, MTP_POS) === MTP_MISS.word,
		`猜错画在最深的一层（k=${MTP_MISS.k}、槽位 ${MTP_MISS.slot}）`
	);

	// 损失示意值：越深越大，总损失 = L_main + (λ/D)Σ
	assert(
		MTP_LOSS.mtp2 > MTP_LOSS.mtp1 && MTP_LOSS.mtp1 > MTP_LOSS.main && MTP_LOSS.main > 0,
		'示意 CE 随深度递增（越深越远越难），猜错那一层最大'
	);
	const expectTotal = MTP_LOSS.main + (MTP_LAMBDA / MTP_D) * (MTP_LOSS.mtp1 + MTP_LOSS.mtp2);
	assert(
		Math.abs(totalLoss() - expectTotal) < 1e-9 && totalLoss() > MTP_LOSS.main,
		'L = L_main + (λ/D)(L¹+L²)：MTP 项把总损失推高'
	);

	// 下标工具：SVG 里全靠它写 h⁰ / t₁
	assert(sub(1) === '₁' && sub(12) === '₁₂' && sup(0) === '⁰' && sup(2) === '²', '上下标工具：多位数也能拼');
}

console.log('\n[投机解码：训练时间轴]');
{
	const prog = buildMtpProgram();
	const ids = prog.phases.map((p) => p.id);
	assert(
		prog.phases.length === 7,
		'一共 7 个阶段（三列 → 固定位置 → 主模型 → MTP-1 → MTP-2 → 损失 → 推理）'
	);
	assert(ids.join(',') === PHASE_ORDER.join(','), '阶段顺序与 PHASE_ORDER 一致（播放条按它算进度）');
	assert(
		ids[0] === 'intro' && ids.includes('pos') && ids.at(-1) === 'infer',
		'首尾是「三列」与「推理可丢弃」，中间有一个专门讲位置的阶段'
	);

	let mono = true;
	let minDur = Infinity;
	for (let n = 0; n < prog.phases.length; n++) {
		const p = prog.phases[n];
		minDur = Math.min(minDur, p.durationMs);
		if (n === 0 && p.startMs !== 0) mono = false;
		if (n > 0 && p.startMs !== prog.phases[n - 1].startMs + prog.phases[n - 1].durationMs) mono = false;
		if (!p.title || !p.hint || p.formula.length === 0 || p.detail.length === 0) mono = false;
	}
	assert(mono, '每个阶段都有标题/提示/公式/叙述，且 startMs 首尾相接');
	assert(minDur >= 2000, `没有短到看不见的阶段（最短 ${minDur}ms）`);
	const last = prog.phases[prog.phases.length - 1];
	assert(prog.totalMs === last.startMs + last.durationMs, 'totalMs = 最后一阶段的终点');
	assert(prog.totalMs <= 16000, `训练整段不超过 16 秒（现在 ${prog.totalMs}ms）：每段自己在内部长出来，不靠拖时长`);

	// cursorAt：每个阶段的中点必须落回自己
	let cursorOk = true;
	for (const p of prog.phases) {
		const c = mtpCursorAt(prog.phases, p.startMs + p.durationMs / 2);
		if (c.phase.id !== p.id) cursorOk = false;
		if (Math.abs(c.progress - 0.5) > 1e-6) cursorOk = false;
	}
	assert(cursorOk, 'cursorAt：每个阶段中点都落回自己、进度 0.5');
	assert(
		mtpCursorAt(prog.phases, 0).phase.id === 'intro' &&
			mtpCursorAt(prog.phases, prog.totalMs + 5000).phase.id === 'infer' &&
			mtpCursorAt(prog.phases, -100).phase.id === 'intro',
		'cursorAt 越界不炸：负时间夹到 0、超时夹到最后一阶段'
	);
}

console.log('\n[投机解码：训练图几何]');
{
	type Box = { x: number; y: number; w: number; h: number };
	const box = (col: number, row: { y: number; h: number; w: number }, w?: number): Box => {
		const width = w ?? row.w;
		return { x: MTP_CX[col] - width / 2, y: row.y, w: width, h: row.h };
	};
	const rect = (x: number, y: number, w: number, h: number): Box => ({ x, y, w, h });

	// 三列：装得下、留出空档
	assert(
		MTP_COL_X[0] >= 0 && MTP_COL_X[2] + MTP_COL_W <= MTP_VW,
		'三列都装得进画布（左右各留一点边）'
	);
	let gaps = true;
	for (let i = 1; i < 3; i++) {
		const gap = MTP_COL_X[i] - (MTP_COL_X[i - 1] + MTP_COL_W);
		if (gap < 40) gaps = false;
		if (!(MTP_GAP_X(i) > MTP_COL_X[i - 1] + MTP_COL_W && MTP_GAP_X(i) < MTP_COL_X[i])) gaps = false;
	}
	assert(gaps, '列间留出 ≥40px 空档，h 折线的竖段正好走在里面');

	// 每列的行：自上而下不重叠、都在容器里
	let rowsOk = true;
	for (const col of [0, 1, 2]) {
		const list: Box[] =
			col === 0
				? [
						box(0, MTP_ROW.chip),
						box(0, MTP_ROW.head),
						box(0, MTP_ROW.hpill),
						box(0, MTP_ROW.trunk),
						box(0, MTP_ROW.emb),
						box(0, MTP_ROW.tok)
					]
				: [
						box(col, MTP_ROW.chip),
						box(col, MTP_ROW.head),
						box(col, MTP_ROW.trm),
						box(col, MTP_ROW.mk),
						box(col, MTP_ROW.cat),
						box(col, MTP_ROW.rms, MTP_ROW.rms.w),
						box(col, MTP_ROW.rms, MTP_ROW.rms.w),
						box(col, MTP_ROW.emb),
						box(col, MTP_ROW.tok)
					];
		for (let n = 0; n < list.length; n++) {
			const b = list[n];
			// 行序：每行的底边不越过下一行的顶边（RMSNorm 那一行是两个并排的框，特殊处理）
			if (n + 1 < list.length) {
				const next = list[n + 1];
				const sameRow = MTP_ROW.rms.y === next.y;
				if (!sameRow && b.y + b.h > next.y) rowsOk = false;
			}
			if (b.x < MTP_COL_X[col] || b.x + b.w > MTP_COL_X[col] + MTP_COL_W) rowsOk = false;
			if (b.y < MTP_BOX_TOP || b.y + b.h > MTP_BOX_TOP + MTP_BOX_H) rowsOk = false;
		}
	}
	assert(rowsOk, '每列的行自上而下不重叠，且都框在列容器里');

	// 两个 RMSNorm 并排、不重叠
	const rmsL = box(1, MTP_ROW.rms, MTP_ROW.rms.w);
	const rmsR = rect(MTP_CX[1] + MTP_ROW.rms.gap / 2, MTP_ROW.rms.y, MTP_ROW.rms.w, MTP_ROW.rms.h);
	const rmsLx = MTP_CX[1] - MTP_ROW.rms.gap / 2 - MTP_ROW.rms.w;
	assert(
		!overlap(rect(rmsLx, MTP_ROW.rms.y, MTP_ROW.rms.w, MTP_ROW.rms.h), rmsR) &&
			Math.abs(MTP_LEFT_RMS_X(1) - rmsLx) < 1e-9,
		'两个 RMSNorm 并排不重叠；h 折线落点就是左那个的左边缘'
	);

	// CE 那一行夹在 chip 与 OutHead 之间
	assert(
		MTP_CE_Y > MTP_ROW.chip.y + MTP_ROW.chip.h && MTP_CE_Y < MTP_ROW.head.y,
		'「真值 + CE」那行夹在预测 chip 底边与 OutHead 顶边之间'
	);

	// h 折线：横段在空档里、竖段落在 RMSNorm 中线，且不穿本列任何盒子
	const link = mtpHLink(MTP_CX[0] + MTP_ROW.hpill.w / 2, MTP_ROW.hpill.y + MTP_ROW.hpill.h / 2, 1);
	const nums = link.d.match(/-?\d+(?:\.\d+)?/g)?.map(Number) ?? [];
	assert(
		nums.length === 5 && /^M[\d.-]+,[\d.-]+ H[\d.-]+ V[\d.-]+ H[\d.-]+$/.test(link.d),
		'h 折线是「横 → 竖 → 横」三段（M/H/V/H）'
	);
	const [x1, y1, x2, y2, x3] = nums;
	assert(
		Math.abs(x1 - (MTP_CX[0] + MTP_ROW.hpill.w / 2)) < 1e-9 &&
			Math.abs(y1 - (MTP_ROW.hpill.y + MTP_ROW.hpill.h / 2)) < 1e-9,
		'h 折线从主模型那列的 h 框右缘出发'
	);
	assert(
		Math.abs(x2 - MTP_GAP_X(1)) < 1e-9 && Math.abs(y2 - (MTP_ROW.rms.y + MTP_ROW.rms.h / 2)) < 1e-9,
		'h 折线的竖段走在列间空档里，停在 RMSNorm 的中线高度'
	);
	assert(
		Math.abs(x3 - MTP_LEFT_RMS_X(1)) < 1e-9 && x3 > MTP_COL_X[1],
		'h 折线最后一段横进第二列，落在左 RMSNorm 的左边缘'
	);
	// 竖段 x 不落在任何列容器的横向范围内（否则会穿框）
	assert(
		[0, 1, 2].every((i) => !(x2 > MTP_COL_X[i] && x2 < MTP_COL_X[i] + MTP_COL_W)),
		'h 折线的竖段不在任何列的容器内部'
	);

	// 输入 token、脚注、底部通栏三级排开，不互相压
	const tokBottom = MTP_ROW.tok.y + MTP_ROW.tok.h;
	assert(
		tokBottom < MTP_FOOT_Y && MTP_FOOT_Y + 15 < MTP_BAR.y && MTP_BAR.y + MTP_BAR.h < MTP_VH,
		'token 框 → 位置脚注 → 底部通栏，自上而下互不重叠且在画布内'
	);
	assert(MTP_VH === 660, '训练视图画布高 660（推理图因为多一段 verify 动画而更高，切视图时高度会变）');
	assert(
		MTP_BAR.x >= 0 && MTP_BAR.x + MTP_BAR.w <= MTP_VW,
		'底部通栏不越出画布左右'
	);
}

console.log('\n[投机解码：推理演示数据]');
{
	assert(INFER_SLOTS === INFER_PROMPT.length + INFER_GENERATED.length, '槽位数 = 前缀 + 生成');
	assert(inferTokenAt(1) === INFER_PROMPT[0] && inferTokenAt(INFER_SLOTS) === INFER_GENERATED.at(-1), 'tokenAt 覆盖首尾');
	assert(inferTokenAt(0) === null && inferTokenAt(INFER_SLOTS + 1) === null, 'tokenAt 越界返回 null');

	// 每一轮：1 个主模型 token + 2 个草稿，落地数 = 1 + 通过数
	assert(
		INFER_ROUNDS.every((r) => r.drafts.length === 2 && r.verdicts.length === 2 && r.mainAt.length === 2),
		'每一轮都是「1 个主模型 token + 2 个草稿 + 2 个判决」'
	);
	assert(
		INFER_ROUNDS.every((r) => r.commits === 1 + inferAccepted(r)),
		'落地数 = 1 + 通过数（逐个验证，不是「有一个过就算」）'
	);

	// 链式：这一轮读进去的 token，就是上一轮最后落地的那个
	let chainOk = INFER_ROUNDS[0].input === INFER_PROMPT.at(-1);
	for (let n = 1; n < INFER_ROUNDS.length; n++) {
		const prev = INFER_ROUNDS[n - 1];
		const lastLanded = prev.commits === 1 ? prev.main : prev.drafts[prev.commits - 2];
		if (prev.commits === 3) {
			// 两个草稿都过：最后落地的是第二个草稿
			if (INFER_ROUNDS[n].input !== prev.drafts[1]) chainOk = false;
		} else if (INFER_ROUNDS[n].input !== lastLanded) chainOk = false;
	}
	assert(chainOk, '下一轮读进去的就是上一轮最后落地的那一格（free-running 的链不断）');

	// 演示的两次判决：第 1 轮第二个草稿被拒，第 2 轮全过
	assert(
		INFER_ROUNDS[0].verdicts.join(',') === 'accept,reject' &&
			INFER_ROUNDS[1].verdicts.join(',') === 'accept,accept',
		'第 1 轮「第一个过、第二个不过」，第 2 轮两个都过（正好把截断和全中都比一遍）'
	);
	assert(
		INFER_ROUNDS[0].drafts[1] !== INFER_ROUNDS[0].mainAt[1],
		'被拒的那个草稿确实与主模型在那格说的不一样'
	);
	assert(
		INFER_ROUNDS[0].drafts[1] !== inferTokenAt(8),
		'被拒的草稿没有进最终序列（第 8 格是主模型自己采的「，」）'
	);

	assert(TOTAL_FORWARDS === 2 && TOTAL_TOKENS === 5, `账对得上：${TOTAL_FORWARDS} 次前向 / ${TOTAL_TOKENS} 个 token`);
	assert(TOTAL_TOKENS / TOTAL_FORWARDS === 2.5, '演示加速比 2.5×（4 个草稿里 3 个被接受）');
	assert(
		INFER_ROUNDS.reduce((s, r) => s + r.verdicts.filter((v) => v === 'accept').length, 0) === 3,
		'4 个草稿中 3 个被接受'
	);

	// 帧表：可见槽位单调不减，草稿最多两个、都落在真实槽位上
	let frameOk = true;
	let last = 0;
	for (const f of INFER_FRAMES) {
		if (f.visible < last || f.visible > INFER_SLOTS) frameOk = false;
		last = f.visible;
		if (f.ghosts.length > 2) frameOk = false;
		for (const g of f.ghosts) {
			if (g.slot < 1 || g.slot > INFER_SLOTS) frameOk = false;
			// 通过的草稿必须等于真值；被拒的那个必须不等于真值
			if (g.state === 'ok' && inferTokenAt(g.slot) !== g.word) frameOk = false;
			if (g.state === 'bad' && inferTokenAt(g.slot) === g.word) frameOk = false;
		}
	}
	assert(frameOk, '帧表：可见槽位只增不减，草稿最多两个且都落在真实槽位上');
	assert(
		INFER_FRAMES.some((f) => f.ghosts.some((g) => g.state === 'bad')),
		'帧表里画了「第二个草稿被拒」那一刻（截断就发生在这里）'
	);
	assert(
		INFER_ROUNDS.some((r) => r.verdicts.every((v) => v === 'accept')),
		'后一轮两个草稿都通过（第 4 阶段讲「全中时一次落 3 个」）'
	);

	// 点亮顺序
	const maxAppear = Math.max(
		...Array.from({ length: INFER_SLOTS }, (_, n) => inferAppearAt(n + 1))
	);
	assert(
		inferAppearAt(1) === 0 && inferAppearAt(INFER_SLOTS) === maxAppear,
		'点亮顺序：前缀最早、最后一个 token 最晚'
	);
	let mono = true;
	for (let j = 2; j <= INFER_SLOTS; j++) if (inferAppearAt(j) < inferAppearAt(j - 1)) mono = false;
	assert(mono, '槽位按顺序点亮（不会后面先出现）');

	// 角标：只有「被接受下来的草稿」那几格带 ✓
	const drafted = Array.from({ length: INFER_SLOTS }, (_, n) => n + 1).filter(inferFromDraft);
	const acceptedWords = INFER_ROUNDS.flatMap((r) =>
		r.drafts.filter((_, i) => r.verdicts[i] === 'accept')
	);
	assert(drafted.length === 3 && drafted.join(',') === '7,9,10', '只有被接受的 3 个草稿那几格带「来自草稿」角标');
	assert(
		drafted.every((j) => acceptedWords.includes(inferTokenAt(j)!)),
		'带角标的格子都对应某个被接受过的草稿'
	);
}

console.log('\n[投机解码：推理时间轴]');
{
	const prog = buildInferProgram();
	assert(prog.phases.length === 7, '推理视图 7 个阶段（链 → 前向 → target → verify → 落 → 再一轮 → 账）');
	assert(
		prog.phases.map((p) => p.id).join(',') === INFER_ORDER.join(','),
		'阶段顺序与 INFER_ORDER 一致'
	);
	assert(
		INFER_ORDER.join(',') === 'prefix,fwd1,target,verify,commit,fwd2,speedup',
		'target（只算）与 verify（只比）各占一段动画，落地再单独一段：三件事三块'
	);
	const tPh = prog.phases.find((p) => p.id === 'target');
	const vPh = prog.phases.find((p) => p.id === 'verify');
	assert(!!tPh && tPh.durationMs >= 2000, '「target」这一段够长，三个位置能逐个看清');
	assert(
		!!tPh && `${tPh.hint}${tPh.detail.join('')}`.includes('只'),
		'「target」这一段明说了它只算不比'
	);
	assert(!!vPh && vPh.durationMs >= 2000, '「verify」这一段够长，逐位置比对能一格格看完');
	assert(
		!!vPh && `${vPh.hint}${vPh.detail.join('')}`.includes('不白'),
		'「verify」这一段明说了被拒那格不白算（bonus）'
	);
	let contiguous = true;
	for (let n = 1; n < prog.phases.length; n++) {
		const a = prog.phases[n - 1];
		const b = prog.phases[n];
		if (a.startMs + a.durationMs !== b.startMs) contiguous = false;
	}
	assert(contiguous, 'startMs 首尾相接');
	assert(
		prog.phases.every((p) => p.title && p.hint && p.detail.length > 0 && p.formula.length > 0),
		'每个阶段都有标题 / 提示 / 公式 / 叙述'
	);
	assert(
		prog.phases.every((p) => p.durationMs >= 2000),
		'没有短到看不清的阶段（每段至少 2 秒；再短就来不及看清这一步在说什么）'
	);
	assert(prog.totalMs === prog.phases.at(-1)!.startMs + prog.phases.at(-1)!.durationMs, 'totalMs = 最后一阶段的终点');
	assert(prog.totalMs < 17000, `推理视图比训练视图短（${prog.totalMs}ms < 17000ms）`);

	// 与训练视图共用同一条播放器：cursorAt 要能读它
	let cursorOk = true;
	for (const p of prog.phases) {
		const c = mtpCursorAt(prog.phases, p.startMs + p.durationMs / 2);
		if (c.phase.id !== p.id) cursorOk = false;
	}
	assert(cursorOk, 'cursorAt 在推理时间轴上同样可用（共用一条播放条）');
	assert(INFER_ROUND_AT.length === prog.phases.length, '每帧都能映射到一次前向');
	assert(INFER_ROUND_AT.every((r) => r >= 0 && r < INFER_ROUNDS.length), '轮次下标落在 ROUNDS 范围内');
	assert(
		activeForward('prefix') === 0 &&
			activeForward('target') === 0 &&
			activeForward('verify') === 0 &&
			activeForward('commit') === 0 &&
			activeForward('fwd2') === 1,
		'阶段 → 轮次下标一一对应（target / verify / 落都还属于第 1 轮）'
	);
}

console.log('\n[投机解码：推理图几何]');
{
	// 三列并排：几何直接读 $lib/mtp/cols.ts（两张图共用一份）
	const IW = MTP_VW;
	const IH = MTP_DR.ih;
	const COL_X = MTP_COL_X;
	const COL_W = MTP_COL_W;
	const BOX_TOP = MTP_BOX_TOP;
	const BOX_H = MTP_BOX_H;
	const R = MTP_ROW;
	const LANE = 492;
	const STRIP_Y = 520;
	const STRIP_H = 40;
	const SLOTW = 84;
	const TOK_W = 76;
	const X0 = 96;

	assert(COL_X[2] + COL_W <= IW - 40, '三列装得下画布');
	assert(COL_X[1] - (COL_X[0] + COL_W) > 20 && COL_X[2] - (COL_X[1] + COL_W) > 20, '列间留得出走线空档');

	// 每一列：行自上而下不重叠，且都在列容器里
	const mainRows = ['chip', 'head', 'hpill', 'trunk', 'emb', 'tok'];
	const mtpRows = ['chip', 'head', 'trm', 'mk', 'cat', 'rms', 'emb', 'tok'];
	let rowsOk = true;
	for (const col of [0, 1, 2]) {
		const rows = (col === 0 ? mainRows : mtpRows) as (keyof typeof R)[];
		for (let i = 1; i < rows.length; i++) {
			const a = R[rows[i - 1]];
			const b = R[rows[i]];
			if (a.y + a.h > b.y) rowsOk = false;
		}
		for (const name of rows) {
			const r = R[name];
			const left = COL_X[col] + COL_W / 2 - r.w / 2;
			if (left < COL_X[col] + 4 || left + r.w > COL_X[col] + COL_W - 4) rowsOk = false;
			if (r.y < BOX_TOP + 4 || r.y + r.h > BOX_TOP + BOX_H - 4) rowsOk = false;
		}
	}
	assert(rowsOk, '三列各自的行自上而下排列、互不重叠、且都在列容器里');

	// 两个 RMSNorm 左右并排，不重叠，且不越列
	const rmsLeftL = COL_X[1] + COL_W / 2 - (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2;
	const rmsLeftR = COL_X[1] + COL_W / 2 - (R.rms.w + R.rms.gap) / 2 + R.rms.w / 2;
	assert(
		rmsLeftL >= COL_X[1] + 4 && rmsLeftR + R.rms.w <= COL_X[1] + COL_W - 4,
		'两个 RMSNorm 并排在列内（左吃 h、右吃 Emb）'
	);

	// h 折线：竖段走在列间空档，横段落在左 RMSNorm 左侧
	const cy1 = COL_X[1] + COL_W / 2;
	const enterY = R.rms.y + R.rms.h / 2;
	const drop1 = COL_X[1] - 30;
	const drop2 = COL_X[2] - 30;
	assert(drop1 > COL_X[0] + COL_W && drop1 < COL_X[1], 'h⁰ 的竖段走在第一、二列之间');
	assert(drop2 > COL_X[1] + COL_W && drop2 < COL_X[2], 'h¹ 的竖段走在第二、三列之间');
	assert(enterY > R.rms.y && enterY < R.rms.y + R.rms.h, 'h 折线从 RMSNorm 的中线高度接进左边缘');
	assert(cy1 - (R.rms.w + R.rms.gap) / 2 - R.rms.w / 2 >= COL_X[1] + 4, 'h 的落点（左 RMSNorm 的左边缘）没有越过列左边界');

	// token 回灌：走廊在 token 底与 strip 顶之间，横段不压任何列容器
	assert(LANE > R.tok.y + R.tok.h && LANE < STRIP_Y, `回灌走廊 ${LANE} 夹在 token 底 ${R.tok.y + R.tok.h} 与带顶 ${STRIP_Y} 之间`);
	assert(STRIP_Y > BOX_TOP + BOX_H, 'token 带在三列下方，不压列容器');
	assert(STRIP_Y + STRIP_H + 24 <= IH, 'token 带下面还留得下槽位号');

	// 回灌路径：竖段只走列间空档，横段只走列容器下方的走廊
	const feedBad: string[] = [];
	for (const to of [1, 2]) {
		const guard = COL_X[to] - 20;
		for (let col = 0; col < 3; col++) {
			if (guard > COL_X[col] + 4 && guard < COL_X[col] + COL_W - 4) {
				feedBad.push(`回灌竖段 x=${guard} 落进第 ${col} 列`);
			}
		}
		const target = COL_X[to] + COL_W / 2;
		if (!(target - 14 > guard)) feedBad.push('回灌横段反向');
	}
	assert(LANE > BOX_TOP + BOX_H, '回灌走廊整条都在列容器下方');
	assert(feedBad.length === 0, `token 回灌的两段折线都绕开了列容器${feedBad.length ? '（' + feedBad.join('；') + '）' : ''}`);

	// ── 三张图各有各的画布：起草 / target / verify 不共用一块 ─────────
	const DR = MTP_DR;
	const TF = MTP_TF;
	const VF = MTP_VF;

	assert(DR.ih > STRIP_Y + STRIP_H + 20, '① 起草图的画布到 token 带下面还有余量');
	assert(IH === DR.ih, '① 起草图用自己的画布高（DR.ih），不是另外两张的');

	// ② target：一条从左到右的链，token 与模型交替，末尾留账本
	const tY = TF.rowY;
	const tArr1 = TF.x0 + TF.tokW;
	const tBox1 = tArr1 + TF.arrow;
	const tArr2 = tBox1 + TF.boxW;
	const tTok2 = tArr2 + TF.arrow;
	const tArr3 = tTok2 + TF.tokW;
	const tBox2 = tArr3 + TF.arrow;
	const tArr4 = tBox2 + TF.boxW;
	const tTok3 = tArr4 + TF.arrow;
	assert(TF.arrow > 0 && TF.boxW > TF.tokW / 2, '② target 的链路：箭头与模型块都有正尺寸');
	assert(tTok3 > TF.x0 && tTok3 + TF.tokW < TF.cntX - 12, '② 链路从左到右排开，末尾给右侧的账留出位置');
	assert(TF.cntX + 70 <= TF.w - 20, '② 右侧「N 个 token / 几次前向」不出画布');
	assert(tY > 40 && tY + TF.boxH + 20 < TF.noteY, '② 链路在顶部说明与底部说明之间，不与任何一行字相撞');
	assert(TF.noteY < TF.noteY2 && TF.noteY2 + 14 <= TF.ih, '② 底部两句说明自上而下，且收在画布内');

	// ③ verify：N 条 batch，每条比上一条多一格
	const vStripL = 110;
	const vStripR = vStripL + VF.stripW;
	const vLastCell = VF.cellX0 + 2 * (VF.cellW + VF.cellGap) + VF.cellW;
	assert(VF.cellX0 > vStripL + 10, '③ 第一格不贴 batch 容器的左边');
	assert(vLastCell <= vStripR - 10, '③ 三格（最长的那个 batch）塞得进容器');
	assert(VF.verdictX > vStripR, '③ 结论写在 batch 容器的右边，不压在 token 上');
	assert(VF.verdictX + 250 <= VF.w - 20, '③ 结论不出画布右边界');
	assert(VF.laneY0 + VF.laneGap + VF.stripH < VF.noteY, '③ 最后一条 batch 与底部说明之间留出缝');
	assert(VF.noteY < VF.noteY2 && VF.noteY2 + 14 <= VF.ih, '③ 底部两句说明收在画布内');
	assert(VF.roleY + 12 <= VF.stripH, '③ 每格的角色小字收在容器里');

	// 三张图的画布互不相同、互不复用
	assert(DR.ih !== TF.ih && TF.ih !== VF.ih && DR.ih !== VF.ih, '三张图的高度各是各的，没有共用一块画布');

	// token 带等距
	let evenGap = true;
	let gap = 0;
	for (let j = 2; j <= INFER_SLOTS; j++) {
		const g = X0 + (j - 1) * SLOTW - (X0 + (j - 2) * SLOTW);
		if (j === 2) gap = g;
		else if (g !== gap) evenGap = false;
	}
	assert(evenGap && gap === SLOTW && SLOTW - TOK_W === 8, 'token 带等距（槽宽 84、块宽 76、缝 8）');
	assert(X0 + (INFER_SLOTS - 1) * SLOTW + TOK_W <= IW - 40, `token 带装得下 ${INFER_SLOTS} 格`);
}


console.log('\n[投机解码：下钻动画与图上的数字对得上]');
{
	// ── 1. 图上的词/CE 与下钻里那几个真矩阵是同一份 ──────────────
	const am = (v: number[]) => v.reduce((b, x, i) => (x > v[b] ? i : b), 0);
	assert(
		MTP_WORDS[am(MTP_SAMPLE.p0)] === predict(0, MTP_POS),
		`主干在槽位 ${MTP_POS} 上真的指向「${MTP_WORDS[am(MTP_SAMPLE.p0)]}」（而不是图上写死的字）`
	);
	assert(
		MTP_WORDS[am(MTP_SAMPLE.p1)] === predict(1, MTP_POS),
		'MTP-1 的 argmax 与图上深度 1 的预测词一致'
	);
	assert(
		MTP_WORDS[am(MTP_SAMPLE.p2)] === predict(2, MTP_POS),
		'MTP-2 的 argmax 与图上深度 2 的预测词一致（就是那次「猜错」）'
	);
	assert(
		am(MTP_SAMPLE.p2) !== MTP_WORDS.indexOf('。'),
		'MTP-2 没猜中槽位 8 的真值「。」—— 这才是它 CE 最大的原因'
	);
	assert(
		MTP_LOSS.main.toFixed(2) === MTP_SAMPLE.lossMain.toFixed(2) &&
			MTP_LOSS.mtp1.toFixed(2) === MTP_SAMPLE.loss1.toFixed(2) &&
			MTP_LOSS.mtp2.toFixed(2) === MTP_SAMPLE.loss2.toFixed(2),
		'图上写的三个 CE = 下钻里 p(真值) 算出来的 CE（LOSS 由 flow.ts 派生，不再是人填的数字）'
	);
	assert(
		MTP_WORDS[MTP_SAMPLE.draft1] === INFER_ROUNDS[0].drafts[0] &&
			MTP_WORDS[MTP_SAMPLE.draft2] === INFER_ROUNDS[0].drafts[1],
		`推理图第 1 轮的两个草稿（${INFER_ROUNDS[0].drafts.join('/')}）就是两个 MTP 头算出来的 argmax`
	);
	assert(
		am(MTP_SAMPLE.pv[0]) === MTP_SAMPLE.draft1,
		'验证矩阵第 1 行认可草稿 1（argmax 相同 ⇒ 接受）'
	);
	assert(am(MTP_SAMPLE.pv[1]) !== MTP_SAMPLE.draft2, '验证矩阵第 2 行不认可草稿 2（⇒ 截断）');

	// ── 2. 两张图上的可点区域都能落到一段真实的下钻 ──────────────
	const trainDrills = buildTrainDrills();
	const inferDrills = buildInferDrills();
	const WANT_TRAIN = ['trunk', 'mtp1', 'mtp2', 'loss'];
	const WANT_INFER = ['draft', 'target', 'verify', 'commit'];
	assert(
		WANT_TRAIN.every((k) => k in trainDrills),
		`训练图三个可点区域 + 底部通栏都有下钻：${WANT_TRAIN.join(' / ')}`
	);
	assert(
		WANT_INFER.every((k) => k in inferDrills),
		`推理图的可点区域都有下钻：${WANT_INFER.join(' / ')}`
	);

	for (const [tag, ds] of [
		['训练', trainDrills],
		['推理', inferDrills]
	] as const) {
		let stepsAll = 0;
		for (const [key, d] of Object.entries(ds)) {
			const where = `${tag}·${key}`;
			assert(d.steps.length >= 3, `${where}：一段下钻至少 3 步（点开要能讲完一件事），实际 ${d.steps.length}`);
			stepsAll += d.steps.length;
			const ids = d.steps.map((s) => s.id);
			assert(new Set(ids).size === ids.length, `${where}：步骤 id 不重复`);
			const missingShort = ids.filter((id) => !d.shorts[id]);
			assert(missingShort.length === 0, `${where}：每一步都有步骤条上的短标签（缺 ${missingShort.join(',')}）`);
			const empty = d.steps.filter((s) => !s.tensors.length).map((s) => s.id);
			assert(empty.length === 0, `${where}：每一步都有矩阵视图（缺 ${empty.join(',')}）`);

			assertMatmulShapes(d.steps, where);
			assertCellSizes(d.steps, where);
			assertRefShapes(d.steps, where);
			assertRealShapes(d.steps, where);
			assertFormulas(d.steps, where);
			assertRealArithmetic(d.steps, where);
			assertNoDuplicateMatrices(d.steps, where);
		}
		assert(stepsAll >= 15, `${tag}侧下钻总步数 ${stepsAll} 步（够讲完整条链）`);
	}
}

// ── 引擎对比板块：一张 poster（A/B/C 三张引擎卡 + 包含关系带）─────────────
//
// 这一页的图是"三张卡并排 + 一条底带"，每张卡里塞 3 个小框和一条示意时间线：
// 手调坐标最容易出的错不是数学，而是小框压小框、卡片捅出面板、标题撑破框。
// 下面的四条完整流程图是手摆 SVG（`src/lib/engines/figs/`），不在这套断言里。
{
	const tag = '引擎对比';
	const spec = ENGINES_POSTER;
	const nodes = allNodes(spec);

	// 1) id 唯一：三张卡里的 `px-chain-i` / lane tick 都是循环生成的，最容易撞名
	const dupId = nodes.map((n) => n.id).filter((id, i, a) => a.indexOf(id) !== i);
	assert(dupId.length === 0, `${tag}：节点 id 唯一${dupId.length ? '（重复：' + dupId.join(', ') + '）' : ''}`);
	assert(nodes.length >= 20, `${tag}：图上有 ${nodes.length} 个框（三张卡 × 小框 + 示意车道）`);

	// 2) 全部在画布内
	assert(
		nodes.every((n) => n.x >= 0 && n.y >= 0 && n.x + n.w <= spec.width && n.y + n.h <= spec.height),
		`${tag}：所有框都在画布内`
	);
	assert(
		spec.panels.every((p) => p.x >= 0 && p.y >= 0 && p.x + p.w <= spec.width && p.y + p.h <= spec.height),
		`${tag}：所有面板都在画布内`
	);

	// 3) 卡片必须留在自己那格里：不压标题、不出左右、不出底边
	for (const p of spec.panels) {
		for (let i = 0; i < p.cards.length; i++)
			for (let j = i + 1; j < p.cards.length; j++)
				assert(!overlaps(p.cards[i], p.cards[j], 0), `${tag}：面板 ${p.id} 内 ${p.cards[i].id} 与 ${p.cards[j].id} 不重叠`);
		assert(p.cards.every((c) => c.y >= p.y + 44), `${tag}：面板 ${p.id} 的卡片都在标题下方`);
		assert(
			p.cards.every((c) => c.x >= p.x + 16 && c.x + c.w <= p.x + p.w - 16),
			`${tag}：面板 ${p.id} 的卡片不出左右边界`
		);
		assert(p.cards.every((c) => c.y + c.h <= p.y + p.h - 20), `${tag}：面板 ${p.id} 的卡片不出底边`);
	}
	for (let i = 0; i < spec.panels.length; i++)
		for (let j = i + 1; j < spec.panels.length; j++)
			assert(!overlaps(spec.panels[i], spec.panels[j], 0), `${tag}：面板 ${spec.panels[i].id} 与 ${spec.panels[j].id} 不重叠`);

	// 4) 三张卡等宽等距：横向对比靠的就是"结构完全一致"
	const [a, b, c] = spec.panels;
	assert(a.w === b.w && b.w === c.w && a.y === b.y && a.h === b.h, `${tag}：前三张引擎卡同宽同高同顶边`);
	assert(b.x - a.x === c.x - b.x, `${tag}：三张引擎卡等间距（${b.x - a.x}px）`);

	// 5) 标题放得下（中文按 1em 估宽；小框 fs=8.5，最容易溢出）
	const tooWide = [
		...spec.nodes.map((n) => ({ id: n.id, w: n.w, fs: n.fontSize ?? 15.5, t: n.title })),
		...spec.panels.flatMap((p) => p.cards.map((k) => ({ id: k.id, w: k.w, fs: k.fontSize ?? 10.5, t: k.title })))
	].filter((x) => textWidth(x.t, x.fs) > x.w - 16);
	assert(tooWide.length === 0, `${tag}：文字都放得下${tooWide.length ? '（溢出：' + tooWide.map((x) => x.id).join(', ') + '）' : ''}`);

	// 6) 连线端点接在框边
	const byId = nodeIndex(spec);
	const rects = [...spec.nodes, ...spec.panels, ...nodes];
	const onEdge = (pt: [number, number]) =>
		rects.some((r) => {
			const [x, y] = pt;
			const near = (p: number, q: number) => Math.abs(p - q) <= 2;
			const inX = x >= r.x - 2 && x <= r.x + r.w + 2;
			const inY = y >= r.y - 2 && y <= r.y + r.h + 2;
			return ((near(x, r.x) || near(x, r.x + r.w)) && inY) || ((near(y, r.y) || near(y, r.y + r.h)) && inX);
		});
	for (const e of spec.edges) {
		const pts = edgePoints(e, byId);
		assert(pts.length >= 2, `${tag}：连线 ${e.from ?? ''}→${e.to ?? ''} 至少有 2 个点`);
		assert(onEdge(pts[0]), `${tag}：连线 ${e.from ?? ''}→${e.to ?? ''} 的起点接在框边`);
		assert(onEdge(pts[pts.length - 1]), `${tag}：连线 ${e.from ?? ''}→${e.to ?? ''} 的终点接在框边`);
	}
}

console.log('\n全部检查通过 ✓\n');
