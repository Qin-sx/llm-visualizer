/**
 * "流程总览"：把整个 attention + MoE 拆成两类小组，横向串成一条连贯的流。
 *
 *   - **矩阵乘组**：左操作数在左下、右操作数在上、结果在右下
 *   - **单目运算组**：输入在左、输出在右（如 `S_h → P_h`，掩码 + softmax）
 *
 * 同一个矩阵在多个小组里出现时，用曲线把相邻两次出现连起来，
 * 于是"上一步的 Q 就是这一步的 Q"一眼可见。
 *
 * 数据完全从 `Step[]` 推导（只需给单目运算的产物标一个 `overview` 显示名）。
 */
import type { Mat, MatRef, Step, TensorView } from './types';
import { isAnimatable } from './steps';

export interface MatmulItem {
	kind: 'matmul';
	id: string;
	stepId: string;
	/** 左操作数（左下） */
	a: MatRef;
	/** 右操作数（右上） */
	b: MatRef;
	/** 结果（右下） */
	out: MatRef;
	/** 前置运算名，如 ['掩码', 'softmax']（标在节点上方） */
	ops?: string[];
	/** 并行分支个数（>1 时标 ×N） */
	parallel?: number;
}

export interface UnaryItem {
	kind: 'unary';
	id: string;
	stepId: string;
	/** 输入（左） */
	input: MatRef;
	/** 输出（右） */
	output: MatRef;
	/** 运算名，如 ['掩码', 'softmax'] */
	ops: string[];
	/** 并行分支个数（>1 时标 ×N） */
	parallel?: number;
}

export type OverviewItem = MatmulItem | UnaryItem;

/** 某个节点里出现的所有矩阵 key（用于高亮判断与连线） */
export function itemKeys(it: OverviewItem): string[] {
	return it.kind === 'matmul'
		? [refKey(it.a), refKey(it.b), refKey(it.out)]
		: [refKey(it.input), refKey(it.output)];
}

/** 统一 key：跨步骤复用的矩阵用 handoffId，其余用名字 */
export function refKey(ref: { name: string; handoffId?: string }): string {
	return ref.handoffId ?? ref.name;
}

/**
 * 从 `Step[]` 推导总览节点——**一步一个节点**。
 *
 * "一个矩阵乘 / 一个单目运算各出一个节点"会让节点数超过步骤数、看着比详情页还碎，
 * 所以一步只出一个节点：
 *   - 这一步最后一段是矩阵乘（含链式变换 / 链式拼接的第二段）→ 出**矩阵乘节点**；
 *   - 否则出**单目节点**；
 *   - 前面几段的运算名挂在节点的 `ops` 上（如 `掩码 → softmax` 标在 `O_h = P_h·V_h` 上方）；
 *   - 并行分支（一个 token 同时过多个专家）只画第一个 + `×N` 角标。
 *
 * `matrix` / `row` / `bars` / `ewise` 这几类视图**没有具名操作数**可画，
 * 由视图自己在 `TensorViewBase.overview` 里声明"它在总览里叫什么"；连续几个这样的视图
 * 按先后串成 `input → output`（如组内加权平均的 `w ⊙ v → v̄`）。
 * 没声明 `overview` 的就不出节点——否则整步会静默消失。
 */
export function buildOverviewItems(steps: Step[]): OverviewItem[] {
	const items: OverviewItem[] = [];

	for (const step of steps) {
		const anim = step.tensors.filter(isAnimatableView);
		if (!anim.length) continue;

		const ops: string[] = [];
		/** 最后一段的"形状"：矩阵乘 or 单目 */
		let node: OverviewItem | null = null;
		/** 并行分支个数 */
		let parallel = 1;
		/** 当前节点的来源行（并行的 ×N 只统计**同行**的分支——不同行的并行是另一回事） */
		let nodeRow: number | undefined;
		/** 当前节点的来源动画阶段（同 `phase` 才算同一并行分支；不同 phase = 链内先后，不计 ×N） */
		let nodePhase: number | undefined;

		for (const t of anim) {
			const before: OverviewItem | null = node;
			// 并行行（一个 token 同时过多个专家）：只让第一个视图出节点，其余只计数。
			// 必须同行才算：`-indexer-w` 里矩阵乘（row 1）之后的两个 ewise（row 2、parallel）
			// 是它们自己的并行分支，不能算到矩阵乘头上。
			if (t.parallel && node && t.row === nodeRow && (t.phase ?? 0) === nodePhase) {
				parallel++;
				continue;
			}
			switch (t.kind) {
				case 'matmul': {
					node = { kind: 'matmul', id: `${step.id}:${t.name}`, stepId: step.id, a: t.a, b: t.b, out: t.out };
					break;
				}
				case 'ewise': {
					// 逐元素二元运算（如 `v_t − p_t → e_t`）：a/b/out 都是具名操作数，
					// 与 matmul 同构，总览直接画成"a 与 b → out"（以前ewise
					// 只能靠 `overview` 声明出节点，单独成步时会整段消失）
					node = { kind: 'matmul', id: `${step.id}:${t.name}`, stepId: step.id, a: t.a, b: t.b, out: t.out };
					break;
				}
				case 'transform': {
					if (t.preMask) ops.push('掩码');
					ops.push(t.op);
					if (t.then?.b) {
						node = { kind: 'matmul', id: `${step.id}:${t.name}:then`, stepId: step.id, a: t.output, b: t.then.b, out: t.then.result };
						// 链尾还有一段逐行变换（`tail`，如逆 RoPE）：节点仍是这次矩阵乘，
						// 只把它的名字带上，免得总览里"这一步干了什么"漏掉半截
						if (t.tail) ops.push(t.tail.op);
					} else if (t.then) {
						ops.push(t.then.op);
						if (t.tail) ops.push(t.tail.op);
						// 链尾有 `tail` 时，整条链的**最终产物**是 tail.result
						node = { kind: 'unary', id: `${step.id}:${t.name}`, stepId: step.id, input: t.input, output: t.tail?.result ?? t.then.result, ops: [...ops] };
					} else {
						node = { kind: 'unary', id: `${step.id}:${t.name}`, stepId: step.id, input: t.input, output: t.output, ops: [...ops] };
					}
					break;
				}
				case 'concat': {
					ops.push('拼接');
					if (t.then) {
						node = { kind: 'matmul', id: `${step.id}:${t.name}:then`, stepId: step.id, a: t.result, b: t.then.b, out: t.then.result };
					} else {
						const first = t.parts[0];
						node = first
							? { kind: 'unary', id: `${step.id}:${t.name}`, stepId: step.id, input: first, output: t.result, ops: [...ops] }
							: null;
					}
					break;
				}
				case 'sum': {
					ops.push('加权求和');
					if (t.then) ops.push('叠加共享专家');
					const first = t.terms[0];
					if (first) {
						node = {
							kind: 'unary',
							id: `${step.id}:${t.name}`,
							stepId: step.id,
							input: first,
							output: t.then?.result ?? t.result,
							ops: [...ops]
						};
					}
					break;
				}
				case 'lookup': {
					ops.push('查表');
					node = {
						kind: 'unary',
						id: `${step.id}:${t.name}`,
						stepId: step.id,
						input: t.table,
						output: t.result,
						ops: [...ops]
					};
					break;
				}
				case 'loop': {
					// 状态循环：常驻 S 就地更新（update 模式）或输入条 → 结果行（pred / err 模式）。
					// 总览画成"状态循环: k_t → p_t" / "v_t → e_t" / "S → S"
					ops.push('状态循环');
					const first = t.rounds[0];
					const mkRef = (name: string | undefined, len: number | undefined, data?: number[]) =>
						name ? { name, shape: [1, len ?? 1], data: data ? [data] : undefined } : undefined;
					const input =
						t.state ??
						(first ? mkRef(first.inputs[0]?.name, first.inputs[0]?.data.length, first.inputs[0]?.data) : undefined);
					const output =
						t.state ??
						(first?.result ? mkRef(first.result.name, first.result.data.length, first.result.data) : input);
					if (input) {
						node = {
							kind: 'unary',
							id: `${step.id}:${t.name}`,
							stepId: step.id,
							input,
							output: output ?? input,
							ops: [...ops]
						};
					}
					break;
				}
				default:
					break;
			}
			// 这一步的 switch 换过节点的话，记下它的行（供并行的同行判断）
			if (node !== before) {
				nodeRow = t.row;
				nodePhase = t.phase ?? 0;
			}
		}

		// 上面只处理"自带具名操作数"的视图。`matrix` / `row` / `bars` / `ewise` 这几类没有
		// 操作数可画，靠视图自己声明的 `overview` 显示名：这一步里第一个声明的是**输入**、
		// 最后一个声明的是**输出**（如组内加权平均 `w ⊙ v → v̄`）。
		//
		// 合并页（`-compress-pool` 吞并了 `-compress-kv`）两者都有：链式视图（transform）
		// 推出了节点（`v̄ → 压缩 KV`），而它的 input 正是 `overview` 声明的**最后一个**
		// （`v̄`）——真正的起点是声明的第一个（`w ⊙ v`）。把节点输入换成它，总览里这一步
		// 才从源头讲起（`w ⊙ v → 压缩 KV`，中间那段是这一页的细节）。
		//
		// 这里遍历**全部**张量而不是只遍历动画视图：命名"这一步产出了什么"的那一块
		// 不一定是动画的那一块（CSA 的 `-indexer-logits`：节点由 Σ 推出（`头0·w0 → I`），
		// 但"挑出了什么"由下面那一行 `top-k` 说明）。
		// 具名节点优先——已经推出节点时不再覆盖（`-compress-kv` 这类步骤两者都有）。
		if (!node) {
			const named = step.tensors.map(synthRef).filter((r): r is MatRef => !!r);
			if (named.length >= 2) {
				node = {
					kind: 'unary',
					id: `${step.id}:overview`,
					stepId: step.id,
					input: named[0],
					output: named[named.length - 1],
					ops: [...ops]
				};
			}
		} else if (node.kind === 'unary') {
			const named = step.tensors.map(synthRef).filter((r): r is MatRef => !!r);
			if (named.length >= 2 && named[named.length - 1]?.name === node.input.name) {
				node = { ...node, input: named[0] };
			}
		}

		if (!node) continue;
		// 单目节点的 ops 是它自己的（已含运算名）；矩阵乘节点的 ops 是"前置运算"
		const item: OverviewItem =
			node.kind === 'matmul' ? { ...node, ops: [...ops] } : node;
		items.push(parallel > 1 ? { ...item, parallel } : item);
	}

	return items;
}

/** 总览节点上挂的额外信息（前置运算名 / 并行个数） */
export interface OverviewItemExtra {
	/** 前置或本步的运算名，如 ['掩码', 'softmax']；矩阵乘节点上表示"前置运算" */
	ops: string[];
	/** 并行分支个数（>1 时界面上标 ×N） */
	parallel?: number;
}

/** 只认识"需要动画"的视图——和渲染层同一套判定（`core/steps.ts`） */
function isAnimatableView(t: TensorView): boolean {
	return isAnimatable(t);
}

/**
 * 把"没有具名操作数"的视图（`matrix` / `row` / `bars` / `ewise`）合成一个总览用的 `MatRef`。
 *
 * 名字来自视图自己声明的 `TensorViewBase.overview`（如 `'w ⊙ v'`、`'v̄'`）。
 * 没有声明就返回 `null`——那说明这一步本来就不该进总览，硬造一个名字只会画出
 * 一个看不懂的方框。`data` 只是顺带带上（`MiniBox` 只画名字 + 尺寸）。
 */
function synthRef(t: TensorView): MatRef | null {
	if (!t.overview) return null;
	const data =
		t.kind === 'matrix'
			? // 总览只画名字 + 尺寸（MiniBox），`null` 格的矩阵照样能当数据用
				(t.data as Mat)
			: t.kind === 'row' || t.kind === 'bars'
				? [t.data]
				: undefined;
	return { name: t.overview, shape: t.shape, label: t.label, data };
}

/**
 * 一个视图里所有"带 label 的矩阵引用"。
 *
 * 不同视图类型的挂载位置不同（矩阵乘是 a/b/out，变换是 input/output，拼接是 parts/result），
 * 集中在这里列出——新增视图类型时只要补一个 case，步骤号解析就不会漏。
 */
export function matRefsOf(t: TensorView): MatRef[] {
	switch (t.kind) {
		case 'matmul':
			return [t.a, t.b, t.out, ...(t.bPre ? [t.bPre.input] : [])];
		case 'ewise':
			return [t.a, t.b, t.out];
		case 'transform':
			return [
				t.input,
				t.output,
				...(t.then ? [...(t.then.b ? [t.then.b] : []), t.then.result] : []),
				...(t.tail ? [t.tail.result] : [])
			];
		case 'concat':
			return [...t.parts, t.result, ...(t.then ? [t.then.b, t.then.result] : [])];
		case 'sum':
			return [...t.terms, ...(t.termSide ?? []), t.result, ...(t.then ? [...t.then.terms, t.then.result] : [])];
		case 'lookup':
			return [t.table, t.result];
		case 'loop':
			// 常驻 S（update 模式才有；pred / err 的输入条与结果不是 MatRef，不参与计数）
			return t.state ? [t.state] : [];
		default:
			// `kvcache` 等没有矩阵引用的视图：不用解析步骤号占位符
			return [];
	}
}