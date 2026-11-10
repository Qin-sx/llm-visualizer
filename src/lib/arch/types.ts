/**
 * 总体架构图（poster）——「图当索引，动画在下钻」。
 *
 * 页面结构：
 *
 *   ① 一张纵向主干 + 若干虚线放大面板的**总图**，一眼看清整个模型有几段
 *   ② 图上带 ▶ 的框可点 → 下方展开它自己的**动画**（Step[] + StepPanel）
 *   ③ 点到哪一段，总图就高亮那一段
 *
 * 为什么单独一层（`arch/`）而不是塞进 `core/`：`core/` 讲的是「一步算子怎么画」
 * （Step / TensorView / 时间轴），这里是「整个模型长什么样」（节点 / 分组 / 引出线）。
 * 两者是**正交**的：poster 引用下钻 id，但 poster 本身不参与流程构建，
 * `core/` 也完全不知道 poster 的存在。
 *
 * 坐标一律是**逻辑坐标**（像设计稿），渲染层整体 `scale` 到容器宽度；
 * 不做自动布局——手调坐标 + verify 的几何断言，比自动布局稳定得多。
 */

/** 语义色：同一种颜色在图里始终表示同一类东西（全站一致） */
export type Tone =
	| 'io'
	| 'attn'
	| 'ffn'
	| 'state'
	| 'white'
	| 'in'
	| 'tensor'
	| 'out'
	| 'op'
	| 'bar';

/** 框的四个边——连线默认接在边的中点，用 `offset` 可以沿边平移 */
export type Side = 't' | 'b' | 'l' | 'r';

/** 图上的一个框（主干节点，或面板里的一个小框——两者同一个结构） */
export interface PosterNode {
	id: string;
	/** 框里第一行（名字） */
	title: string;
	/** 框里第二行（小字：形状 / 规模 / 一句话） */
	sub?: string;
	x: number;
	y: number;
	w: number;
	h: number;
	tone?: Tone;
	/** 有值 = 可点，点开看这个下钻（值是 `DrillSpec.id`） */
	drill?: string;
	/**
	 * 这个框代表哪些**步骤**（`Step.id`）：点了跳到第一个，播放到其中任一步时自己亮起来。
	 *
	 * 与 `drill` 的区别：`drill` 是"换一段内容"，`picks` 是"在当前这段里挪到某一步"。
	 * 面板里的卡片（`GN → SiLU → Conv3×3`）用 `picks` 反向绑到动画上，
	 * 于是"上图"和"下面的矩阵动画"是**双向**的：点图跳步，走到哪步图亮哪块。
	 */
	picks?: string[];
	/** 还没有动画：显示灰色 ▶ 但不响应点击 */
	soon?: boolean;
	/** 字号覆盖（默认 15.5；面板里的窄框用 9.5~11） */
	fontSize?: number;
	/** 居中单行（面板里的小框默认居中；主干节点是左对齐两行） */
	center?: boolean;
}

/** 虚线分组框（如 `× T 步`、`× 12 block`） */
export interface PosterGroup {
	id: string;
	/** 左上角的标签，如 `× T 步（循环体）` */
	label: string;
	/** 框顶居中的一行公式（如 `Y = GeLU(XA)`）；不传就不画 */
	heading?: string;
	/** 框底居中的一行注（如 `A = [A₁, A₂]`）；不传就不画 */
	caption?: string;
	x: number;
	y: number;
	w: number;
	h: number;
}

/** 虚线放大面板（右侧那些「① ② ③」） */
/** 取景框档位：`s` 小 / `m` 中 / `l` 大 —— 越大图越大、下面的动画区越小 */
export type PosterCap = 's' | 'm' | 'l';

/** 面板内的一行小字标签（分区标题），坐标同样是画布坐标 */
export interface PosterLabel {
	text: string;
	x: number;
	y: number;
	fs?: number;
}

export interface PosterPanel {
	id: string;
	title: string;
	x: number;
	y: number;
	w: number;
	h: number;
	tone?: Tone;
	/** 面板里的框（坐标是**画布坐标**，不是面板相对坐标——与主干共用一套线，连线才好写） */
	cards: PosterNode[];
	/**
	 * 面板里的**行标签**（如 `① ResBlock`）：纯文字，不占框、不可点。
	 * 三段并排的小框如果没有标签，读者只能靠猜哪一行是什么——这正是面板 ② 最初"乱"的原因。
	 */
	labels?: PosterLabel[];
	/** 面板底部的说明文字（每行一条，`\n` 由渲染层拆） */
	notes?: string[];
	/** 点面板标题也能下钻 */
	drill?: string;
	soon?: boolean;
}

/**
 * 一条连线。
 *
 * - 有 `from` / `to`：接在两个框的边上（`fromSide` → `toSide`），中间自动正交折一次；
 * - 只有 `points`：直接照点列画（用于绕行的立管、循环回边、面板引出线）。
 *
 * `arrow: false` 画虚线引出线（面板与主干之间的「放大」关系，不是数据流）。
 */
export interface PosterEdge {
	from?: string;
	to?: string;
	fromSide?: Side;
	toSide?: Side;
	/** 从基准点沿边平移（px），用于同一侧要多根线时错开 */
	fromOffset?: number;
	toOffset?: number;
	/** 显式折线（逻辑坐标点列） */
	points?: [number, number][];
	/** 箭头旁的单行小字，如 `[4×64×64]` */
	dim?: string;
	/** 标注相对箭头的位置：`l` 放左边、`r` 放右边（默认 r） */
	dimSide?: 'l' | 'r';
	dashed?: boolean;
	arrow?: boolean;
	tone?: 'flow' | 'loop' | 'leader';
}

export interface PosterLegendItem {
	label: string;
	tone: Tone;
}

export interface PosterSpec {
	id: string;
	/** 顶部大标题 */
	title: string;
	/** 副标题（一行小字） */
	subtitle?: string;
	/** 逻辑画布尺寸（渲染时整体缩放到容器宽度） */
	width: number;
	height: number;
	nodes: PosterNode[];
	groups: PosterGroup[];
	panels: PosterPanel[];
	edges: PosterEdge[];
	legend?: PosterLegendItem[];
	/**
	 * 图例的左下角位置（可选）。
	 *
	 * 不给时按"右下角固定偏移"摆——那是给 SD 那张 1700 宽、右下角留白的图用的。
	 * 图一宽就摆得下；图窄、右边全是面板时（如 LLM 那张），必须由作图处指定位置，
	 * 否则图例会压在面板上。
	 */
	legendAt?: { x: number; y: number };
}

/** 下钻内容：一个 id 对应一段动画（`arch/drills.ts` 里装配） */
export interface DrillSpec {
	id: string;
	/** 展开区顶部的标题 */
	title: string;
	/** 一句话说明 */
	desc: string;
	/** 这段动画的步骤（由 `lib/diffusion/*` 提供） */
	stepIds: string[];
}
