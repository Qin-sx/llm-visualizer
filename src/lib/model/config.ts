/**
 * v0 精确尺寸配置。
 *
 * 尺寸选择的首要约束：**每个矩阵都要能逐格显示真实数字**。
 * 因此 d_model 取 8、权重取 8×8（64 格），一个矩阵在屏幕上约 280px 宽。
 * 真实 DeepSeek R1 的维度见 `REAL_R1`，界面上会标注缩小了多少倍。
 *
 * 缩放原则：**保留结构性特征，只缩绝对维度**。
 */
import type { ModelConfigLike } from '$lib/core/types';

export const CONFIG: ModelConfigLike & { seed: number } = {
	// ── 序列 ──────────────────────────────
	seq_len: 6, // 6 个 token
	// 词表：真实 129280，这里缩到 12。上限由"矩阵必须能逐格显示数字"倒推——
	// LM Head 的 logits 是一行 vocab 个数，列数超过 14 就会把格子压到 20px 以下、写不下数字
	// （与 d_model 取 8 是同一个约束）。
	vocab_size: 12,
	causal: true, // DeepSeek R1 是 decoder-only，注意力需施加因果掩码

	// ── 主干 ──────────────────────────────
	num_layers: 4, // 4 层
	d_model: 8, // 隐藏维度：8 维，一屏放得下
	first_k_dense: 3, // 前 3 层是 dense FFN、第 4 层起 MoE（真实 DeepSeek-R1 `first_k_dense_replace: 3`）

	// ── Attention（最简单的 MHA）──────────
	num_heads: 2, // 2 个头
	head_dim: 4, // 每头 4 维；2 × 4 = 8 = d_model

	// ── MLA（Multi-head Latent Attention）─────────────────
	// 维度按同一套原则缩放：**保留结构性特征，只缩绝对维度**。
	// 三个必须保住的特征：
	//   ① kv_lora_rank < q_lora_rank < d_model（真实 512 < 1536 < 7168）
	//   ② kv_lora_rank ≪ num_heads × qk_nope_head_dim，否则"压缩"看不出来
	//   ③ qk_rope_head_dim 取 2 而不是 1 —— RoPE 必须能旋转"一对"
	q_lora_rank: 3, // Q 的低秩维度（真实 1536）
	kv_lora_rank: 2, // KV 的共享潜向量维度（真实 512）★ MLA 的核心
	qk_nope_head_dim: 3, // 每头"不含位置编码"的 Q/K 维度（真实 128）
	qk_rope_head_dim: 2, // 每头位置编码占的维度（真实 64）——不可压缩，必须单独缓存
	v_head_dim: 3, // 每头 V 维度（真实 128，与 qk_nope_head_dim 相等）

	// ── Dense FFN（前 3 层）───────────────
	dense_intermediate: 8,

	// ── MoE（后 2 层）─────────────────────
	// 路由专家的中间维度**小于** d_model（R1 真实也是 2048 < 7168）：
	// 细粒度专家的特点，dense FFN 才是真的升维
	moe_intermediate: 4, // 每个专家的中间维度
	num_routed_experts: 4, // 4 个路由专家
	num_shared_experts: 1, // 1 个共享专家
	top_k: 2, // 每个 token 激活 2 个路由专家

	seed: 42
};

/**
 * DeepSeek R1 真实 config（`model/ds-r1/config.json`）。
 * 仅用于界面上标注"真实 size 是多少、缩小了几倍"。
 */
export const REAL_R1 = {
	num_layers: 61,
	d_model: 7168,
	num_heads: 128,
	head_dim: 128, // qk_nope_head_dim
	rope_head_dim: 64, // qk_rope_head_dim
	v_head_dim: 128,
	/** MLA 的低秩维度：KV 潜向量 512、Q 潜向量 1536 */
	kv_lora_rank: 512,
	q_lora_rank: 1536,
	dense_intermediate: 18432,
	moe_intermediate: 2048,
	num_routed_experts: 256,
	num_shared_experts: 1,
	top_k: 8,
	vocab_size: 129280
} as const;

/** 标注缩放倍数，如 "缩小 896×" */
export function scaleLabel(real: number, shown: number): string {
	if (shown <= 0) return '';
	const f = real / shown;
	if (f < 1.5) return '与真实同量级';
	if (f < 10) return `缩小 ${f.toFixed(1)}×`;
	return `缩小 ${Math.round(f)}×`;
}

export type LayerKind = 'dense' | 'moe';

/** 某层的 FFN 类型：前 `first_k_dense` 层是 dense FFN，其余是 MoE（V4 全 MoE） */
export function layerKind(cfg: ModelConfigLike, layer: number): LayerKind {
	return layer < cfg.first_k_dense ? 'dense' : 'moe';
}

/**
 * 默认插件组合——这是**配置**而非核心逻辑，所以允许出现具体插件名。
 * 对应 R1 的结构：前 N 层 dense，其余 MoE。
 */
export const DEFAULT_FFN_BY_KIND: Record<LayerKind, string> = {
	dense: 'dense-ffn',
	moe: 'deepseek-moe'
};

// ── DeepSeek V4-Flash ─────────────────────────────────────
/**
 * V4-Flash 的缩放版。结构取官方 4 层 parity harness（`compress_ratios=[0,0,4,128]`），
 * 所以层选择器还是 4 个 chip。
 *
 * 与 R1 版的两处结构性差别：
 *   ① **序列更长**（8 而不是 6）—— 压缩要有历史可压；
 *   ② **全 MoE**（没有 dense 层），前两层是纯 SWA 层。
 *
 * **三个"128/4"是怎么缩的**（用户定的）：真实的压缩比 `4` → `2`、`128` → `4`，
 * 滑窗 `128` → `4`。这样 8 个 token 下：CSA 压出 4 条、HCA 压出 2 条
 * （**方向不能反**：CSA 压得轻、条目多；HCA 压得狠、条目少）。
 *
 * 序列取 8 而不是 16 是**布局约束**，不是随便缩的：注意力分数矩阵要画成真正的
 * `matmul` 视图（能逐格写数字），它的列数 = 序列长度 + 压缩条目数 + 1(sink)，
 * 而 `MatmulView` 的格子边长是 `290/列数`、低于 20px 就写不下数字：
 *
 * | 序列 | SWA 列数/格子 | CSA 列数/格子 | HCA 列数/格子 |
 * | --- | --- | --- | --- |
 * | 16 | 17 / 17px ✗ | 25 / 15px ✗ | 21 / 15px ✗ |
 * | 8 | 9 / 32px ✓ | 13 / 22px ✓ | 11 / 26px ✓ |
 *
 * 16 的时候**三种层型都写不下数字**（连纯滑窗的 17 列也只有 17px），所以必须降到 8。
 */
export const V4_FLASH_CFG: ModelConfigLike & { seed: number } = {
	seq_len: 8, // 8 个 token：压缩比 2 → 4 条压缩条目，比 4 → 2 条
	vocab_size: 12,
	causal: true,

	num_layers: 4, // 官方 parity harness 的层数
	d_model: 8,
	first_k_dense: 0, // 全 MoE，没有 dense 层

	// ── 混合注意力（V4 的核心）──────────────
	// 每头 4 维 = 不含位置编码 2 + 位置编码 2（真实 448 + 64 = 512）。
	// 头维压得很小是**布局约束**：压缩器的 gate 要投影出 2·coff·head_dim 段
	// （重叠窗口下是 4·head_dim），再宽就写不下数字了。
	num_heads: 2,
	head_dim: 4,
	qk_nope_head_dim: 2,
	qk_rope_head_dim: 2,
	v_head_dim: 4, // K = V 共享，所以 V 的宽度就是 head_dim
	q_lora_rank: 4, // Q 的低秩潜向量（真实 1024）

	swa_window: 4, // 最近 4 个 token 用精确 KV（真实 128）——必须 < 序列长度，否则滑窗就退化成纯因果了
	compress_ratios: [0, 0, 2, 4], // 纯 SWA / 纯 SWA / CSA(真实 4) / HCA(真实 128)
	rope_theta: 10000, // 纯滑窗层用主 RoPE
	compress_rope_theta: 40000, // 压缩层改用压缩版 YaRN RoPE（真实 base 40000）

	index_n_heads: 2, // indexer 的头数（真实 64）
	index_head_dim: 2, // indexer 每头维度（真实 128）——比注意力的 head_dim=4 更窄，q^I 和 Q 一眼可分
	index_topk: 2, // 4 条压缩条目里挑 2 条（真实 512）

	o_groups: 2, // 输出投影分成 2 组各自降到低秩（真实 8 组）
	o_lora_rank: 4, // 每组降到 4 维再拼回来（真实 1024）

	// ── MoE（V4 全 MoE，复用 deepseek-moe 插件）──
	dense_intermediate: 8, // V4 没有 dense 层，这个字段用不上（类型要求）
	moe_intermediate: 4,
	num_routed_experts: 4,
	num_shared_experts: 1,
	top_k: 2,

	// ── mHC 混合残差流（真实 4 条，展示缩成 2 条）──────
	// 真实 `hc_mult = 4`（结构），但 4 条流并排太挤、页面复杂——展示只画 2 条，
	// 每个 mHC 页面都标注"真实 4 条流，此处只演示 2 条"。门控形状随 hc 缩放
	// （`mix = (2+hc)·hc = 8`，`fn: [8, 2×d_model]`，真实 `[24, 4×4096]`）。
	hc_mult: 2,
	hc_sinkhorn_iters: 20,
	hc_eps: 1e-6,

	// ── hash 路由（V4 前几层不学路由）──────
	// 真实 `num_hash_layers = 3`（前 3 层 hash），demo 用前 2 层：
	// 前 2 层（SWA 那两层）的 MoE 不学路由，直接按 token id 查哈希表选专家。
	n_hash_layers: 2,

	seed: 42
};

/** DeepSeek V4-Flash 真实 config（`model/ds-v4-flash/config.json`） */
export const REAL_V4_FLASH = {
	num_layers: 43,
	d_model: 4096,
	num_heads: 64,
	head_dim: 512, // qk_nope_head_dim 448 + qk_rope_head_dim 64
	rope_head_dim: 64,
	v_head_dim: 512, // K = V 共享
	q_lora_rank: 1024,
	swa_window: 128,
	compress_rope_theta: 40000,
	index_topk: 512,
	index_n_heads: 64,
	index_head_dim: 128,
	o_groups: 8,
	o_lora_rank: 1024,
	moe_intermediate: 2048,
	num_routed_experts: 256,
	num_shared_experts: 1,
	top_k: 6,
	vocab_size: 129280,
	// mHC：4 条并行残差流、Sinkhorn 迭代 20 次、eps 1e-6（config.json 与 sglang 默认一致）
	hc_mult: 4,
	hc_sinkhorn_iters: 20,
	hc_eps: 1e-6,
	// hash 路由：真实前 3 层不学路由（`num_hash_layers: 3`）
	n_hash_layers: 3
} as const;

/** 真实维度（界面上标注"真实 size 是多少、缩小了几倍"用） */
export type RealDims =
	| typeof REAL_R1
	| typeof REAL_V4_FLASH
	| typeof REAL_V4_1
	| typeof REAL_QWEN3_8
	| typeof REAL_GLM;

/**
 * 一个**代表模型**：缩放配置 + 真实维度 + 逐层结构。
 *
 * 注意力与 FFN 都按层定下来，UI 上就不再是"自由组合插件"——
 * 而是"选一个代表模型 + 选一层"。这样非法组合（如 MLA 配 V4）根本不存在。
 */
export interface ModelSpec {
	id: string;
	name: string;
	desc: string;
	cfg: ModelConfigLike & { seed: number };
	real: RealDims;
	/** 逐层的 FFN 插件 id */
	ffnByLayer: string[];
	/** 逐层的注意力插件 id；`null` = 这一层的注意力由用户在 `attnChoices` 里选 */
	attnByLayer: (string | null)[];
	/** 用户可挑的注意力语义（空 = 逐层固定，不给选） */
	attnChoices: string[];
	/** 层选择器上每层的标注（如 `dense` / `MoE` / `SWA` / `C4` / `C128`） */
	layerLabels: string[];
	/**
	 * 检视层层 chip 的色调（可选）：按层给颜色区分层类型（如 Qwen3.8 的 GDN 蓝 / GAttn 紫，
	 * 对齐 DeepSeek 的"层有颜色"——但 Qwen3.8 全 dense 没有 MoE 层，颜色区分落在注意力维度）。
	 * 值 = CSS 色调名（渲染成 `.layer-chip.tone-<名>`）。
	 */
	layerTones?: string[];
	/**
	 * 层选择器上的**分段标注**（可选）：在 `from` 号 chip 前面插一个分隔标签。
	 * V4.1 的 CED 用它标"编码器段 / 解码器段"（demo：编码器 0-4、解码器 5-7）。
	 */
	layerSegments?: { label: string; from: number }[];
	/**
	 * 真实层栈 = 这里列出的层**重复多少遍**（可选）。有它时，层选择器末尾标一个 `× N`，
	 * 说明"后面是同一个重复结构，省掉了"；`tail` 是不成整周期的余数（GLM 的 MTP 收尾层），
	 * `note` 放悬停说明。**层与层不一样、折不起来**的模型不填这个字段，层就逐层全列出来。
	 */
	layerRepeat?: { times: number; unit: '周期' | '层'; tail?: string; note?: string };
	/**
	 * 层故事里的残差形态：
	 * `none` = 没有残差阶段；`plain` = 普通残差（x + 子层输出，每层两次）；`mhc` = V4 的 mHC
	 * （`hc_mult` 条并行残差流 + 每子层 pre/post 混合 + 末尾 `hc_head` 压回）。
	 */
	residual: 'none' | 'plain' | 'mhc';
}

/** R1：前 3 层 dense FFN、其余 MoE；注意力可选 MHA / MLA */
export const R1_MODEL: ModelSpec = {
	id: 'r1',
	name: 'DeepSeek R1',
	desc: '61 层、MLA 注意力 + 细粒度 MoE。这里缩成 4 层（前 3 层 dense FFN、第 4 层起 MoE），注意力可选 MHA 或 MLA。',
	cfg: CONFIG,
	real: REAL_R1,
	ffnByLayer: ['dense-ffn', 'dense-ffn', 'dense-ffn', 'deepseek-moe'],
	attnByLayer: [null, null, null, null],
	attnChoices: ['mha', 'mla'],
	layerLabels: ['dense', 'dense', 'dense', 'MoE'],
	// 真实 61 层全是同一个 MLA + MoE，只有"前 3 层 dense"这一处例外
	layerRepeat: { times: 61, unit: '层', note: '真实 61 层：前 3 层 dense FFN，其余 58 层 MoE；注意力全是 MLA' },
	residual: 'plain'
};

/** V4-Flash：全 MoE；注意力逐层固定（纯 SWA / CSA / HCA） */
export const V4_FLASH_MODEL: ModelSpec = {
	id: 'v4-flash',
	name: 'DeepSeek V4-Flash',
	desc: '43 层全 MoE + 混合注意力：每层的注意力由 compress_ratios 决定——纯 SWA、CSA（4 倍压缩 + indexer 稀疏检索）或 HCA（128 倍压缩，稠密）。这里缩成官方的 4 层 parity 结构。',
	cfg: V4_FLASH_CFG,
	real: REAL_V4_FLASH,
	ffnByLayer: ['deepseek-moe', 'deepseek-moe', 'deepseek-moe', 'deepseek-moe'],
	attnByLayer: ['swa', 'swa', 'csa', 'hca'],
	attnChoices: [],
	layerLabels: ['SWA', 'SWA', 'C4', 'C128'],
	// V4 的残差是 mHC（4 条并行流）
	// 真实 43 层：全 MoE，注意力按 compress_ratios 在 SWA / C4 / C128 之间轮转
	layerRepeat: { times: 43, unit: '层', note: '真实 43 层：全 MoE，SWA / C4 / C128 三类层轮转（前 3 层还是 hash 路由）' },
	residual: 'mhc'
};

// ── DeepSeek V4.1-Flash ─────────────────────────────────
/**
 * V4.1-Flash 的缩放版（对照真实 config.json 逐条过完 verify 约束）：
 *
 *   `compress_ratios = [0,0,2,2,2,1,1,1]`（8 层）——层 0-1 纯 SWA、
 *   层 2 一个 ratio-2 Full（组 = 2-4）、层 5 一个 ratio-1 Full（= 候选源，组 = 5-7）、
 *   层 6 一个 Reindex（池内重打分）、其余 Reuse。
 *
 * 与 V4 的两处结构性差别（CSA2 / CED）：
 *   ① **只有 kv_source 层写压缩 KV**（`[2,5]`），其余层读共享池（`loc//ratio` 纯算术寻址）；
 *   ② **层 5 的全局 KV 从"编码器末态"投影**（层 4 的输出），解码器段共享这一份；
 *   ③ 压缩比只有 1 / 2（没有 4 / 128），**无重叠窗口、无 ape**；
 *   ④ `q_head_norm = false`（V4.1 删了每头 RMSNorm）；
 *   ⑤ Single-Pass mHC（`hc_pre_from_prev_sublayer = true`，数值上与顺序执行等价）。
 *
 * 格子尺寸的边界核算（C1）：`seq_len = 8` 是上界——最宽的一处是
 * 层 5 的打分矩阵（8 滑窗 + 8 全局 + 1 sink = 17 列 → 总列数 38 → 23px ≥ 20px），
 * 它的 softmax 链（`transformCellSize(17, hasTail)`）恰在 20px 边界，seq 不能再涨。
 */
export const V4_1_CFG: ModelConfigLike & { seed: number } = {
	seq_len: 8,
	vocab_size: 12,
	causal: true,

	num_layers: 8, // 真实 40（20 编码器 + 20 解码器）+ 3 DSpark 草稿
	d_model: 8,
	first_k_dense: 0, // 全 MoE

	// ── 混合注意力（CSA2）─────────────────
	// 头维与 V4 demo 一致（nope 2 + rope 2）；q_head_norm 关掉（V4.1 删每头 RMSNorm）
	num_heads: 2,
	head_dim: 4,
	qk_nope_head_dim: 2,
	qk_rope_head_dim: 2,
	v_head_dim: 4, // K = V 共享
	q_lora_rank: 4,

	swa_window: 4,
	compress_ratios: [0, 0, 2, 2, 2, 1, 1, 1],
	rope_theta: 10000,
	compress_rope_theta: 40000, // 演示值沿用 V4 demo（真实 160000）

	// ── CSA2 层间共享（核心）───────────────
	kv_source_layer_ids: [2, 5], // 层 2 = 编码器组 Full；层 5 = 解码器全局 KV 的 Full（= 候选源）
	index_source_layer_ids: [2, 5, 6], // 层 2/5 的 Full 自跑 indexer；层 6 = Reindex（池内重打分）
	candidate_source_layer_id: 5,
	candidate_topk_blocks: 2, // 真实 2048
	candidate_block_size: 2, // 真实 8 —— 候选池 = 2×2 = 4 条（真实 16,384）
	index_n_heads: 2,
	index_head_dim: 2,
	index_topk: 2, // 固定计数（不是比例）——这本身就是真实的语义

	o_groups: 2,
	o_lora_rank: 4,

	// ── mHC（Single-Pass 变体）────────────
	hc_mult: 2, // 真实 4，演示 2 条流
	hc_sinkhorn_iters: 20,
	hc_eps: 1e-6,
	hc_pre_from_prev_sublayer: true, // V4.1 = Single-Pass mHC
	q_head_norm: false, // V4.1 删每头 RMSNorm

	// ── MoE（无 hash 路由——V4.1 配置没有 num_hash_layers）──
	dense_intermediate: 8, // V4.1 没有 dense 层，字段用不上（类型要求）
	moe_intermediate: 4,
	num_routed_experts: 4,
	num_shared_experts: 1,
	top_k: 2,
	n_hash_layers: 0,

	// ── Engram（查表记忆）───────────────────────
	engram_layer_ids: [1], // 真实 [1, 14]（都在编码器段）；演示只挂层 1
	// 8 个 = seq_len；第 1 个 "The" 与第 7 个 "the" 做大小写对照（规范化后同 id → 同行号）
	engram_tokens: ['The', 'quick', 'brown', 'fox', 'jumps', 'over', 'the', 'dog'],

	seed: 42
};

/** DeepSeek V4.1-Flash 真实 config（`model/ds-v4.1-flash/config.json`） */
export const REAL_V4_1 = {
	num_layers: 40,
	d_model: 5120,
	num_heads: 64,
	head_dim: 512, // nope 448 + rope 64（真实 head_dim 512，qk_rope 64）
	rope_head_dim: 64,
	v_head_dim: 512, // K = V 共享
	q_lora_rank: 1280,
	swa_window: 128,
	compress_rope_theta: 160000,
	index_topk: 512,
	index_n_heads: 32,
	index_head_dim: 128,
	o_groups: 8,
	o_lora_rank: 1024,
	moe_intermediate: 2304,
	num_routed_experts: 384,
	num_shared_experts: 1,
	top_k: 6,
	vocab_size: 129280,
	// mHC：与 V4 一致（hc_mult 4 / Sinkhorn 20 / eps 1e-6），Single-Pass（pre_from_prev=true）
	hc_mult: 4,
	hc_sinkhorn_iters: 20,
	hc_eps: 1e-6,
	// CSA2 / CED（真实 config.json）
	kv_sources: [2, 8, 14, 20],
	index_sources: [2, 8, 14, 20, 24, 28, 32, 36],
	candidate_source: 20,
	candidate_topk_blocks: 2048,
	candidate_block_size: 8,
	// Engram（真实 config.json）：两张 ≈3.84 亿行 × 256 维 fp8 表 ≈ 98 GB/张（合计 ≈ 196B 参数）
	engram_layer_ids: [1, 14],
	engram_num_embeddings: [384006168, 384016682],
	engram_head_dim: 256,
	engram_max_ngram_size: 4,
	engram_n_heads: 8,
	engram_vocab_size: 16000000,
	engram_compressed_vocab_size: 99092
} as const;

/** V4.1-Flash：全 MoE + CSA2（Full / Reindex / Reuse）逐层固定 */
export const V4_1_FLASH_MODEL: ModelSpec = {
	id: 'v4.1-flash',
	name: 'DeepSeek V4.1-Flash',
	desc: '40 层 CED（20 编码器 + 20 解码器）+ CSA2：只有 4 层写压缩 KV、8 层跑索引、其余 30 层搭便车；压缩比 1 / 2（无重叠、无 ape）、q_head_norm 关闭、Single-Pass mHC。这里缩成 8 层：2 纯 SWA + ratio-2 一组（层 2 Full）+ ratio-1 一组（层 5 Full / 层 6 Reindex）。',
	cfg: V4_1_CFG,
	real: REAL_V4_1,
	ffnByLayer: [
		'deepseek-moe',
		'deepseek-moe',
		'deepseek-moe',
		'deepseek-moe',
		'deepseek-moe',
		'deepseek-moe',
		'deepseek-moe',
		'deepseek-moe'
	],
	attnByLayer: [
		'swa',
		'swa',
		'csa2-full',
		'csa2-reuse',
		'csa2-reuse',
		'csa2-full',
		'csa2-reindex',
		'csa2-reuse'
	],
	attnChoices: [],
	layerLabels: ['SWA', 'SWA', 'C2-F', 'C2-R', 'C2-R', 'C1-F', 'C1-I', 'C1-R'],
	// CED：层 0-4 = 编码器（含纯 SWA 与 ratio-2 组）、层 5-7 = 解码器（ratio-1，共享全局 KV）
	layerSegments: [
		{ label: '编码器', from: 0 },
		{ label: '解码器', from: 5 }
	],
	// V4.1 的残差是 mHC（Single-Pass 变体，数值与 V4 相同）
	// 真实 40 层 = 20 编码器 + 20 解码器，正好是这里 8 层的 5 遍
	layerRepeat: { times: 40, unit: '层', note: '真实 40 层 = 20 编码器（滑窗 + 压缩组）+ 20 解码器（ratio-1 全局）；这里每段各取一段示意' },
	residual: 'mhc'
};

// ── Qwen3.8（GDN 1+ 混合注意力）────────────────────────────
/**
 * Qwen3.8-27B 的缩放版
 *
 *   `layer_types` 真实是 16 × (3 × linear_attention → 1 × full_attention) 共 64 层，
 *   演示缩成 **4 层 = 一个周期**：层 0-2 是 GDN（Gated DeltaNet 线性注意力）、
 *   层 3 是 Gated Attention（GQA 稠密全局层——27B 主线，QSA 是 Flash-Next 的替换，v2）。
 *
 * 结构保真的几个点：
 *   ① GDN 状态 [2 × 4]：QK 1 头 × 2 维（行）、V 2 头 × 2 维（列）——
 *      真实 [2048 × 6144]（16×128 / 48×128），**V 头数 > QK 头数**（真实 3:1，演示 2:1）；
 *   ② 全局层 GQA：Q 头数 > KV 头数（真实 24/4 = 6:1，演示 2/1）；
 *   ③ 真实 Q 投影把 5120 扩到 24×256=6144（注意力加宽），演示缩成 Q 总数 = d_model、标注真实；
 *   ④ GDN 递推在 fp32 累加（`mamba_ssm_dtype: float32`，防误差累积）。
 *
 * 演示省略（标注真实）：GDN 输入的因果卷积（`linear_conv_kernel_dim: 4`）、
 * 注意力的 swish 输出门（`attn_output_gate`）、partial-RoPE（真实 0.25，演示整维旋转）。
 */
export const QWEN3_8_CFG: ModelConfigLike & { seed: number } = {
	seq_len: 8, // 与 V4.1 一致（GDN 要有历史可压；C1 全流程最宽 24 列，宽松）
	vocab_size: 12,
	causal: true,

	num_layers: 4, // 一个周期（真实 64 = 16 周期）
	d_model: 8,
	first_k_dense: 4, // 27B 全稠密 FFN（真实 hidden 5120 / intermediate 17408，SwiGLU）

	// ── GDN（线性注意力）──────────────
	// 状态 = [gdn_qk_heads×gdn_qk_head_dim, gdn_v_heads×gdn_v_head_dim] = [1×2, 2×2] = [2 × 4]
	gdn_qk_heads: 1,
	gdn_qk_head_dim: 2,
	gdn_v_heads: 2,
	gdn_v_head_dim: 2,

	// ── GAttn（GQA 全局注意力）────────
	// Q 头 2 × 头维 4 = 8 = d_model；KV 1 头 × 4 = 4（真实 24 / 4，6:1）
	num_heads: 2,
	head_dim: 4,
	num_key_value_heads: 1,
	rope_theta: 10000000, // 真实 1e7

	// ── FFN（全稠密，复用 dense-ffn）──
	dense_intermediate: 8,
	moe_intermediate: 4, // 类型要求（不用）
	num_routed_experts: 4,
	num_shared_experts: 1,
	top_k: 2,

	seed: 42
};

/** Qwen3.8-27B 真实 config（`model/qwen3.8-27B-fp8/config.json` 的 text_config，已逐字段核实） */
export const REAL_QWEN3_8 = {
	num_layers: 64,
	d_model: 5120,
	layout: '16 × (3 × (GDN→FFN) → 1 × (GAttn→FFN))',
	gdn_qk_heads: 16,
	gdn_qk_head_dim: 128, // 状态行 2048
	gdn_v_heads: 48,
	gdn_v_head_dim: 128, // 状态列 6144（= 3 × 状态行）
	num_heads: 24,
	num_key_value_heads: 4,
	head_dim: 256, // 真实 Q 总数 24×256=6144 > hidden 5120（注意力加宽 1.2×）
	rope_theta: 10000000,
	partial_rotary_factor: 0.25, // RoPE 只转每头的 1/4（GDN 32/128、GAttn 64/256）
	dense_intermediate: 17408, // SwiGLU
	context: 262144, // 原生 256K，服务端 YaRN 可扩 1M
	vocab_size: 248320, // LM Head（填充后）
	mtp_layers: 1, // `mtp_num_hidden_layers: 1`，共享 embedding
	attn_output_gate: 'swish', // "Gated Attention" 名称来源
	linear_conv_kernel_dim: 4 // GDN 输入的因果卷积
} as const;

/** Qwen3.8（27B 结构）：全稠密 FFN + 混合注意力逐层固定（3 GDN + 1 GAttn） */
export const QWEN3_8_MODEL: ModelSpec = {
	id: 'qwen3.8',
	name: 'Qwen3.8（27B 结构）',
	desc: '64 层 "GDN 1+" 混合注意力：每 4 层里 3 层 Gated DeltaNet（线性注意力，固定大小状态、缓存不随序列涨）+ 1 层 Gated Attention（GQA 稠密全局层）。这里缩成 4 层 = 一个周期。27B 主线（QSA 是 Flash-Next 的替换，v2）。',
	cfg: QWEN3_8_CFG,
	real: REAL_QWEN3_8,
	ffnByLayer: ['dense-ffn', 'dense-ffn', 'dense-ffn', 'dense-ffn'],
	attnByLayer: ['gdn', 'gdn', 'gdn', 'gattn'],
	attnChoices: [],
	layerLabels: ['GDN', 'GDN', 'GDN', 'GAttn'],
	// 全 dense 没有 MoE 层的颜色区分，用注意力类型上色：GDN 蓝（3 层"记"）、GAttn 紫（1 层"查"）
	layerTones: ['blue', 'blue', 'blue', 'purple'],
	// 真实 64 层 = 16 个周期（48 GDN + 16 GAttn）
	layerRepeat: { times: 16, unit: '周期', note: '真实 64 层 = 48 GDN + 16 GAttn：这 4 层就是最小周期，重复 16 遍' },
	residual: 'plain'
};

// ── GLM-5.3-Flash（KDA 3 : DSA 1 混合注意力）───────────────
/**
 * GLM-5.3-Flash 的缩放版
 *
 *   真实 `layer_types` 45 项：`linear_attention`（KDA）与 `deepseek_sparse_attention`
 *   （DSA）按 **3:1** 交替，DSA 落在索引 3 / 7 / 11 / … / 43（共 11 层），其余 34 层 KDA。
 *   演示缩成 **4 层 = 一个周期**：层 0-2 KDA、层 3 DSA。
 *
 * 结构保真的几个点：
 *   ① KDA 状态 [4 × 4]：单头（真实 64 头 × [128 × 128]），**V 头数 = QK 头数**（与 GDN 的 3:1 相反）；
 *   ② α 是**逐通道**的（每行一个系数，来自 f = x·W_f 的 4 个 logits），且被 `gate_lower_bound = -5` 夹住；
 *   ③ 短卷积 kernel = 4（真实 `short_conv_kernel_size: 4`）——KDA 唯一的位置信息来源；
 *   ④ 全局层是 **NoPE MLA**（真实 `qk_rope_head_dim: 0`、`mla_use_nope: true`）+ 索引器 top-k；
 *   ⑤ 前 3 层 dense FFN、其余 MoE（真实 `first_k_dense_replace: 3`）；
 *   ⑥ 残差 mHC（真实 `hc_mult: 4`，演示 2 条流，与 V4 演示同口径）。
 *
 * 演示省略（标注真实）：KDA 的逐通道短卷积权重（演示共用一个 4-tap 核）、
 * 索引器 Key 的 IndexPool 池化（`index_kpool: 4`，8 个 token 太小看不出池化）、
 * 视觉塔（`vision_config`，depth 24 / patch 14 / 448²）、MTP 第 45 层、fp8 权重。
 */
export const GLM_CFG: ModelConfigLike & { seed: number } = {
	seq_len: 8, // 线性层要有足够历史才看得出"状态被压缩"
	vocab_size: 12,
	causal: true,

	num_layers: 4, // 一个周期（真实 45 = 11 周期 + 1 层收尾）
	d_model: 8,
	first_k_dense: 3, // 真实 first_k_dense_replace: 3（前 3 层 dense，其余 MoE）

	// ── KDA（线性注意力，34 层）──────────
	// 状态 = [kda_heads×head_dim, kda_heads×v_head_dim] = 单头 [4 × 4]（真实 64 头 × [128 × 128]）
	kda_heads: 1,
	kda_head_dim: 4,
	kda_v_head_dim: 4,
	kda_gate_lower_bound: -5, // 真实 gate_lower_bound: -5.0
	kda_short_conv_kernel_size: 4, // 真实 short_conv_kernel_size: 4

	// ── DSA（稀疏全局注意力，11 层）──────
	// Q 头 2 × nope 3；**没有 rope 段**（真实 qk_rope_head_dim: 0）
	num_heads: 2,
	head_dim: 3,
	qk_nope_head_dim: 3,
	qk_rope_head_dim: 0,
	v_head_dim: 3,
	q_lora_rank: 3, // 真实 1536
	kv_lora_rank: 2, // 真实 512
	index_n_heads: 2, // 真实 32
	index_head_dim: 2, // 真实 128
	index_topk: 3, // 真实 2048

	// ── FFN（前 3 层 dense + 第 4 层 MoE）──
	dense_intermediate: 8,
	moe_intermediate: 4,
	num_routed_experts: 4, // 真实 288
	num_shared_experts: 1,
	top_k: 2, // 真实 8

	// ── 残差 mHC ────────────────────────
	hc_mult: 2, // 真实 4（演示 2 条流，与 V4 演示同口径）
	hc_sinkhorn_iters: 20,
	hc_eps: 1e-6,

	seed: 42
};

/** GLM-5.3-Flash 真实 config（`zai-org/GLM-5.3-Flash/config.json` 的 text_config） */
export const REAL_GLM = {
	num_layers: 45,
	d_model: 4096,
	layout: '11 × (3 × (KDA→FFN) → 1 × (DSA→FFN)) + 1',
	// 线性层（KDA）：与 GDN 同族但 V 头数 = QK 头数、α 逐通道且有下限
	kda_heads: 64,
	kda_head_dim: 128,
	kda_v_head_dim: 128,
	kda_gate_lower_bound: -5,
	kda_short_conv_kernel_size: 4,
	kda_layers: 34,
	// 全局层（DSA = NoPE MLA + 稀疏索引）
	num_heads: 64,
	qk_nope_head_dim: 256,
	qk_rope_head_dim: 0, // **NoPE**：整个模型不做位置编码
	v_head_dim: 256,
	head_dim: 256, // 单头维（= qk_nope，NoPE 所以没有 rope 段）
	q_lora_rank: 1536,
	kv_lora_rank: 512,
	dsa_layers: 11,
	index_n_heads: 32,
	index_head_dim: 128,
	index_topk: 2048,
	index_kpool: 4, // IndexPool：4 个索引器 Key 池化成 1 个
	// MoE
	dense_intermediate: 12288,
	moe_intermediate: 2048,
	num_routed_experts: 288,
	num_shared_experts: 1,
	top_k: 8,
	routed_scaling_factor: 2.5,
	first_k_dense_replace: 3,
	// 上下文 / 词表 / 残差
	context: 1048576, // 1M
	vocab_size: 154880,
	hc_mult: 4,
	hc_sinkhorn_iters: 20,
	mtp_layers: 1, // 第 45 层是 MTP 头
	vision: 'depth 24 / hidden 1024 / patch 14 / 448²'
} as const;

/** GLM-5.3-Flash（320B-A18B 结构）：KDA 3 : DSA 1 混合注意力逐层固定（3 KDA + 1 DSA） */
export const GLM_FLASH_MODEL: ModelSpec = {
	id: 'glm-5.3-flash',
	name: 'GLM-5.3-Flash',
	desc: '45 层 "KDA 3 : DSA 1" 混合注意力：34 层 KDA（Kimi Delta Attention，逐通道遗忘门 + −5 下限 + 短卷积，无 KV 缓存）+ 11 层 DSA（NoPE MLA + 索引器 top-2048 稀疏全局）。1M 上下文、原生多模态、mHC 残差。这里缩成 4 层 = 一个周期。',
	cfg: GLM_CFG,
	real: REAL_GLM,
	ffnByLayer: ['dense-ffn', 'dense-ffn', 'dense-ffn', 'deepseek-moe'],
	attnByLayer: ['kda', 'kda', 'kda', 'glm-dsa'],
	attnChoices: [],
	layerLabels: ['KDA', 'KDA', 'KDA', 'DSA'],
	// KDA 蓝（3 层"记"）、DSA 紫（1 层"查"）——与 Qwen3.8 的 GDN/GAttn 同色语言
	layerTones: ['blue', 'blue', 'blue', 'purple'],
	// 真实 45 层 = 11 个周期 + 1 层 MTP 收尾
	layerRepeat: { times: 11, unit: '周期', tail: ' + 1 层', note: '真实 45 层 = 11 × 这 4 层 + 1 层 MTP；注意力 3:1 循环，FFN 只有前 3 层是 dense，第 4 层起全 MoE' },
	residual: 'mhc'
};

export const MODELS: ModelSpec[] = [R1_MODEL, V4_FLASH_MODEL, V4_1_FLASH_MODEL, QWEN3_8_MODEL, GLM_FLASH_MODEL];

export function getModel(id: string): ModelSpec {
	return MODELS.find((m) => m.id === id) ?? R1_MODEL;
}

/**
 * 这个模型会用到的插件（不含 `ffnId` 覆盖用的备选）。
 *
 * 用途有二：`initWeights` 据此判断"这个插件要不要初始化"，UI / 校验据此判断
 * "某个插件在这个模型下根本不存在"。
 */
export function pluginsOf(spec: ModelSpec): string[] {
	return [
		...new Set([
			...spec.ffnByLayer,
			...spec.attnByLayer.filter((a): a is string => !!a),
			...spec.attnChoices,
			// V4.1 的 engram：cfg 声明了 engram 层才初始化（独立阶段，不在 attention / ffn 槽）
			...(spec.cfg.engram_layer_ids?.length ? ['engram'] : [])
		])
	];
}

/**
 * 某一层的注意力插件候选。
 *
 * 逐层固定的（V4）只有它自己那一个；`null` 的（R1）是用户可挑的那几个——
 * 权重按**候选**初始化，所以换选择不需要重新初始化。
 */
export function attnIdsFor(spec: ModelSpec, layer: number): string[] {
	const fixed = spec.attnByLayer[layer];
	return fixed ? [fixed] : spec.attnChoices;
}

/**
 * FFN 插件候选：所有层都按同一套初始化。
 *
 * 与注意力不同，FFN 的权重形状不依赖层号（也不依赖 V4 那些字段），
 * 而且流程允许用 `ffnId` 整网覆盖（校验脚本就会这么做），所以这里放全量。
 */
export function ffnIdsOf(spec: ModelSpec): string[] {
	return [...new Set([...spec.ffnByLayer, ...Object.values(DEFAULT_FFN_BY_KIND)])];
}

/** 某层的注意力插件 id：逐层固定的直接用，`null` 的由用户在 `attnChoices` 里选 */
export function attnIdFor(spec: ModelSpec, layer: number, choice: string): string {
	return spec.attnByLayer[layer] ?? choice;
}

/** 某层的 FFN 插件 id */
export function ffnIdFor(spec: ModelSpec, layer: number): string {
	return spec.ffnByLayer[layer] ?? DEFAULT_FFN_BY_KIND[layerKind(spec.cfg, layer)];
}

/**
 * 某一层的 engram 插件（`cfg.engram_layer_ids` 声明的层才有；其余层返回 `null`）。
 *
 * engram 不是 attention / FFN 槽的插件，而是"层输入流上的查表记忆注入"——
 * 流程按这个 id 解析插件、forward 按它决定在哪层算，core 不出现 engram 名字。
 */
export function engramIdFor(spec: ModelSpec, layer: number): string | null {
	return spec.cfg.engram_layer_ids?.includes(layer) ? 'engram' : null;
}
