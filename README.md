# LLM Visualizer

可插拔地拆解大模型的**注意力**与 **MoE** 内部机制 —— 按代表模型（DeepSeek R1 / V4-Flash /
GLM-5.3-Flash / Qwen3.8）的结构等比缩小，用逐步骤动画把每一步的矩阵运算演给你看。另有六条平行的线：
**扩散模型 / 内核机制（FlashAttention 与执行调度）/ 并行机制（TP 切分）/ 硬件机制 / 投机解码 /
Agent **。

> 讲的是**机制**，不是知识：维度按所选模型的结构等比缩小，权重是固定 seed 的随机值。

## 快速开始

宿主机不需要装 Node，全程在容器里跑：

```bash
./dev.sh up        # 起服务并打开浏览器 → http://localhost:9000
./dev.sh down      # 停止
./dev.sh logs      # 实时看日志
```

| 命令 | 作用 |
| --- | --- |
| `./dev.sh check` | 类型检查（svelte-check） |
| `./dev.sh verify` | 端到端校验：在 Node 里跑参考模型与插件，断言数学正确性 |
| `./dev.sh build` | 产出静态站点到 `./build` |
| `./dev.sh restart` | 重启（页面报 500 时先试这个） |

端口默认 **9000**，可用 `PORT=9100 ./dev.sh up` 覆盖。不想用脚本就直接
`docker compose up -d dev` / `docker compose run --rm check`。

## 界面能看什么

- **代表模型**：DeepSeek R1（61 层 MLA + 细粒度 MoE）/ DeepSeek V4-Flash（43 层全 MoE + 混合注意力）/
  GLM-5.3-Flash（45 层 "KDA 3 : DSA 1" 混合注意力）/ Qwen3.8（3 层 GDN + 1 层全注意力）。
  注意力与 FFN **逐层**由模型定下来，所以非法组合（MLA 配 V4）根本不存在
- **Attention 插件**：R1 下可选 MHA / MLA（V4 / GLM / Qwen3.8 逐层固定）
- **Attention 实现**：选到 MLA 时多一个「矩阵吸收合并」执行方式，输出与朴素版逐元素相同
- **检视层**：层 chip 上标两层信息——上面是注意力类型（`KDA` / `DSA` / `SWA` / `C4` / `C128` / `GDN` /
  `GAttn`，R1 下则是 FFN 类型），下面是 FFN 类型（`dense` / `MoE`）。真实层栈如果只是**同一段结构重复**，
  就只列一个周期，右边标 `× N 周期`（GLM `× 11 周期 + 1 层`、Qwen3.8 `× 16 周期`）或 `真实 N 层`
  （R1 / V4 / V4.1 这一类"节选一段示意"的），后面那段就不再铺开；层与层真不一样的模型则逐层全列。
- **FFN / MoE**：按模型结构——R1 前 3 层 dense FFN、其余 MoE；V4 全 MoE（层 chip 上直接标了 dense / MoE，重复结构用 `× N 周期` 省略）
- **展示阶段开关**：Embedding / Attention / FFN-MoE / Residual / LM Head 五段可开关，关掉的**整段从流程里去掉**。
  Residual 分两种：R1 普通残差（`x + 子层输出` 每层两次）；V4 的 mHC（4 条并行残差流 + 每子层 pre/post + 末尾 hc_head）
- **流程总览**：整条链的张量方框图，点方框跳到该步；当前步的输入从哪来用带箭头的线画出
- **每步的数据流图**：分层 DAG，高亮本步正在算的节点
- **KV Cache 视图**：缓存里到底躺着什么，并与 MHA 的缓存体积对比
- **播放器**：播放 / 暂停 / 单步 / 拖动 / 变速
- **内核机制（`/kernel/`）**：FlashAttention 的**循环**（FA1：KV 外层 / Q 内层）、分块调度、
  online softmax、mask 的两种粒度（整块 skip vs 元素级 mask）与 HBM 访问量账本。
  顶部是 KV / Q / 阶段三条循环进度，每个阶段有自己的微动画
  （矩阵乘 / 掩码 / 求行最大值 / S−m̃→exp 链 / 逐列行和 ℓ̃ / P̃V 乘法 / 逐行缩放 + 相加 / 整块跳过 / 归一化）。
- **Agent 页内选择**：顶部只有一个 Agent 页签；进入 `/rsi/` 或 `/kda/` 后，页面顶部两张卡（InferRSI / KDA）切换，当前页用靛蓝描边。
- **InferRSI（`/rsi/`）**：七段总图 + 六张可步进图（流程骨架 / 一轮内部 / 怎么判通过 / 留下什么 / 基准会变 / 知识从哪来）。
- **KDA（`/kda/`）**：NVIDIA Kernel Design Agents 的九步循环总图 + 五张可步进图（九步循环 / 任务契约 / 记录与晋升 / 导出内核 / 知识从哪来）；wishlist 只作社区需求入口说明。
- 两页默认只显示总图，点图或按钮展开；图内模块可点跳步。

### V4 的三档混合注意力

每层由 `compress_ratios` 决定：`0` = 纯滑窗（只看最近 128 个 token 的精确 KV）、
`4` = **CSA**（滑窗 + 4 倍压缩历史 + indexer 挑 top-k）、`128` = **HCA**（滑窗 + 128 倍压缩，全看）。
三类层完全同构——滑窗 KV 与压缩 KV 进的是**同一个 softmax**。
压缩条目不是简单平均，而是 `W_gate` 学出来的加权平均；`attn_sink`、K = V 共用、
输出做逆 RoPE、分组低秩输出投影这些细节也都在页面上。

### GLM-5.3-Flash 的 "KDA 3 : DSA 1"

45 层 = **34 层 KDA（线性注意力）+ 11 层 DSA（稀疏全局）**，严格 3:1 交替（DSA 落在第 4、8、…、44 层）。
页面缩成 4 层 = 一个周期：

- **KDA**（`slots/attention/kda.ts`）：delta rule 线性注意力，状态是一个固定大小的 $S$，
  **没有任何 KV cache**。与 GDN 的差别有两处——遗忘门 $lpha_t$ 是**逐通道**向量（作用在 $S$ 的每一行），
  并且被 `gate_lower_bound = -5` 夹住（每步至少保留 $e^{-5}pprox0.67\%$ 的旧信息）；
  另外这一层不做 RoPE，位置信息只由 kernel = 4 的**因果短卷积**携带
- **DSA**（`slots/attention/glm-dsa.ts`）：NoPE MLA（`qk_rope_head_dim = 0`）+ 索引器。索引器用一个很窄的
  Q/K（真实 32 头 × 128 维 vs 主注意力 64 头 × 256 维）给历史 token 打分，每行只留 top-2048，
  主注意力改成**稀疏 softmax**；最近的 2 个 token 永远保留（`index_kpool_always_select_tail`）；
  索引器 Key 还会 4 个一组池化（IndexPool，8 个 token 太小看不出来，页面上标注）
- 前 3 层 dense FFN、其余 MoE（`first_k_dense_replace: 3`），残差 mHC（真实 `hc_mult: 4`）

"线性层记、稀疏层查"是这套架构的全部要点：3/4 的层用 $O(L)$ 的常数状态换掉 KV cache，
剩下 1/4 留一条精确检索通路——代价是 KV 仍然存在，只是层数少了。

### Qwen3.8 的 "GDN 3 : GQA 1"

64 层 = **48 层 GDN（线性注意力）+ 16 层全注意力**，`full_attention_interval: 4`（页面缩成 4 层 = 一个周期）。

- **GDN**（`slots/attention/gdn.ts`）：delta rule 线性注意力，状态 $S$ 是 [QK 维 × V 维] 的快速权重记忆。
  与前缀投影后的 Q/K/V 各过一遍 `linear_conv_kernel_dim = 4` 的**因果短卷积**（depthwise conv1d，
  逐通道 4 个 tap，权重是训练学到的参数）；**这一层没有 RoPE**——sglang 的 GDN forward 不接
  positions，局部顺序由短卷积给、长程由状态递推给。V 头比 QK 多（真实 48 vs 16），
  因为状态是"值记忆"，V 更宽 = 每份记忆装得更满。
- **全注意力层**（`slots/attention/gattn.ts`）：GQA（24 头 / 4 组 KV），partial-RoPE
  （`partial_rotary_factor = 0.25`，只转每头 1/4 维），RoPE 只在层内这一种层里出现。
- 门控：α = exp(−exp(A_log)·softplus(a + dt_bias))（遗忘，先衰减旧状态），β = σ(b)（写回强度），
  两个都由 `in_proj_ba` 一个投影给出（真实里是每 V 头一个标量）。

### 内核机制：FlashAttention

`/kernel/` 与主页面平级（顶栏「模型机制 / 内核机制」）。当前实现 **FA1 的循环**：
**KV 块外层、Q 块内层**——K/V 每列载入一次，Q/Õ 每个内层重读；整块在因果线右侧时先 `skip`
（块级 mask，连乘都不做），对角线块才在算完 S 后逐元素 `mask`。全部循环结束后统一
`O = Õ/ℓ`。max 阶段单独演 `m̃ = rowmax(S)` 与 `m′ = max(m, m̃)`，`lsum` 阶段再逐列把
`P̃` 加行和、演 `ℓ̃ = rowsum(P̃)`（和 max 对称：一行一个数 vs 一列加一次）；`update` 阶段
除了 Õ 的缩放相加，下排的 ℓ 也**分三块、各跟各的段**：① `ℓ（旧）⊙ e^{m−m′}` →
② `ℓ̃ ⊙ e^{m̃−m′}` → ③ 相加得 `ℓ′`，逐行展开，和上面 ①②③ 同步推进——ℓ 与 Õ 用同一组因子。
底部累加器会停在这些中间态；
页面能调块大小、开关因果，用「重播本阶段（本块 load-q → update）/ 重播本页（只播当前阶段）/ 下一个 Q / 下一个 KV」按循环跳转，
并实时对账 FA1 的 HBM 账本（短序列下它反而更贵，长序列才省；FA2 接口已预留）。
数学结果与朴素实现逐元素一致。

## 目录结构

```
src/lib/
  core/        与算子无关的地基：类型、矩阵运算、注册表、时间轴、步骤时长规则
  slots/       算子插件（算什么）：attention/{mha,mla,absorb,swa,csa,hca,gdn,gattn,kda,glm-dsa}、
               ffn-moe/{dense-ffn,deepseek-moe}；attention/hybrid.ts 是 V4 三类层共用的核心
  stages/      阶段（流程里的一个环节）：embedding、lm-head
  flows/       流程：llm（Embedding → Attention → FFN/MoE → LM Head）
  kernels/     内核机制：flash.ts（分块数学）+ program.ts（循环 / 游标 / 播放器）
  model/       参考模型：代表模型配置、随机权重、前向
  arch/        海报：posters/{llm,diffusion,sd15,engines,rsi,kda}.ts + 布局 / 连线 / 主题
  components/  渲染层，按顶层板块分目录：
               common/         共用件：导航、播放器、步骤面板、海报、矩阵排版、Dataflow
               common/views/   11 种张量视图（矩阵乘 / 掩码 / 拼接 / 变换 / 查表 / 缓存 …）
               kernel/         内核机制：分块调度网格、Linear vs MHA 画布
               parallel/       并行机制：TP 切分画布、all-reduce、rank 泳道
               hardware/       硬件机制：芯片解剖、规格表、图集
               speculative/    投机解码：一页只讲谱系 —— 七站对照（时间轨 + 起草/验证两张注意力矩阵）
  rsi/         InferRSI：palette（取色）+ figs/（六张手摆 SVG：流程骨架 / 一轮内部 / 判通过 / 留痕 / 漂移 / 知识从哪来）
  kda/         KDA：figs/（五张手摆 SVG：九步循环 / 任务契约 / 证据与晋升 / 导出内核 / 知识从哪来）
  overlays/    并行 / 量化标注（只留接口，尚未实现）
src/routes/    主页面（模型机制）+ diffusion / kernel / parallel / hardware / speculative / rsi / kda / licenses
scripts/verify.ts   端到端校验
```

## 四层可插拔

| 层 | 管什么 | 加东西要动哪 |
| --- | --- | --- |
| **Flow** | 一条流程 = 一串阶段 | 新写 `flows/xxx.ts` + `registerFlow()` |
| **Stage** | 流程里的一个环节 | 新写 `stages/xxx.ts`，在流程里列进去 |
| **Semantics** | 算什么（如 MLA / CSA） | 新写 `slots/<插槽>/xxx.ts` + `register()` |
| **Implementation** | 怎么算（如吸收合并） | 同目录 + `registerImplementation()` |

四层互不干扰：`core/` 里没有"按算子分支"的逻辑，加插件、换实现、加流程都不需要改 core 与组件。

## 校验

```bash
./dev.sh verify
```

在 Node 里直接跑一遍参考模型与插件，断言：形状与数值（softmax 归一化、因果掩码、RoPE 保范数、
逆 RoPE 把绝对位置变成相对位置、压缩权重按列归一化）、矩阵乘的形状真的能乘、
吸收合并与朴素版**逐元素相同**、可插拔性、播放器能翻到底、确定性。

## 第三方许可

`/licenses/` 页列出随构建产物分发的第三方软件及其许可。注意 `gsap` 用的是
GreenSock 标准许可（非 MIT），其条款要求保留版权声明。
