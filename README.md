# LLM Visualizer

可插拔地拆解大模型的**注意力**与 **MoE** 内部机制 —— 按代表模型（DeepSeek R1 / V4-Flash）的
结构等比缩小，用逐步骤动画把每一步的矩阵运算演给你看。另有五条平行的线：
**扩散模型 / 内核机制（FlashAttention 与执行调度）/ 并行机制（TP 切分）/ 硬件机制 / 投机解码**。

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

- **代表模型**：DeepSeek R1（61 层 MLA + 细粒度 MoE）/ DeepSeek V4-Flash（43 层全 MoE + 混合注意力）。
  注意力与 FFN **逐层**由模型定下来，所以非法组合（MLA 配 V4）根本不存在
- **Attention 插件**：R1 下可选 MHA / MLA（V4 下逐层固定，不给选）
- **Attention 实现**：选到 MLA 时多一个「矩阵吸收合并」执行方式，输出与朴素版逐元素相同
- **检视层**：4 层任选，层号下方标着这一层的注意力类型（`dense` / `MoE`，或 V4 的 `SWA` / `C4` / `C128`）
- **FFN / MoE**：按模型结构——R1 前 2 层 dense FFN、其余 MoE；V4 全 MoE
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

### V4 的三档混合注意力

每层由 `compress_ratios` 决定：`0` = 纯滑窗（只看最近 128 个 token 的精确 KV）、
`4` = **CSA**（滑窗 + 4 倍压缩历史 + indexer 挑 top-k）、`128` = **HCA**（滑窗 + 128 倍压缩，全看）。
三类层完全同构——滑窗 KV 与压缩 KV 进的是**同一个 softmax**。
压缩条目不是简单平均，而是 `W_gate` 学出来的加权平均；`attn_sink`、K = V 共用、
输出做逆 RoPE、分组低秩输出投影这些细节也都在页面上。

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
  slots/       算子插件（算什么）：attention/{mha,mla,absorb,swa,csa,hca}、
               ffn-moe/{dense-ffn,deepseek-moe}；attention/hybrid.ts 是 V4 三类层共用的核心
  stages/      阶段（流程里的一个环节）：embedding、lm-head
  flows/       流程：llm（Embedding → Attention → FFN/MoE → LM Head）
  kernels/     内核机制：flash.ts（分块数学）+ program.ts（循环 / 游标 / 播放器）
  model/       参考模型：代表模型配置、随机权重、前向
  arch/        海报：posters/{llm,diffusion,sd15}.ts + 布局 / 连线 / 主题
  components/  渲染层，按顶层板块分目录：
               common/         共用件：导航、播放器、步骤面板、海报、矩阵排版、Dataflow
               common/views/   11 种张量视图（矩阵乘 / 掩码 / 拼接 / 变换 / 查表 / 缓存 …）
               kernel/         内核机制：分块调度网格、Linear vs MHA 画布
               parallel/       并行机制：TP 切分画布、all-reduce、rank 泳道
               hardware/       硬件机制：芯片解剖、规格表、图集
               speculative/    投机解码：一页只讲谱系 —— 七站对照（时间轨 + 起草/验证两张注意力矩阵）
  overlays/    并行 / 量化标注（只留接口，尚未实现）
src/routes/    主页面（模型机制）+ diffusion / kernel / parallel / hardware / speculative / licenses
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
