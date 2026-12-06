/**
 * 推理图（`InferDraft`）的分段顺序：世界线从左往右走，七个阶段一一对应。
 *
 * 组件用它把「当前阶段下标 `idx`」映射到图上该亮哪一列、哪条线，
 * 也是「点图跳段」时把点击区域换成播放位置的唯一依据。
 */
export const INFER_ORDER = ['prefix', 'fwd1', 'target', 'verify', 'commit', 'fwd2', 'speedup'] as const;
