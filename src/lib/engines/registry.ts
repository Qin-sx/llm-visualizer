/**
 * 「引擎对比」页唯一的数据表：三列对照。
 *
 * 这一页不放动画——每条流程的画法在页面下方的四张全图里，
 * 这里只负责"同一件事，三种答案"的横向对齐。
 */
export const ENGINE_COMPARE: { key: string; core: string; diff: string; omni: string }[] = [
	{
		key: '调度单位',
		core: '1 个 token step',
		diff: '1 个去噪 step',
		omni: '1 个 stage（内部还可再循环）'
	},
	{
		key: '请求内的状态',
		core: 'KV 缓存，逐 token 增长',
		diff: '整张 latent，尺寸不变',
		omni: '跨进程的张量 + 各 stage 自己的状态'
	},
	{
		key: '一次请求',
		core: '1 次 prefill + N 次 decode',
		diff: 'T 次全图前向 + 1 次解码',
		omni: 'K 个 stage 串联'
	},
	{
		key: '输出形态',
		core: '逐 token 流出',
		diff: '整张图一次交付',
		omni: '文本与音频片段交错流出'
	},
	{
		key: '主要扩展手段',
		core: 'continuous batching + 前缀复用',
		diff: '跳步复用 + CFG / 序列并行',
		omni: '多进程铺开 + 流式切块'
	}
];
