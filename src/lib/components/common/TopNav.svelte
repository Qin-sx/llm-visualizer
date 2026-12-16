<script lang="ts">
	import { base } from '$app/paths';

	/**
	 * 顶层板块切换：模型机制（LLM 主页面）/ 扩散模型 / 引擎对比 / 内核机制（执行调度）/
	 * 并行机制（TP 切分）/ 硬件机制 / 投机解码 / Agent。
	 *
	 * 板块是**平级**的：主线讲「LLM 算什么」，扩散讲「另一类模型算什么」（图生成没有
	 * 因果掩码、多了一条采样循环，塞进主线的模型下拉会把两套维度体系搅在一起），
	 * 引擎对比讲「同一类推理在不同引擎里各以什么为调度单位」（token 步 / 去噪步 / stage），
	 * 内核讲「同一份数学在 GPU 上怎么算」，并行讲「切到多张卡上怎么算」，
	 * 硬件讲「同一段内核在五代芯片上各拆成什么」，
	 * 投机解码讲「草稿怎么来」：从 EAGLE 到 DSpark 的七站谱系 —— 串行链、草稿树、
	 * 块并行、整块扩散，重点在每一代换掉的是哪一环。
	 * Agent 只占一个顶层页签（不再把 InferRSI 和 KDA 并列）：进页面后用页内的
	 * AgentSwitch 两张卡在 /rsi 与 /kda 之间切换。
	 * 用导航切换而不是塞进「Attention 实现」下拉——否则主线的选择器会被
	 * 分块大小、并行度这类执行参数污染。
	 */
	let {
		active
	}: {
		active:
			| 'model'
			| 'diffusion'
			| 'engines'
			| 'kernel'
			| 'parallel'
			| 'hardware'
			| 'speculative'
			| 'rsi'
			| 'kda';
	} = $props();
</script>

<nav class="topnav">
	<a class="tab" class:on={active === 'model'} href={base + '/'}>模型机制</a>
	<a class="tab" class:on={active === 'diffusion'} href={base + '/diffusion/'}>扩散模型</a>
	<a class="tab" class:on={active === 'engines'} href={base + '/engines/'}>引擎对比</a>
	<a class="tab" class:on={active === 'kernel'} href={base + '/kernel/'}>内核机制</a>
	<a class="tab" class:on={active === 'parallel'} href={base + '/parallel/'}>并行机制</a>
	<a class="tab" class:on={active === 'hardware'} href={base + '/hardware/'}>硬件机制</a>
	<a class="tab" class:on={active === 'speculative'} href={base + '/speculative/'}>投机解码</a>
	<a class="tab" class:on={active === 'rsi' || active === 'kda'} href={base + '/rsi/'}>Agent</a>
</nav>

<style>
	.topnav {
		display: inline-flex;
		padding: 2px;
		border: 1px solid #e2e8f0;
		border-radius: 999px;
		background: #f8fafc;
	}
	.tab {
		padding: 0.24rem 0.7rem;
		border-radius: 999px;
		font-size: 0.74rem;
		color: #64748b;
		text-decoration: none;
		white-space: nowrap;
	}
	.tab:hover {
		color: #4338ca;
	}
	.tab.on {
		background: #ffffff;
		color: #3730a3;
		font-weight: 600;
		box-shadow: 0 1px 2px rgb(15 23 42 / 0.08);
	}
</style>
