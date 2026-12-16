<script lang="ts">
	/**
	 * RSI 页几张机理图共用的步进驱动器：图本身只画 SVG，播放条与说明条在这里。
	 *
	 * 为什么单独抽出来：这一页有五六张「一步一动作」的图，每张都重复一遍
	 * `setInterval + 边界钳制 + AnimBar` 既啰嗦又容易在一张图里改错，
	 * 所以把「第几步」这件事收成一个组件，图只声明 steps 和每步的 SVG。
	 *
	 * 说明条是**一帧一句**：图里只放结构，观点写在这里，不要两边都写。
	 */
	import AnimBar from '$lib/components/common/AnimBar.svelte';
	import type { Snippet } from 'svelte';

	let {
		count,
		step = $bindable(0),
		playing = $bindable(false),
		speed = $bindable(1),
		ms = 2800,
		titles = [],
		caption = '',
		children
	}: {
		count: number;
		step?: number;
		playing?: boolean;
		speed?: number;
		/** 每步停多久（毫秒），由调用方按这一步的信息量给 */
		ms?: number;
		titles?: string[];
		caption?: string;
		children: Snippet;
	} = $props();

	function toggle() {
		if (step >= count - 1) step = 0;
		playing = !playing;
	}
	function prev() {
		step = Math.max(0, step - 1);
	}
	function next() {
		step = Math.min(count - 1, step + 1);
	}
	function seek(ratio: number) {
		step = Math.round(ratio * (count - 1));
	}

	$effect(() => {
		if (!playing) return;
		const id = setInterval(() => {
			if (step >= count - 1) {
				playing = false;
				return;
			}
			step += 1;
		}, ms / speed);
		return () => clearInterval(id);
	});

	// 走到最后一步立即结束播放，别让按钮停在「暂停」等下一个 interval。
	$effect(() => {
		if (playing && step >= count - 1) playing = false;
	});
</script>

<div class="shell">
	<div class="svgwrap">
		{@render children()}
	</div>
	{#if caption}
		<p class="cap" aria-live="polite">{caption}</p>
	{/if}
	<AnimBar
		{playing}
		{step}
		{count}
		{titles}
		onToggle={toggle}
		onRestart={() => (step = 0)}
		onPrev={prev}
		onNext={next}
		onSeek={seek}
		{speed}
		onSpeed={(v) => (speed = v)}
	/>
</div>

<style>
	.shell {
		display: flex;
		flex-direction: column;
		gap: 0.4rem;
	}
	.svgwrap {
		width: 100%;
	}
	.svgwrap :global(svg) {
		width: 100%;
		height: auto;
		display: block;
	}
	/*
	 * 步进切换必须有过渡。
	 * 图里的 `opacity` / `fill` / `stroke` 是跟着 step 改属性的；不写 transition 时
	 * 每跳一步整张图会瞬间明暗翻转一次，播放起来就像「一直抖动 / 闪烁」。
	 * 与 engines 那两张图同一个口径：fill / stroke 0.35s，opacity 0.4s。
	 */
	.svgwrap :global(svg *) {
		transition:
			opacity 0.4s ease,
			fill 0.35s ease,
			stroke 0.35s ease,
			stroke-width 0.35s ease;
	}
	.cap {
		margin: 0;
		padding: 0.5rem 0.7rem;
		border-left: 3px solid #c7d2fe;
		border-radius: 0 0.4rem 0.4rem 0;
		background: #f8fafc;
		font-size: 0.78rem;
		line-height: 1.6;
		color: #334155;
		min-height: 3.1rem;
	}
</style>
