<script lang="ts">
	/**
	 * 图内播放条：和机制页（kernel 的 sparse 页、engines 的 miles 图）同一套控制——
	 * ▶/⏸ 圆钮、↺ 从头、‹ › 单步、拖动条、步点（十步以内用圈号，超过十步一律用阿拉伯数字）。
	 *
	 * 只做「第几步」这一件事：进度 = step / (count-1)，动画时长由调用方决定。
	 */
	const CIRCLED = ['①', '②', '③', '④', '⑤', '⑥', '⑦', '⑧', '⑨', '⑩'];

	let {
		playing,
		step,
		count,
		titles = [],
		onToggle,
		onRestart,
		onPrev,
		onNext,
		onSeek,
		speed,
		onSpeed
	}: {
		playing: boolean;
		step: number;
		count: number;
		/** 每一步的短名，用于 title / 悬停提示 */
		titles?: string[];
		onToggle: () => void;
		onRestart: () => void;
		onPrev: () => void;
		onNext: () => void;
		/** 拖动条：0…1 → 落在哪一步（四舍五入） */
		onSeek?: (ratio: number) => void;
		speed?: number;
		onSpeed?: (v: number) => void;
	} = $props();

	const SPEEDS = [0.5, 1, 2];
	const ratio = $derived(count > 1 ? step / (count - 1) : 0);
</script>

<div class="ctl">
	<button class="play" onclick={onToggle} aria-label={playing ? '暂停' : '播放'}>
		{#if playing}
			<svg viewBox="0 0 10 10" width="9" height="9"
				><rect x="1" y="1" width="3" height="8" fill="currentColor" /><rect
					x="6"
					y="1"
					width="3"
					height="8"
					fill="currentColor"
				/></svg
			>
		{:else}
			<svg viewBox="0 0 10 10" width="9" height="9"
				><path d="M2 1 L9 5 L2 9 Z" fill="currentColor" /></svg
			>
		{/if}
	</button>
	<button class="mini" onclick={onRestart} aria-label="从头播" title="从头播">↺</button>
	<button class="mini stp" onclick={onPrev} disabled={step === 0} aria-label="上一步" title="上一步"
		>‹</button
	>
	<button
		class="mini stp"
		onclick={onNext}
		disabled={step >= count - 1}
		aria-label="下一步"
		title="下一步">›</button
	>

	{#if onSeek}
		<input
			class="scrub"
			type="range"
			min="0"
			max="1000"
			value={Math.round(ratio * 1000)}
			oninput={(e) => onSeek(Number((e.currentTarget as HTMLInputElement).value) / 1000)}
			aria-label="拖动到某一步"
		/>
	{/if}

	<div class="steps" class:dense={count > 18}>
		{#each Array.from({ length: count }, (_, i) => i) as i (i)}
			<button
				class="sd"
				class:on={i === step}
				class:done={i < step}
				onclick={() => onSeek?.(count > 1 ? i / (count - 1) : 0)}
				title={titles[i] ?? `第 ${i + 1} 步`}>{count > CIRCLED.length ? i + 1 : (CIRCLED[i] ?? i + 1)}</button
			>
		{/each}
	</div>

	{#if speed !== undefined && onSpeed}
		<div class="speeds">
			{#each SPEEDS as s (s)}
				<button class="chip" class:active={speed === s} onclick={() => onSpeed(s)}>{s}×</button>
			{/each}
		</div>
	{/if}

	<span class="count">{step + 1} / {count}</span>
</div>

<style>
	.ctl {
		display: flex;
		align-items: center;
		gap: 0.3rem;
		margin-top: 0.5rem;
		padding-right: 3px;
	}
	.play {
		width: 20px;
		height: 20px;
		display: grid;
		place-items: center;
		border: 0;
		border-radius: 999px;
		background: #4f46e5;
		color: #fff;
		cursor: pointer;
		flex: none;
	}
	.play:hover {
		background: #4338ca;
	}
	.mini {
		border: 1px solid #e2e8f0;
		background: #fff;
		color: #94a3b8;
		width: 20px;
		height: 20px;
		border-radius: 999px;
		font-size: 0.66rem;
		line-height: 1;
		cursor: pointer;
		flex: none;
	}
	.mini.stp {
		font-size: 0.95rem;
		color: #475569;
		line-height: 1;
		padding-bottom: 0.12rem;
	}
	.mini:hover {
		background: #f8fafc;
	}
	.mini:disabled {
		opacity: 0.3;
		cursor: default;
	}
	.scrub {
		flex: 1;
		min-width: 40px;
		height: 3px;
		-webkit-appearance: none;
		appearance: none;
		background: #eef2f7;
		border-radius: 999px;
		cursor: pointer;
	}
	.scrub::-webkit-slider-thumb {
		-webkit-appearance: none;
		width: 9px;
		height: 9px;
		border-radius: 999px;
		background: #6366f1;
		border: 2px solid #fff;
		box-shadow: 0 0 0 1px #c7d2fe;
	}
	.scrub::-moz-range-thumb {
		width: 9px;
		height: 9px;
		border-radius: 999px;
		background: #6366f1;
		border: 2px solid #fff;
	}
	.steps {
		display: flex;
		gap: 1px;
		flex: none;
	}
	/* 20 步以上：步点收窄，避免把最右的「第几步 / 共几步」挤出画布 */
	.steps.dense .sd {
		width: 13px;
		font-size: 0.56rem;
	}
	.sd {
		width: 16px;
		height: 16px;
		border: 1px solid transparent;
		padding: 0;
		border-radius: 0.24rem;
		background: transparent;
		color: #cbd5e1;
		font-size: 0.62rem;
		line-height: 1;
		display: grid;
		place-items: center;
		cursor: pointer;
	}
	.sd:hover {
		background: #f1f5f9;
		color: #64748b;
	}
	.sd.done {
		color: #a5b4fc;
	}
	.sd.on {
		background: #4f46e5;
		color: #fff;
		font-weight: 700;
	}
	.speeds {
		display: flex;
		gap: 0.2rem;
	}
	.chip {
		padding: 0.14rem 0.4rem;
		font-size: 0.66rem;
		border-radius: 999px;
		border: 1px solid #e2e8f0;
		background: #fff;
		color: #64748b;
		cursor: pointer;
	}
	.chip.active {
		background: #eef2ff;
		border-color: #c7d2fe;
		color: #4338ca;
	}
	.count {
		margin-left: auto;
		flex: none;
		white-space: nowrap;
		min-width: 46px;
		text-align: right;
		font-size: 0.7rem;
		color: #94a3b8;
	}
</style>
