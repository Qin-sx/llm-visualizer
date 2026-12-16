<script lang="ts">
	import { base } from '$app/paths';

	/**
	 * Agent 页内的二选一（InferRSI / KDA）：
	 * 两张并排的菜单卡，当前页那张用靛蓝描边；切换是跳到对应路由。
	 */
	let { active }: { active: 'rsi' | 'kda' } = $props();

	const ITEMS = [
		{
			id: 'rsi' as const,
			name: 'InferRSI',
			blurb: '自进化循环：agent 怎么把项目越改越好',
			href: base + '/rsi/'
		},
		{
			id: 'kda' as const,
			name: 'KDA',
			blurb: 'Kernel Design Agents：kernel 的九步优化循环',
			href: base + '/kda/'
		}
	];
</script>

<div class="agent-switch" aria-label="Agent 页面选择">
	{#each ITEMS as it (it.id)}
		<a
			class="abtn"
			class:on={active === it.id}
			href={it.href}
			aria-current={active === it.id ? 'page' : undefined}
		>
			<span class="an">{it.name}</span>
			<span class="ab">{it.blurb}</span>
		</a>
	{/each}
</div>

<style>
	/* 两张并排菜单卡，选中描靛蓝 */
	.agent-switch {
		display: flex;
		gap: 0.6rem;
		flex-wrap: wrap;
		margin-top: 0.85rem;
	}
	.abtn {
		display: flex;
		flex-direction: column;
		gap: 0.15rem;
		align-items: flex-start;
		padding: 0.5rem 0.85rem;
		border: 1px solid #e2e8f0;
		border-radius: 0.6rem;
		background: #ffffff;
		text-decoration: none;
		cursor: pointer;
		transition: border-color 0.15s, background 0.15s;
	}
	.an {
		font-size: 0.84rem;
		font-weight: 700;
		color: #0f172a;
	}
	.ab {
		font-size: 0.68rem;
		color: #94a3b8;
	}
	.abtn:hover {
		border-color: #c7d2fe;
	}
	.abtn.on {
		border-color: #6366f1;
		background: #eef2ff;
	}
	.abtn.on .an {
		color: #3730a3;
	}
	.abtn.on .ab {
		color: #6366f1;
	}
</style>
