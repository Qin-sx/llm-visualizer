<script lang="ts">
	/**
	 * 内核机制 · Linear vs MHA 对比页（/kernel/ 内 tab 的内容）。
	 *
	 * 控件区的「▶▶ 同时开始」同时启动两条播放条，便于对照。
	 * 两张画布的布局参照并行机制页：一页画完、阶段只改揭示进度、横向滚动。
	 */
	import { untrack } from 'svelte';
	import PlayerBar from '$lib/components/common/Player.svelte';
	import MhaFlowCanvas from '$lib/components/kernel/MhaFlowCanvas.svelte';
	import LinearFlowCanvas from '$lib/components/kernel/LinearFlowCanvas.svelte';
	import GdnFlowCanvas from '$lib/components/kernel/GdnFlowCanvas.svelte';
	import { computeLinear, type LinearTrace, type PhiKind } from '$lib/kernels/linear';
	import {
		buildGdnProgram,
		buildMhaProgram,
		buildLinearProgram,
		createLinearPlayer,
		cursorAt,
		type LinearCursor,
		type LinearProgram,
		type MhaPhaseId
	} from '$lib/kernels/linearProgram';

	const CFG = { N: 6, d: 2, causal: true, seed: 7 };

	// 默认 elu+1：过核函数这一步要有可见的数值变化（identity 时 φ(x)=x，前后一样，
	// 用户 2026-10-30 反馈"φ的前后为什么数值是一样的"）
	let phi = $state<PhiKind>('elu1');
	// svelte-ignore state_referenced_locally
	let trace = $state<LinearTrace>(computeLinear({ ...CFG, phi }));
	// svelte-ignore state_referenced_locally
	let mhaProgram = $state<LinearProgram>(buildMhaProgram(trace));
	// svelte-ignore state_referenced_locally
	let linearProgram = $state<LinearProgram>(buildLinearProgram(trace));
	// svelte-ignore state_referenced_locally
	let gdnProgram = $state<LinearProgram>(buildGdnProgram(trace));
	// svelte-ignore state_referenced_locally
	let mhaCursor = $state<LinearCursor>(cursorAt(mhaProgram.phases, 0));
	// svelte-ignore state_referenced_locally
	let linearCursor = $state<LinearCursor>(cursorAt(linearProgram.phases, 0));
	// svelte-ignore state_referenced_locally
	let gdnCursor = $state<LinearCursor>(cursorAt(gdnProgram.phases, 0));

	let playingMha = $state(false);
	let playingLinear = $state(false);
	let playingGdn = $state(false);
	let speedMha = $state(1);
	let speedLinear = $state(1);
	let speedGdn = $state(1);
	let mhaPlayer: ReturnType<typeof createLinearPlayer> | null = null;
	let linearPlayer: ReturnType<typeof createLinearPlayer> | null = null;
	let gdnPlayer: ReturnType<typeof createLinearPlayer> | null = null;

	// φ 切换 → 重算 trace 与三个程序，重建三条播放条
	$effect(() => {
		const tr = computeLinear({ ...CFG, phi });
		const mp = buildMhaProgram(tr);
		const lp = buildLinearProgram(tr);
		const gp = buildGdnProgram(tr);
		trace = tr;
		mhaProgram = mp;
		linearProgram = lp;
		gdnProgram = gp;
		const pl = createLinearPlayer(
			mp,
			(c) => {
				mhaCursor = c;
			},
			(v) => {
				playingMha = v;
			}
		);
		const pl2 = createLinearPlayer(
			lp,
			(c) => {
				linearCursor = c;
			},
			(v) => {
				playingLinear = v;
			}
		);
		const pl3 = createLinearPlayer(
			gp,
			(c) => {
				gdnCursor = c;
			},
			(v) => {
				playingGdn = v;
			}
		);
		pl.setSpeed(untrack(() => speedMha));
		pl2.setSpeed(untrack(() => speedLinear));
		pl3.setSpeed(untrack(() => speedGdn));
		mhaPlayer = pl;
		linearPlayer = pl2;
		gdnPlayer = pl3;
		return () => {
			pl.destroy();
			pl2.destroy();
			pl3.destroy();
		};
	});

	$effect(() => {
		mhaPlayer?.setSpeed(speedMha);
	});
	$effect(() => {
		linearPlayer?.setSpeed(speedLinear);
	});
	$effect(() => {
		gdnPlayer?.setSpeed(speedGdn);
	});

	const mhaPhase = $derived(mhaCursor.phase);
	const linearPhase = $derived(linearCursor.phase);
	const gdnPhase = $derived(gdnCursor.phase);
	const mhaProgress = $derived(
		mhaProgram.totalMs > 0
			? (mhaPhase.startMs + mhaCursor.progress * mhaPhase.durationMs) / mhaProgram.totalMs
			: 0
	);
	const linearProgress = $derived(
		linearProgram.totalMs > 0
			? (linearPhase.startMs + linearCursor.progress * linearPhase.durationMs) / linearProgram.totalMs
			: 0
	);
	const gdnProgress = $derived(
		gdnProgram.totalMs > 0
			? (gdnPhase.startMs + gdnCursor.progress * gdnPhase.durationMs) / gdnProgram.totalMs
			: 0
	);
	const mhaLabel = $derived(
		`第 ${mhaCursor.phaseIndex + 1} / ${mhaProgram.phases.length} 步 · ${mhaPhase.title}`
	);
	const linearLabel = $derived(
		`第 ${linearCursor.phaseIndex + 1} / ${linearProgram.phases.length} 步 · ${linearPhase.title}`
	);
	const gdnLabel = $derived(
		`第 ${gdnCursor.phaseIndex + 1} / ${gdnProgram.phases.length} 步 · ${gdnPhase.title}`
	);

	/** 同时开始：三条播放条都回到开头再一起播放（保留各自速度） */
	const startBoth = () => {
		mhaPlayer?.seekRatio(0);
		linearPlayer?.seekRatio(0);
		gdnPlayer?.seekRatio(0);
		mhaPlayer?.play();
		linearPlayer?.play();
		gdnPlayer?.play();
	};
</script>

<section class="lead">
	<p>
		同一份随机 <b>Q / K / V</b> 喂三种算法。<b>MHA</b>（softmax）：Q·Kᵀ → ×1/√d →
		softmax → P·V，中间量是随序列增长的 6×6；<b>Linear</b>（核形式，矩阵）：
		<b>乘法顺序变了</b>——先 φ(K)ᵀ·V 得到恒定的 2×2，再 φ(Q)·Y，<b>softmax 换成核函数 φ</b>；
		<b>GDN</b>（递推形式）：同一个递推逐 token 演化，因果（y_t 只读过去）。
		三条播放条各自播放，按「▶▶ 同时开始」并排对照。
	</p>
</section>

<section class="controls">
	<label>
		<span class="ctl">φ 核</span>
		<select bind:value={phi}>
			<option value="identity">identity（无 softmax）</option>
			<option value="elu1">elu+1（非负核）</option>
		</select>
	</label>
	<div class="field">
		<span class="ctl">尺寸</span>
		<span class="ro">N = {CFG.N} · d = {CFG.d}</span>
	</div>
	<div class="field">
		<span class="ctl">因果</span>
		<span class="ro">开（decoder）</span>
	</div>
	<div class="spacer"></div>
	<button class="ghost both" onclick={startBoth}>▶▶ 同时开始</button>
</section>

<section class="card mha-card">
	<div class="card-head">
		<h2>MHA（softmax）</h2>
		<span class="sub">{mhaPhase.title} · {mhaPhase.hint}</span>
	</div>
	<div class="progress"><div class="fill" style={`width:${mhaCursor.progress * 100}%`}></div></div>
	<MhaFlowCanvas trace={trace} stage={mhaPhase.id as MhaPhaseId} progress={mhaCursor.progress} />
	<div class="player-wrap">
		<PlayerBar
			playing={playingMha}
			progress={mhaProgress}
			stepIndex={mhaCursor.phaseIndex}
			stepCount={mhaProgram.phases.length}
			stepLabel={mhaLabel}
			speed={speedMha}
			onToggle={() => mhaPlayer?.toggle()}
			onPrev={() => mhaPlayer?.prevPhase()}
			onNext={() => mhaPlayer?.nextPhase()}
			onRestart={() => mhaPlayer?.restart()}
			onSeek={(r) => mhaPlayer?.seekRatio(r)}
			onSpeed={(v) => (speedMha = v)}
			hint="MHA：每步重扫历史，行在变长"
		/>
	</div>
</section>

<section class="card lin-card">
	<div class="card-head">
		<h2>Linear（核形式）</h2>
		<span class="sub">{linearPhase.title} · {linearPhase.hint}</span>
	</div>
	<div class="progress"><div class="fill" style={`width:${linearCursor.progress * 100}%`}></div></div>
	<LinearFlowCanvas trace={trace} stage={linearPhase.id as 'phi' | 'kv' | 'qy'} progress={linearCursor.progress} />
	<div class="player-wrap">
		<PlayerBar
			playing={playingLinear}
			progress={linearProgress}
			stepIndex={linearCursor.phaseIndex}
			stepCount={linearProgram.phases.length}
			stepLabel={linearLabel}
			speed={speedLinear}
			onToggle={() => linearPlayer?.toggle()}
			onPrev={() => linearPlayer?.prevPhase()}
			onNext={() => linearPlayer?.nextPhase()}
			onRestart={() => linearPlayer?.restart()}
			onSeek={(r) => linearPlayer?.seekRatio(r)}
			onSpeed={(v) => (speedLinear = v)}
			hint="Linear：先 φ(K)ᵀ·V（2×2 恒定），再 φ(Q)·Y"
		/>
	</div>
</section>

<section class="card gdn-card">
	<div class="card-head">
		<h2>GDN（递推形式）</h2>
		<span class="sub">{gdnPhase.title} · {gdnPhase.hint}</span>
	</div>
	<div class="progress"><div class="fill" style={`width:${gdnCursor.progress * 100}%`}></div></div>
	<GdnFlowCanvas trace={trace} stage={gdnPhase.id as 'update' | 'read'} progress={gdnCursor.progress} />
	<div class="player-wrap">
		<PlayerBar
			playing={playingGdn}
			progress={gdnProgress}
			stepIndex={gdnCursor.phaseIndex}
			stepCount={gdnProgram.phases.length}
			stepLabel={gdnLabel}
			speed={speedGdn}
			onToggle={() => gdnPlayer?.toggle()}
			onPrev={() => gdnPlayer?.prevPhase()}
			onNext={() => gdnPlayer?.nextPhase()}
			onRestart={() => gdnPlayer?.restart()}
			onSeek={(r) => gdnPlayer?.seekRatio(r)}
			onSpeed={(v) => (speedGdn = v)}
			hint="GDN：逐 token 递推，状态恒定 4 格"
		/>
	</div>
</section>

<section class="note">
	<p>
		三种算法<b>数值不同是特性不是 bug</b>：MHA 的行 softmax 给出 <b>凸组合</b>（权重和为 1）、
		Linear 与 GDN 给出 <b>未归一化</b>的加权和；另外 MHA 的因果掩码在 S 上三角生效（∅），
		Linear 的 Y 是<b>全量累加</b>、GDN 是<b>逐 token 递推</b>（α 衰减 + φ 核写入）。
		这正是三种视角的区别。
	</p>
</section>

<style>
	.lead {
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.7rem 0.9rem;
	}
	.lead p {
		margin: 0;
		font-size: 0.78rem;
		line-height: 1.65;
		color: #475569;
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.7rem;
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.55rem 0.75rem;
	}
	.controls label,
	.field {
		display: flex;
		align-items: center;
		gap: 0.35rem;
	}
	.ctl {
		font-size: 0.66rem;
		color: #64748b;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	.ro {
		font-size: 0.68rem;
		color: #334155;
		font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
	}
	select {
		font-size: 0.68rem;
		padding: 0.16rem 0.3rem;
		border: 1px solid #cbd5e1;
		border-radius: 0.35rem;
		background: #fff;
		color: #334155;
	}
	.spacer {
		flex: 1;
	}
	.ghost {
		padding: 0.22rem 0.5rem;
		border: 1px solid #e2e8f0;
		border-radius: 0.35rem;
		background: #fff;
		font-size: 0.66rem;
		color: #475569;
		cursor: pointer;
		white-space: nowrap;
	}
	.ghost:hover {
		border-color: #a5b4fc;
		color: #4338ca;
	}
	.ghost.both {
		border-color: #4f46e5;
		color: #4338ca;
		font-weight: 600;
	}
	.card {
		background: #fff;
		border: 1px solid #e2e8f0;
		border-radius: 0.7rem;
		padding: 0.85rem 0.95rem;
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
	}
	.mha-card .progress .fill {
		background: #4f46e5;
	}
	.lin-card .progress .fill {
		background: #10b981;
	}
	.gdn-card .progress .fill {
		background: #d97706;
	}
	.card-head {
		display: flex;
		align-items: baseline;
		gap: 0.6rem;
		flex-wrap: wrap;
	}
	.card-head h2 {
		margin: 0;
		font-size: 0.98rem;
		color: #1e293b;
	}
	.sub {
		font-size: 0.66rem;
		color: #94a3b8;
	}
	.progress {
		height: 3px;
		border-radius: 999px;
		background: #eef2ff;
		overflow: hidden;
	}
	.progress .fill {
		height: 100%;
	}
	.note {
		background: #fffbeb;
		border: 1px solid #fde68a;
		border-radius: 0.7rem;
		padding: 0.6rem 0.9rem;
	}
	.note p {
		margin: 0;
		font-size: 0.72rem;
		line-height: 1.6;
		color: #92400e;
	}
	.note b {
		color: #78350f;
	}
</style>
