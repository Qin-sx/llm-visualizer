<script lang="ts">
	/**
	 * KDA「导出 HF kernel」：通过校验之后的独立可选项，四步走完。
	 *
	 * 口径全部来自 `docs/huggingface-export.md`：
	 * - 通过任务的校验命令后，可以导出所选 CuTe-DSL 候选；不要求先晋升，
	 *   任务继续拥有自己的校验与晋升标准。
	 * - 导出与发布是两件事：先 get_local_kernel 本地验证，再 kernel-builder upload。
	 * 字段名用文档自己的说法（前提 / 命令 / 产物 / 验证 / 边界），不编「判错会怎样」。
	 */
	import FigShell from '$lib/rsi/FigShell.svelte';
	import { FIG, DIM, PANEL_EDGE } from '$lib/rsi/palette';
	import { wrap } from '$lib/rsi/wrap';

	const W = 1080;
	const X0 = 34;
	const CW = 240;
	const GAP = 14;
	const CY = 40;
	const CH = 56;
	const cx = (i: number) => X0 + i * (CW + GAP);

	type Field = { k: string; v: string };
	type Step = { name: string; sub: string; tone: keyof typeof FIG; fields: Field[] };

	const STEPS: Step[] = [
		{
			name: '① 前提（prerequisite）',
			sub: '通过校验（validation）的候选',
			tone: 'io',
			fields: [
				{
					k: '前提',
					v: '候选通过任务的校验命令（validation command）后才会被导出（export）；任务仍保留自己的校验命令与晋升标准（promotion criteria）。'
				},
				{
					k: '环境',
					v: 'Python 3.11 或更新版本；安装 Hugging Face 的 kernel-builder 与 setuptools——builder 要支持 create-pyproject、setup.py build_kernel、hash；校验与加载环境另装 kernels 包。'
				},
				{
					k: '配置 release.toml',
					v: 'repo_id（仓库 ID）、version（版本）、license（许可证）、license_file（许可证文件）、cuda_capabilities（CUDA 能力）、python_depends（默认 ["nvidia-cutlass-dsl"]）、readme_file（可选；不写就自动生成短 kernel card）。'
				},
				{
					k: '源码目录',
					v: '只留 Python 与 JSON 源码文件；会忽略 Python 字节码缓存；symlinks（符号链接）与其他源码类型会被拒绝；输出目录必须在源码目录之外。'
				},
				{
					k: '入口',
					v: '--entrypoint 相对 --solution-dir（源码目录），支持嵌套路径（如 package/kernel.py）；可选 --kernel-builder 指定 builder 可执行文件。'
				},
				{
					k: '硬边界',
					v: '动态 import 与没有起别名的点号本地 import 需要手工打包，否则会明确报错；原生 CUDA/C++ 源码需要另一种构建方式，这里不支持。'
				}
			]
		},
		{
			name: '② 导出（export）',
			sub: 'export_huggingface.py 脚本',
			tone: 'in',
			fields: [
				{
					k: '命令',
					v: 'python scripts/export_huggingface.py --solution-dir ../task-workspace/solution --entrypoint kernel.py --config ../task-workspace/release.toml --output ../task-workspace/outputs/huggingface'
				},
				{
					k: '做的是什么',
					v: '导出器（exporter）复制一份源码快照，只在导出副本里改写 import；原候选保持不变。'
				},
				{
					k: '输出',
					v: '生成 source/ 与 hub/；已有输出目录永远不会被覆盖；构建失败不会留下半成品目录。'
				},
				{
					k: '包标识',
					v: '每个包的模块标识（module identifier）包含源码快照与发布设置的摘要（digest）。' 
				},
				{
					k: '导入改写',
					v: '候选辅助模块的普通 import 会在导出副本里改成相对 import；已有的相对 import 与第三方 import 保持不变。'
				},
				{
					k: '硬边界',
					v: '输出目录要在源目录之外；失败不留半成品；原候选的 import 写法不被改动。'
				}
			]
		},
		{
			name: '③ 产物（artifacts）',
			sub: 'source/ + hub/',
			tone: 'out',
			fields: [
				{
					k: 'source/',
					v: '生成的纯 Python builder 工程（torch-noarch）。'
				},
				{
					k: 'hub/',
					v: 'README.md、build/CARD.md、build/torch-cuda/，可以直接拿去验证。'
				},
				{
					k: 'metadata.json',
					v: 'builder 会把架构、依赖和文件摘要（file-digest）写到 hub/build/torch-cuda/metadata.json。'
				},
				{
					k: '暴露的接口',
					v: '包提供 run；如果存在 prepare，也会暴露出来。'
				},
				{
					k: '包标识',
					v: '模块标识（module identifier）包含快照（snapshot）与发布设置（release settings）的摘要（见第 ② 步）。'
				},
				{
					k: '边界',
					v: 'metadata.json 由 builder 写；要改就改发布设置或源文件，不要直接改生成出来的构建产物。'
				}
			]
		},
		{
			name: '④ 验证与发布（publish）',
			sub: '先验证再上传',
			tone: 'state',
			fields: [
				{
					k: '本地验证',
					v: 'from kernels import get_local_kernel; kernel = get_local_kernel(Path("../task-workspace/outputs/huggingface/hub"), trust_remote_code=True)'
				},
				{
					k: '跑正确性',
					v: '用 kernel.run 跑任务的正确性用例（correctness cases），包括要求的 stream（流）、repeated-call（重复调用）与 graph-capture（图捕获）行为。' 
				},
				{
					k: '首次编译',
					v: 'torch-cuda 包第一次使用时仍会编译它的 CuTe 内核；不承诺支持未列出的 GPU 架构。'
				},
				{
					k: '注意',
					v: '测 prepare 返回的启动函数（launch function），不等于测整个 run 调用。' 
				},
				{
					k: '发布',
					v: '发布（publishing）与导出（export）是两件事。上传命令：kernel-builder upload ../task-workspace/outputs/huggingface/hub --repo-id your-org/your-kernel --repo-type kernel --branch v1'
				},
				{
					k: '消费',
					v: '用 kernels 包加载：from kernels import get_kernel; kernel = get_kernel("your-org/your-kernel", version=1, trust_remote_code=True)。如果加载器默认不信任某个发布者，就需要手动选择信任（opt-in）。'
				}
			]
		}
	];

	const FS = 10;
	const LH = 14.2;
	const COL_X = [48, 562];
	const TEXT_W = 452;
	const PANEL_Y = 112;
	const ROW_Y0 = PANEL_Y + 62;
	const COLS = [
		[0, 1, 2],
		[3, 4, 5]
	];
	const COL_HINT = ['做法与命令', '产物、验证与边界'];

	const wrapped = STEPS.map((s) => s.fields.map((f) => wrap(f.v, FS, TEXT_W)));
	const rowH = [0, 1, 2, 3, 4, 5].map((i) => 26 + Math.max(...wrapped.map((w) => w[i].length)) * LH + 12);
	const tops = COLS.map((col) => {
		let y = ROW_Y0;
		return col.map((i) => {
			const top = y;
			y += rowH[i];
			return top;
		});
	});
	const colBottom = COLS.map((col, ci) => tops[ci][tops[ci].length - 1] + rowH[col[col.length - 1]]);
	const PANEL_H = Math.max(...colBottom) - PANEL_Y + 18;
	const BAND_Y = PANEL_Y + PANEL_H + 14;
	const H = BAND_Y + 72;

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const cur = $derived(STEPS[step]);
	const rows = $derived(wrapped[step]);

	const captions = [
		'前提：候选已通过任务的校验命令（validation command）；任务仍保留自己的校验与晋升标准；环境需要 Python 3.11+、kernel-builder 与 setuptools。',
		'导出（export）：导出器取一份源码快照，只在导出副本里改写 import；原候选不动，已有输出不覆盖，失败不留半成品。',
		'产物：source/ 是纯 Python 的 builder 工程（torch-noarch）；hub/ 里有 README、CARD 与 torch-cuda 构建；metadata.json 由 builder 写。',
		'验证与发布：用 get_local_kernel 在本地跑正确性用例（含 stream、重复调用、graph capture）；发布（publishing）与导出（export）是两件事。'
	];
</script>

<FigShell
	count={STEPS.length}
	bind:step
	bind:playing
	bind:speed
	ms={3600}
	titles={['前提', '导出', '产物', '验证与发布']}
	caption={captions[step]}
>
	<figure class="fig">
		<svg
			viewBox={`0 0 ${W} ${H}`}
			role="img"
			aria-label="KDA 导出 Hugging Face 内核（HF kernel）的四个步骤：备好通过校验（validation）的 CuTe-DSL 候选与 release.toml、运行导出脚本、核对 source 与 hub 产物、本地验证后上传发布"
		>
			<defs>
				<marker id="kd-export-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
					<path d="M0 0 L10 5 L0 10 z" fill="#94a3b8" />
				</marker>
			</defs>

			{#each STEPS as s, i (s.name)}
				{@const t = FIG[s.tone]}
				{@const x = cx(i)}
				{@const done = i < step}
				{@const on = i === step}
				<g
					class="hit"
					role="button"
					tabindex="0"
					aria-label={`跳到第 ${i + 1} 步：${s.name}`}
					opacity={on ? 1 : done ? 0.92 : 0.55}
					onclick={() => (step = i)}
					onkeydown={(e) => {
						if (e.key === 'Enter' || e.key === ' ') {
							e.preventDefault();
							step = i;
						}
					}}
				>
					<title>{`点这里看第 ${i + 1} 步：${s.name} · ${s.sub}`}</title>
					<rect x={x} y={CY} width={CW} height={CH} rx="9" fill={on ? t.fill : '#ffffff'} stroke={on ? t.stroke : '#cbd5e1'} stroke-width={on ? 2 : 1.2} />
					<text x={x + 14} y={CY + 24} font-size="11.5" font-weight="700" fill="#1e293b">{s.name}</text>
					<text x={x + 14} y={CY + 41} font-size="8.6" fill={DIM}>{s.sub}</text>
					<path d={`M${x} ${CY + CH - 2} h${CW}`} stroke={t.stroke} stroke-width="2.5" opacity={on ? 1 : 0} />
					<path d={`M${x + CW - 20} ${CY + 12} l5 5 l8 -10`} fill="none" stroke="#4faa3c" stroke-width="1.8" stroke-linecap="round" opacity={done ? 1 : 0} />
				</g>
				{#if i < STEPS.length - 1}
					<path d={`M${x + CW + 1} ${CY + CH / 2} H${x + CW + GAP - 2}`} stroke={i < step ? '#94a3b8' : '#d7dee7'} stroke-width="1.4" marker-end="url(#kd-export-arrow)" />
				{/if}
			{/each}

			<rect x={X0} y={PANEL_Y} width={W - 2 * X0} height={PANEL_H} rx="10" fill="#fbfdff" stroke={PANEL_EDGE} />
			<text x={COL_X[0]} y={PANEL_Y + 26} font-size="11" font-weight="700" fill={FIG[cur.tone].stroke}>
				第 {step + 1} / {STEPS.length} 步 · {cur.name} · {cur.sub}
			</text>
			<text x={W - X0 - 16} y={PANEL_Y + 26} text-anchor="end" font-size="8.6" fill={DIM}>
				点任一步可跳转 · 导出是可选出口，不替代任务自己的校验与晋升标准
			</text>
			<line x1="542" y1={PANEL_Y + 42} x2="542" y2={PANEL_Y + PANEL_H - 18} stroke="#e2e8f0" stroke-width="1" />
			{#each COL_HINT as hint, ci (hint)}
				<text x={COL_X[ci]} y={PANEL_Y + 48} font-size="8.6" fill="#94a3b8">{hint}</text>
			{/each}

			{#each COLS as col, ci (ci)}
				{#each col as fi, k (fi)}
					{@const top = tops[ci][k]}
					{@const f = cur.fields[fi]}
					<rect x={COL_X[ci]} y={top + 1} width="3" height="11" rx="1.5" fill="#6d94cc" />
					<text x={COL_X[ci] + 10} y={top + 11} font-size="9.4" font-weight="700" fill="#334155">{f.k}</text>
					{#each rows[fi] as line, li (li)}
						<text x={COL_X[ci]} y={top + 30 + li * LH} font-size={FS} fill="#1e293b">{line}</text>
					{/each}
				{/each}
			{/each}

			<rect x={X0} y={BAND_Y} width={W - 2 * X0} height="56" rx="8" fill="#fffdf5" stroke="#e7d3a3" />
			<text x={X0 + 16} y={BAND_Y + 19} font-size="9.2" font-weight="700" fill="#7a5a1e">
				导出不等于发布：候选通过任务的校验命令（validation command）即可导出，不要求先晋升；先本地验证，再上传。
			</text>
			<text x={X0 + 16} y={BAND_Y + 35} font-size="8.6" fill={DIM}>
				发布（publishing）与导出（export）是两件事：先本地验证，再上传。
			</text>
			<text x={X0 + 16} y={BAND_Y + 49} font-size="8.4" fill={DIM}>
				上传工具把 card 发到 main、build 发到版本分支；原生 CUDA/C++、动态 import 不支持，会显式报错。口径来自仓库 main 分支 docs/huggingface-export.md。
			</text>
		</svg>
	</figure>
</FigShell>

<style>
	.hit {
		cursor: pointer;
	}
	.hit:hover {
		opacity: 1;
	}
	.hit:focus-visible {
		outline: 2px solid #818cf8;
		outline-offset: 2px;
	}
	.fig {
		margin: 0;
	}
</style>
