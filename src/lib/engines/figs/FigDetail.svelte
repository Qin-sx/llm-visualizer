<script lang="ts">
	/**
	 * C-2 · 同一段对话：装法 3（轮次）与装法 4（全双工）各跑一遍。
	 *
	 * 两个部分上下分开、各有自己的时间轴（0–8 s），输入完全相同：
	 * 用户说了两句（0–1.8 s、3.5–5.8 s），并在 3.5 s 打断了系统的第一轮回应。
	 * ① 轮次：等静音判定才开口；被打断要作废、截断、重开一轮。
	 * ② 全双工：不等判定就开口；被打断只是下一拍把状态切到「听」。
	 */
	import { TONES } from '$lib/arch/theme';
	import { DIM, FLOW, LOOP } from './palette';

	const W = 1080;
	const H = 588;

	const X0 = 168;
	const X1 = 1040;
	const T = 8000;
	const px = (ms: number) => X0 + (ms / T) * (X1 - X0);

	const MIC = TONES.tensor;
	const LM = TONES.attn;
	const VOC = TONES.op;

	const you = [
		{ a: 0, b: 1800 },
		{ a: 3500, b: 5800 }
	];
	const overlaps = [
		{ a: 1000, b: 1800, text: '重叠 0.8 s' },
		{ a: 5000, b: 5800, text: '重叠 0.8 s' }
	];
	const units = Array.from({ length: 40 }, (_, i) => {
		const t = i * 200;
		return (t >= 1000 && t < 3700) || t >= 5000;
	});
</script>

<figure class="fig">
	<svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="C-2 同一段对话两种装法：轮次路线等静音判定才开口、被打断要作废重来；全双工不等判定就开口、被打断只切一拍状态">
		<defs>
			<marker id="dt-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
				<path d="M 0 0 L 10 5 L 0 10 z" fill={FLOW} />
			</marker>
		</defs>

		<text x="24" y="26" font-size="12" font-weight="700" fill="#334155">同一段对话，两种装法各跑一遍</text>
		<text x="24" y="46" font-size="10.5" fill={DIM}>
			输入完全一样：用户说两句（0–1.8 s、3.5–5.8 s），并在 3.5 s 打断系统的第一轮回应。上面是 C-1 的装法 3，下面是装法 4。
		</text>
		<text x="24" y="64" font-size="10.5" fill={LOOP}>
			上面每轮都要等静音判定，被打断这一轮就作废；下面不等判定，被打断只是换一拍的状态。
		</text>

		<!-- ============ ① 轮次 ============ -->
		<rect x="16" y="80" width="1048" height="176" rx="10" fill="#fdfefe" stroke="#e6edf5" />
		<text x="32" y="102" font-size="11" font-weight="700" fill={FLOW}>① 轮次（装法 3）：等用户停下 + 静音判定，被打断就作废重来</text>

		<text x="32" y="127" font-size="10" fill={DIM}>用户</text>
		{#each you as u, i (i)}
			<rect x={px(u.a)} y="112" width={px(u.b) - px(u.a)} height="26" rx="5" fill={MIC.fill} stroke={MIC.stroke} />
		{/each}
		<text x={(px(0) + px(1800)) / 2} y="129" text-anchor="middle" font-size="9" fill={MIC.fg}>第一句</text>
		<text x={(px(3500) + px(5800)) / 2} y="129" text-anchor="middle" font-size="9" fill={MIC.fg}>第二句（插话进场）</text>

		<text x="32" y="175" font-size="10" fill={DIM}>系统</text>
		<rect x={px(1800)} y="160" width={px(2600) - px(1800)} height="26" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-dasharray="4 3" />
		<text x={(px(1800) + px(2600)) / 2} y="177" text-anchor="middle" font-size="8.5" fill={DIM}>静音 0.8 s</text>

		<rect x={px(2600)} y="160" width={px(3400) - px(2600)} height="26" rx="5" fill={LM.fill} stroke={LM.stroke} />
		<rect x={px(3400)} y="160" width={px(3700) - px(3400)} height="26" rx="5" fill={VOC.fill} stroke={VOC.stroke} />
		<text x={px(3000)} y="177" text-anchor="middle" font-size="8.5" fill="#7c4a10">回应</text>

		<rect x={px(3700)} y="160" width={px(4200) - px(3700)} height="26" rx="5" fill="#ffffff" stroke={LOOP} stroke-dasharray="4 3" />
		<text x={(px(3700) + px(4200)) / 2} y="177" text-anchor="middle" font-size="8.5" fill={LOOP}>作废</text>

		<rect x={px(4200)} y="160" width={px(5800) - px(4200)} height="26" rx="5" fill="#f8fafc" stroke="#e2e8f0" stroke-dasharray="4 4" />
		<text x={(px(4200) + px(5800)) / 2} y="177" text-anchor="middle" font-size="8.5" fill="#94a3b8">等用户说完（5.8 s）</text>

		<rect x={px(5800)} y="160" width={px(6600) - px(5800)} height="26" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-dasharray="4 3" />
		<text x={(px(5800) + px(6600)) / 2} y="177" text-anchor="middle" font-size="8.5" fill={DIM}>静音 0.8 s</text>

		<rect x={px(6600)} y="160" width={px(8000) - px(6600)} height="26" rx="5" fill={LM.fill} stroke={LM.stroke} />
		<text x={px(7300)} y="177" text-anchor="middle" font-size="8.5" fill="#7c4a10">再回应</text>

		<line x1={px(3500)} y1="112" x2={px(3500)} y2="186" stroke={LOOP} stroke-width="1.1" stroke-dasharray="4 3" />
		<text x={px(3500) - 6} y="108" text-anchor="end" font-size="8.5" fill={LOOP}>3.5 s 用户插话</text>
		<text x={px(1000)} y="204" font-size="8.4" fill={LOOP}>
			检出用户开口 → 取消在飞的一步 → 丢弃未播的块 → 截断已进历史的文本 → 重开一轮
		</text>

		<line x1={X0} y1="228" x2={X1} y2="228" stroke={FLOW} stroke-width="1.2" marker-end="url(#dt-arrow)" />
		{#each [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000] as t (t)}
			<line x1={px(t)} y1="228" x2={px(t)} y2="232" stroke={FLOW} stroke-width="1" />
			<text x={px(t)} y="244" text-anchor="middle" font-size="8.5" fill={DIM}>{t / 1000}s</text>
		{/each}

		<!-- ============ ② 全双工 ============ -->
		<rect x="16" y="266" width="1048" height="196" rx="10" fill="#fdfefe" stroke="#e6edf5" />
		<text x="32" y="288" font-size="11" font-weight="700" fill={FLOW}>② 全双工（装法 4）：不等判定就开口，被打断只切一拍状态</text>

		{#each overlaps as o (o.a)}
			<rect x={px(o.a)} y="292" width={px(o.b) - px(o.a)} height="108" fill="#fdecef" opacity="0.75" />
			<text x={(px(o.a) + px(o.b)) / 2} y="312" text-anchor="middle" font-size="8" fill={LOOP} stroke="#ffffff" stroke-width="2.4" paint-order="stroke">{o.text}</text>
		{/each}

		<text x="32" y="317" font-size="10" fill={DIM}>用户</text>
		{#each you as u, i (i)}
			<rect x={px(u.a)} y="302" width={px(u.b) - px(u.a)} height="24" rx="5" fill={MIC.fill} stroke={MIC.stroke} />
		{/each}

		<text x="32" y="361" font-size="10" fill={DIM}>系统</text>
		<line x1={px(3500)} y1="302" x2={px(3500)} y2="406" stroke={LOOP} stroke-width="1.1" stroke-dasharray="4 3" />
		<rect x={px(1000)} y="348" width={px(3200) - px(1000)} height="24" rx="5" fill={LM.fill} stroke={LM.stroke} />
		<rect x={px(3200)} y="348" width={px(3700) - px(3200)} height="24" rx="5" fill={VOC.fill} stroke={VOC.stroke} />
		<text x={px(1900)} y="363" text-anchor="middle" font-size="8.5" fill="#7c4a10">用户说话时系统就开口</text>

		<rect x={px(3700)} y="348" width={px(5000) - px(3700)} height="24" rx="5" fill="#ffffff" stroke="#cbd5e1" stroke-dasharray="4 3" />
		<text x={(px(3700) + px(5000)) / 2} y="363" text-anchor="middle" font-size="8.5" fill={DIM}>这几拍在听</text>

		<rect x={px(5000)} y="348" width={px(5800) - px(5000)} height="24" rx="5" fill={LM.fill} stroke={LM.stroke} />
		<rect x={px(5800)} y="348" width={px(8000) - px(5800)} height="24" rx="5" fill={VOC.fill} stroke={VOC.stroke} />
		<text x={px(5400)} y="363" text-anchor="middle" font-size="8.5" fill="#7c4a10">接话</text>
		<text x={px(5000) + 4} y="344" font-size="8.5" fill={LOOP} stroke="#ffffff" stroke-width="2.4" paint-order="stroke">用户还在说，系统就接上了</text>

		<text x="32" y="398" font-size="10" fill={DIM}>决策</text>
		{#each units as s, i (i)}
			<rect
				x={px(i * 200) + 0.5}
				y="386"
				width={px(200) - px(0) - 1}
				height="15"
				rx="2"
				fill={s ? VOC.fill : '#ffffff'}
				stroke={s ? VOC.stroke : '#d7dee8'}
			/>
		{/each}
		<text x={X1} y="414" text-anchor="end" font-size="8.2" fill={DIM}>每格 200 ms；只有「说 / 听」两种状态，没有"作废"</text>

		<line x1={X0} y1="430" x2={X1} y2="430" stroke={FLOW} stroke-width="1.2" marker-end="url(#dt-arrow)" />
		{#each [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000] as t (t)}
			<line x1={px(t)} y1="430" x2={px(t)} y2="434" stroke={FLOW} stroke-width="1" />
			<text x={px(t)} y="446" text-anchor="middle" font-size="8.5" fill={DIM}>{t / 1000}s</text>
		{/each}

		<!-- 三条差别 -->
		<line x1="24" y1="478" x2="1056" y2="478" stroke="#dbe3ec" />
		<text x="24" y="498" font-size="10.5" fill="#334155">
			· 开口时机：① 每轮都要等用户停下 + 0.8 s 判定（2.6 s、6.6 s）；② 1.0 s、5.0 s 就开口，两次用户都还在说。
		</text>
		<text x="24" y="520" font-size="10.5" fill={LOOP}>
			· 被打断后：① 作废已生成未播的块、截断历史、重走一轮，从停住到再开口空着 2.9 s；② 下一拍切「听」，什么都不丢。
		</text>
		<text x="24" y="542" font-size="10.5" fill="#334155">
			· 不是反应更快：两条都在约 0.2 s 内停住；差别是 ② 再开口不需要先跨过"一轮结束"这个边界。
		</text>
		<text x="24" y="566" font-size="9.3" fill={DIM}>
			蓝 = 用户的音频　橙 = 语言模型（SGLang 核心）　粉 = 流式声码（自研）　浅红竖带 = 两边同时出声　时间与说话长度示意
		</text>
	</svg>
	<figcaption>
		<b>C-2 · 同一段对话，两种装法。</b>上面每轮都要等静音判定，被打断时这一轮作废，要等用户把新的一句说完才能重新开口；
		下面不等判定，被打断只是把下一拍切成听，所以系统能在用户说到一半时就接话。两条路线停顿一样快，差别在停下来之后要不要跨过一个轮次边界。
	</figcaption>
</figure>

<style>
	.fig {
		margin: 0;
	}
	figcaption {
		margin-top: 0.6rem;
		font-size: 0.78rem;
		line-height: 1.6;
		color: #64748b;
	}
	figcaption b {
		color: #334155;
	}
</style>
