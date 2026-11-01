/**
 * 五颗芯片的硬件数据与纯函数。
 *
 * 数据来自各厂商公开资料（官方博客、白皮书、调优指南）与源码里的常量；
 * 每颗芯片的 `sources` 字段给出具体链接，原图与署名见 ./sources.ts。
 *
 * 口径提醒：
 * - `denseTFLOPS` 是整卡 FP16/BF16 dense 峰值，`perCoreTFLOPS` 会除以 `cores`；
 * - `ridgePoint` 用整卡峰值 / 带宽（FLOP/B），与块大小无关；
 * - 910B 固定用 **B2 代表**（24 AIC / 48 AIV、1.8GHz、353–376T），其它 SKU 只在 note 里提；
 * - 文件末尾那几个 `tile*` / `bcLimit` 函数是算例口径的代码版，页面不直接用它们，
 *   但 `npm run verify` 会校验（改数据表时这些断言会先炸）。
 */
import type { ChipId, ChipProfile } from './types';

const KB = 1024;

export const CHIPS: Record<ChipId, ChipProfile> = {
	a100: {
		id: 'a100',
		short: 'A100',
		name: 'A100 (SM80)',
		family: 'nvidia',
		archFamily: 'sm80',
		process: '7nm · 2020',
		cores: 108,
		coreLabel: 'SM',
		memLevels: [
			{ id: 'gm', label: 'HBM2e 80GB', capacityKB: 80 * 1024 * KB, kind: 'storage', confidence: 'vendor' },
			{ id: 'l2', label: 'L2 40MB', capacityKB: 40 * KB, kind: 'storage', confidence: 'vendor' },
			{
				id: 'smem',
				label: 'L1 / smem 同池 164KB',
				capacityKB: 164,
				kind: 'storage',
				confidence: 'vendor',
				note: '可配置 carveout'
			},
			{
				id: 'reg',
				label: 'Register File 256KB/SM',
				capacityKB: 256,
				kind: 'storage',
				confidence: 'vendor',
				note: '65536×32-bit'
			},
			{ id: 'tc', label: 'Tensor Core（3 代）', kind: 'compute', confidence: 'vendor' }
		],
		ladderIds: ['smem', 'reg', 'tc'],
		mma: {
			name: 'mma.sync.aligned.m16n8k16',
			m: 16,
			n: 8,
			k: 16,
			issuer: 'warp',
			confidence: 'vendor'
		},
		moveInstr: 'cp.async + wait_group（双缓冲）',
		precisions: 'FP16 / BF16 / TF32 / INT8（2:4 稀疏）',
		bandwidthGBs: 2039,
		denseTFLOPS: 312,
		precisionLabel: 'FP16 / BF16',
		feature: 'softmax 在寄存器里做：算完直接用，不产生 N×N 中间矩阵。',
		confidence: 'vendor',
		sources: [
			'https://raw.githubusercontent.com/jstzwj/ai-infra-plugins/refs/heads/main/plugins/flash-attention/skills/flash-attention/references/14-gpu-architecture.md'
		],
		note: '源码里 hdim128 的官方 tile 是 {128, 64, 4 warps, 1 stage}'
	},
	h100: {
		id: 'h100',
		short: 'H100',
		name: 'H100 (SM90)',
		family: 'nvidia',
		archFamily: 'sm90',
		process: '4nm · 2022',
		cores: 132,
		coreLabel: 'SM',
		memLevels: [
			{ id: 'gm', label: 'HBM3 80GB', capacityKB: 80 * 1024 * KB, kind: 'storage', confidence: 'vendor' },
			{ id: 'l2', label: 'L2 50MB', capacityKB: 50 * KB, kind: 'storage', confidence: 'vendor' },
			{
				id: 'smem',
				label: 'L1 / smem 同池 228KB',
				capacityKB: 228,
				kind: 'storage',
				confidence: 'vendor',
				note: '227KB/block'
			},
			{ id: 'reg', label: 'Register File 256KB/SM', capacityKB: 256, kind: 'storage', confidence: 'vendor' },
			{ id: 'tc', label: 'Tensor Core（4 代）', kind: 'compute', confidence: 'vendor' }
		],
		ladderIds: ['smem', 'reg', 'tc'],
		mma: {
			name: 'wgmma.mma_async.m64n128k16',
			m: 64,
			n: 128,
			k: 16,
			issuer: 'warpgroup',
			confidence: 'vendor',
			note: 'fp8 时 K=8'
		},
		moveInstr: 'TMA（cp.async.bulk.tensor）+ mbarrier',
		precisions: 'FP16 / BF16 / TF32 / FP8 / INT8',
		bandwidthGBs: 3352,
		denseTFLOPS: 989,
		precisionLabel: 'FP16 / BF16',
		feature: 'TMA + WGMMA：搬运与计算拆给不同 warp 组，cluster 内还能互访 smem。',
		confidence: 'vendor',
		sources: [
			'https://raw.githubusercontent.com/jstzwj/ai-infra-plugins/refs/heads/main/plugins/flash-attention/skills/flash-attention/references/14-gpu-architecture.md'
		],
		note: 'FA3 的 cluster 是条件开启（Enable_cluster），不是默认'
	},
	b200: {
		id: 'b200',
		short: 'B200',
		name: 'B200 (SM100)',
		family: 'nvidia',
		archFamily: 'sm100',
		process: '4nm 双 die · 2024',
		cores: 148,
		coreLabel: 'SM',
		memLevels: [
			{ id: 'gm', label: 'HBM3e 180GB', capacityKB: 180 * 1024 * KB, kind: 'storage', confidence: 'vendor' },
			{ id: 'l2', label: 'L2 126MB', capacityKB: 126 * KB, kind: 'storage', confidence: 'inferred', note: 'GB200 口径' },
			{
				id: 'smem',
				label: 'L1 / smem 同池 228KB',
				capacityKB: 228,
				kind: 'storage',
				confidence: 'vendor',
				note: '227KB/block'
			},
			{
				id: 'tmem',
				label: 'TMEM 256KB/SM',
				capacityKB: 256,
				kind: 'storage',
				confidence: 'vendor',
				note: '128 lane × 512 col'
			},
			{ id: 'reg', label: 'Register File 256KB/SM', capacityKB: 256, kind: 'storage', confidence: 'vendor' },
			{ id: 'tc', label: 'Tensor Core（5 代）', kind: 'compute', confidence: 'vendor' }
		],
		ladderIds: ['smem', 'tmem', 'tc'],
		mma: {
			name: 'tcgen05.mma 128×128×16',
			m: 128,
			n: 128,
			k: 16,
			issuer: 'cta-pair',
			confidence: 'inferred',
			note: '单线程发射；2-CTA cooperative'
		},
		moveInstr: 'TMA + TMEM（S/P 在 TMEM 两槽 ping-pong）',
		precisions: 'FP16 / BF16 / FP8 / FP6 / FP4 / INT8',
		bandwidthGBs: 8000,
		denseTFLOPS: 2250,
		precisionLabel: 'FP16 / BF16',
		feature: '累加器搬进 TMEM：一个 CTA 对协同算一块，寄存器不再卡住 tile 大小。',
		confidence: 'vendor',
		sources: ['https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html'],
		note: 'FA4 里 S/P 在 TMEM 两个 slot ping-pong'
	},
	a910b: {
		id: 'a910b',
		short: '910B',
		name: '昇腾 910B2 (DAV_2201)',
		family: 'ascend',
		archFamily: 'ascend',
		process: '7nm · 2022（A2）',
		cores: 24,
		coreLabel: 'AIC',
		aivs: 48,
		memLevels: [
			{ id: 'gm', label: 'HBM2e 64GB', capacityKB: 64 * 1024 * KB, kind: 'storage', confidence: 'estimated' },
			{ id: 'l2', label: 'L2 192MB', capacityKB: 192 * KB, kind: 'storage', confidence: 'estimated' },
			{ id: 'l1', label: 'L1 512KB', capacityKB: 512, kind: 'storage', confidence: 'estimated' },
			{ id: 'l0a', label: 'L0A 64KB', capacityKB: 64, kind: 'storage', confidence: 'vendor' },
			{ id: 'l0b', label: 'L0B 64KB', capacityKB: 64, kind: 'storage', confidence: 'vendor' },
			{ id: 'l0c', label: 'L0C 128KB', capacityKB: 128, kind: 'storage', confidence: 'vendor' },
			{ id: 'cube', label: 'Cube 16×16×16', kind: 'compute', confidence: 'vendor', note: '4096 MAC/cycle' },
			{ id: 'ub', label: 'UB 192KB/AIV', capacityKB: 192, kind: 'storage', confidence: 'vendor' },
			{ id: 'vector', label: 'Vector（SIMD）', kind: 'compute', confidence: 'vendor' }
		],
		ladderIds: ['l1', 'l0a', 'l0b', 'cube', 'l0c', 'ub', 'vector'],
		mma: {
			name: 'Cube 16×16×16',
			m: 16,
			n: 16,
			k: 16,
			issuer: 'cube',
			confidence: 'vendor',
			note: '4096 MAC/cycle'
		},
		moveInstr: 'MTE2 进 / MTE3 出，靠 flag 与事件同步',
		precisions: 'FP16 / BF16 / INT8',
		bandwidthGBs: 1600,
		denseTFLOPS: 353,
		precisionLabel: 'FP16 / BF16',
		feature: 'Cube 与 Vector 分离：softmax 要把 S 从 L0C 搬到 UB，比 GPU 多两级 staging。',
		confidence: 'estimated',
		sources: [
			'https://gitcode.com/cann/cann-learning-hub',
			'https://ai6s.net/6aa8af828f401d3626604ea0.html'
		],
		note: 'B2 代表；B1 25/50 ≈414T，B3 20/40 ≈320T，B4 20/40、L2 96MB'
	},
	a950: {
		id: 'a950',
		short: '950P',
		name: '昇腾 950PR (DAV_3510)',
		family: 'ascend',
		archFamily: 'ascend',
		process: '工艺未公开 · 2026',
		cores: 32,
		coreLabel: 'AIC',
		aivs: 64,
		memLevels: [
			{ id: 'gm', label: 'HiBL 1.0 128GB', capacityKB: 128 * 1024 * KB, kind: 'storage', confidence: 'estimated' },
			{ id: 'l2', label: 'L2 112–128MB', capacityKB: 112 * KB, kind: 'storage', confidence: 'estimated' },
			{ id: 'l1', label: 'L1 512KB', capacityKB: 512, kind: 'storage', confidence: 'vendor' },
			{ id: 'l0a', label: 'L0A 64KB', capacityKB: 64, kind: 'storage', confidence: 'vendor' },
			{ id: 'l0b', label: 'L0B 64KB', capacityKB: 64, kind: 'storage', confidence: 'vendor' },
			{ id: 'l0c', label: 'L0C 256KB', capacityKB: 256, kind: 'storage', confidence: 'vendor' },
			{ id: 'cube', label: 'Cube 16×16×16', kind: 'compute', confidence: 'vendor', note: 'FP8 8192 MAC' },
			{
				id: 'ub',
				label: 'UB 256KB/AIV',
				capacityKB: 256,
				kind: 'storage',
				confidence: 'vendor',
				note: 'CANN 口径可用 248KB'
			},
			{ id: 'vector', label: 'Vector（SIMD + SIMT）', kind: 'compute', confidence: 'vendor' }
		],
		ladderIds: ['l1', 'l0a', 'l0b', 'cube', 'l0c', 'ub', 'vector'],
		mma: {
			name: 'Cube 16×16×16',
			m: 16,
			n: 16,
			k: 16,
			issuer: 'cube',
			confidence: 'vendor',
			note: 'FP8 8192 MAC、MXFP4 16384 MAC'
		},
		moveInstr: 'MTE2 进 / MTE3 出，AIC 可直写 UB，Cube 与 Vector 按轮次重叠',
		precisions: 'FP16 / BF16 / FP8 / MXFP8 / HiF8 / MXFP4 / INT8',
		bandwidthGBs: 1600,
		denseTFLOPS: 432,
		precisionLabel: 'FP16 / BF16',
		feature: '一个 AIC 配两个 AIV：SIMD 与 SIMT 在同一核里并存，CV 流水按轮次错开一拍。',
		confidence: 'estimated',
		sources: [
			'https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf',
			'https://www.eet-china.com/mp/a502367.html'
		],
		note: 'AIC:AIV = 1:2；Server 版 32/64，PCIE 版 28/56'
	}
};

export const CHIP_ORDER: ChipId[] = ['a100', 'h100', 'b200', 'a910b', 'a950'];

/** 取某颗芯片某个存储层的容量；未公开返回 undefined */
export function capOf(chip: ChipProfile, id: ChipProfile['memLevels'][number]['id']): number | undefined {
	return chip.memLevels.find((m) => m.id === id)?.capacityKB;
}

/** 单核峰值（TFLOPS）：GPU 按 SM，昇腾按 AIC */
export function perCoreTFLOPS(chip: ChipProfile): number {
	return chip.denseTFLOPS / chip.cores;
}

/** 整卡平衡点：每 1 字节内存流量要配多少次浮点运算才不亏（与块大小无关） */
export function ridgePoint(chip: ChipProfile): number {
	return (chip.denseTFLOPS * 1e12) / (chip.bandwidthGBs * 1e9);
}

/** 核心规模：GPU 是 SM 数，昇腾写成 AIC + AIV */
export function coreSummary(chip: ChipProfile): string {
	return chip.aivs ? `${chip.cores} AIC + ${chip.aivs} AIV` : `${chip.cores} SM`;
}

/**
 * 片上存储阶梯的一行文字（从 L1/smem 往里，不含 GM/L2）：
 * GPU 是 smem → 寄存器 → 计算；昇腾是 L1 → L0A/L0B → Cube → L0C → UB → Vector。
 */
export function ladderText(chip: ChipProfile): string {
	const short: Record<string, string> = {
		smem: 'smem/L1',
		reg: '寄存器',
		tmem: 'TMEM',
		tc: 'Tensor Core',
		l1: 'L1',
		l0a: 'L0A',
		l0b: 'L0B',
		l0c: 'L0C',
		ub: 'UB',
		cube: 'Cube',
		vector: 'Vector'
	};
	return chip.ladderIds.map((id) => short[id] ?? id).join(' → ');
}

// ---------------------------------------------------------------------------
// 以下是按「一块 tile 要多少指令 / 多少时间」口径实现的纯函数：页面不展示分块算例，
// 但 verify.ts 会逐项校验，保证数据表与公式始终自洽。
// ---------------------------------------------------------------------------

/** 一个 Br×Bc tile 在 QK+PV 两个 matmul 上的总浮点数 */
export function tileFlops(br: number, bc: number, d: number): number {
	return 4 * br * bc * d;
}

/** 一个 tile 里要发多少条 MMA（`perTile` 是 QK + PV） */
export function mmaIssues(
	chip: ChipProfile,
	br: number,
	bc: number,
	d: number
): { perMatmul: number; perTile: number; shape: string } {
	const { m, n, k, name } = chip.mma;
	const perMatmul = Math.ceil(br / m) * Math.ceil(bc / n) * Math.ceil(d / k);
	return { perMatmul, perTile: perMatmul * 2, shape: name };
}

export interface FitRow {
	label: string;
	usedKB: number;
	capKB?: number;
	ok: boolean;
}

export interface TileFit {
	rows: FitRow[];
	ok: boolean;
	firstFail?: string;
	kind: 'smem' | 'ascend';
}

/** 这个 tile 放不放得下：GPU 看 smem，昇腾看 L0C + UB */
export function tileFit(chip: ChipProfile, br: number, bc: number, d: number): TileFit {
	if (chip.family === 'nvidia') {
		const used = ((br + 2 * bc) * d * 2) / 1024;
		const cap = capOf(chip, 'smem');
		const ok = cap === undefined ? true : used <= cap;
		return {
			kind: 'smem',
			ok,
			firstFail: ok ? undefined : 'smem',
			rows: [{ label: `smem (${br}+2×${bc})×${d}×2B`, usedKB: used, capKB: cap, ok }]
		};
	}

	const l0c = (br * bc * 4) / 1024;
	const ub = (4 * br * (bc + d)) / 1024;
	const l0cCap = capOf(chip, 'l0c');
	const ubCap = capOf(chip, 'ub');
	const l0cOk = l0cCap === undefined ? true : l0c <= l0cCap;
	const ubOk = ubCap === undefined ? true : ub <= ubCap;
	return {
		kind: 'ascend',
		rows: [
			{ label: `L0C ${br}×${bc}×4B`, usedKB: l0c, capKB: l0cCap, ok: l0cOk },
			{ label: `UB 4×${br}×(${bc}+${d})`, usedKB: ub, capKB: ubCap, ok: ubOk }
		],
		ok: l0cOk && ubOk,
		firstFail: l0cOk ? (ubOk ? undefined : 'ub') : 'l0c'
	};
}

/** 单核啃完一个 tile 的时间（µs），mfu 默认 1.0 = 峰值 */
export function tileMicros(chip: ChipProfile, br: number, bc: number, d: number, mfu = 1): number {
	return (tileFlops(br, bc, d) / (perCoreTFLOPS(chip) * 1e12 * mfu)) * 1e6;
}

/** 单缓冲下的 Bc 上限（Br 固定），GPU 用 smem 容量推、昇腾用 L1 */
export function bcLimit(chip: ChipProfile, br: number, d: number): number {
	const cap = capOf(chip, chip.family === 'nvidia' ? 'smem' : 'l1');
	if (cap === undefined) return NaN;
	return (cap / ((2 * d) / 1024) - br) / 2;
}

/** 一个 head 的「名义算术强度」（FLOP/B）：N=8192、d=128、Bc=128 时约 83.6 */
export function nominalAI(n = 8192, d = 128, bc = 128): number {
	const heads = n / bc;
	const flashBytes = (4 * n * d + 3 * n * d * heads) * 2;
	return (4 * n * n * d) / flashBytes;
}
