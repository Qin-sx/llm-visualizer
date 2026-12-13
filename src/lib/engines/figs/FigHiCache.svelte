<script lang="ts">
	/**
	 * A-3 · HiCache：前缀树 + 设备 / 主机 / 存储三级，页是最小搬运单位（动画，24 帧）。
	 *
	 * 预取 / 三道闸 / 留痕这三件工程配套不在这条故事线上，单独一个播放器（FigHiCacheExtra）。
	 *
	 * 左：radix 前缀树 —— 每节左端一段 token、右端一个「层 + 页」编号（L1 2 · L2 0 · L3 0）。
	 * 请求进来就在树上挂节；整页被丢弃的节点直接消失；只有副本、没有设备页的画虚线框。
	 * 右：三层池 —— L1 设备 5 页、L2 主机 2 页、L3 硬盘 3 份，卡里是这一页的 token，
	 * 卡下小字是它占的设备槽（主机、硬盘那份写「原设备槽」）。
	 * 底下一条「请求账本」：每个请求一行，写它带进来哪些 token、落在哪页哪几个槽；
	 * 命中的请求不占新槽，整行写「命中 · 不占新槽」；失效（页被丢弃）的请求整行变灰。
	 *
	 * 故事线按默认策略 write_through_selective 走：A、B 先占 4 页（谁都还没有副本）
	 * → 请求 E 发 1–4 + 60–63：前 4 个 token 与 A 相同、第 5 个岔开 → 树把「1–8」劈成
	 * 「1–4」（父，两个请求共用）+「5–8」（A 的子），E 的 60–63 是兄弟，落页 5
	 * → 父节复用 1 次（门限 2，还不够）；请求 X 再用一遍 1–8（父 2 / 子 1），请求 Y 再一遍
	 * （父 3 / 子 2）→ 两页都到门限 → D2H
	 * → 备份的 ack 一到，同一页立刻排队写盘 → A 的 1–4、5–8 在设备 / 主机 / 盘各一份
	 * → 设备满时 demote 已备份的页（只清设备）→ 只用过一次的 E 被直接删（不发 D2H）
	 * → 只在主机的页 H2D 回填 → 请求 V 只共用前 4 个 token，树把「9–16」劈成
	 * 「9–12」+「13–16」，V 自己要写 70–73 又占一页、设备 5/5 → demote 1–4（只清设备）
	 * → 复用再触发一次备份：U 记第 2 次 → 主机满，换掉最冷的 1–4
	 * → 9–12 写进主机页 0、ack 后写盘 2 → 之后只剩盘的页拉起时又挤掉 5–8
	 * → 没备份过的子节「13–16」被直接删 → 最后 H2D 回填（两跳）。
	 *
	 * 主机驱逐不是后台行为：只有请求来要主机页（备份或拉起）才会换人。
	 *
	 * 代码依据：write_through_threshold（unified_radix_cache.py:603-605）、
	 * _inc_hit_count_and_check（unified_tree_core.py:1221）决定「复用够次数才备份」；
	 * _finish_write_through_ack（unified_radix_cache.py:1991）→ write_backup_storage（:2175）
	 * 决定「ack 后立刻写盘」；evict_device_leaf（unified_tree_core.py:1993）分 demote /
	 * 先拷再放 / 直接删（_delete_unbacked_device_leaf :2108）；drive_host_eviction（:2136）
	 * 只换主机副本；load_back 即 H2D 回填。节点同时记 value（设备槽）与 host_value（主机索引）。
	 */
	import { FIG, LOOP, DIM, PANEL, PANEL_EDGE } from './palette';
	import AnimBar from '$lib/components/common/AnimBar.svelte';

	const W = 1080;
	const H = 682;

	type Card = { page: number; owner: string; cells: number[]; toks: number[]; cache?: boolean; ghost?: boolean };

	/* 卡里写 token、卡下写槽号：token 是这一页的内容，cells 是它落在哪 4 个设备槽上。 */
	const C = (page: number, owner: string, cells: number[], toks: number[], cache?: boolean, ghost?: boolean): Card => ({
		page,
		owner,
		cells,
		toks,
		cache,
		ghost
	});
	const tokensOf = (c: Card) => c.toks;

	type Move = { lane: 'gpu' | 'cpu' | 'disk'; page: number; label: string };
	type Mark = { t: string; kind: 'hit' | 'new' | 'sum' };
	type Step = {
		tag: string;
		cap: string;
		status: string;
		gpu: (Card | null)[];
		cpu: (Card | null)[];
		disk: (Card | null)[];
		moving?: Move[];
		marks?: Mark[];
	};

	/* 默认配置是 write_through_selective：备份由「复用」触发（第 2 次命中），不是由驱逐触发；
	   备份 ack 之后同一页立刻排队写盘，所以主机和盘几乎同时拿到副本。
	   驱逐：已备份 → 只清设备（demote）；没备份 → 写透下直接删，连 D2H 都不发。
	   一次「搬」仍拆两帧：先拷（源还在、落点在写），再落位。 */
	const steps: Step[] = [
		{
			tag: '三层就位',
			cap: '三级池：设备 5 页、主机 2 页、盘 3 份。搬运单位是整页。',
			status: '三层都空着，等第一个请求',
			gpu: [null, null, null, null, null],
			cpu: [null, null],
			disk: [null, null, null]
		},
		{
			tag: '两个请求占掉 4 页',
			cap: 'A 写 1–8 占页 1、2；B 写 9–16 占页 3、4。刚写完不备份。',
			status: '设备 4/5；主机、硬盘还空',
			gpu: [
				C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				null
			],
			cpu: [null, null],
			disk: [null, null, null],
			marks: [
				{ t: 'A 1–8 → 页 1、2', kind: 'sum' },
				{ t: 'B 9–16 → 页 3、4', kind: 'sum' }
			]
		},
		{
			tag: '新请求：前缀一样、后面岔开',
			cap: 'E 发 1–4 + 60–63：前 4 个和 A 相同 → 树把「1–8」劈成「1–4」+「5–8」，hash 也按页劈（split_node_hash_value）。',
			status: '分裂：1–8 → 1–4 ＋ 5–8；E 拿页 5，父节复用 1 次',
			gpu: [
				C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'E', [20, 21, 22, 23], [60, 61, 62, 63])
			],
			cpu: [null, null],
			disk: [null, null, null],
			marks: [{ t: '第 5 个 token 分叉', kind: 'sum' }]
		},
		{
			tag: '一个前缀，两个子',
			cap: '父节「1–4」被 A、E 共用，hit_count 记 1；门限 2，还不到备份。',
			status: '「1–4」被两个请求引用，复用 1 次',
			gpu: [
				C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'E', [20, 21, 22, 23], [60, 61, 62, 63])
			],
			cpu: [null, null],
			disk: [null, null, null],
			marks: [{ t: '「1–4」复用 1 次', kind: 'sum' }]
		},
		{
			tag: '再复用一遍：还不够',
			cap: 'X 再用一遍 1–8：父节 2 次、子节 1 次。子节没到门限 → 什么都不搬。',
			status: '父节 2 次、子节 1 次：只到一半',
			gpu: [
				C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'E', [20, 21, 22, 23], [60, 61, 62, 63])
			],
			cpu: [null, null],
			disk: [null, null, null],
			marks: [{ t: '「1–4」2 次 · 「5–8」1 次', kind: 'sum' }]
		},
		{
			tag: '复用够了 → 备份',
			cap: 'Y 再来：父节 3 次、子节 2 次，两页同时 D2H。主机页 0、1 是刚占的落点，还在写。',
			status: '备份中：设备页 1、2 → 主机页 0、1',
			gpu: [
				C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'E', [20, 21, 22, 23], [60, 61, 62, 63])
			],
			cpu: [C(0, '', [], [], false, true), C(1, '', [], [], false, true)],
			disk: [null, null, null],
			moving: [
				{ lane: 'gpu', page: 1, label: 'D2H 备份' },
				{ lane: 'gpu', page: 2, label: 'D2H 备份' },
				{ lane: 'cpu', page: 0, label: '备份中' },
				{ lane: 'cpu', page: 1, label: '备份中' }
			],
			marks: [{ t: '备份 2 页', kind: 'sum' }]
		},
		{
			tag: '备份到齐 → 立刻写盘',
			cap: 'D2H 的 ack 一到立刻写盘（盘 0、1）。盘不是「主机满了才挤下去」那一级。',
			status: '主机两页就位，盘 0、1 正在写',
			gpu: [
				C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'E', [20, 21, 22, 23], [60, 61, 62, 63])
			],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, '', [], [], false, true), C(1, '', [], [], false, true), null],
			moving: [
				{ lane: 'disk', page: 0, label: '写入中' },
				{ lane: 'disk', page: 1, label: '写入中' }
			],
			marks: [{ t: 'A 1–4 → 盘 0', kind: 'sum' }, { t: 'A 5–8 → 盘 1', kind: 'sum' }]
		},
		{
			tag: '盘也到位 · 一页三份',
			cap: '一页三份：设备页 1/2、主机页 0/1、盘 0/1。谁先没掉都不影响算。',
			status: 'A 的两页各有三份：设备 + 主机 + 盘',
			gpu: [
				C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'E', [20, 21, 22, 23], [60, 61, 62, 63])
			],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			moving: [
				{ lane: 'disk', page: 0, label: '写入' },
				{ lane: 'disk', page: 1, label: '写入' }
			],
			marks: [{ t: '三份：设备 · 主机 · 盘', kind: 'sum' }]
		},
		{
			tag: 'D 要页 → 先 demote',
			cap: 'D 要 1 页，设备 5/5 → 分配失败才驱逐：A 的页 1 已备份 → demote，只清设备。',
			status: 'demote：只清设备那份，主机和盘不动',
			gpu: [null, C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]), C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]), C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]), C(5, 'E', [20, 21, 22, 23], [60, 61, 62, 63])],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			moving: [{ lane: 'gpu', page: 1, label: 'demote' }],
			marks: [{ t: '设备少 1 页', kind: 'sum' }]
		},
		{
			tag: 'D 拿到设备页 1',
			cap: '页 1 换人写字，槽 4–7 不变。A 的 1–4 只剩主机和盘。',
			status: '设备 5/5 又满了；A 的 1–4 只剩两层',
			gpu: [C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]), C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]), C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]), C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]), C(5, 'E', [20, 21, 22, 23], [60, 61, 62, 63])],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			marks: [{ t: '100–103 写进页 1 的 4 格', kind: 'sum' }]
		},
		{
			tag: 'Z 要页 → 挑到没备份的',
			cap: 'Z 要 1–4，回填得先占页，设备又满 → 挑中没备份的 E：不拷、直接删（_delete_unbacked_device_leaf）。',
			status: '未备份的页：不发 D2H，直接删',
			gpu: [C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]), C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]), C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]), C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]), C(5, '', [], [], false, true)],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			moving: [{ lane: 'gpu', page: 5, label: '丢弃' }],
			marks: [{ t: 'E 60–63 丢弃', kind: 'sum' }]
		},
		{
			tag: '只主机有 → H2D 回填',
			cap: 'Z 一进调度就发起回填：主机页 0 → 设备页 5，主机那份留着。',
			status: '回填中：主机页 0 → 设备页 5',
			gpu: [C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]), C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]), C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]), C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]), C(5, '', [], [], false, true)],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			moving: [
				{ lane: 'cpu', page: 0, label: 'H2D' },
				{ lane: 'gpu', page: 5, label: '回填' }
			],
			marks: [{ t: '1', kind: 'hit' }, { t: '2', kind: 'hit' }, { t: '3', kind: 'hit' }, { t: '4', kind: 'hit' }]
		},
		{
			tag: '回填完成',
			cap: '1–4 落进页 5，Z 开算。',
			status: '主机命中：代价 1 次拷贝',
			gpu: [C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]), C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]), C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]), C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]), C(5, 'A', [20, 21, 22, 23], [1, 2, 3, 4])],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			marks: [{ t: '1', kind: 'hit' }, { t: '2', kind: 'hit' }, { t: '3', kind: 'hit' }, { t: '4', kind: 'hit' }]
		},
		{
			tag: 'Z 算完 → 1–4 留在设备页 5',
			cap: 'Z 算完，1–4 写回树上，设备页 5 就留着——请求结束不驱逐任何页。设备 5/5、主机 2/2 都满了。',
			status: '三层都满了，下个请求没地方放',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'A', [20, 21, 22, 23], [1, 2, 3, 4])
			],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			marks: [{ t: '设备 5/5 · 主机 2/2', kind: 'sum' }]
		},
		{
			tag: 'V 只共用前 4 个 → 又劈一次',
			cap: 'V 发 9–12（命中）+ 70–73：前缀只共用 9–12 → 树把「9–16」劈成「9–12」+「13–16」，9–12 记 1 次。',
			status: '同一页被两个请求共用 → 又要分裂',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'A', [20, 21, 22, 23], [1, 2, 3, 4])
			],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			marks: [{ t: '9–12 复用 1', kind: 'sum' }]
		},
		{
			tag: 'V 要写新 token → 先 demote',
			cap: 'V 的 70–73 要占一页，设备 5/5 → 分配不到才驱逐：1–4 已备份 → demote，只清设备那份。',
			status: 'demote：只清设备那份，主机和盘不动',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, '', [], [], false, true)
			],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			moving: [{ lane: 'gpu', page: 5, label: 'demote' }],
			marks: [{ t: '设备少 1 页', kind: 'sum' }]
		},
		{
			tag: 'V 落设备页 5 · 1–4 只剩两层',
			cap: '70–73 写进页 5，槽 20–23 换成 V 的。1–4 现在只剩主机 0 和盘 0。',
			status: '设备 5/5 又满了；1–4 只剩两层',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'V', [20, 21, 22, 23], [70, 71, 72, 73])
			],
			cpu: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			marks: [{ t: '70–73 写进页 5 的 4 格', kind: 'sum' }]
		},
		{
			tag: 'U 也要 9–12 → 备份，主机满',
			cap: 'U 同样要 9–12 → 第 2 次复用，触发备份。主机 2/2 满 → 换掉最冷的 1–4（盘 0 已有），9–12 往页 0 里写。',
			status: '备份在写：主机页 0，同时换掉 1–4',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'V', [20, 21, 22, 23], [70, 71, 72, 73])
			],
			cpu: [C(0, '', [], [], false, true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), null],
			moving: [
				{ lane: 'gpu', page: 3, label: 'D2H 备份' },
				{ lane: 'cpu', page: 0, label: '备份中' }
			],
			marks: [{ t: '9–12 复用 2 → 备份', kind: 'sum' }]
		},
		{
			tag: '备份到齐 → 立刻写盘 2',
			cap: '9–12 落到主机页 0，ack 一到就写盘 2。1–4 现在只剩盘 0 一份。',
			status: '9–12 三份齐；1–4 只剩盘上',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'V', [20, 21, 22, 23], [70, 71, 72, 73])
			],
			cpu: [C(0, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), C(2, '', [], [], false, true)],
			moving: [
				{ lane: 'cpu', page: 0, label: '收到' },
				{ lane: 'disk', page: 2, label: '写入中' }
			],
			marks: [{ t: '主机 2/2 · 盘 3/3', kind: 'sum' }]
		},
		{
			tag: 'W 只剩盘 → 拉起，主机又满',
			cap: 'W 要 1–4：设备、主机都没有 → 只剩盘 0；拉起要主机页，主机 2/2 满 → 换掉 5–8（盘 1 已有）。',
			status: '拉起中：盘 0 → 主机页 1，顺带换掉 5–8',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'V', [20, 21, 22, 23], [70, 71, 72, 73])
			],
			cpu: [C(0, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true), C(1, '', [], [], false, true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), C(2, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true)],
			moving: [
				{ lane: 'disk', page: 0, label: '拉起' },
				{ lane: 'cpu', page: 1, label: '拉起中' }
			],
			marks: [{ t: '1', kind: 'hit' }, { t: '2', kind: 'hit' }, { t: '3', kind: 'hit' }, { t: '4', kind: 'hit' }]
		},
		{
			tag: '拉起完成 · 还差一跳',
			cap: '1–4 进主机页 1，还差一跳才到设备。',
			status: '第一跳完成：盘 → 主机',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'B', [16, 17, 18, 19], [13, 14, 15, 16]),
				C(5, 'V', [20, 21, 22, 23], [70, 71, 72, 73])
			],
			cpu: [C(0, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true), C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), C(2, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true)],
			moving: [{ lane: 'cpu', page: 1, label: '收到' }],
			marks: [{ t: '主机 2/2', kind: 'sum' }]
		},
		{
			tag: '回填要设备页 → 再腾',
			cap: '回填要设备页，设备 5/5 → B 的 13–16 没备份过，直接删，树上只剩「9–12」。',
			status: '未备份的页腾出来，就是真丢',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, '', [], [], false, true),
				C(5, 'V', [20, 21, 22, 23], [70, 71, 72, 73])
			],
			cpu: [C(0, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true), C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), C(2, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true)],
			moving: [{ lane: 'gpu', page: 4, label: '丢弃' }],
			marks: [{ t: 'B 13–16 丢弃', kind: 'sum' }]
		},
		{
			tag: 'H2D：主机页 1 → 设备页 4',
			cap: '1–4 整页拷进空出的设备页 4，主机那份留着。',
			status: '回填中：主机页 1 → 设备页 4',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, '', [], [], false, true),
				C(5, 'V', [20, 21, 22, 23], [70, 71, 72, 73])
			],
			cpu: [C(0, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true), C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), C(2, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true)],
			moving: [
				{ lane: 'cpu', page: 1, label: 'H2D' },
				{ lane: 'gpu', page: 4, label: '回填' }
			],
			marks: [{ t: '1', kind: 'hit' }, { t: '2', kind: 'hit' }, { t: '3', kind: 'hit' }, { t: '4', kind: 'hit' }]
		},
		{
			tag: '两跳到位 · 收口',
			cap: 'W 开算：设备 0 跳 / 主机 1 跳 / 盘 2 跳。备份由复用触发，驱逐时没备份的页就是真丢。',
			status: '一棵树，三级池，三条命中路径',
			gpu: [
				C(1, 'D', [4, 5, 6, 7], [100, 101, 102, 103]),
				C(2, 'A', [8, 9, 10, 11], [5, 6, 7, 8]),
				C(3, 'B', [12, 13, 14, 15], [9, 10, 11, 12]),
				C(4, 'A', [16, 17, 18, 19], [1, 2, 3, 4]),
				C(5, 'V', [20, 21, 22, 23], [70, 71, 72, 73])
			],
			cpu: [C(0, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true), C(1, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true)],
			disk: [C(0, 'A', [4, 5, 6, 7], [1, 2, 3, 4], true), C(1, 'A', [8, 9, 10, 11], [5, 6, 7, 8], true), C(2, 'B', [12, 13, 14, 15], [9, 10, 11, 12], true)],
			marks: [{ t: '设备命中 0 跳', kind: 'sum' }, { t: '主机命中 1 跳', kind: 'sum' }, { t: '盘命中 2 跳', kind: 'sum' }]
		}
	];

	/* 每一步的树：节 = 一段 token + 右端「现在在哪层哪几页」。
	   d = 1 表示挂在上一节下面。前缀相同就共用父节：A 的「1–8」在 E 进来时被劈成
	   「1–4」（父，两个请求共用）+「5–8」（A 的子），E 的「60–63」是同一父节下的兄弟。
	   右端顺带记这一节被复用了多少次（hit_count）——到 2 才备份。
	   整页丢弃的节直接消失，父节留着。 */
	type TreeNode = { id: string; d: number; toks: string; page: number; tier: string; who: string };

	const T = (id: string, d: number, toks: string, tier: string, page: number, who: string): TreeNode => ({ id, d, toks, tier, page, who });

	const TR0: TreeNode[] = [];
	const TR2: TreeNode[] = [
		T('A1', 0, '1–8', '设备 1·2', 1, 'A'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B')
	];
	const TR3: TreeNode[] = [
		T('A1', 0, '1–4', '设备 1 · 复用 1', 1, 'A'),
		T('A2', 1, '5–8', '设备 2', 2, 'A'),
		T('E', 1, '60–63', '设备 5', 5, 'E'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B')
	];
	const TR5: TreeNode[] = [
		T('A1', 0, '1–4', '设备 1 · 复用 2', 1, 'A'),
		T('A2', 1, '5–8', '设备 2 · 复用 1', 2, 'A'),
		T('E', 1, '60–63', '设备 5', 5, 'E'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B')
	];
	const TR6: TreeNode[] = [
		T('A1', 0, '1–4', '设备 1 · 复用 3', 1, 'A'),
		T('A2', 1, '5–8', '设备 2 · 复用 2', 2, 'A'),
		T('E', 1, '60–63', '设备 5', 5, 'E'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B')
	];
	const TR7: TreeNode[] = [
		T('A1', 0, '1–4', '设备 1 · 主机 0', 1, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1', 2, 'A'),
		T('E', 1, '60–63', '设备 5', 5, 'E'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B')
	];
	const TR8: TreeNode[] = [
		T('A1', 0, '1–4', '设备 1 · 主机 0 · 盘 0', 1, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1 · 盘 1', 2, 'A'),
		T('E', 1, '60–63', '设备 5', 5, 'E'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B')
	];
	const TR9: TreeNode[] = [
		T('A1', 0, '1–4', '主机 0 · 盘 0', 1, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1 · 盘 1', 2, 'A'),
		T('E', 1, '60–63', '设备 5', 5, 'E'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B')
	];
	const TR10: TreeNode[] = [
		T('A1', 0, '1–4', '主机 0 · 盘 0', 1, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1 · 盘 1', 2, 'A'),
		T('E', 1, '60–63', '设备 5', 5, 'E'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR11: TreeNode[] = [
		T('A1', 0, '1–4', '主机 0 · 盘 0', 1, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1 · 盘 1', 2, 'A'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR13: TreeNode[] = [
		T('A1', 0, '1–4', '设备 5 · 主机 0 · 盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1 · 盘 1', 2, 'A'),
		T('B1', 0, '9–16', '设备 3·4', 3, 'B'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR14: TreeNode[] = [
		T('A1', 0, '1–4', '设备 5 · 主机 0 · 盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 1', 3, 'B'),
		T('B2', 1, '13–16', '设备 4', 4, 'B'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR15: TreeNode[] = [
		T('A1', 0, '1–4', '主机 0 · 盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 1', 3, 'B'),
		T('B2', 1, '13–16', '设备 4', 4, 'B'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR16: TreeNode[] = [
		T('A1', 0, '1–4', '主机 0 · 盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 1', 3, 'B'),
		T('B2', 1, '13–16', '设备 4', 4, 'B'),
		T('V', 1, '70–73', '设备 5', 5, 'V'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR17: TreeNode[] = [
		T('A1', 0, '1–4', '盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 主机 1 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 2', 3, 'B'),
		T('B2', 1, '13–16', '设备 4', 4, 'B'),
		T('V', 1, '70–73', '设备 5', 5, 'V'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR18: TreeNode[] = [
		T('A1', 0, '1–4', '盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 2 · 主机 0 · 盘 2', 3, 'B'),
		T('B2', 1, '13–16', '设备 4', 4, 'B'),
		T('V', 1, '70–73', '设备 5', 5, 'V'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR19: TreeNode[] = [
		T('A1', 0, '1–4', '主机 1 · 盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 2 · 主机 0 · 盘 2', 3, 'B'),
		T('B2', 1, '13–16', '设备 4', 4, 'B'),
		T('V', 1, '70–73', '设备 5', 5, 'V'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR20: TreeNode[] = [
		T('A1', 0, '1–4', '主机 1 · 盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 2 · 主机 0 · 盘 2', 3, 'B'),
		T('B2', 1, '13–16', '设备 4', 4, 'B'),
		T('V', 1, '70–73', '设备 5', 5, 'V'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR21: TreeNode[] = [
		T('A1', 0, '1–4', '主机 1 · 盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 2 · 主机 0 · 盘 2', 3, 'B'),
		T('V', 1, '70–73', '设备 5', 5, 'V'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR22: TreeNode[] = [
		T('A1', 0, '1–4', '主机 1 · 盘 0', 5, 'A'),
		T('A2', 1, '5–8', '设备 2 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 2 · 主机 0 · 盘 2', 3, 'B'),
		T('V', 1, '70–73', '设备 5', 5, 'V'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];
	const TR23: TreeNode[] = [
		T('A1', 0, '1–4', '设备 4 · 主机 1 · 盘 0', 4, 'A'),
		T('A2', 1, '5–8', '设备 2 · 盘 1', 2, 'A'),
		T('B1', 0, '9–12', '设备 3 · 复用 2 · 主机 0 · 盘 2', 3, 'B'),
		T('V', 1, '70–73', '设备 5', 5, 'V'),
		T('D', 0, '100–103', '设备 1', 1, 'D')
	];

	const TREES: TreeNode[][] = [
		TR0,
		TR2,
		TR3,
		TR3,
		TR5,
		TR6,
		TR7,
		TR8,
		TR9,
		TR10,
		TR11,
		TR11,
		TR13,
		TR13,
		TR14,
		TR15,
		TR16,
		TR17,
		TR18,
		TR19,
		TR20,
		TR21,
		TR22,
		TR23
	];

	const OWNER: Record<string, { fill: string; stroke: string }> = {
		A: { fill: '#dbe8fa', stroke: '#6d94cc' },
		B: { fill: '#fffbeb', stroke: '#fbbf24' },
		D: { fill: '#f0fdfa', stroke: '#0d9488' },
		E: { fill: '#fdf2f8', stroke: '#db2777' },
		V: { fill: '#f5f3ff', stroke: '#7c3aed' }
	};

	/* 每个请求带进来哪些 token、落在哪页哪几个槽：这一条把「token → 页 → 槽」串起来，
	   卡里只写页的内容，账本才写「谁带来的、占哪儿」。dead = 到这一步已经失效。 */
	type Req = { who: string; toks: string; slot: string; note: string; from: number; to?: number };
	const REQS: Req[] = [
		{ who: 'A', toks: '1–8', slot: '页 1 槽 4–7 · 页 2 槽 8–11', note: '写满 8 个 token', from: 1 },
		{ who: 'B', toks: '9–16', slot: '页 3 槽 12–15 · 页 4 槽 16–19', note: '写满 8 个 token', from: 1 },
		{ who: 'E', toks: '1–4 · 60–63', slot: '页 5 槽 20–23；1–4 复用 A 的槽', note: '前 4 个和 A 一样', from: 2, to: 10 },
		{ who: 'X', toks: '1–8', slot: '命中 · 不占新槽', note: '父节第 2 次', from: 4 },
		{ who: 'Y', toks: '1–8', slot: '命中 · 不占新槽', note: '子节第 2 次 → 备份', from: 5 },
		{ who: 'D', toks: '100–103', slot: '页 1 槽 4–7', note: '接空出来的设备页', from: 8 },
		{ who: 'Z', toks: '1–4', slot: '命中主机 0 → 回填页 5 槽 20–23', note: '用完把页 5 还回池', from: 10 },
		{ who: 'V', toks: '9–12 + 70–73', slot: '9–12 命中 · 70–73 → 页 5 槽 20–23', note: '只共用前 4 个 → 树劈开', from: 14 },
		{ who: 'U', toks: '9–12', slot: '命中 · 不占新槽', note: '第 2 次 → 触发备份', from: 17 },
		{ who: 'W', toks: '1–4', slot: '只有盘 → 拉起 → 页 4 槽 16–19', note: '先拉起再回填，两跳', from: 19 }
	];

	/* 账本比池子快一帧：池子在第 N 帧腾槽、搬家，造成它的请求在第 N-1 帧就先出现在账本里
	   （虚线 = 还没落地），否则「凭什么要让出一个 slot」永远是结果先到、动因后到。
	   第 0 帧是图例，A、B 不提前。 */
	const shownAt = (from: number) => (from <= 1 ? from : from - 1);
	const reqRows = $derived(
		REQS.filter((r) => shownAt(r.from) <= step).map((r) => ({
			...r,
			pending: step < r.from,
			dead: r.to !== undefined && step >= r.to
		}))
	);

	const CW = 128;
	const CH = 64;
	const COL_X = (i: number) => 344 + i * 140;
	const ROW = { l1: 58, l2: 168, l3: 278 };

	const ROWY = (i: number) => 96 + i * 44;
	const NODE_H = 32;
	/* 父节 = 往上最近的 d-1 节点；连线必须从父节出发，不能连到「上一行」——
	   否则兄弟节会被画成一条链（60–63 连到 5–8 去了）。 */
	const parentOf = (i: number) => {
		for (let j = i - 1; j >= 0; j -= 1) if (tree[j].d === tree[i].d - 1) return j;
		return -1;
	};
	const nodeX = (n: TreeNode) => (n.d === 0 ? 56 : 80);
	const nodeW = (n: TreeNode) => (n.d === 0 ? 180 : 156);
	/* 层 + 页写成一个编号：L1 = 设备池、L2 = 主机池、L3 = 硬盘 */
	const tierCode = (t: string) => t.replace('设备', 'L1').replace('主机', 'L2').replace('盘', 'L3').replace(/ /g, ' ');

	const hasDevice = (t: string) => t.startsWith('设备');

	function tierColor(t: string): string {
		if (t.startsWith('设备')) return '#2f5d8a';
		if (t.startsWith('主机')) return '#15803d';
		if (t.startsWith('盘')) return '#a35a1a';
		return DIM;
	}

	let step = $state(0);
	let playing = $state(false);
	let speed = $state(1);

	const cur = $derived(steps[step]);
	const tree = $derived(TREES[step] ?? []);
	const spineEnd = $derived.by(() => {
		const heads = tree.map((n, i) => (n.d === 0 ? i : -1)).filter((i) => i >= 0);
		return heads.length ? ROWY(heads[heads.length - 1]) + NODE_H / 2 : 86;
	});

	$effect(() => {
		if (!playing) return;
		const id = setInterval(() => {
			if (step >= steps.length - 1) {
				playing = false;
				return;
			}
			step += 1;
		}, 2400 / speed);
		return () => clearInterval(id);
	});

	type Placed = { x: number; y: number; lane: 'gpu' | 'cpu' | 'disk'; card: Card | null; tag: string | null };

	const laneName = (lane: Placed['lane']) => (lane === 'gpu' ? '设备页' : lane === 'cpu' ? '主机页' : '盘上');

	const marks = $derived.by(() => {
		let x = 30;
		return (cur.marks ?? []).map((m) => {
			const w = m.kind === 'sum' ? 164 : 44;
			const o = { ...m, x, w };
			x += w + 10;
			return o;
		});
	});

	const placed = $derived.by(() => {
		const out: Placed[] = [];
		const tagOf = (lane: Move['lane'], page: number) => cur.moving?.find((m) => m.lane === lane && m.page === page)?.label ?? null;
		cur.gpu.forEach((c, i) => out.push({ x: COL_X(i), y: ROW.l1, lane: 'gpu', card: c, tag: tagOf('gpu', c?.page ?? -1) }));
		cur.cpu.forEach((c, i) => out.push({ x: COL_X(i), y: ROW.l2, lane: 'cpu', card: c, tag: tagOf('cpu', c?.page ?? -1) }));
		cur.disk.forEach((c, i) => out.push({ x: COL_X(i), y: ROW.l3, lane: 'disk', card: c, tag: tagOf('disk', c?.page ?? -1) }));
		return out;
	});
</script>

<figure class="fig">
	<svg
		viewBox={`0 0 ${W} ${H}`}
		width="100%"
		role="img"
		aria-label="A-3 · HiCache 动画：前缀树上每节写 token 段和这页现在的层与页号，新请求前缀相同、后面岔开时这节会分裂成父子；底部账本列出每个请求带来的 token 落在哪几页哪几个槽；被复用够两次的页才备份到主机并立刻写盘，设备驱逐时已备份的只清设备、没备份的直接丢，命中只在主机或盘上要回填一到两跳"
	>
		<defs>
			<marker id="a3-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
				<path d="M0 0 L10 5 L0 10 z" fill="#8fa3c8" />
			</marker>
		</defs>

		<!-- ① 树 -->
		<rect x="16" y="36" width="296" height="400" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="30" y="60" font-size="10.2" font-weight="700">① radix 前缀树：节 = token 段 + 现在在哪（层 + 页）</text>

		<circle cx="26" cy="78" r="5" fill="#e0e7ff" stroke="#8fa3c8" stroke-width="1.1" />
		<text x="38" y="81.5" font-size="8.4" font-weight="700">根</text>
		<path d={`M26 84 V${spineEnd}`} fill="none" stroke="#b8c2cf" stroke-width="1.2" stroke-linecap="round" />

		{#each tree as n, i (n.id)}
			{@const cy = ROWY(i) + NODE_H / 2}
			{#if n.d === 0}
				<path
					d={`M26 ${cy - 9} Q26 ${cy} 34 ${cy} H${nodeX(n)}`}
					fill="none"
					stroke="#b8c2cf"
					stroke-width="1.2"
					stroke-linecap="round"
				/>
			{:else}
				{@const p = parentOf(i)}
				{@const px = p >= 0 ? nodeX(tree[p]) + 16 : 26}
				<path
					d={`M${px} ${p >= 0 ? ROWY(p) + NODE_H : cy - 9} V${cy - 9} Q${px} ${cy} ${px + 8} ${cy} H${nodeX(n)}`}
					fill="none"
					stroke="#b8c2cf"
					stroke-width="1.2"
					stroke-linecap="round"
				/>
			{/if}
			<rect
				x={nodeX(n)}
				y={ROWY(i)}
				width={nodeW(n)}
				height={NODE_H}
				rx="7"
				fill={OWNER[n.who].fill}
				stroke={OWNER[n.who].stroke}
				stroke-width="1.1"
				stroke-dasharray={hasDevice(n.tier) ? 'none' : '4 3'}
			/>
			<text x={nodeX(n) + 10} y={ROWY(i) + 20} font-size="9.6" font-weight="700">{n.toks}</text>
			<text x={nodeX(n) + nodeW(n) - 9} y={ROWY(i) + 20} text-anchor="end" font-size="8" font-weight="700" fill={tierColor(n.tier)}
				>{tierCode(n.tier)}</text
			>
		{/each}

		{#if tree.length === 0}
			<text x="164" y="150" text-anchor="middle" font-size="8.8" fill={DIM}>还没有请求：树只有根</text>
		{/if}


		<!-- ② 三层 -->
		<text x="340" y="50" font-size="10.2" font-weight="700">L1 · GPU 设备池（5 页，页 0 留 padding）：只有这层参与计算</text>
		<rect x="328" y="58" width="736" height="86" rx="9" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="340" y="160" font-size="10.2" font-weight="700">L2 · CPU 主机池（2 页）：显存的整页备份，命中它要先回填</text>
		<rect x="328" y="168" width="736" height="86" rx="9" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="340" y="270" font-size="10.2" font-weight="700">L3 · 硬盘存储（3 份）：按 hash 存，最慢</text>
		<rect x="328" y="278" width="736" height="86" rx="9" fill={PANEL} stroke={PANEL_EDGE} />

		{#each placed as p (p.lane + '-' + p.x)}
			{#if p.card && p.card.ghost}
				<!-- 落点：拷贝还在路上，这格先占住；源那页此刻仍归原主、还没腾出来 -->
				<rect x={p.x} y={p.y} width={CW} height={CH} rx="7" fill="#fbfcfd" stroke={LOOP} stroke-width="1.4" stroke-dasharray="5 3" />
				<text x={p.x + 9} y={p.y + 16} font-size="8.6" font-weight="700" fill="#a8442a">{laneName(p.lane)}{p.card.page}</text>
				<text x={p.x + CW / 2} y={p.y + 41} text-anchor="middle" font-size="9" font-weight="700" fill="#a8442a">{p.tag ?? ''}</text>
			{:else if p.card}
				<g>
					<rect
						x={p.x}
						y={p.y}
						width={CW}
						height={CH}
						rx="7"
						fill={OWNER[p.card.owner]?.fill ?? FIG.white.fill}
						stroke={p.tag ? LOOP : (OWNER[p.card.owner]?.stroke ?? PANEL_EDGE)}
						stroke-width={p.tag ? 1.8 : 1.1}
						stroke-dasharray={p.card.cache ? '5 3' : 'none'}
					/>
					<text x={p.x + 9} y={p.y + 16} font-size="8.6" font-weight="700">
						{p.lane === 'gpu' ? '设备页' : p.lane === 'cpu' ? '主机页' : '盘上'}{p.card.page} · {p.card.owner}
					</text>
					{#each tokensOf(p.card) as t, k (k)}
						<rect x={p.x + 9 + k * 27} y={p.y + 22} width="23" height="19" rx="3" fill="#fff" stroke={OWNER[p.card.owner]?.stroke ?? PANEL_EDGE} stroke-width="0.8" />
						<text x={p.x + 20.5 + k * 27} y={p.y + 35.5} text-anchor="middle" font-size="7.6">{t}</text>
					{/each}
					<text x={p.x + 9} y={p.y + 52} font-size="7.2" fill={p.card.cache ? DIM : '#a8442a'}>
						{p.card.cache ? '只是备份（引用 0）' : '有请求引用，在用'}
					</text>
					<text x={p.x + 9} y={p.y + 79} font-size="7.4" font-weight="700" fill="#64748b">
						{p.lane === 'gpu' ? '槽 ' : '原设备槽 '}{p.card.cells[0]}–{p.card.cells[p.card.cells.length - 1]}
					</text>
					{#if p.tag}
						<rect x={p.x + 74} y={p.y + 4} width="46" height="13" rx="4" fill="#fef2f2" stroke={LOOP} />
						<text x={p.x + 97} y={p.y + 14} text-anchor="middle" font-size="7.2" fill="#a8442a" font-weight="700">{p.tag}</text>
					{/if}
				</g>
			{:else}
				<rect x={p.x} y={p.y} width={CW} height={CH} rx="7" fill="#fff" stroke={PANEL_EDGE} stroke-dasharray="4 3" />
				<text x={p.x + CW / 2} y={p.y + CH / 2 + 3} text-anchor="middle" font-size="8" fill={DIM}>
					{p.lane === 'gpu' ? '设备页 ' + (Math.round((p.x - 344) / 140) + 1) + ' 空' : p.lane === 'cpu' ? '主机页 ' + Math.round((p.x - 344) / 140) + ' 空' : '空位'}
				</text>
			{/if}
		{/each}

		<!-- 图例 + 说明 -->
		<text x="340" y="378" font-size="8.2" fill={DIM}>页的颜色 = 它属于哪个请求</text>
		{#each Object.entries(OWNER) as [k, v], i (k)}
			<rect x={340 + i * 52} y="384" width="40" height="17" rx="3" fill={v.fill} stroke={v.stroke} stroke-width="1" />
			<text x={340 + i * 52 + 20} y="396" text-anchor="middle" font-size="8.2" font-weight="700" fill="#334155">{k}</text>
		{/each}
		<text x="340" y="412" font-size="8.4" fill="#475467">节右侧的编号 = 这页现在在哪：L1 = GPU 设备池，L2 = CPU 主机池，L3 = 硬盘。</text>
		<text x="340" y="430" font-size="8.4" fill="#475467">框里是这一页的 token，框下是它占的设备槽号；主机和硬盘上的那张，是同一页的备份。</text>
		<text x="340" y="448" font-size="8.4" fill="#475467">整页丢弃的节点从树上消失；设备页 0 留给 padding；红框 = 正在搬，虚线 = 只是副本。</text>

		<!-- ②b 请求账本：token → 页 → 槽 -->
		<rect x="16" y="474" width="1048" height="200" rx="10" fill={PANEL} stroke={PANEL_EDGE} />
		<text x="30" y="494" font-size="9.2" font-weight="700" fill="#334155">每一步谁带进来什么 · 落在哪页哪几个槽</text>
		<text x="1050" y="494" text-anchor="end" font-size="9.6" font-weight="700" fill="#1e293b">{cur.status}</text>
		{#each reqRows as r, i (r.who)}
			{@const x0 = 30 + Math.floor(i / 5) * 512}
			{@const y0 = 514 + (i % 5) * 26}
			<g opacity={r.dead ? 0.42 : r.pending ? 0.72 : 1}>
				<rect x={x0} y={y0 - 11} width="17" height="14" rx="3" fill={OWNER[r.who]?.fill ?? '#fff'} stroke={OWNER[r.who]?.stroke ?? PANEL_EDGE} stroke-width="0.9" stroke-dasharray={r.pending ? '2 1.6' : 'none'} />
				<text x={x0 + 8.5} y={y0} text-anchor="middle" font-size="7.8" font-weight="700" fill="#334155">{r.who}</text>
				<text x={x0 + 24} y={y0} font-size="8.4" font-weight="600" fill={OWNER[r.who]?.stroke ?? '#334155'}>{r.toks}</text>
				<text x={x0 + 118} y={y0} font-size="8" fill="#64748b">→</text>
				<text x={x0 + 130} y={y0} font-size="8.2" fill="#334155">{r.slot}</text>
				<text x={x0 + 372} y={y0} font-size="7.6" fill={DIM}>{r.pending ? '下一步：' : ''}{r.note}</text>
			</g>
		{/each}

		{#each marks as m (m.t)}
			<rect
				x={m.x}
				y="640"
				width={m.w}
				height="22"
				rx="5"
				fill={m.kind === 'hit' ? '#ecfdf5' : m.kind === 'sum' ? '#fff' : '#fff'}
				stroke={m.kind === 'hit' ? '#6bbf8a' : PANEL_EDGE}
				stroke-width="1"
			/>
			<text x={m.x + m.w / 2} y="655" text-anchor="middle" font-size="8.4" fill={m.kind === 'hit' ? '#15803d' : '#334155'}>{m.t}</text>
		{/each}
		<text x="1050" y="655" text-anchor="end" font-size="7.8" fill={DIM}>虚线 = 下一步才进来；灰 = 已失效；「命中」= 没占新槽</text>

	</svg>
	<figcaption>
		<p class="cap">
			<strong>{cur.tag}。</strong>{cur.cap}
		</p>
		<AnimBar
			{step}
			count={steps.length}
			titles={steps.map((s) => s.tag)}
			{playing}
			{speed}
			onToggle={() => (playing = !playing)}
			onRestart={() => {
				step = 0;
				playing = true;
			}}
			onPrev={() => (step = Math.max(0, step - 1))}
			onNext={() => (step = Math.min(steps.length - 1, step + 1))}
			onSeek={(i: number) => (step = Math.round(i * (steps.length - 1)))}
			onSpeed={(s: number) => (speed = s)}
		/>
	</figcaption>
</figure>
