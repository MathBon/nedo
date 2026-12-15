# 布料自碰撞检测的空间哈希实现。
# 宽相：把面/边原语按中心放入 64^3 均匀网格（坐标取模环绕），Triton kernel
# 生成 cell key、直方图和排序后的原语顺序；查询时枚举 27 邻域并按 CSR 区间取候选。
# 窄相：VT（顶点-三角形）与 EE（边-边）精确距离判定，并用预计算的过滤键排除
# 拓扑邻接对。Detector 负责缓存查询、按观测到的每行命中数自动扩容，并可选地用
# CUDA Graph 捕获计算；SurfaceDetector 只检测四面体网格的表面顶点。
from dataclasses import dataclass, replace

import torch
import triton

from ..config import SolverConfig
from ..state import ContactPairs
from .counting import CountingEngine
from .hash_kernels import (
    grid_centers_extent,
    grid_keys_histogram,
    pack,
    pack_primitives,
    query_contacts,
    query_cross_edges,
)

# 配置未显式指定每行缓冲上限时的默认容量：VT 每顶点 256，EE 每边 512。
# 实际容量还会与 SolverConfig.grid_row_reserve 取较大值。
_DEFAULT_ROW_CAPACITY = {"vt": 256, "ee": 512}


# 构建空间哈希网格并返回查询所需的四个量：
#   keys    —— 每个原语（按输入顺序）的 cell 编码 kx + 64*ky + 4096*kz；
#   cell    —— 网格边长（长度为 1 的张量，由 kernel 写入）；
#   offsets —— 每个 cell 在排序后原语数组中的起始区间（长度 64^3 + 1）；
#   order   —— 按 key 稳定排序后的原语排列（order[pos] 为排序位置上的原语 id）。
# 参数 radius 是查询半径，pair_margin 决定 EE 是否需要更大的 cell 余量。
def _build_grid(positions, primitives, radius, pair_margin):
    # counts 统计每个 cell 的原语数；extent/cell/centers 由下面两个 kernel 填写。
    count = len(primitives)
    counts = primitives.new_zeros(64**3)
    extent = primitives.new_zeros(1)
    keys = primitives.new_empty(count)
    cell = positions.new_empty(1)
    centers = positions.new_empty((3, count))
    grid = (triton.cdiv(count, 256),)
    # 第一步：算每个原语包围盒中心与全局最大 extent；
    # 第二步：量化到 64^3 网格，写 key 并做直方图。
    # 随后用稳定排序让同一 cell 的原语在数组内连续且保序。
    grid_centers_extent[grid](positions, primitives, centers, extent, count, primitives.shape[1], 256)
    grid_keys_histogram[grid](*centers.unbind(), extent, keys, counts, cell, radius, count, pair_margin, 256)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    # Stable sort preserves spatial ordering within each cell and keeps capped queries deterministic.
    order = torch.argsort(keys, stable=True).int()
    return keys, cell, offsets, order


# 对单一原语类型做双端查询：源集合（顶点或边）对目标原语集（面或边）。
# 宽相基于目标原语建立空间哈希；源行用顶点坐标或边中点定位 cell。
# rows 为源行数，dst_prim 形状 (n_target, k)。若某行命中数超过当前 cap，
# 则把 cap 提升到 2 的幂后重跑，直到没有截断。返回扁平化的 (src, dst) 索引对。
def _query_bipartite_kind(positions, dst_prim, rows, radius, epsilon, *, is_vt, src_edges=None):
    device = positions.device
    empty_i32 = torch.empty(0, dtype=torch.int32, device=device)
    n = len(dst_prim)
    if not n or not rows:
        return empty_i32, empty_i32
    k = dst_prim.shape[1]
    # 用目标原语建网格，并按 cell 顺序打包其顶点坐标，便于窄相连续访存。
    keys, cell, offsets, order = _build_grid(positions, dst_prim, radius, pair_margin=not is_vt)
    verts = dst_prim.new_empty((k, n))
    coords = positions.new_empty((k * 3, n))
    pack_primitives[(triton.cdiv(n, 256),)](positions, dst_prim, order, verts, coords, n, k, 256)
    # targets/counts 每个源行一行；cap 初始为 64，若命中数超过 cap 则扩容重试。
    cap = 64
    while True:
        targets = torch.empty((rows, cap), dtype=torch.int32, device=device)
        counts = torch.empty(rows, dtype=torch.int32, device=device)
        if is_vt:
            query_contacts[(rows,)](
                positions, order, keys, offsets, verts, coords, empty_i32, empty_i32,
                targets, counts, cell, radius, epsilon, n, cap, 64, True, False,
                num_warps=1, enable_fp_fusion=False,
            )
        else:
            query_cross_edges[(rows,)](
                positions, src_edges, order, offsets, verts, coords, targets, counts,
                cell, radius, epsilon, n, cap, 64, num_warps=1, enable_fp_fusion=False,
            )
        # 所有行都能装下才结束；否则按最大命中数扩容（2 的幂）。
        max_count = int(counts.max())
        if max_count <= cap:
            break
        cap = triton.next_power_of_2(max_count)
    # 用 counts 的 CSR 前缀和把稀疏 (rows, cap) 结果压缩成连续 src/dst 数组。
    out_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    total = int(out_offsets[-1])
    if not total:
        return empty_i32, empty_i32
    src = torch.empty(total, dtype=torch.int32, device=device)
    dst = torch.empty(total, dtype=torch.int32, device=device)
    pack[(triton.cdiv(rows, 4),)](counts, targets, out_offsets, src, dst, rows, cap, 4, 32, num_warps=4)
    return src, dst


# 布料源集合（顶点/边）对另一组独立原语（例如大型静态碰撞体）做 VT 和 EE 查询。
# 返回 (vt_v, vt_f, ee_a, ee_b) 四个扁平索引数组。
def query_bipartite(positions, src_count, src_edges, dst_faces, dst_edges, radius, epsilon):
    """Query cloth vertices/edges against a separate primitive set (e.g. large static colliders)."""
    vt_v, vt_f = _query_bipartite_kind(positions, dst_faces, src_count, radius, epsilon, is_vt=True)
    ee_a, ee_b = _query_bipartite_kind(
        positions, dst_edges, len(src_edges), radius, epsilon, is_vt=False, src_edges=src_edges,
    )
    return vt_v, vt_f, ee_a, ee_b


# 把排序后的过滤键编码转换成每行的 CSR 偏移，供 kernel 二分排除拓扑近邻。
# 键编码为 first*len(primitive)+second：VT 为 (vertex, face)，EE 为 (edge, edge)。
# 若键为空，或所有键都是“共享顶点”的平凡邻接对（kernel 里的显式顶点判等
# 已经能排除），则返回 None 关闭过滤以省去二分查询。
def _filter_offsets(kind, keys, primitive, rows):
    if not keys.numel():
        return None
    # 解码每个键的行列编号，并判断是否存在“非平凡”的过滤对。
    first = keys // len(primitive)
    second = keys % len(primitive)
    if kind == "vt":
        extra = (first[:, None] != primitive[second]).all(dim=1)
    else:
        a, b = primitive[first].unbind(1)
        c, d = primitive[second].unbind(1)
        extra = (a != c) & (a != d) & (b != c) & (b != d)
    if not extra.any():
        return None
    # 每个源行的键区间为 [row*len(primitive), (row+1)*len(primitive))，用二分求边界。
    boundaries = torch.arange(rows + 1, device=keys.device) * len(primitive)
    return torch.searchsorted(keys, boundaries, out_int32=True)


# 一个查询槽位（VT 或 EE）的完整状态：原语、过滤键及其 CSR 偏移、每行上限、
# 目标/计数缓冲，以及 calculate() 后填充的 kept（截断后的行计数）与 offsets。
@dataclass
class _QuerySlot:
    kind: str
    primitives: torch.Tensor
    filters: torch.Tensor
    filter_offsets: torch.Tensor | None
    limit: int | None
    capacity: int
    targets: torch.Tensor | None
    counts: torch.Tensor | None
    kept: torch.Tensor | None = None
    offsets: torch.Tensor | None = None

    @property
    def is_vt(self) -> bool:
        return self.kind == "vt"


# 一次可复用的空间哈希查询。
# 构造时保存位置副本与容量；capture=True 时用 CUDA Graph 捕获 calculate()，
# 之后 run() 只需 copy_ + replay。VT 槽位以顶点为行、面为目标；EE 槽位以边为行、
# 边为目标，输出时把无向对规范化为 (min, max)。
class GridQuery:
    """Captured or eager broad and narrow phase for VT and undirected EE pairs."""

    def __init__(self, detector, positions, radius, epsilon, capacities, *, capture=True):
        model = detector.model
        config = detector.config
        device = positions.device
        # 位置副本：run() 用 copy_ 原地更新，保证 CUDA Graph 捕获的地址不变。
        self.positions = positions.contiguous().clone()
        self.radius = radius
        self.epsilon = epsilon
        self.capacities = capacities

        vt_cap, ee_cap = capacities
        # 面/边索引转成 int32 连续张量；n_verts/n_edges 是查询行数。
        faces = model.faces.int().contiguous()
        edges = model.edges.int().contiguous()
        n_verts = len(positions)
        n_edges = len(edges)

        # counting 后端且未指定缓冲上限时，按顶点/边数的 64 倍扩容并设上下限。
        use_counting = (
            config.collision_backend == "counting"
            and config.vt_buffer_size is None
            and config.ee_buffer_size is None
            and device.type == "cuda"
        )
        if use_counting:
            vt_cap = max(vt_cap, min(max(n_verts * 64, 131072), 4_194_304))
            ee_cap = max(ee_cap, min(max(n_edges * 64, 262144), 8_388_608))
            self.capacities = (vt_cap, ee_cap)

        # VT 槽位：源为 n_verts 个顶点，目标为全部面；过滤器保存需要排除的拓扑近邻键。
        self.vt = _QuerySlot(
            kind="vt",
            primitives=faces,
            filters=model.vertex_triangle_filter,
            filter_offsets=None if use_counting else _filter_offsets("vt", model.vertex_triangle_filter, faces, n_verts),
            limit=config.vt_buffer_size,
            capacity=vt_cap,
            targets=None if use_counting else torch.empty((n_verts, vt_cap), dtype=torch.int32, device=device),
            counts=None if use_counting else torch.empty(n_verts, dtype=torch.int32, device=device),
        )
        # EE 槽位：源为 n_edges 条边，目标也是边；无向对在打包时规范化。
        self.ee = _QuerySlot(
            kind="ee",
            primitives=edges,
            filters=model.edge_edge_filter,
            filter_offsets=None if use_counting else _filter_offsets("ee", model.edge_edge_filter, edges, n_edges),
            limit=config.ee_buffer_size,
            capacity=ee_cap,
            targets=None if use_counting else torch.empty((n_edges, ee_cap), dtype=torch.int32, device=device),
            counts=None if use_counting else torch.empty(n_edges, dtype=torch.int32, device=device),
        )
        self.slots = (self.vt, self.ee)
        self.counting = None
        if use_counting:
            cached_filters = getattr(detector, "_counting_filters", None)
            self.counting = CountingEngine(
                positions, faces, edges, model.vertex_triangle_filter, model.edge_edge_filter,
                radius, epsilon, (vt_cap, ee_cap), getattr(model, "cloth_counts", None),
                cached_filters=cached_filters,
            )
            if cached_filters is None:
                detector._counting_filters = (self.counting.vt_flt, self.counting.ee_flt)
        self.summary = None
        self.graph = None

        # CUDA Graph 捕获：先在独立 stream 上做一次 warmup（分配 kernel 内部所需内存），
        # 再在同一 stream 上捕获 calculate()。位置缓冲必须在捕获前分配好且地址固定，
        # 因此 run() 只做原地 copy_。
        if capture:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                self.calculate()
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.calculate()

    # 对一个槽位执行查询：建网格 -> 按 cell 顺序打包原语坐标 -> 启动窄相 kernel。
    # 原语为空时只清零计数，避免启动空 grid。
    def _query_slot(self, slot: _QuerySlot):
        prim = slot.primitives
        n = len(prim)
        if not n:
            slot.counts.zero_()
            return
        # 宽相：网格只由目标原语构成；VT 不需要 EE 的成对 margin。
        keys, cell, offsets, order = _build_grid(self.positions, prim, self.radius, pair_margin=not slot.is_vt)
        vertices = prim.new_empty((prim.shape[1], n))
        coordinates = self.positions.new_empty((prim.shape[1] * 3, n))
        # 过滤器为空时仍传入 keys 作为占位，kernel 由 has_filter 决定是否使用。
        has_filter = slot.filter_offsets is not None
        pack_primitives[(triton.cdiv(n, 256),)](
            self.positions, prim, order, vertices, coordinates, n, prim.shape[1], 256,
        )
        query_contacts[(len(slot.counts),)](
            self.positions, order, keys, offsets, vertices, coordinates,
            slot.filters, slot.filter_offsets if has_filter else keys,
            slot.targets, slot.counts, cell, self.radius, self.epsilon,
            n, slot.capacity, 64, slot.is_vt, has_filter,
            num_warps=1, enable_fp_fusion=False,
        )

    # 执行两个槽位的查询，并计算打包所需的信息：
    #   kept    —— 每行实际保留数（设置 limit 时截断）；
    #   offsets —— kept 的 CSR 前缀和；
    #   summary —— [vt_total, vt_max, ee_total, ee_max]。
    def calculate(self):
        if self.counting is not None:
            self.summary = self.counting.run(self.positions)
            return
        summary = []
        for slot in self.slots:
            self._query_slot(slot)
            # limit 为 None 表示不截断；否则每行最多保留 limit 个命中。
            if slot.limit is None:
                slot.kept = slot.counts
            else:
                slot.kept = slot.counts.clamp_max(slot.limit)
            slot.offsets = torch.cat((slot.counts.new_zeros(1), slot.kept.cumsum(0)))
            max_count = slot.counts.max() if slot.counts.numel() else slot.counts.new_zeros(())
            summary.append(slot.offsets[-1])
            summary.append(max_count)
        self.summary = torch.stack(summary)

    # 更新位置并执行查询：存在 CUDA Graph 时 replay，否则重算。
    # 返回 summary（每类总数与每行最大值），供 collect_pairs 决策扩容。
    def run(self, positions):
        self.positions.copy_(positions)
        if self.graph is None:
            self.calculate()
        else:
            self.graph.replay()
        return self.summary

    # 把 (rows, capacity) 的稀疏目标矩阵压缩成两个连续一维数组。
    # 输出缓冲按 next_power_of_2(max(size,1)) 补齐后切片；CACHED 的行 stride 为 slot.capacity。EE（CANONICALIZE）会输出 min/max。
    def _pack_slot(self, slot: _QuerySlot, size: int):
        # storage 的第 0/1 行分别存放 sources/targets，切片后交给 pack kernel。
        storage = slot.counts.new_empty((2, triton.next_power_of_2(max(size, 1))), dtype=torch.int32)
        sources, targets = storage[:, :size].unbind()
        if size:
            pack[(triton.cdiv(len(slot.counts), 4),)](
                slot.kept, slot.targets, slot.offsets, sources, targets,
                len(slot.counts), slot.capacity, 4, 32, not slot.is_vt, num_warps=4,
            )
        return sources, targets

    # 由 summary 取出 VT/EE 总数，分别打包后组成 ContactPairs。
    def pairs(self, summary) -> ContactPairs:
        vt_total, _, ee_total, _ = summary
        if self.counting is not None:
            return self.counting.pairs(vt_total, ee_total)
        vertex_ids, face_ids = self._pack_slot(self.vt, vt_total)
        edge_a, edge_b = self._pack_slot(self.ee, ee_total)
        return ContactPairs(vertex_ids, face_ids, edge_a, edge_b)


# 根据观测到的每行最大值决定新的行容量：若设置了固定 limit 或无需扩容则不变，
# 否则向上取 2 的幂（triton.next_power_of_2）。
def _next_capacity(slot: _QuerySlot, observed_max: int) -> int:
    if slot.limit is not None or observed_max <= slot.capacity:
        return slot.capacity
    return triton.next_power_of_2(observed_max)


# 带自动行容量扩张的检测器。
# get_query 缓存 GridQuery；collect_pairs 根据 summary 判断是否需要重建更大的查询；
# detect 是主要入口：positions -> ContactPairs。
class Detector:
    """Managed spatial-hash contact detector with automatic row-capacity growth."""

    # model 提供面/边与过滤键；config 提供缓冲上限与 edge_eps；
    # buffers 暴露底层原始缓冲，captured_query/query_key 用于缓存查询结构。
    def __init__(self, model, config: SolverConfig | None = None):
        self.model = model
        self.config = config or SolverConfig()
        self.buffers = {}
        self.captured_query = None
        self.query_key = None

    # 获取（必要时重建）缓存查询。key 覆盖半径、epsilon、缓冲上限、设备、形状
    # 与 capture 标志；容量在配置未指定时取默认值与 grid_row_reserve 的较大者。
    def get_query(self, positions, radius, epsilon, capture) -> GridQuery:
        config = self.config
        limits = (config.vt_buffer_size, config.ee_buffer_size)
        # key 覆盖碰撞后端、半径、epsilon、缓冲上限、设备、形状与 capture 标志；
        # 只有影响查询结构/缓冲区形状的参数变化时才重建。
        key = (config.collision_backend, radius, epsilon, limits, positions.device, positions.shape, capture)
        if key != self.query_key:
            vt_reserve, ee_reserve = config.grid_row_reserve or (0, 0)
            vt_cap = config.vt_buffer_size or max(_DEFAULT_ROW_CAPACITY["vt"], vt_reserve)
            ee_cap = config.ee_buffer_size or max(_DEFAULT_ROW_CAPACITY["ee"], ee_reserve)
            self.captured_query = GridQuery(self, positions, radius, epsilon, (vt_cap, ee_cap), capture=capture)
            self.query_key = key
        return self.captured_query

    # 根据本次 summary 中每行最大值计算下一轮容量；若容量变化，则重建 GridQuery
    # 并重新运行一次。然后缓存原始 targets/counts 供外部读取，返回打包后的 ContactPairs。
    def collect_pairs(self, query: GridQuery, summary) -> ContactPairs:
        _, vt_max, _, ee_max = summary
        # 若设置了 limit（固定上限），_next_capacity 会保持当前容量。
        capacities = (_next_capacity(query.vt, vt_max), _next_capacity(query.ee, ee_max))
        if capacities != query.capacities:
            query = GridQuery(
                self, query.positions, query.radius, query.epsilon, capacities,
                capture=query.graph is not None,
            )
            self.captured_query = query
            summary = query.run(query.positions).tolist()
        # 暴露底层缓冲（例如图执行/调试用），不参与返回值构造；counting 后端不维护这些缓冲。
        if query.counting is None:
            self.buffers["vt"] = (query.vt.targets, query.vt.counts)
            self.buffers["ee"] = (query.ee.targets, query.ee.counts)
        return query.pairs(summary)

    # 检测入口：epsilon 缺省取 config.edge_eps；positions.float() 仅用于生成/查找查询结构，
    # 实际查询在 positions 上执行；summary 转成 python 列表后交给 collect_pairs。
    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None, capture=True) -> ContactPairs:
        epsilon = self.config.edge_eps if edge_eps is None else edge_eps
        query = self.get_query(positions.float(), radius, epsilon, capture)
        return self.collect_pairs(query, query.run(positions).tolist())


# 只对四面体网格表面顶点做检测的 Detector。
# 构造时提取 faces 中出现过的顶点并建立局部重编号模型；detect 在表面子集上查询，
# 再把局部顶点 id 映回全局 id（面/边 id 保持不变）。
class SurfaceDetector(Detector):
    """Run contact queries only on boundary vertices of a tetrahedral mesh."""

    def __init__(self, model, config: SolverConfig | None = None):
        # 表面顶点全局 id（升序），也用于 detect 时的顶点抽取与结果映射。
        ids = model.faces.unique()
        # 全局 -> 局部索引；非表面顶点为 -1。
        local = torch.full((len(model.rest),), -1, dtype=torch.long, device=ids.device)
        local[ids] = torch.arange(len(ids), device=ids.device)
        keys, nf = model.vertex_triangle_filter, len(model.faces)
        # 把 VT 过滤键中的顶点/面编号重映射到局部编号（面数不变）。
        local_vt = (local[keys // nf] * nf + keys % nf).sort().values
        # 构造只含表面顶点、拓扑与过滤键同步重编号的局部模型。
        surface_model = replace(
            model,
            rest=model.rest[ids].contiguous(),
            faces=local[model.faces].contiguous(),
            edges=local[model.edges].contiguous(),
            vertex_triangle_filter=local_vt,
        )
        super().__init__(surface_model, config)
        self.surface_ids = ids.to(torch.int32).contiguous()
        # 可选：把静止姿态下距离小于 radius 的顶点/边对加入过滤器，
        # 避免初始就相互靠近的邻域在模拟中持续产生接触。
        rest_radius = self.config.rest_exclusion_radius
        if rest_radius > 0.0:
            self._add_rest_exclusions(rest_radius)

    # 用无缓冲上限的配置在静止姿态跑一次检测，把近邻对编码后并入过滤键。
    @torch.no_grad()
    def _add_rest_exclusions(self, radius: float):
        # 无上限配置：静止姿态需要完整结果，不能按每行容量截断。
        uncapped = replace(self.config, vt_buffer_size=None, ee_buffer_size=None)
        pairs = Detector(self.model, uncapped).detect(self.model.rest, radius, capture=False)
        nf, ne = len(self.model.faces), len(self.model.edges)
        # VT 键编码为 vertex*nf + face；EE 键按有向边 id 编码，两种顺序都加入。
        vt = pairs.vertex_ids.to(torch.int64) * nf + pairs.face_ids.to(torch.int64)
        ea, eb = pairs.edge_a.to(torch.int64), pairs.edge_b.to(torch.int64)
        ee = torch.cat((ea * ne + eb, eb * ne + ea))
        # 合并后去重排序，得到新的过滤键。
        self.model = replace(
            self.model,
            vertex_triangle_filter=torch.cat((self.model.vertex_triangle_filter, vt)).unique(sorted=True),
            edge_edge_filter=torch.cat((self.model.edge_edge_filter, ee)).unique(sorted=True),
        )

    # 在表面顶点子集上运行父类检测，再把返回的顶点 id 映射回全局 id。
    @torch.no_grad()
    def detect(self, positions, radius, *, edge_eps=None, capture=True) -> ContactPairs:
        surface = positions[self.surface_ids]
        pairs = super().detect(surface, radius, edge_eps=edge_eps, capture=capture)
        return ContactPairs(self.surface_ids[pairs.vertex_ids], pairs.face_ids, pairs.edge_a, pairs.edge_b,
                            bucket_ends=pairs.bucket_ends, bucket_radius=pairs.bucket_radius)
