# 模块说明：
# 定义训练时的批处理与反向传播核心：
#   - 把多个 episode 的物理能量/梯度合并成一次 Warp 核函数启动（BatchedEnergy）；
#   - 缓存每个 episode 的静态轨迹模板与物理梯度，供内层多次优化迭代复用；
#   - 把学习型优化器的前向（特征 + 图网络）与反向（物理目标对网络参数的梯度）
#     打包进固定形状的 CUDA Graph（_StaticGraphBucket）；
#   - prepare_batch 为新建/重置的 episode 计算人体接触、惯性目标、布料接触与历史状态。
# 整体训练目标是自监督的：没有真值，loss 是学习型优化器输出一步更新后，
# 候选状态在物理增量势能下的总能量；网络参数通过该能量对更新的梯度进行更新。
from dataclasses import dataclass
import math

import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..collision.body import BodyShape, allocate_contact_outputs, contact_point, query_components
from ..energy.kernels import EnergyTrajectory, trajectory_energy, trajectory_gradient, trajectory_total_energy
from ..energy.physical import EnergyTerms, set_trajectory_state
from ..nn.network import MeshGraph, forward_packed, packed_node_features
from ..solver.solver import StepResult
from ..state import BodyContact, ContactSnapshot, History
from ..warp_utils import from_torch, warp_stream


# Warp 模块选项：训练路径不需要 Warp 自动微分（反向由自定义 torch.autograd.Function 实现），
# 关闭 backward 与 fp 融合以降低编译/运行时开销。
wp.set_module_options({"enable_backward": False, "fuse_fp": False})

# total energy 核函数每个 episode 的输出分箱数（用于分摊原子累加，与物理项数无关）。
_TOTAL_ENERGY_BINS = 256
# 最多缓存多少个静态形状的 CUDA Graph 桶，避免显存无限增长。
_MAX_STATIC_BUCKETS = 16


# 每个 episode 的瞬时缓存，挂在 Episode._cache 上。
# 作用：
#   - trajectory_ct: 一帧内保持不变的 EnergyTrajectory ctypes 模板（惯性、当前位置、接触对），
#     避免每次内层迭代都重建；
#   - grad/grad_key: 按（body_stiffness, cloth_stiffness）缓存的物理梯度；
#   - pending_grad: 本步已算好但尚未提交的梯度，等 episode 接受结果后再提交，
#     防止被拒绝/重置的 episode 污染缓存。
@dataclass
class EpisodeCache:
    """Transient per-frame Warp trajectory template and reusable per-step gradient cache."""

    # 静态轨迹模板；None 表示尚未缓存。
    trajectory_ct: object = None
    # 能量分箱数（与 episode.solver.energy.bins 一致）。
    bins: int = 0
    # 该轨迹的接触对数量（顶点-三角形 + 边-边）。
    pair_count: int = 0
    # 强引用，防止 ctypes 指向的底层张量被提前释放。
    refs: object = None
    # 缓存的物理梯度，形状 [N, 3]。
    grad: torch.Tensor | None = None
    # 梯度对应的接触刚度键 (body_stiffness, cloth_stiffness)。
    grad_key: tuple[float, float] | None = None
    # 待提交的 (key, grad)。
    pending_grad: tuple[tuple[float, float], torch.Tensor] | None = None

    # 把 pending_grad 提交为当前有效缓存；在 episode 完成一步后被调用。
    def commit_gradient(self):
        if self.pending_grad is not None:
            self.grad_key, self.grad = self.pending_grad
            self.pending_grad = None

    # 清空梯度缓存；episode 重置或进入新帧时调用。
    def clear_gradient(self):
        self.grad = None
        self.grad_key = None
        self.pending_grad = None


# 批量计算物理能量的 Warp 核函数。
# 网格布局为 (episode 行, 该项轨迹内索引)：每行一个 episode，每列对应轨迹内的一个基元索引（顶点/面/hinge/布料接触对），能量项是 values 的行。
# 只处理 index < t.count 的有效项，其余为填充。
@wp.kernel
def _physical_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_energy(index, t, True)


# 批量计算物理能量对顶点位置的梯度（解析梯度）。
@wp.kernel
def _physical_gradient_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_gradient(index, t)


# 批量累加每个 episode 的总能量到 256 个分箱中。
@wp.kernel
def _physical_total_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_total_energy(index, t)


# 把“逐 episode 总能量”包装成可对候选位置求梯度的向量 [B]。
# forward 原样返回 total（形状 [B]），但保存 summed_gradient（[n_verts,3]）与 node_ids（[n_verts]）。
# backward 中：
#   grad_output 是每个 episode 的上游权重（形状 [B]）；
#   按 node_ids 把每个顶点的梯度乘以其所属 episode 的权重并返回。
# 这样一次物理总能量求和即可对拼接后的所有顶点位置反传。
# 注意：@once_differentiable 表示不支持二阶导，符合“物理梯度只算一次”的设计。
class _TotalEnergy(torch.autograd.Function):
    @staticmethod
    # forward 不做计算，只保存反向所需张量。
    def forward(ctx, candidate, total, summed_gradient, node_ids):
        ctx.save_for_backward(summed_gradient, node_ids)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        # node_ids[v] 给出顶点 v 属于哪个 episode 行。
        summed_gradient, node_ids = ctx.saved_tensors
        # 返回对 candidate 的梯度；其余输入（total/summed_gradient/node_ids）不需要梯度。
        return grad_output[node_ids, None] * summed_gradient, None, None, None


# 固定槽位的环形缓冲区：复用 pinned host 内存、设备 Warp 数组与 ctypes 视图，
# 避免每个训练 step 反复分配/释放 EnergyTrajectory 数组。
class _TrajectoryBatchBuffer:
    """Ring buffer of pinned host + device EnergyTrajectory arrays to avoid per-step alloc/ctypes churn."""

    # slots 是环形槽数量；同一槽位要等若干步后才会被覆盖，给异步拷贝留出时间。
    def __init__(self, slots: int = 4):
        # 环形槽数量。
        self._slots = slots
        # 当前槽位游标。
        self._cursor = 0
        # 当前分配的容量（可容纳的轨迹数量）。
        self._capacity = 0
        # 当前容量对应的设备。
        self._device = None
        # 每个槽位保存 (host Warp 数组, device Warp 数组, ctypes 视图)。
        self._ring = []

    # 确保容量足够且设备匹配；否则重新分配所有槽位。
    def _ensure(self, count: int, device: torch.device):
        # 容量足够且设备未变时直接复用。
        if count <= self._capacity and device == self._device:
            return
        # 容量至少取请求数量，并按翻倍/下限 8 扩张。
        self._capacity = max(count, self._capacity * 2, 8)
        # 记录新设备。
        self._device = device
        # EnergyTrajectory 的 ctypes 结构体类型，用于直接写入 host 内存。
        c_type = EnergyTrajectory.ctype
        dev_str = str(device)
        self._ring = []
        # 每个槽位分配 host（CUDA 时 pinned）与 device 数组，并建立 ctypes 视图。
        for _ in range(self._slots):
            # pinned 内存可让 H2D 拷贝异步执行且不经过 pageable staging。
            host = wp.empty(self._capacity, dtype=EnergyTrajectory, device="cpu", pinned=device.type == "cuda")
            # 设备端最终供 Warp 核函数读取的数组。
            dev = wp.empty(self._capacity, dtype=EnergyTrajectory, device=dev_str)
            # ctypes 视图直接指向 host 内存，便于按结构体逐项赋值。
            buf = (c_type * self._capacity).from_address(host.ptr)
            self._ring.append((host, dev, buf))

    # 把一组 ctypes 结构体上传到设备，返回设备端 Warp 数组。
    # 返回的数组只在本次核函数启动期间有效，下一次 upload 可能复用同一槽位。
    def upload(self, device: torch.device, ctype_list) -> wp.array:
        # 本批需要上传的轨迹数量。
        n = len(ctype_list)
        # 确保缓冲区容量足够且设备匹配。
        self._ensure(n, device)
        # 取当前槽位三元组，并环形推进游标。
        host, dev, buf = self._ring[self._cursor]
        self._cursor = (self._cursor + 1) % self._slots
        # 逐个复制结构体到 host 缓冲区。
        for i, ct in enumerate(ctype_list):
            buf[i] = ct
        # 异步 H2D 拷贝；count=n 只拷贝有效项。
        wp.copy(dev, host, count=n)
        # 返回设备数组。
        return dev


# 全局共享的轨迹缓冲区；所有 BatchedEnergy 实例复用它。
_TRAJECTORY_BUFFER = _TrajectoryBatchBuffer()


# 修改 Warp 数组视图的指针与形状，使其指向现有 torch 张量的某个字节偏移。
# 用于把拼接后的 candidate/grad 缓冲区按 episode 切开，而不做数据拷贝。
def _patch_vec3_1d(arr, ptr: int, n: int):
    # data 指向原始字节；grad=0 表示这些视图不参与 Warp 自动微分。
    arr.data = ptr
    arr.grad = 0
    # 形状设为 1D 的 n 个 vec3；stride=12 字节（3 个 float32）。
    arr.shape[0] = n
    arr.strides[0] = 12
    # 只保留第一维。
    arr.ndim = 1


# 同上，但构造 2D [rows, cols] float32 视图，stride 分别为 cols*4 与 4 字节。
def _patch_f32_2d(arr, ptr: int, rows: int, cols: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = rows
    arr.shape[1] = cols
    arr.strides[0] = cols * 4
    arr.strides[1] = 4
    arr.ndim = 2


# 为 episode 构建并缓存“当前帧内不变”的 EnergyTrajectory ctypes 模板。
# 缓存静态几何/材质参数，并引用 inertial/current 与接触数组；候选位置 x、梯度等每次迭代通过 _patch_io 重定向。
# 副作用：写入 episode._cache 的 trajectory_ct/bins/pair_count/refs，并清空旧梯度缓存。
def cache_episode_trajectory(episode):
    """Build and cache the static per-frame EnergyTrajectory ctypes template on an episode."""
    # 没有缓存对象（例如推理路径）时直接返回。
    cache = getattr(episode, "_cache", None)
    if cache is None:
        return
    # 惯性位置与当前位置必须连续，才能被 Warp 视图安全引用。
    state = episode.state
    inertial = state.inertial.contiguous()
    current = state.positions.contiguous()
    # 用当前接触与布料对构建轨迹；接触刚度此处传 0，实际刚度在 BatchedEnergy 中覆盖。
    trajectory = episode.solver.energy.build_trajectory(
        state.body_contact, state.collision_snapshot.contacts, 0.0, 0.0)
    # 让轨迹直接引用 inertial/current 张量；这些张量在当前帧内保持不变。
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    # 保存 ctypes 模板，后续按 episode 复制并 patch。
    cache.trajectory_ct = trajectory.__ctype__()
    # 记录分箱数与接触对数量，用于计算每次核函数启动的列数。
    cache.bins = episode.solver.energy.bins
    # 该轨迹的接触对数量（顶点-三角形 + 边-边）。
    cache.pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
    # 持有张量引用，防止 ctypes 指针悬空。
    cache.refs = (state.body_contact, state.collision_snapshot, inertial, current)
    # 新模板对应新的几何/接触，旧梯度缓存失效。
    cache.clear_gradient()


# 批量查询 garment 顶点到人体表面的最近点/间隙。
# candidate: [B, N, 3] 待查询的 garment 顶点（每个 episode 一行）；
# current/next: [B, V, 3] 当前帧与下一帧的人体顶点；
# 输出写到预分配的 [B, N, ...] 张量：最近点、位移、面索引、重心坐标、外法线、间隙。
@wp.kernel
def _closest_batch(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3], next: wp.array2d[wp.vec3],
                   faces: wp.array2d[wp.int32], meshes: wp.array[wp.uint64],
                   points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], ids: wp.array2d[wp.int64],
                   bary: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], clearance: wp.array2d[float]):
    row, i = wp.tid()
    # contact_point 返回最近点、位移、面索引、重心坐标、法线与间隙；max_dist=1e8 表示不裁剪。
    p, d, face, weights, n, gap = contact_point(candidate[row, i], current[row], next[row], faces, meshes[row], 1.0e8)
    points[row, i] = p
    motion[row, i] = d
    ids[row, i] = face
    bary[row, i] = weights
    normals[row, i] = n
    clearance[row, i] = gap


# 对一批 episode 做人体接触查询。
# queries 是 BodyContactQuery 列表（通常共享同一人体拓扑）；
# 返回与 candidate 行数相同的 BodyContact 列表。
@torch.no_grad()
def query_body_batch(queries, candidate, body_next, body_current):
    # 在 Warp 流上执行；不自动同步，交给后续 torch 操作/显式同步。
    with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
        # 每个 query 用下一帧人体顶点 refit BVH；update_bounds=False 跳过包围盒更新。
        ids = [query.refit(body_next[row], update_bounds=False) for row, query in enumerate(queries)]
        # 收集每个 episode 的 merged mesh id，转成设备张量供核函数按行索引。
        meshes = torch.tensor(ids, dtype=torch.int64).to(candidate.device, non_blocking=True)
        # 为 [B, N, ...] 输出分配张量。
        tensors, outputs = allocate_contact_outputs(candidate)
        # 一次启动覆盖所有 episode、所有顶点。
        wp.launch(_closest_batch, candidate.shape[:2], inputs=[
            from_torch(candidate, dtype=wp.vec3), from_torch(body_current, dtype=wp.vec3),
            from_torch(body_next, dtype=wp.vec3), from_torch(queries[0].faces),
            from_torch(meshes, dtype=wp.uint64)], outputs=outputs)
        # 人体网格通常是单连通分量；此时不需要额外的多分量碰撞平面查询。
        shape_count = len(queries[0].components)
        if shape_count == 1:
            # 按行拆分输出，构造 BodyContact.single（碰撞平面退化为点/法线）。
            return [BodyContact.single(*(tensor[row] for tensor in tensors)) for row in range(len(candidate))]
        # 人体网格由多个不连通分量组成时，需要额外的分量查询，得到碰撞平面。
        # 把所有 query 的 shape 结构体拼成一个 Warp 数组，按行索引。
        shapes = wp.array([shape for query in queries for shape in query.shapes],
                          dtype=BodyShape, device=str(candidate.device))
        # 查询每个分量的碰撞平面。
        collisions = query_components(candidate, body_next, body_current, shapes, shape_count)
    # 把最近点信息与碰撞平面组合成完整 BodyContact。
    return [BodyContact(*(tensor[row] for tensor in (*tensors, *collisions))) for row in range(len(candidate))]


# 对一批 episode 做布料自碰撞检测。
# detectors 是每个 episode 的 Detector；positions 是对应当前帧的参考/目标位置。
# 返回 ContactPairs 列表。
@torch.no_grad()
def detect_batch(detectors, positions, radius):
    # 没有 episode 时直接返回空列表。
    if not detectors:
        return []
    # 若多个 episode 复用了同一个 Detector 对象，批量查询会互相覆盖内部状态，
    # 只能退化为逐个检测。
    # 慢路径：逐 episode 检测。
    if len(set(detectors)) != len(detectors):
        return [detector.detect(x, radius, capture=False) for detector, x in zip(detectors, positions)]
    # 每个 detector 取得可复用的 GridQuery；capture=False 表示训练路径不使用 CUDA Graph。
    queries = [detector.get_query(x.float(), radius, detector.config.edge_eps, capture=False)
               for detector, x in zip(detectors, positions)]
    # 批量执行空间哈希查询，summaries 是每个 episode 的计数摘要。
    summaries = torch.stack([query.run(x) for query, x in zip(queries, positions)]).tolist()
    # 根据摘要收集接触对；必要时会自动扩容行缓冲。
    return [detector.collect_pairs(query, counts) for detector, query, counts in zip(detectors, queries, summaries)]


# 把多个 episode 的物理能量/梯度打包成一次 Warp 启动。
# 输入 episodes 共享同一套能量核函数接口；sizes 是每个 episode 的顶点数。
# body_stiffness/cloth_stiffness 是当前训练步的接触刚度（已乘接触缩放）。
class BatchedEnergy:
    def __init__(self, episodes, body_stiffness, cloth_stiffness):
        # 记录 episode 列表、每个 episode 的顶点数、最大分箱数与刚度。
        self.episodes = episodes
        # 每个 episode 的顶点数，用于在拼接缓冲区中切分。
        self.sizes = [len(e.solver.model.rest) for e in episodes]
        # 所有 episode 中最大的能量分箱数。
        self.bins = max(e.solver.energy.bins for e in episodes)
        self.body_stiffness = float(body_stiffness)
        self.cloth_stiffness = float(cloth_stiffness)
        # 每个 episode 对应的 ctypes 模板与核函数列数。
        self.ctypes = []
        self.counts = []
        # 逐个 episode 准备 ctypes 模板。
        for episode in episodes:
            cache = getattr(episode, "_cache", None)
            ct = None if cache is None else cache.trajectory_ct
            # 若已有缓存模板则复用；否则现场构建（例如推理或首次使用）。
            if ct is None:
                trajectory = episode.solver.energy.build_trajectory(
                    episode.state.body_contact, episode.state.collision_snapshot.contacts,
                    self.body_stiffness, self.cloth_stiffness if episode.cloth_contact else 0.0)
                ct = trajectory.__ctype__()
                bins = episode.solver.energy.bins
                pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
            else:
                bins = cache.bins
                pair_count = cache.pair_count
            # 本 episode 的布料接触刚度；未启用布料接触时为 0。
            cloth_k = self.cloth_stiffness if episode.cloth_contact else 0.0
            # 有布料接触时，核函数列数取 bins 与 pair_count 的较大者；
            # 否则只需 bins（弹性/重力/人体接触等）。
            count = max(bins, pair_count) if cloth_k else bins
            # 覆盖 ctypes 中的刚度与列数；ct 可能是缓存模板，因此每次都要重设。
            ct.body_k = self.body_stiffness
            ct.cloth_k = cloth_k
            ct.count = count
            self.ctypes.append(ct)
            self.counts.append(count)
        # 批处理的最大列数，决定核函数网格宽度。
        self.count = max(self.counts)

    # 把 ctypes 模板中的指针重定向到当前 torch 缓冲区。
    # candidate/grad: 拼接后的 [N_total,3] 顶点与梯度缓冲区；
    # inertial/current: 可选，若为 None 则保留模板中已缓存的指针；
    # values: 可选 [B,256] 能量输出；
    # rows: 可选，只激活指定 episode 行（其余保留原指针）。
    # 返回 (active ctypes 列表, 最大列数)。
    def _patch_io(self, candidate, grad, inertial, current, *, rows=None, values=None):
        # 取各缓冲区基地址；None 表示不 patch 对应字段。
        cand_ptr = candidate.data_ptr()
        grad_ptr = grad.data_ptr()
        in_ptr = None if inertial is None else inertial.data_ptr()
        cur_ptr = None if current is None else current.data_ptr()
        val_ptr = None if values is None else values.data_ptr()
        # 每个 episode 的 256 个 float32 输出占 1024 字节。
        val_row_bytes = _TOTAL_ENERGY_BINS * 4
        # rows=None 表示所有 episode 都参与；否则只激活选中行。
        selected_set = None if rows is None else set(rows)
        active = []
        max_count = 0
        offset = 0
        # 遍历所有 episode，offset 以 vec3 为单位累计。
        for row, (ct, size, count) in enumerate(zip(self.ctypes, self.sizes, self.counts)):
            if selected_set is None or row in selected_set:
                byte_off = offset * 12
                # x 指向 candidate 中该 episode 的切片。
                _patch_vec3_1d(ct.x, cand_ptr + byte_off, size)
                # 仅在提供对应缓冲区时 patch inertial/current/values。
                if in_ptr is not None:
                    _patch_vec3_1d(ct.inertial, in_ptr + byte_off, size)
                if cur_ptr is not None:
                    _patch_vec3_1d(ct.current, cur_ptr + byte_off, size)
                if val_ptr is not None:
                    # values 按 episode 行写入独立的分箱区域。
                    _patch_f32_2d(ct.values, val_ptr + row * val_row_bytes, 1, _TOTAL_ENERGY_BINS)
                # 梯度累加目标。
                _patch_vec3_1d(ct.summed_gradient, grad_ptr + byte_off, size)
                # 记录激活项与最大列数。
                active.append(ct)
                if count > max_count:
                    max_count = count
            offset += size
        # 返回激活的 ctypes 与网格宽度。
        return active, max_count

    # 计算拼接候选位置对每个顶点的物理梯度。
    # 参数 out: 可选复用缓冲区；返回 [N_total,3] 梯度。
    # 无梯度需求，整个函数在 no_grad 下运行（物理梯度是解析计算的）。
    @torch.no_grad()
    def gradient(self, candidate, inertial=None, current=None, rows=None, out=None):
        # 按需分配或复用梯度缓冲区。
        grad = torch.zeros_like(candidate) if out is None else out.zero_()
        # patch 指针并得到激活列表。
        active, max_count = self._patch_io(candidate, grad, inertial, current, rows=rows)
        if active:
            # 分批上传并启动梯度核函数。
            with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
                dev_arr = _TRAJECTORY_BUFFER.upload(candidate.device, active)
                # 网格为 (active 行数, max_count)。
                wp.launch(_physical_gradient_batch, (len(active), max_count), inputs=[dev_arr])
        return grad

    # 计算每个 episode 的总能量及其对候选位置的梯度。
    # 返回：per_episode [B] 总能量、grad [N_total,3]。
    @torch.no_grad()
    def total_and_gradient(self, candidate, inertial=None, current=None):
        # 每个 episode 的 256 个能量分箱。
        values = candidate.new_zeros((len(self.sizes), _TOTAL_ENERGY_BINS))
        grad = torch.zeros_like(candidate)
        # 同时 patch 候选位置、梯度与 values 输出。
        active, max_count = self._patch_io(candidate, grad, inertial, current, values=values)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = _TRAJECTORY_BUFFER.upload(candidate.device, active)
            # 一次启动完成所有 episode 的总能量累加。
            wp.launch(_physical_total_energy_batch, (len(active), max_count), inputs=[dev_arr])
        # 对分箱求和，得到每个 episode 的标量总能量。
        return values.sum(-1), grad

    # 返回可微的逐 episode 总能量向量 [B]（经 _TotalEnergy），同时返回解析梯度。
    # node_ids: [N_total]，用于在反向时把上游 episode 权重映射到顶点。
    def total_energy(self, candidate, node_ids, inertial=None, current=None):
        total, grad = self.total_and_gradient(candidate, inertial, current)
        return _TotalEnergy.apply(candidate, total, grad, node_ids), grad

    # 计算逐项能量与逐项梯度（不做缓存、不复用轨迹），可用于调试或分项损失（raw 仅被 terms 调用，terms 当前仓库无调用者）。
    # values: [B, 8, bins]，gradients: [8, N_total, 3]。
    @torch.no_grad()
    def raw(self, candidate, inertial, current):
        # 逐项输出：8 个物理能量项 × 每个 episode 的分箱。
        values = candidate.new_zeros((len(self.sizes), 8, self.bins))
        gradients = candidate.new_zeros((8, len(candidate), 3))
        # 为每个 episode 新建轨迹（不复用缓存），以便独立写入 values/gradients。
        trajectories = [
            e.solver.energy.build_trajectory(
                e.state.body_contact, e.state.collision_snapshot.contacts,
                self.body_stiffness, self.cloth_stiffness if e.cloth_contact else 0.0)
            for e in self.episodes]
        offset = 0
        # 按 episode 切片，把候选位置/惯性/当前位置/输出视图写入轨迹。
        for row, (trajectory, size) in enumerate(zip(trajectories, self.sizes)):
            nodes = slice(offset, offset + size)
            set_trajectory_state(trajectory, candidate[nodes], inertial[nodes], current[nodes],
                                 values[row], gradients[:, nodes])
            offset += size
        # 一次启动所有 episode 的逐项能量核函数。
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = wp.array(trajectories, dtype=EnergyTrajectory, device=str(candidate.device))
            wp.launch(_physical_energy_batch, (len(self.sizes), self.count), inputs=[dev_arr])
        # 返回每个 episode 的总能量与逐项梯度。
        return values.sum(-1), gradients

    # 用 EnergyTerms 包装成可微输出，供按项加权/反向。
    def terms(self, candidate, inertial, current, node_ids):
        values, gradients = self.raw(candidate, inertial, current)
        return EnergyTerms.apply(candidate, values, gradients, node_ids)


# 把多个 episode 的 CSR 图拼成块对角图。
# 每个 graph 的 neighbors [E] 与 row_ptr [V+1]；
# 拼接时给邻居索引加顶点偏移、给 row_ptr 加边偏移，最后补上总边数。
# 返回新的 MeshGraph，节点数等于所有图节点数之和。
def join_graphs(graphs):
    # 收集邻居索引与行指针。
    neighbors = []
    rows = []
    vertices = 0
    edge_count = 0
    # 按图顺序累计顶点数/边数。
    for graph in graphs:
        # 邻居索引加上该图的顶点偏移。
        neighbors.append(graph.neighbors + vertices)
        # row_ptr 去掉末尾哨兵后加上该图的边偏移。
        rows.append(graph.row_ptr[:-1] + edge_count)
        vertices += len(graph.row_ptr) - 1
        edge_count += len(graph.neighbors)
    # 最后一个 row_ptr 是总边数。
    rows.append(graphs[-1].row_ptr.new_full((1,), edge_count))
    # 拼接后构造 MeshGraph。
    return MeshGraph(torch.cat(neighbors), torch.cat(rows))


# 检查每个 episode 的 log_scale 是否有效：指数化后必须有限且不小于浮点最小值。
# log_scales 形状 [B,1,3]；返回 [B] bool。
def _valid_scales(log_scales: torch.Tensor) -> torch.Tensor:
    scales = log_scales.detach().exp()
    # 与网络中的 MIN_LOG_SCALE 约束配合，防止尺度过小导致更新消失。
    return (torch.isfinite(scales) & (scales >= torch.finfo(scales.dtype).tiny)).all(dim=(1, 2))


# 检查每个 episode 的候选位置是否全部有限。
# proposal [N_total,3]，lengths [B]；按 segment 取 min，得到 [B] bool。
def _finite_proposals(proposal: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    # segment_reduce 的 unsafe=True 允许长度之和等于输入长度且不做边界检查。
    return torch.segment_reduce(
        torch.isfinite(proposal).all(-1).float(), "min", lengths=lengths, unsafe=True).bool()


# 检查一组梯度张量是否全部有限；返回 0 维 bool 张量。
def _grads_finite_tensor(gradients) -> torch.Tensor:
    # _foreach_norm 的 inf 范数即最大绝对值；任何一个非有限即失败。
    return torch.stack(torch._foreach_norm(gradients, float("inf"))).isfinite().all()


# 把一组 episode 的输入拼成连续缓冲区，供 BatchedEnergy 使用。
# 返回 (states, candidate, inertial, current, pins, targets)。
# candidate/inertial/current 均为 detach 后的连续拼接张量；
# 若所有 episode 都已有轨迹模板，inertial/current 返回 None 以复用模板中的指针。
def _pack_episode_inputs(group, sizes):
    # 收集状态并按顶点维拼接候选位置。
    states = [e.state for e in group]
    candidate = torch.cat([s.candidate for s in states]).detach()
    # 所有 episode 都缓存了轨迹模板时，无需再传 inertial/current。
    all_cached = all(
        (cache := getattr(e, "_cache", None)) is not None and cache.trajectory_ct is not None
        for e in group
    )
    # 否则拼接惯性位置与当前位置。
    inertial = None if all_cached else torch.cat([s.inertial for s in states]).detach()
    current = None if all_cached else torch.cat([s.positions for s in states]).detach()

    # pin 索引需要加上每个 episode 的顶点偏移，目标值直接拼接。
    offset = 0
    pin_indices = []
    pin_targets = []
    # 只处理有 pin 的 episode，避免空张量拼接。
    for episode, size in zip(group, sizes):
        if episode.solver.has_pins:
            pin_indices.append(episode.solver.pin_indices + offset)
            pin_targets.append(episode.control.pin_targets)
        offset += size
    # 把固定点当前位置强设为目标值；后续 proposal 也会再次施加。
    pins = torch.cat(pin_indices) if pin_indices else None
    targets = torch.cat(pin_targets) if pin_targets else None
    if pins is not None:
        candidate[pins] = targets
    # 返回打包结果。
    return states, candidate, inertial, current, pins, targets


# 计算每个 episode 的物理梯度，并尽量复用缓存。
# 缓存键是 (body_stiffness, cloth_stiffness)，因为梯度依赖接触刚度。
# 返回 (grad [N_total,3], keys 列表)。
def _compute_gradients(group, sizes, energy, candidate, inertial, current, *, out=None):
    # 每个 episode 的缓存键。
    keys = [(energy.body_stiffness, energy.cloth_stiffness if e.cloth_contact else 0.0) for e in group]
    # 找出缓存缺失或键不匹配的 episode 行。
    missing = []
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is None or cache.grad_key != key or cache.grad is None:
            missing.append(row)

    # 全部命中缓存：直接拼接缓存的梯度。
    if not missing:
        cached = [e._cache.grad for e in group]
        grad = torch.cat(cached) if out is None else torch.cat(cached, out=out)
    # 全部缺失：一次性计算整批梯度。
    elif len(missing) == len(group):
        grad = energy.gradient(candidate, inertial, current, out=out)
    # 部分缺失：只为缺失行计算，再复制其余行的缓存。
    else:
        grad = energy.gradient(candidate, inertial, current, rows=missing, out=out)
        missing_set = set(missing)
        offset = 0
        # 把缓存梯度的行写回拼接缓冲区。
        for row, (episode, size) in enumerate(zip(group, sizes)):
            if row not in missing_set:
                grad[offset:offset + size].copy_(episode._cache.grad)
            offset += size
    # 返回梯度与键。
    return grad, keys


# 把批量结果拆回每个 episode，构造 StepResult 并更新梯度缓存。
# selected: 原始 episode 索引列表；sizes: 每个 episode 顶点数；
# proposal: [N_total,3]；raw_gradients: [N_total,3]；updates: [N_total,3]；
# log_scales: [B,1,3]；after: [B] 总能量；proposal_grad: [N_total,3]。
def _finalize_results(selected, group, sizes, keys, proposal, raw_gradients, updates,
                      log_scales, after, proposal_grad):
    # 按 episode 顶点数切分所有批量张量。
    positions = proposal.split(sizes)
    grad_slices = raw_gradients.split(sizes)
    update_slices = updates.split(sizes)
    next_grads = proposal_grad.split(sizes)
    # 为每个 episode 暂存下一步内层迭代可复用的物理梯度。
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is not None:
            # candidate 是 detached 的，StepResult 中的新梯度对下一步是常量；
            # History 保存 (物理梯度, 学习器更新, 新 log_scale)，与推理时 Solver 的约定一致。
            cache.pending_grad = (key, next_grads[row])
    # 返回 [(episode 索引, StepResult), ...]；History 的批量维均为 1。
    return [
        (index, StepResult(positions[row], History(grad_slices[row][None], update_slices[row][None],
                                                   log_scales[row:row + 1]), after[row]))
        for row, index in enumerate(selected)
    ]


# 固定形状的 CUDA Graph 桶：把“特征打包 + 学习型优化器前向”和“物理目标反传”捕获为两张图。
# 同一桶内所有张量形状固定；实际 batch 通过 pack_inputs 写入，不足部分用 dummy 顶点/边填充。
class _StaticGraphBucket:
    """Bucketed static-shape compiled forward + backward CUDA Graphs for packed LearnedOptimizer."""

    # 参数：
    #   compiled: 已编译的 combined 函数，返回 (updates, next_log_scale, raw_gradient)；
    #   static_grads: 网络参数的持久梯度缓冲区列表（图回放要求地址稳定）；
    #   batch_size: 该桶对应的 episode 数；
    #   n_cap/e_cap: 顶点/边容量（含填充）；
    #   device: CUDA 设备；
    #   capture_stream: 专用捕获流。
    def __init__(self, compiled, static_grads, batch_size: int, n_cap: int, e_cap: int,
                 device: torch.device, capture_stream):
        self.batch_size = batch_size
        self.n_cap = n_cap
        self.e_cap = e_cap

        # 物理梯度与历史更新缓冲区，形状 [n_cap,3]。
        self.gradient = torch.zeros(n_cap, 3, device=device)
        # 上一次物理梯度。
        self.last_gradient = torch.zeros(n_cap, 3, device=device)
        # 上一次学习器更新。
        self.last_update = torch.zeros(n_cap, 3, device=device)
        # 每个 episode 的 log_scale，形状 [batch_size+1,1,3]（最后一行给 dummy）。
        self.log_scale = torch.zeros(batch_size + 1, 1, 3, device=device)
        # 固定点掩码，形状 [n_cap]，dummy 顶点置 True。
        self.pinned = torch.ones(n_cap, dtype=torch.bool, device=device)
        # 每个 segment（episode）的顶点数，形状 [batch_size+1]。
        self.lengths = torch.ones(batch_size + 1, dtype=torch.int64, device=device)
        # 每个顶点所属 episode 行，形状 [n_cap]。
        self.node_ids = torch.full((n_cap,), batch_size, dtype=torch.int64, device=device)
        # CSR 邻居索引，形状 [e_cap]。
        self.neighbors = torch.zeros(e_cap, dtype=torch.int64, device=device)
        # CSR 行指针，形状 [n_cap+1]。
        self.row_ptr = torch.zeros(n_cap + 1, dtype=torch.int64, device=device)
        # 反向时上游梯度（物理总能量对候选位置的梯度）。
        self.upstream_grad = torch.zeros(n_cap, 3, device=device)
        # 用于生成 segment 编号的 0..batch_size-1。
        self._seg_range = torch.arange(batch_size, device=device, dtype=torch.int64)
        # 用于生成 dummy 顶点填充的 0..n_cap。
        self._pad_v = torch.arange(n_cap + 1, device=device, dtype=torch.int64)
        # 用于生成 dummy 边填充的 0..e_cap-1。
        self._pad_e = torch.arange(e_cap, device=device, dtype=torch.int64)
        # pinned host 缓冲，异步拷贝 lengths。
        self._lens_host = torch.empty(batch_size + 1, dtype=torch.int64, pin_memory=True)

        # Valid non-empty dummy inputs for warmup/capture (sum(lengths) == n_cap, edges evenly distributed).
        # 构造合法且非空的 dummy 输入，保证图捕获时所有 kernel 网格都至少执行一次：
        # 总长度等于 n_cap，边在 dummy 顶点间均匀分布，避免单点竞争。
        self.lengths.fill_(1)
        self.lengths[batch_size] = n_cap - batch_size
        # 前 batch_size 个顶点分别属于各 episode，其余归 dummy 行 batch_size。
        self.node_ids[:batch_size].copy_(self._seg_range)
        self.node_ids[batch_size:].fill_(batch_size)
        # 真实 episode 的顶点不是 pinned；dummy 顶点全部 pinned，避免影响统计。
        self.pinned[:batch_size].fill_(False)
        # 把 e_cap 条边均匀分给 n_cap 个顶点。
        self.row_ptr.copy_((self._pad_v * e_cap) // n_cap)
        # 均匀填充每条边指向的顶点。
        self.neighbors.copy_((self._pad_e * n_cap) // e_cap)

        # 捕获前让捕获流等待当前流，确保所有初始化完成。
        capture_stream.wait_stream(torch.cuda.current_stream(device))
        # 新版 PyTorch 提供覆盖“stale capture stream”检查的接口；存在时才调用。
        override_fn = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        if override_fn is not None:
            # 打开覆盖，允许反向在捕获流上执行。
            override_fn(True)
        # 关闭梯度累加流不匹配的警告；捕获/回放会刻意使用不同流。
        warn_fn = getattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch", None)
        if warn_fn is not None:
            # 临时关闭该警告。
            warn_fn(False)

        # 同一个 graph pool 供前向/反向两张图共享内存。
        graph_pool = torch.cuda.graph_pool_handle()
        # 在捕获流上先做 3 次 warmup：初始化优化器/内核缓存，避免捕获到一次性的初始化操作。
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                # 清空持久梯度缓冲区。
                torch._foreach_zero_(static_grads)
                # 前向 + 反向 warmup；backward 使用固定的 upstream_grad。
                u, ls, rg = compiled(self.gradient, self.last_gradient, self.last_update, self.log_scale,
                                     self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr)
                u.backward(self.upstream_grad)
            # 清理 warmup 产生的中间张量；此时图尚未捕获。
            del u, ls, rg

            # 捕获前向图：packed features + 学习型优化器。
            self.fwd_graph = torch.cuda.CUDAGraph()
            self.bwd_graph = torch.cuda.CUDAGraph()
            # 用共享 pool 在捕获流上录制前向。
            with torch.cuda.graph(self.fwd_graph, pool=graph_pool, stream=capture_stream):
                # 保存图输出：updates [n_cap,3]、next_log_scale [B+1,1,3]、raw_gradient [n_cap,3]。
                self.updates, self.next_log_scale, self.raw_gradient = compiled(
                    self.gradient, self.last_gradient, self.last_update, self.log_scale,
                    self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr)
            # 捕获反向图：从 updates 反传到网络参数，梯度写入 static_grads。
            with torch.cuda.graph(self.bwd_graph, pool=graph_pool, stream=capture_stream):
                # 反向前清零持久梯度；图中的 zero + backward 都会被回放。
                torch._foreach_zero_(static_grads)
                self.updates.backward(self.upstream_grad)
            # 结束捕获后清空梯度，保证第一次真实 step 从零开始。
            torch._foreach_zero_(static_grads)
        # 让当前流等待捕获流，之后才能使用图输出。
        torch.cuda.current_stream(device).wait_stream(capture_stream)

    # 把实际 episode 数据写入固定形状缓冲区，返回每个 episode 的长度。
    # states/group/sizes 与前面批量路径一致；graphs 为各 episode 的 MeshGraph；
    # n_verts 是真实顶点数（不含填充）。
    def pack_inputs(self, states, group, sizes, graphs, n_verts: int) -> torch.Tensor:
        # batch_size 固定为桶创建时的值。
        batch_size = self.batch_size
        # 拷贝历史梯度/更新；out= 直接写入预分配缓冲，地址保持不变（图回放要求）。
        torch.cat([s.history.last_gradient[0] for s in states], out=self.last_gradient[:n_verts])
        # 拷贝历史更新。
        torch.cat([s.history.last_update[0] for s in states], out=self.last_update[:n_verts])
        # 拷贝每个 episode 的 log_scale。
        torch.cat([s.history.log_scale for s in states], out=self.log_scale[:batch_size])
        # 拷贝固定点掩码。
        torch.cat([e.solver.model.pinned for e in group], out=self.pinned[:n_verts])
        # 填充顶点置为 pinned，网络不会为其产生更新。
        if n_verts < self.n_cap:
            self.pinned[n_verts:].fill_(True)

        # 写入每个 episode 的真实顶点数；dummy segment 吸收剩余容量。
        for row, size in enumerate(sizes):
            self._lens_host[row] = size
        self._lens_host[batch_size] = self.n_cap - n_verts
        # 异步拷贝 lengths 到设备。
        self.lengths.copy_(self._lens_host, non_blocking=True)
        # 真实 episode 的长度视图；dummy 长度只用于保持 sum 一致。
        lengths = self.lengths[:batch_size]
        # 用 repeat_interleave 生成 node_ids：第 r 个 episode 的顶点标记为 r。
        self.node_ids[:n_verts].copy_(torch.repeat_interleave(self._seg_range, lengths, output_size=n_verts))
        # 填充顶点统一归到 dummy 行 batch_size。
        if n_verts < self.n_cap:
            self.node_ids[n_verts:].fill_(batch_size)

        # 把各 episode 的 CSR 图拼接到预分配数组；v_off/e_off 为全局偏移。
        v_off = 0
        e_off = 0
        # 逐图写入 neighbors 与 row_ptr（加上偏移）。
        for graph in graphs:
            nv = len(graph.row_ptr) - 1
            ne = len(graph.neighbors)
            torch.add(graph.neighbors, v_off, out=self.neighbors[e_off:e_off + ne])
            torch.add(graph.row_ptr[:-1], e_off, out=self.row_ptr[v_off:v_off + nv])
            # 累计顶点/边偏移。
            v_off += nv
            e_off += ne
        # 计算填充量。
        n_pad = self.n_cap - v_off
        e_pad = self.e_cap - e_off
        # 有填充边时，把它们均匀分散到 dummy 顶点，避免单个 dummy 顶点度过大造成核函数热点。
        if e_pad > 0:
            # Spread padded edges evenly across dummy vertices to avoid single-vertex hotspot/contention.
            self.neighbors[e_off:].copy_(v_off + (self._pad_e[:e_pad] * n_pad) // e_pad)
            self.row_ptr[v_off:].copy_(e_off + (self._pad_v[:n_pad + 1] * e_pad) // n_pad)
        # 没有填充边时，dummy 顶点的 row_ptr 全部指向末尾。
        else:
            self.row_ptr[v_off:].fill_(e_off)
        # 返回真实 episode 的长度，供 _finite_proposals 的 segment_reduce 使用；图前向使用完整的 self.lengths（含 dummy 段）。
        return lengths

    # 用物理总能量对候选位置的上游梯度回传网络。
    # proposal_grad [n_verts,3]；pinned 顶点的上游梯度置 0（它们由约束固定，不应训练）；
    # 填充顶点梯度置 0，然后回放反向图。
    def backward(self, proposal_grad: torch.Tensor, n_verts: int, *, has_pins: bool):
        # 写入上游梯度并按需屏蔽 pinned/填充部分。
        self.upstream_grad[:n_verts].copy_(proposal_grad)
        if has_pins:
            # pinned 顶点的更新被约束吸收，不参与网络梯度。
            self.upstream_grad[:n_verts].masked_fill_(self.pinned[:n_verts, None], 0.0)
        if n_verts < self.n_cap:
            # 填充顶点梯度清零。
            self.upstream_grad[n_verts:].zero_()
        # 回放捕获的反向图，梯度累加到 static_grads。
        self.bwd_graph.replay()


# 训练批处理器：负责把一个 batch 的 episode 前向、物理评估与反向组织起来。
# 在 CUDA + 训练模式下优先使用固定形状 CUDA Graph；否则退回动态路径。
class TrainingBatch:
    def __init__(self, network):
        # 编译特征打包与学习型优化器前向，减少 Python/调度开销。
        self.network = network
        # 特征打包：计算物理梯度的归一化特征与 raw_gradient。
        self.features = torch.compile(packed_node_features, dynamic=True)
        # 优化器前向：输出每顶点更新与新的 log_scale。
        self.forward = torch.compile(lambda *args: forward_packed(network, *args), dynamic=True)
        # combined 函数在第一次建桶时惰性编译。
        self._compiled_combined = None
        # 按 (batch_size,n_cap,e_cap) 缓存 CUDA Graph 桶。
        self._buckets = {}
        # 捕获流与持久梯度缓冲区惰性创建。
        self._capture_stream = None
        self._static_grads = None

    # 为网络参数准备地址稳定的梯度缓冲区。
    # CUDA Graph 回放要求梯度张量地址不变，因此第一次调用时创建并长期持有；
    # 之后若 PyTorch 替换了 p.grad（例如 zero_grad(set_to_none=True)），重新指回缓存。
    def _ensure_static_grads(self):
        if self._static_grads is None:
            # 首次调用：为每个需要梯度的参数分配/复用 grad。
            grads = []
            for p in self.network.parameters():
                if p.requires_grad:
                    # 确保 p.grad 存在且地址固定。
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    grads.append(p.grad)
            # 缓存梯度列表。
            self._static_grads = grads
        else:
            # 后续调用：若 p.grad 被替换，恢复为缓存张量。
            for p, grad in zip((p for p in self.network.parameters() if p.requires_grad), self._static_grads):
                if p.grad is not grad:
                    p.grad = grad
        # 返回持久梯度缓冲区。
        return self._static_grads

    # 取得或创建匹配当前 batch 形状的 CUDA Graph 桶。
    # 仅 CUDA 且网络处于训练模式时启用；否则返回 None 走动态路径。
    def _get_bucket(self, batch_size: int, n_verts: int, n_edges: int, device: torch.device):
        if device.type != "cuda" or not self.network.training:
            return None
        # Ensure n_cap > n_verts strictly (>= 64 dummy vertices) and tie e_cap to 8 * n_cap.
        # n_cap 向上取整到 4096 的倍数，并至少多留 64 个 dummy 顶点（保证 n_cap > n_verts）。
        n_cap = max(4096, ((n_verts + 64 + 4095) // 4096) * 4096)
        # e_cap 至少为 8*n_cap，并向上取整到 32768 的倍数，容纳邻接边。
        e_cap = max(8 * n_cap, ((n_edges + 32767) // 32768) * 32768)
        # 桶键包含 batch_size 与两个容量。
        key = (batch_size, n_cap, e_cap)
        # 命中缓存则复用；桶数量达到上限后不再新建，返回 None 走动态路径。
        bucket = self._buckets.get(key)
        if bucket is not None or len(self._buckets) >= _MAX_STATIC_BUCKETS:
            return bucket
        # 首次建桶时创建专用捕获流。
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=device)
        # 惰性编译 combined 函数：把特征打包与网络前向合成一个可捕获的整体。
        if self._compiled_combined is None:
            network = self.network

            # 定义 combined 的闭包，捕获 self.network。
            def _combined(gradient, last_gradient, last_update, log_scale, pinned, lengths, node_ids,
                          neighbors, row_ptr):
                # 由历史张量与 log_scale 构造 History。
                history = History(last_gradient, last_update, log_scale)
                # 特征打包：返回 [n_cap,9] 特征与 raw_gradient [n_cap,3]。
                features, raw_grad = packed_node_features(
                    gradient=gradient, history=history, pinned=pinned, lengths=lengths, node_ids=node_ids)
                # 学习型优化器前向：输出 updates [n_cap,3] 与 next_log_scale [B+1,1,3]（含 dummy 行）。
                updates, next_log_scale = forward_packed(
                    network, features, MeshGraph(neighbors, row_ptr), log_scale, lengths, node_ids)
                return updates, next_log_scale, raw_grad

            # 编译 combined；dynamic=True 允许不同 n_cap 复用同一编译产物。
            self._compiled_combined = torch.compile(_combined, mode="default", dynamic=True)
        # 创建图桶；_ensure_static_grads 提供地址稳定的梯度缓冲区。
        bucket = _StaticGraphBucket(
            self._compiled_combined, self._ensure_static_grads(), batch_size, n_cap, e_cap,
            device, self._capture_stream)
        # 缓存并返回。
        self._buckets[key] = bucket
        return bucket

    # 动态路径：不使用 CUDA Graph，直接执行 iterate 并对能量和反向。
    # 可用于 CPU、推理/评估模式、batch 形状不匹配或 NaN 回退。
    def _dynamic_iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness,
                                      static_grads=None):
        # 使用持久梯度缓冲区或清空网络梯度。
        if static_grads is not None:
            torch._foreach_zero_(static_grads)
        else:
            self.network.zero_grad(set_to_none=True)
        # 前向得到每个 episode 的 StepResult。
        completed = self.iterate(episodes, selected,
                                 body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        # 损失 = 各 episode 最终物理能量之和。
        losses = torch.stack([r.energy for _, r in completed]) if completed else None
        # 通过自定义反传把物理目标梯度传回网络参数。
        if losses is not None:
            losses.sum().backward()
        # 收集梯度；静态缓冲区时直接使用。
        grads = static_grads if static_grads is not None else [
            p.grad for p in self.network.parameters() if p.grad is not None
        ]
        # 检查梯度是否有限。
        finite = not grads or bool(_grads_finite_tensor(grads))
        # 返回完成结果、detach 后的损失（用于日志）与有限性标志。
        return completed, (losses.detach() if losses is not None else None), finite

    # 融合前向 + 能量 + 反向的训练步，使用固定形状 CUDA Graph。
    # 返回 (completed, per_episode_energy, finite)。
    # completed 为 [(episode 索引, StepResult), ...]；energy 已 detach，仅用于日志。
    def iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        """Fused forward + energy + optimistic backward with bucketed CUDA Graphs and single D2H sync."""
        # 空 batch 直接返回。
        if not selected:
            return [], None, True

        # 取出本批 episode 及其顶点数/图/设备。
        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        n_verts = sum(sizes)
        graphs = [e.solver.graph for e in group]
        n_edges = sum(len(g.neighbors) for g in graphs)
        device = group[0].state.positions.device

        # 尝试取得 CUDA Graph 桶；不满足条件时走动态路径。
        bucket = self._get_bucket(len(selected), n_verts, n_edges, device)
        if bucket is None:
            return self._dynamic_iterate_and_backward(
                episodes, selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)

        # 准备地址稳定的梯度缓冲区与打包输入。
        static_grads = self._ensure_static_grads()
        # candidate 等已拼接；inertial/current 可能为 None（复用缓存轨迹）。
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        # 构建批量能量计算器。
        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        # 计算当前候选位置的物理梯度，直接写入桶的梯度缓冲区。
        _, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current,
                                     out=bucket.gradient[:n_verts])
        # 把历史/固定点/图/长度写入桶的固定形状输入。
        lengths = bucket.pack_inputs(states, group, sizes, graphs, n_verts)

        # 回放前向图：一次性完成特征打包 + 网络前向。
        bucket.fwd_graph.replay()
        # 取出真实的 updates 与 log_scale 切片（dummy 部分丢弃），detach 后用于构造 proposal。
        updates_slice = bucket.updates[:n_verts].detach()
        log_scales_slice = bucket.next_log_scale[:len(selected)].detach()
        # 学习器给出的一步候选位置。
        proposal = candidate + updates_slice
        # 固定点被约束到目标位置。
        if pins is not None:
            proposal[pins] = targets
        # 计算 proposal 的物理总能量与对位置的解析梯度。
        after, proposal_grad = energy.total_and_gradient(proposal, inertial, current)
        # 用该梯度作为上游信号回放反向图，更新网络参数梯度。
        bucket.backward(proposal_grad, n_verts, has_pins=pins is not None)

        # 逐 episode 有效性检查：能量有限、proposal 有限、log_scale 有效。
        episode_ok = torch.isfinite(after) & _finite_proposals(proposal, lengths) & _valid_scales(log_scales_slice)
        # 把 GPU 上的检查结果一次性搬到 CPU，避免多次同步；
        # 最后一个检查项是网络参数梯度是否有限。
        checks = torch.cat((episode_ok, _grads_finite_tensor(static_grads).reshape(1))).cpu().tolist()
        # 若有 episode 无效，忽略它们，只对有效子集走动态路径重算，避免 NaN 污染梯度。
        if not all(checks[:-1]):
            # Rare NaN fallback: re-run only the finite subset cleanly without poisoning grads.
            valid_selected = [idx for idx, ok in zip(selected, checks[:-1]) if ok]
            # 动态回退使用同一组持久梯度缓冲区。
            return self._dynamic_iterate_and_backward(
                episodes, valid_selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
                static_grads=static_grads)

        # 输出更新：有 pinned 时用 proposal-candidate（已施加约束），否则用原始 updates。
        updates_out = (proposal - candidate) if pins is not None else updates_slice.clone()
        # 构造每个 episode 的 StepResult，并暂存下一步可复用的物理梯度。
        completed = _finalize_results(
            selected, group, sizes, keys, proposal, bucket.raw_gradient[:n_verts].clone(),
            updates_out, log_scales_slice.clone(), after, proposal_grad)
        # 返回完成项、能量（detach）和梯度有限性。
        return completed, after.detach(), bool(checks[-1])

    # 非图路径的批量前向/反向：拼接后一次网络前向，再用物理总能量反传。
    # 该函数可被 autograd 跟踪（没有 no_grad），由调用方决定是否 backward。
    def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        # 空 batch 直接返回。
        if not selected:
            return []

        # 拼接输入；pinned 为所有 episode 固定点掩码的拼接。
        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        pinned = torch.cat([e.solver.model.pinned for e in group])

        # 计算物理梯度（同时用于网络输入与日志/历史）。
        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        gradient, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current)
        # 把所有 episode 的图拼成块对角图。
        graph = join_graphs([e.solver.graph for e in group])
        # 每个 episode 的顶点数作为 segment 长度。
        lengths = torch.tensor(sizes).to(candidate.device, non_blocking=True)
        # 生成每个顶点的 episode 归属，供 packed 特征与网络使用。
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=candidate.device), lengths, output_size=len(candidate))
        # 拼接历史状态：last_gradient/last_update 为 [N,3]，log_scale 为 [B,1,3]。
        history = History(torch.cat([s.history.last_gradient[0] for s in states]),
                          torch.cat([s.history.last_update[0] for s in states]),
                          torch.cat([s.history.log_scale for s in states]))

        # 计算 [N,9] 特征与 raw_gradient [N,3]。
        features, raw_gradient = self.features(
            gradient=gradient, history=history, pinned=pinned,
            lengths=lengths, node_ids=node_ids)
        # 网络前向：updates [N,3]、log_scales [B,1,3]。
        updates, log_scales = self.forward(features, graph, history.log_scale, lengths, node_ids)
        # 候选位置 = 当前候选 + 学习器更新。
        proposal = candidate + updates
        # 固定点约束。
        if pins is not None:
            proposal[pins] = targets

        # 物理总能量（可微）与解析梯度；_TotalEnergy 让网络梯度经由 proposal 回传。
        after, proposal_grad = energy.total_energy(proposal, node_ids, inertial, current)
        # 有效性检查，口径与图路径一致。
        episode_ok = torch.isfinite(after) & _finite_proposals(proposal, lengths) & _valid_scales(log_scales)
        # 同步到 CPU 得到 bool 列表。
        flags = episode_ok.cpu().tolist()
        # 有无效 episode 时只对有效子集重跑，避免 NaN 样本影响梯度。
        if not all(flags):
            # Re-run only the finite subset as a clean batch; zeroing weights does not isolate NaN grads.
            valid_selected = [index for index, ok in zip(selected, flags) if ok]
            return self.iterate(episodes, valid_selected,
                                body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)

        # 构造 StepResult；updates 用 proposal-candidate（已施加 pinned 约束）。
        return _finalize_results(
            selected, group, sizes, keys, proposal, raw_gradient, proposal - candidate,
            log_scales, after, proposal_grad)


# 为新建或重置的 episode 准备一帧的批量初始状态。
# 主要工作：
#   1. 按 (garment, 是否有 pin) 分组，保证同组共享模型拓扑与接触过滤；材质与 dt 可因 episode 而异；
#   2. 批量查询人体接触与碰撞对；
#   3. 按半隐式欧拉/重力/自适应模式计算惯性位置与候选目标；
#   4. 施加固定点约束并写入 state；
#   5. 初始化历史、检测布料接触并缓存轨迹模板。
@torch.no_grad()
def prepare_batch(episodes):
    # 按共享模型的条件分组：同一 garment + 相同 pin 状态才能共用 Model/拓扑。
    groups = {}
    for episode in episodes:
        groups.setdefault((episode.sequence.garment, episode.solver.has_pins), []).append(episode)
    # 每组共用一个 solver 的配置（组内 solver 配置一致，仅 iterations 可能不同）。
    for group in groups.values():
        # 取组内共享的 solver（同组共享拓扑与 solver 配置，仅 iterations 可不同；材质和 dt 可因 episode 而异）。
        solver = group[0].solver
        # 堆叠当前位置与速度，形状 [B,N,3]。
        positions = torch.stack([e.state.positions for e in group])
        velocity = torch.stack([e.state.velocity for e in group])
        # 批量人体接触查询：用下一帧人体做 BVH，当前帧用于连续碰撞检测。
        contacts = query_body_batch([e.solver.body_query for e in group], positions,
                                    torch.stack([e.control.body_next for e in group]),
                                    torch.stack([e.control.body_current for e in group]))
        # 每个 episode 的时间步。
        timesteps = positions.new_tensor([e.solver.model.config.dt for e in group])[:, None, None]
        # 半隐式阻尼系数 exp(-damping_rate*dt)；damping_rate=0 时为 1。
        damping = positions.new_tensor([
            math.exp(-e.solver.model.config.damping_rate * e.solver.model.config.dt)
            if e.solver.model.config.damping_rate else 1.0
            for e in group
        ])[:, None, None]
        # 惯性位置 = 当前位置 + dt * 阻尼 * 速度。
        inertial = positions + timesteps * damping * velocity
        # 重力在一个时间步内产生的位移 g*dt^2（代码中通过 y 分量体现）。
        gravity_step = positions.new_tensor([
            e.solver.model.config.gravity * (e.solver.model.config.dt ** 2) for e in group
        ])[:, None]
        # 初始化模式：inertial/gravity/adaptive，决定初始候选目标。
        mode = solver.config.initialization
        # inertial 模式或重力为零：目标就是惯性位置。
        if mode == "inertial" or not bool((gravity_step != 0).any()):
            target = inertial
        # gravity 模式：惯性位置减去一个重力步长。
        elif mode == "gravity":
            target = inertial.clone()
            target[..., 1] -= gravity_step
        # adaptive 模式：只允许垂直速度变化带来的位移，且不超过重力步长。
        else:
            # 上一帧速度；首次推进时用当前速度。
            prev_vel = torch.stack([
                e.state.velocity if e.state.previous_velocity is None else e.state.previous_velocity
                for e in group
            ])
            # dy = clamp((v_prev_y - v_y)*dt, 0, g*dt^2)，即自适应重力修正。
            dy = torch.minimum(((prev_vel[..., 1] - velocity[..., 1]) * timesteps[..., 0]).clamp_min(0.0), gravity_step)
            target = inertial.clone()
            target[..., 1] -= dy
        # 有固定点时，把惯性位置与目标位置上的 pin 顶点都设为给定目标。
        if solver.has_pins:
            pin_targets = torch.stack([e.control.pin_targets for e in group])
            inertial[:, solver.pin_indices] = pin_targets
            if target is not inertial:
                target[:, solver.pin_indices] = pin_targets

        # 用目标位置作为布料接触检测的参考状态。
        reference = target.clone()
        # 批量检测布料自碰撞；query_radius 来自 solver 配置。
        pairs = detect_batch([e.solver.detector for e in group], reference, solver.config.query_radius)
        # 把结果写回每个 episode 的 state。
        for row, episode in enumerate(group):
            state = episode.state
            # 人体接触、惯性、候选目标与碰撞快照。
            state.body_contact = contacts[row]
            state.inertial = inertial[row]
            state.candidate = target[row]
            state.collision_snapshot = ContactSnapshot(reference[row], pairs[row])
            # 新 episode 的迭代计数从 0 开始。
            state.iteration = 0
            # 首次推进时初始化历史（全零梯度/更新与初始 log_scale）。
            if state.history is None:
                state.history = solver.network.initial_history(state.positions[None])
            # 缓存本帧静态轨迹模板，供内层迭代复用。
            cache_episode_trajectory(episode)
