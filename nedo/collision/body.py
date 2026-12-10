# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

# 本模块实现候选点对刚体三角网格的最近点与带符号距离查询。
# 基本流程：用 wp.Mesh 为刚体表面建立 BVH，再在 Warp kernel 中调用
# wp.mesh_query_point_sign_parity 找到最近面；接触点用 next 顶点位置和重心坐标
# 插值，接触点运动量由 current->next 的位移按重心加权得到。
# BodyContactQuery 支持把网格按连通分量拆分、分别建立 BVH，从而对多部件刚体
# 做按分量的查询与 AABB 剔除。输出结构对应 nedo.state.BodyContact / ContactPlanes。
import torch
import warp as wp
from trimesh.geometry import faces_to_edges
from trimesh.graph import connected_component_labels

from ..state import BodyContact, ContactPlanes
from ..warp_utils import KernelLauncher, device_from_torch, from_torch, warp_stream

# 本模块 kernel 只做前向几何查询，关闭 Warp 反向传播以减小开销。
wp.set_module_options({"enable_backward": False})


# 计算点 p 到三角形 (a,b,c) 的最近点及其重心坐标 (u,v,w)。
# 返回值满足 closest = u*a + v*b + w*c 且 u+v+w=1。
# 先尝试把 p 投影到三角形内部；失败则退化为三条边上的最近点。
@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    ab = b - a
    ac = c - a
    normal = wp.cross(ab, ac)
    area_sq = wp.length_sq(normal)
    # 非退化三角形：用叉积在该平面内的分量求重心坐标。
    # v 对应 ab 方向、w 对应 ac 方向；三者均非负说明投影落在三角形内部。
    if area_sq > 0.0:
        v = wp.dot(wp.cross(p - a, ac), normal) / area_sq
        w = wp.dot(wp.cross(ab, p - a), normal) / area_sq
        u = 1.0 - v - w
        if wp.min(wp.vec3(u, v, w)) >= 0.0:
            return a + v * ab + w * ac, wp.vec3(u, v, w)

    # 内部投影失败（退化三角形或投影在边外）：遍历三条边求最近点，
    # 取距离最小者并记录对应的重心坐标。
    vertices = wp.matrix_from_rows(a, b, c)
    closest = a
    bary = wp.vec3(1.0, 0.0, 0.0)
    best = wp.length_sq(p - a)
    for i in range(3):
        j = (i + 1) % 3
        edge = vertices[j] - vertices[i]
        length_sq = wp.length_sq(edge)
        if length_sq > 0.0:
            t = wp.clamp(wp.dot(p - vertices[i], edge) / length_sq, 0.0, 1.0)
            point = vertices[i] + t * edge
            distance = wp.length_sq(p - point)
            if distance < best:
                best = distance
                closest = point
                bary = wp.vec3(0.0)
                bary[i] = 1.0 - t
                bary[j] = t
    return closest, bary


# 把三角面按连通分量分组。
# trimesh 的 connected_component_labels 在“面边图”的顶点上计算标签，
# 这里再用每个面首个顶点的标签给面归类。
# 只有一个连通分量时返回只含原 faces 的单元素列表；否则返回按分量拆分的 faces 列表。
def _components(faces):
    triangles = faces.detach().cpu().numpy()
    vertex_labels = connected_component_labels(faces_to_edges(triangles))
    groups = {}
    for index, label in enumerate(vertex_labels[triangles[:, 0]]):
        groups.setdefault(label, []).append(index)
    if len(groups) == 1:
        return [faces]
    return [torch.as_tensor(triangles[indices], device=faces.device) for indices in groups.values()]


# Warp 结构体：把一个连通分量的 BVH 句柄 mesh 与该分量的三角面索引打包，
# 便于以 wp.array[BodyShape] 的形式一次传给多分量 kernel。
@wp.struct
class BodyShape:
    mesh: wp.uint64
    faces: wp.array2d[wp.int32]


# AABB 粗剔除：点超出分量包围盒 lo/hi 外扩 radius 的范围时返回 True。
# radius <= 0 或未提供包围盒（lo 第一维为 0）时不做剔除。
@wp.func
def _outside_bounds(point: wp.vec3, lo: wp.array2d[float], hi: wp.array2d[float],
                    comp: int, radius: float) -> bool:
    if radius <= 0.0 or lo.shape[0] == 0:
        return False
    return (point[0] < lo[comp, 0] - radius or point[0] > hi[comp, 0] + radius
            or point[1] < lo[comp, 1] - radius or point[1] > hi[comp, 1] + radius
            or point[2] < lo[comp, 2] - radius or point[2] > hi[comp, 2] + radius)


# 把每个分量的 AABB 复位为 (+1e30, -1e30)（数值哨兵，等同无穷大），供后续 atomic_min/atomic_max 累积。
@wp.kernel
def _reset_bounds(lo: wp.array2d[float], hi: wp.array2d[float]):
    c = wp.tid()
    for axis in range(3):
        lo[c, axis] = 1.0e30
        hi[c, axis] = -1.0e30


# 逐个顶点累积分量 AABB：body[vert_ids[i]] 属于分量 comp_ids[i]，
# 对三个轴分别做原子 min/max。
@wp.kernel
def _accumulate_bounds(body: wp.array[wp.vec3], vert_ids: wp.array[wp.int32],
                       comp_ids: wp.array[wp.int32],
                       lo: wp.array2d[float], hi: wp.array2d[float]):
    i = wp.tid()
    p = body[vert_ids[i]]
    c = comp_ids[i]
    for axis in range(3):
        wp.atomic_min(lo, c, axis, p[axis])
        wp.atomic_max(hi, c, axis, p[axis])


# 在 BVH 网格上查询点 point 的带符号最近点，返回六元组：
#   closest —— 用 next 顶点按命中面重心坐标插值出的接触点（跟随当前形变）；
#   motion  —— 该接触点从 current 到 next 的位移（按重心坐标加权）；
#   face    —— 命中的三角面索引，未命中为 -1；
#   bary    —— 命中面的重心坐标 (u,v,w)；
#   normal  —— 接触法线（point-closest 方向乘 parity 符号；距离过小时用面法线）；
#   gap     —— 带符号距离 sign * |point-closest|。
# max_dist 为 BVH 查询的最大半径。未命中时返回哨兵点、face=-1、normal=+y、gap=max_dist。
@wp.func
def contact_point(point: wp.vec3, current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                  faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float):
    # parity 查询给出最近面、重心坐标与内外侧符号（result.sign）。
    result = wp.mesh_query_point_sign_parity(mesh, point, max_dist)
    if not result.result:
        # 未命中：用一个远离原点的哨兵点表示“无接触”，避免下游把原点当成接触点。
        up = wp.vec3(0.0, 1.0, 0.0)
        return point - 1.0e8 * up, wp.vec3(0.0), wp.int64(-1), wp.vec3(0.0), up, max_dist
    face = result.face
    a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
    pa, pb, pc = next[a], next[b], next[c]
    u, v = result.u, result.v
    w = 1.0 - u - v
    closest = u * pa + v * pb + w * pc
    relative = point - closest
    length = wp.length(relative)
    # 距离足够大时用实际方向；否则（点几乎落在面上）退回三角形法线作为方向。
    if length > 1.0e-7:
        normal = result.sign * (relative / length)
    else:
        normal = wp.normalize(wp.cross(pb - pa, pc - pa))
    motion = (pa - current[a]) * u + (pb - current[b]) * v + (pc - current[c]) * w
    return closest, motion, wp.int64(face), wp.vec3(u, v, w), normal, result.sign * length


# 利用上一帧命中面做搜索半径 hint：若缓存面有效，先算 point 到该三角形的距离，
# 把 BVH 查询半径收紧到略大于该距离（1.001 倍 + 1e-4 余量），减少查询开销。
# 无缓存或缓存越界时返回原始 max_dist。
@wp.func
def _tighten_radius(point: wp.vec3, next: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                    prev_face: wp.int32, max_dist: float):
    if prev_face >= 0 and prev_face < faces.shape[0]:
        pa = next[faces[prev_face, 0]]
        pb = next[faces[prev_face, 1]]
        pc = next[faces[prev_face, 2]]
        cl, _ = triangle_closest_point(pa, pb, pc, point)
        d_hint = wp.length(point - cl)
        return wp.min(max_dist, d_hint * 1.001 + 1.0e-4)
    return max_dist


# 单分量路径的接触 kernel（带 AABB 剔除与可选 prev_face 缓存）。
# 只输出 points/motion/normals；被剔除或未命中的点写入远离原点的哨兵值。
@wp.kernel
def _closest_planes(candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                    faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float,
                    bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
                    prev_faces: wp.array[wp.int32],
                    points: wp.array[wp.vec3], motion: wp.array[wp.vec3], normals: wp.array[wp.vec3]):
    i = wp.tid()
    pt = candidate[i]
    # AABB 剔除：点离该分量太远时直接写哨兵值，跳过 BVH 查询。
    if _outside_bounds(pt, bounds_lo, bounds_hi, 0, cull_radius):
        up = wp.vec3(0.0, 1.0, 0.0)
        points[i] = pt - 1.0e8 * up
        motion[i] = wp.vec3(0.0)
        normals[i] = up
        return
    search_r = max_dist
    # 若提供了非空的 prev_faces 缓存，则用上一帧命中面收紧搜索半径。
    has_cache = prev_faces.shape[0] > 0
    if has_cache:
        search_r = _tighten_radius(pt, next, faces, prev_faces[i], max_dist)
    p, d, face, _weights, n, _gap = contact_point(pt, current, next, faces, mesh, search_r)
    if has_cache:
        prev_faces[i] = wp.int32(face)
    points[i] = p
    motion[i] = d
    normals[i] = n


# 单分量完整输出 kernel：不做粗剔除、不用缓存，逐点输出
# points/motion/面 id/重心坐标/法线/带符号间隙。
@wp.kernel
def _closest(candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
             faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float,
             points: wp.array[wp.vec3], motion: wp.array[wp.vec3], ids: wp.array[wp.int64],
             bary: wp.array[wp.vec3], normals: wp.array[wp.vec3], clearance: wp.array[float]):
    i = wp.tid()
    p, d, face, weights, n, gap = contact_point(candidate[i], current, next, faces, mesh, max_dist)
    points[i] = p
    motion[i] = d
    ids[i] = face
    bary[i] = weights
    normals[i] = n
    clearance[i] = gap


# 多分量路径 kernel：grid 维度为 (batch_rows, n_points, n_components)，
# 即每个候选点对每个刚体分量分别查询一次。
# shapes 按行优先排列：第 row 行的第 component 个分量位于
# shapes[row * shape_count + component]。同样支持 AABB 剔除与 prev_faces 缓存，
# 每个分量输出自己的接触点、运动量与法线。
@wp.kernel
def _component_contacts(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3],
                        next: wp.array2d[wp.vec3], shapes: wp.array[BodyShape], shape_count: int, max_dist: float,
                        bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
                        prev_faces: wp.array3d[wp.int32],
                        points: wp.array3d[wp.vec3], motion: wp.array3d[wp.vec3],
                        normals: wp.array3d[wp.vec3]):
    row, i, component = wp.tid()
    pt = candidate[row, i]
    if _outside_bounds(pt, bounds_lo, bounds_hi, component, cull_radius):
        up = wp.vec3(0.0, 1.0, 0.0)
        points[row, i, component] = pt - 1.0e8 * up
        motion[row, i, component] = wp.vec3(0.0)
        normals[row, i, component] = up
        return
    shape = shapes[row * shape_count + component]
    search_r = max_dist
    has_cache = prev_faces.shape[0] > 0
    if has_cache:
        search_r = _tighten_radius(pt, next[row], shape.faces, prev_faces[row, i, component], max_dist)
    p, d, face, _weights, n, _gap = contact_point(pt, current[row], next[row],
                                                  shape.faces, shape.mesh, search_r)
    if has_cache:
        prev_faces[row, i, component] = wp.int32(face)
    points[row, i, component] = p
    motion[row, i, component] = d
    normals[row, i, component] = n


# 按 candidate 形状分配接触输出张量并转换成 Warp 数组。
# 返回 (torch 张量元组, warp 数组列表)，顺序为：
# points, motion, ids, bary, normals, clearance。
# 其中 points/motion/bary/normals 与 candidate 同形；ids/clearance 为 candidate.shape[:-1]，ids 为 int64。
def allocate_contact_outputs(candidate):
    points = torch.empty_like(candidate)
    motion = torch.empty_like(candidate)
    bary = torch.empty_like(candidate)
    normals = torch.empty_like(candidate)
    ids = torch.empty(candidate.shape[:-1], dtype=torch.int64, device=candidate.device)
    clearance = candidate.new_empty(candidate.shape[:-1])
    tensors = (points, motion, ids, bary, normals, clearance)
    arrays = [
        from_torch(points, dtype=wp.vec3),
        from_torch(motion, dtype=wp.vec3),
        from_torch(ids),
        from_torch(bary, dtype=wp.vec3),
        from_torch(normals, dtype=wp.vec3),
        from_torch(clearance),
    ]
    return tensors, arrays


# 批量多分量最近点查询。
# 参数：
#   candidate    —— (..., 3) 待查询点；
#   body_next    —— 刚体顶点在目标位置；
#   body_current —— 刚体顶点在当前（上一步）位置，用于计算接触点运动；
#   shapes       —— 打包好的 BodyShape 数组（每行 shape_count 个分量）；
#   shape_count  —— 每个 batch 行的分量数；
#   max_dist     —— BVH 查询半径；
#   outputs      —— 可选三元输出 (points, motion, normals)，形状 (..., shape_count, 3)；
#   prev_faces   —— 可选上一帧命中面缓存，2D 会自动升为 3D；
#   bounds       —— 可选 (lo, hi) 分量 AABB Warp 数组；缺省用空数组关闭剔除；
#   cull_radius  —— AABB 外扩半径，0 表示不剔除；
#   launcher     —— 可选 KernelLauncher，用于复用 launch 描述符。
# 返回 outputs（三个张量）。
def query_components(candidate, body_next, body_current, shapes, shape_count, max_dist=1.0e8, *,
                     outputs=None, prev_faces=None, bounds=None, cull_radius=0.0, launcher=None):
    # 缺省输出缓冲：形状 (batch, n_points, shape_count, 3)。
    if outputs is None:
        outputs = [candidate.new_empty((*candidate.shape[:2], shape_count, 3)) for _ in range(3)]
    # 缓存归一化：未提供时用空张量（关闭缓存）；2D 缓存补一个 batch 维。
    if prev_faces is None:
        prev_faces = candidate.new_empty((0, 0, 0), dtype=torch.int32)
    elif prev_faces.ndim == 2:
        prev_faces = prev_faces[None]
    # 未提供 AABB 时用空数组，kernel 中会直接跳过剔除。
    if bounds is None:
        empty_bounds = candidate.new_empty((0, 3))
        lo_wp = from_torch(empty_bounds)
        hi_wp = lo_wp
    else:
        lo_wp, hi_wp = bounds
    dim = (*candidate.shape[:2], shape_count)
    dev = device_from_torch(candidate.device)
    # 两条启动路径：直接 wp.launch，或通过 KernelLauncher 复用已缓存的 launch 描述符。
    if launcher is None:
        args = [
            from_torch(candidate, dtype=wp.vec3),
            from_torch(body_current, dtype=wp.vec3),
            from_torch(body_next, dtype=wp.vec3),
            shapes,
            shape_count,
            float(max_dist),
            lo_wp,
            hi_wp,
            float(cull_radius),
            from_torch(prev_faces),
            from_torch(outputs[0], dtype=wp.vec3),
            from_torch(outputs[1], dtype=wp.vec3),
            from_torch(outputs[2], dtype=wp.vec3),
        ]
        wp.launch(_component_contacts, dim, inputs=args, device=dev)
    else:
        args = [
            (candidate, wp.vec3),
            (body_current, wp.vec3),
            (body_next, wp.vec3),
            shapes,
            shape_count,
            float(max_dist),
            lo_wp,
            hi_wp,
            float(cull_radius),
            prev_faces,
            (outputs[0], wp.vec3),
            (outputs[1], wp.vec3),
            (outputs[2], wp.vec3),
        ]
        launcher.launch(_component_contacts, dim, inputs=args, device=dev)
    return outputs


# 对单个刚体网格（可含多个连通分量）的最近点/带符号距离查询封装。
# 构造时预先算好面索引、连通分量与各分量顶点 id；refit/query 时更新顶点位置。
# 单分量查询使用合并 BVH；多分量查询会为每个分量建 BVH。query() 不做 AABB 剔除；query_into() 内部始终绑定分量 AABB，仅当 cull_radius > 0 时实际剔除。
# 顶点数据通过 self.points 原地更新，便于复用与 CUDA Graph。
class BodyContactQuery:
    """Closest-point signed-distance queries against a (possibly multi-component) collider mesh."""

    def __init__(self, faces):
        wp.init()
        device = faces.device
        # int32 连续的 face 副本：Warp kernel 只接受 int32 索引。
        self.faces = faces.to(dtype=torch.int32).contiguous().clone()
        # 面索引的 Warp 视图，供 _closest_planes 使用。
        self._faces_wp = from_torch(self.faces)
        self.launcher = KernelLauncher()
        # 展平的一维面索引，用于 wp.Mesh 构造与 refit（所有分量共享顶点数组）。
        self.indices = self.faces.flatten().contiguous()
        # 按连通分量拆分的面集合（列表，元素是 (n_faces, 3) 张量）。
        self.components = _components(self.faces)
        # 每个分量的展平面索引，用于建立独立 BVH。
        self.component_indices = [part.flatten().contiguous() for part in self.components]
        self.component_meshes = []
        self.shapes = []
        self.shape_array = None
        self.mesh = None
        self.points = None
        self._refit_streams = None
        self._refit_start = None
        self._refit_done = None
        self._empty_prev_faces = faces.new_empty(0, dtype=torch.int32)
        self._empty_prev_faces_3d = faces.new_empty((0, 0, 0), dtype=torch.int32)

        # 为每个分量收集去重后的顶点 id，并生成对应分量编号，
        # 供 _accumulate_bounds 用原子操作累积各分量 AABB。
        comp_verts = []
        comp_ids = []
        for idx, part in enumerate(self.components):
            verts = part.unique().to(torch.int32)
            comp_verts.append(verts)
            comp_ids.append(torch.full_like(verts, idx))
        self._comp_verts = torch.cat(comp_verts).contiguous()
        self._comp_ids = torch.cat(comp_ids).contiguous()
        # 每个分量的 AABB（运行时由 _update_bounds 刷新）。
        self._bounds_lo = torch.empty((len(self.components), 3), dtype=torch.float32, device=device)
        self._bounds_hi = torch.empty((len(self.components), 3), dtype=torch.float32, device=device)
        self._comp_verts_wp = from_torch(self._comp_verts)
        self._comp_ids_wp = from_torch(self._comp_ids)
        self._bounds_lo_wp = from_torch(self._bounds_lo)
        self._bounds_hi_wp = from_torch(self._bounds_hi)

    # 重新计算所有分量的 AABB：先复位为 ±1e30（数值哨兵，等同无穷大），再对分量内每个顶点做原子 min/max。
    def _update_bounds(self, points_wp, device):
        self.launcher.launch(_reset_bounds, len(self.components),
                             inputs=[self._bounds_lo_wp, self._bounds_hi_wp], device=device)
        self.launcher.launch(_accumulate_bounds, len(self._comp_verts),
                             inputs=[points_wp, self._comp_verts_wp, self._comp_ids_wp,
                                     self._bounds_lo_wp, self._bounds_hi_wp], device=device)

    # 刷新每个分量 BVH 的顶点位置。
    # 分量少于 4 个或不在 CUDA 上时顺序 refit；否则用最多 8 条 Warp stream
    # 并行 refit（分量按 k::n_streams 轮转分配），并用事件与主流同步。
    def _refit_components(self, dev):
        meshes = self.component_meshes
        if len(meshes) < 4 or not dev.is_cuda:
            for mesh in meshes:
                mesh.refit()
            return
        if self._refit_streams is None:
            n_streams = min(len(meshes), 8)
            self._refit_streams = [wp.Stream(dev) for _ in range(n_streams)]
            self._refit_start = wp.Event(dev)
            self._refit_done = [wp.Event(dev) for _ in range(n_streams)]
        main_stream = wp.get_stream(dev)
        main_stream.record_event(self._refit_start)
        n_streams = len(self._refit_streams)
        for k, stream in enumerate(self._refit_streams):
            stream.wait_event(self._refit_start)
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                for mesh in meshes[k::n_streams]:
                    mesh.refit()
            stream.record_event(self._refit_done[k])
        for event in self._refit_done:
            main_stream.wait_event(event)

    # 清空缓存 BVH（保留预先算好的面分量），下次 refit 会重新构建 mesh。
    def reset_mesh(self):
        """Drop cached BVH meshes while preserving precomputed face components."""
        self.points = None
        self.mesh = None
        self.component_meshes.clear()
        self.shapes.clear()
        self.shape_array = None

    # 更新网格顶点位置并（按需）重建/刷新 BVH 与分量 AABB。
    # 参数：
    #   body          —— 刚体顶点位置 (n, 3)；
    #   merged        —— 是否构建/刷新合并 BVH（单分量时总是构建）；
    #   update_bounds —— 是否刷新分量 AABB。
    # 返回值：合并 mesh 的 Warp id；没有合并 mesh 时返回 None。
    # 首次调用分配 self.points 并新建 wp.Mesh；之后原地 copy_ 并 refit。
    def refit(self, body, *, merged=True, update_bounds=True):
        dev = wp.device_from_torch(body.device)
        # 首次调用：建立顶点副本与（合并/分量的）BVH。
        if self.points is None:
            self.points = body.contiguous().clone()
            points_wp = from_torch(self.points, dtype=wp.vec3)
            if merged or len(self.components) == 1:
                self.mesh = wp.Mesh(points=points_wp, indices=from_torch(self.indices))
            if len(self.components) > 1:
                for comp_faces, indices in zip(self.components, self.component_indices):
                    mesh = wp.Mesh(points=points_wp, indices=from_torch(indices))
                    self.component_meshes.append(mesh)
                    shape = BodyShape()
                    shape.mesh = mesh.id
                    shape.faces = from_torch(comp_faces)
                    self.shapes.append(shape)
                self.shape_array = wp.array(self.shapes, dtype=BodyShape, device=dev)
        # 后续调用：原地更新顶点，再 refit 已有 BVH（分量可并行）。
        else:
            self.points.copy_(body)
            points_wp = from_torch(self.points, dtype=wp.vec3)
            if merged:
                if self.mesh is None:
                    self.mesh = wp.Mesh(points=points_wp, indices=from_torch(self.indices))
                else:
                    self.mesh.refit()
            self._refit_components(dev)
        if update_bounds:
            self._update_bounds(points_wp, dev)
        return self.mesh.id if self.mesh is not None else None

    # 为 n 个候选点、每个分量分配一组 ContactPlanes，形状 (n, components, 3)。
    def allocate_planes(self, n, device) -> ContactPlanes:
        shape = (n, len(self.components), 3)
        return ContactPlanes(
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
        )

    # 对 candidate 做最近点查询。
    # 未给 body_current 时以 body_next 代替。流程：refit 合并 BVH -> 分配输出 ->
    # 启动 _closest kernel。单分量直接返回 BodyContact.single；多分量再运行
    # query_components，把分量结果作为 collision_* 字段。
    @torch.no_grad()
    def query(self, candidate, body_next, body_current=None, *, max_dist=1.0e8):
        # 没有当前步位置时只用目标位置，接触点运动量为 0。
        if body_current is None:
            body_current = body_next
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            mesh = self.refit(body_next, merged=True)
            tensors, outputs = allocate_contact_outputs(candidate)
            wp.launch(_closest, len(candidate), inputs=[
                from_torch(candidate, dtype=wp.vec3), from_torch(body_current, dtype=wp.vec3),
                from_torch(body_next, dtype=wp.vec3), from_torch(self.faces), wp.uint64(mesh), float(max_dist)],
                outputs=outputs, device=wp.device_from_torch(candidate.device))
            # 单分量：collision_* 直接复用同一组查询结果。
            if len(self.components) == 1:
                return BodyContact.single(*tensors)
            # 多分量：分别查询每个分量，得到 (n, components, 3) 的 collision 字段。
            collisions = query_components(candidate[None], body_next[None], body_current[None],
                                          self.shape_array, len(self.components), max_dist)
        return BodyContact(*tensors, *(tensor[0] for tensor in collisions))

    # 把查询结果直接写入调用方的 ContactPlanes（target），支持 prev_faces 缓存与 AABB 剔除。
    # 参数：
    #   candidate    —— 待查询点 (n, 3)；
    #   body_next    —— 目标位置顶点；
    #   body_current —— 当前步位置顶点；
    #   target       —— ContactPlanes：单分量字段形状 (n, 1, 3)（squeeze(1) 写入）；多分量为 (n, c, 3)（加 batch 维写入）；
    #   max_dist     —— BVH 查询半径；
    #   cull_radius  —— AABB 剔除半径，0 时若 max_dist < 1e7 则取 max_dist；
    #   prev_faces   —— 上一帧命中面缓存（单/多分量形状不同）；
    #   refit        —— False 且已有缓存时跳过 BVH refit。
    # 返回 None（原地写 target）。
    @torch.no_grad()
    def query_into(self, candidate, body_next, body_current, target, *,
                   max_dist=1.0e8, cull_radius=0.0, prev_faces=None, refit=True):
        # 默认用查询半径作为剔除半径（仅当 max_dist < 1e7，即非默认的 1e8 哨兵值）。
        if cull_radius == 0.0 and max_dist < 1.0e7:
            cull_radius = max_dist
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            # 需要时刷新 BVH；多分量查询走独立分量路径。
            if refit or self.points is None:
                self.refit(body_next, merged=len(self.components) == 1)
            # 单分量：直接启动 _closest_planes，输出写入 target 的 squeeze 视图。
            if len(self.components) == 1:
                pf = self._empty_prev_faces if prev_faces is None else prev_faces
                self.launcher.launch(_closest_planes, len(candidate), inputs=[
                    (candidate, wp.vec3),
                    (body_current, wp.vec3),
                    (body_next, wp.vec3),
                    self._faces_wp,
                    wp.uint64(self.mesh.id),
                    float(max_dist),
                    self._bounds_lo_wp,
                    self._bounds_hi_wp,
                    float(cull_radius),
                    pf,
                    (target.collision_points.squeeze(1), wp.vec3),
                    (target.collision_displacement.squeeze(1), wp.vec3),
                    (target.collision_normals.squeeze(1), wp.vec3),
                ], device=device_from_torch(candidate.device))
            # 多分量：走 query_components，输出张量按分量组织。
            else:
                pf = self._empty_prev_faces_3d if prev_faces is None else prev_faces
                query_components(
                    candidate[None], body_next[None], body_current[None],
                    self.shape_array, len(self.components), max_dist,
                    outputs=(target.collision_points[None], target.collision_displacement[None],
                             target.collision_normals[None]),
                    prev_faces=pf,
                    bounds=(self._bounds_lo_wp, self._bounds_hi_wp),
                    cull_radius=cull_radius,
                    launcher=self.launcher,
                )
