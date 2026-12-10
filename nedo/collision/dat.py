# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

# Divide and Truncate（DAT）无穿透投影。
# 对每个接触对，先找一个分离平面把两类原语（顶点/三角形或两条边）分到两侧
# （divide），再沿顶点位移方向计算到达该平面的最大步长比例并截断（truncate），
# 最后用接触半径预算再限制一次，保证一步更新后不发生穿透。
# 本文件包含：包围盒扩张、逐对截断比例的原子 min 累积、以及最终位置应用。
from dataclasses import dataclass

import torch
import warp as wp

from ..state import ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .separators import ee_division_plane, plane_truncation_t, separation_eps, vt_division_plane

# 本模块 kernel 只用于推理/前向投影，关闭 Warp 反向传播。
wp.set_module_options({"enable_backward": False})


# division_plane 会把平面位置至少在两侧各留出 gap 的 5%；包围盒扩张时按
# 1/(1-0.05)≈1/0.94 的保守系数放大，确保被截断的顶点仍落在扩张盒内。
# Conservative slack for division_plane's 5% minimum ratio (1 / (1 - 0.05) ~= 1 / 0.94).
_MARGIN_SCALE = wp.constant(1.0 / 0.94)


# 投影结果：positions 为投影后的顶点位置；needs_refresh 是长度 1 或 2 的标记，
# [0] 表示几何变化较大需要重新检测，[1]（可选）表示被跟踪的刚体顶点发生移动。
@dataclass(frozen=True)
class Projection:
    positions: torch.Tensor
    needs_refresh: torch.Tensor


# 把 AABB 沿各轴扩张，覆盖本步位移与数值容差：
#   pad = (motion + 24*separation_eps(scale) + 0.01*extent) / 0.94 + 1e-5*scale
# 其中 scale 为坐标绝对值的最大量级（至少 1），extent 为原包围盒最大边长。
@wp.func
def _expand_box(lo: wp.vec3, hi: wp.vec3, motion: float):
    scale = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
    extent = wp.max(hi - lo)
    pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale
    p = wp.vec3(pad, pad, pad)
    return lo - p, hi + p


# 两个 AABB 在任一轴上严格分离时返回 True。
@wp.func
def _aabbs_separated(lo0: wp.vec3, hi0: wp.vec3, lo1: wp.vec3, hi1: wp.vec3) -> bool:
    return (hi0[0] < lo1[0] or hi1[0] < lo0[0]
            or hi0[1] < lo1[1] or hi1[1] < lo0[1]
            or hi0[2] < lo1[2] or hi1[2] < lo0[2])


# 计算顶点沿位移到达分割平面（法线 normal，经过点 plane）的截断比例 t；
# 若 t<1，用原子 min 合并到该顶点的 fractions 中
# （同一顶点可能被多个接触平面的分割面截断，取最严格者）。
@wp.func
def _clip_vertex(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                 gamma: float, eps: float, fractions: wp.array[float]):
    t = plane_truncation_t(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fractions, vertex, t)


# 为每个面和每条边计算扩张 AABB（基于 origin 位置与本步位移）。
# 一个 kernel 同时处理 face_bounds 与 edge_bounds：idx 落在对应长度内的部分各自计算。
@wp.kernel(module="unique", module_options={"enable_backward": False})
def _build_prim_bounds(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    face_bounds: wp.array2d[wp.vec3], edge_bounds: wp.array2d[wp.vec3],
):
    idx = wp.tid()
    if idx < face_bounds.shape[0]:
        # 面 AABB：三个顶点的包围盒按最大位移扩张。
        a, b, c = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        pa, pb, pc = origin[a], origin[b], origin[c]
        lo = wp.min(pa, wp.min(pb, pc))
        hi = wp.max(pa, wp.max(pb, pc))
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[a]),
                                wp.max(wp.length_sq(displacement[b]), wp.length_sq(displacement[c]))))
        blo, bhi = _expand_box(lo, hi, motion)
        face_bounds[idx, 0] = blo
        face_bounds[idx, 1] = bhi
    if idx < edge_bounds.shape[0]:
        # 边 AABB：两个端点的包围盒按最大位移扩张。
        ea, eb = edges[idx, 0], edges[idx, 1]
        epa, epb = origin[ea], origin[eb]
        lo = wp.min(epa, epb)
        hi = wp.max(epa, epb)
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[ea]), wp.length_sq(displacement[eb])))
        blo, bhi = _expand_box(lo, hi, motion)
        edge_bounds[idx, 0] = blo
        edge_bounds[idx, 1] = bhi


# VT 截断：遍历 VT 接触对，做 AABB 快速排除与全零位移跳过，
# 由 vt_division_plane 得到分离平面；若有效，则对顶点和三角形三个顶点
# 分别计算到达平面的截断比例（两侧法线符号相反）。
# 使用 grid-stride 循环，stride 由调用方按可用线程数决定。
@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 vert_bounds: wp.array2d[wp.vec3], face_bounds: wp.array2d[wp.vec3],
                 faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
                 pair_counts: wp.array[int], stride: int, gamma: float, fractions: wp.array[float]):
    # pair_counts 非空时，其第 0 项为本轮 VT 对数（可小于缓冲长度）。
    count = vertex_ids.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        # 扩张 AABB 仍无重叠时不可能穿透，直接跳过。
        if _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
            continue
        t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
        dv, dt0, dt1, dt2 = displacement[v], displacement[t0], displacement[t1], displacement[t2]
        # 该对四个顶点本步都没动，无需截断。
        if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
                and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
            continue
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        # 求分离平面；valid 为 False 表示找不到分隔方向。
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if valid:
            # 对点与三角形顶点分别截断：三角形侧法线取反。
            _clip_vertex(v, pv, dv, normal, plane, gamma, eps, fractions)
            _clip_vertex(t0, p0, dt0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t1, p1, dt1, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t2, p2, dt2, -normal, plane, gamma, eps, fractions)


# EE 截断：与 _vt_truncate 类似，对边-边接触对求分离平面并截断四条边的端点。
# pair_counts 的第 1 项为本轮 EE 对数。
@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 edge_bounds: wp.array2d[wp.vec3],
                 edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
                 pair_counts: wp.array[int], stride: int, gamma: float, fractions: wp.array[float]):
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    for pair in range(wp.tid(), count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        # 两扩张 AABB 分离则跳过。
        if _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
            continue
        a0, a1 = edges[ea, 0], edges[ea, 1]
        b0, b1 = edges[eb, 0], edges[eb, 1]
        da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
        # 四个端点均未移动则跳过。
        if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
                and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
            continue
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        # 求边-边分离平面；两边的顶点分别用相反法线截断。
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if valid:
            _clip_vertex(a0, pa0, da0, normal, plane, gamma, eps, fractions)
            _clip_vertex(a1, pa1, da1, normal, plane, gamma, eps, fractions)
            _clip_vertex(b0, pb0, db0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(b1, pb1, db1, -normal, plane, gamma, eps, fractions)


# 应用截断结果并做接触半径预算限制：
#   direction = displacement * fraction（沿本步位移方向的最大安全步长）；
#   再以 reference 为球心、radius 为半径做球面约束：若终点会越出球面，
#   求解 |offset + budget*direction| = radius 的非负根，得到 budget ∈ [0,1]。
# 最终位置 pos = current + direction*budget。
# 若球面预算把位移截断（budget<1）或最终位置偏离 reference 达到 refresh_radius，则标记 needs_refresh[0]；
# 若启用 moved_start>=0 且索引 i>=moved_start 的顶点位置改变，则标记 needs_refresh[1]。
@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _apply_truncation(
    reference: wp.array[wp.vec3], current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], fractions: wp.array[float], radius: float,
    positions: wp.array[wp.vec3],
    refresh_radius: float, moved_start: int, refresh: wp.array[wp.int32],
):
    # 逐顶点处理：point 为当前位置，direction 为按分离平面截断后的位移。
    i = wp.tid()
    point = current[i]
    direction = displacement[i] * fractions[i]
    # 以 reference 为球心、radius 为半径的二次方程：|offset + budget*direction|^2 = radius^2。
    offset = point - reference[i]
    a = wp.dot(direction, direction)
    b = 2.0 * wp.dot(offset, direction)
    c = wp.dot(offset, offset) - radius * radius
    budget = float(1.0)
    # 仅当终点越出球面且方向非零时才求根。
    if wp.length(offset + direction) > radius and a > 0.0:
        disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        # Avoid cancellation for small outward steps.
        # 数值稳定求根：b>=0 时用 -2c/(b+disc)，避免 -b+disc 的抵消。
        root = float(0.0)
        if b >= 0.0:
            root = -2.0 * c / wp.max(b + disc, 1.0e-30)
        else:
            root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
        budget = wp.clamp(root, 0.0, 1.0)
    # 写出最终位置，并根据是否截断/远离参考点设置刷新标记。
    pos = point + direction * budget
    positions[i] = pos
    if budget < 1.0 or wp.length(pos - reference[i]) >= refresh_radius:
        wp.atomic_max(refresh, 0, 1)
    # 可选：跟踪被指定区间（通常是刚体）的顶点位置是否改变，供联合求解器决定 refit。
    if moved_start >= 0 and i >= moved_start:
        if pos[0] != point[0] or pos[1] != point[1] or pos[2] != point[2]:
            wp.atomic_max(refresh, 1, 1)


# 初始化投影：计算每个顶点从 origin 到 proposed 的位移，按位移扩张顶点 AABB，
# 把截断比例初始化为 1，并在 i==0 时清零 refresh 标记（长度可能为 1 或 2）。
@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_projection(proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3],
                     displacement: wp.array[wp.vec3], vert_bounds: wp.array2d[wp.vec3],
                     fractions: wp.array[float], refresh: wp.array[wp.int32]):
    # 位移与 AABB：_expand_box 会覆盖本步位移与数值容差。
    i = wp.tid()
    p = origin[i]
    d = proposed[i] - p
    displacement[i] = d
    blo, bhi = _expand_box(p, p, wp.length(d))
    vert_bounds[i, 0] = blo
    vert_bounds[i, 1] = bhi
    fractions[i] = 1.0
    if i == 0:
        refresh[0] = 0
        if refresh.shape[0] > 1:
            refresh[1] = 0


# DAT 投影器。持有与模型同形的位移、AABB、截断比例缓冲，以及面和边索引。
# query_radius 是检测阶段使用的查询半径；radius 属性给出实际投影半径
# （gamma*query_radius/2），用于最后的位置预算限制。
class DAT:
    """Divide and Truncate (DAT) to guarantee intersection-free vertex updates."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85):
        wp.init()
        # max_blocks 设为 SM 数的 16 倍，供 grid-stride kernel 计算总线程数上限。
        self.launcher = KernelLauncher(max_blocks=wp.get_device(str(model.rest.device)).sm_count * 16)
        self.query_radius = query_radius
        self.gamma = gamma
        # 空 pair_counts 表示使用缓冲区中的全部 pair（不做计数截断）。
        self._empty_counts = model.rest.new_empty(0, dtype=torch.int32)
        self._faces_i32 = model.faces.to(torch.int32).contiguous()
        self._edges_i32 = model.edges.to(torch.int32).contiguous()
        self._empty_counts_wp = from_torch(self._empty_counts)
        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)

        # 以下缓冲在构造时一次分配；project 时重复使用，避免每步分配。
        num_verts = len(model.rest)
        self._displacement = model.rest.new_empty((num_verts, 3))
        self._vert_bounds = model.rest.new_empty((num_verts, 2, 3))
        self._fractions = model.rest.new_empty(num_verts)
        self._face_bounds = model.rest.new_empty((len(self._faces_i32), 2, 3))
        self._edge_bounds = model.rest.new_empty((len(self._edges_i32), 2, 3))
        self._empty_bounds = model.rest.new_empty((0, 2, 3))
        self._disp_wp = from_torch(self._displacement, dtype=wp.vec3)
        self._vert_bounds_wp = from_torch(self._vert_bounds, dtype=wp.vec3)
        self._fractions_wp = from_torch(self._fractions)
        self._face_bounds_wp = from_torch(self._face_bounds, dtype=wp.vec3)
        self._edge_bounds_wp = from_torch(self._edge_bounds, dtype=wp.vec3)
        self._empty_bounds_wp = from_torch(self._empty_bounds, dtype=wp.vec3)

    # 投影阶段允许的单步位移半径：比查询半径更保守（乘 gamma 再减半）。
    @property
    def radius(self):
        return self.gamma * self.query_radius * 0.5

    # 执行一次 DAT 投影。
    # 参数：
    #   snapshot         —— 接触参考位置与接触对（VT/EE）；
    #   proposed         —— 本步提议位置；
    #   current          —— 当前（投影前）位置；
    #   pair_counts      —— 可选 [vt_count, ee_count] 的 Warp 视图，用于限制实际处理的对数；
    #   track_moved_from —— >=0 时从该顶点索引起跟踪位置变化，写入 needs_refresh[1]。
    # 返回 Projection（投影后位置 + 刷新标记）。
    @torch.no_grad()
    def project(self, snapshot: ContactSnapshot, proposed: torch.Tensor, current: torch.Tensor,
                *, pair_counts=None, track_moved_from: int = -1) -> Projection:
        # 输出位置与 refresh 标记；track_moved_from>=0 时需要两个标记。
        positions = torch.empty_like(current, memory_format=torch.contiguous_format)
        refresh_len = 2 if track_moved_from >= 0 else 1
        refresh = torch.empty(refresh_len, device=current.device, dtype=torch.int32)

        origin_arg = (current, wp.vec3)
        counts_arg = self._empty_counts_wp if pair_counts is None else pair_counts

        pairs = snapshot.contacts
        vt_n = pairs.vertex_ids.numel()
        ee_n = pairs.edge_a.numel()

        # 所有 kernel 在 PyTorch 当前流对应的 Warp stream 上执行。
        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            # 1) 初始化位移、顶点 AABB、截断比例与刷新标记。
            self.launcher.launch(_init_projection, len(current), [
                (proposed, wp.vec3), origin_arg, self._disp_wp,
                self._vert_bounds_wp, self._fractions_wp, refresh])
            # 2) 只有存在接触对时才计算原语 AABB 并做截断。
            if vt_n or ee_n:
                # 仅对存在的接触类型计算对应原语的 AABB。
                nf = len(self._faces_i32) if vt_n else 0
                ne = len(self._edges_i32) if ee_n else 0
                fb_wp = self._face_bounds_wp if vt_n else self._empty_bounds_wp
                eb_wp = self._edge_bounds_wp if ee_n else self._empty_bounds_wp
                self.launcher.launch(_build_prim_bounds, max(nf, ne), inputs=[
                    origin_arg, self._disp_wp, self._faces_wp, self._edges_wp, fb_wp, eb_wp])
                # grid-stride 的总线程数上限；取 pair 数与线程数的较小者作为 grid 大小。
                max_threads = self.launcher.max_blocks * 256
                # VT 截断：逐对求分离平面并更新顶点 fractions。
                if vt_n:
                    stride = min(vt_n, max_threads) if max_threads else vt_n
                    self.launcher.launch(_vt_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, self._vert_bounds_wp, fb_wp, self._faces_wp,
                        pairs.vertex_ids, pairs.face_ids,
                        counts_arg, stride, self.gamma, self._fractions_wp])
                # EE 截断。
                if ee_n:
                    stride = min(ee_n, max_threads) if max_threads else ee_n
                    self.launcher.launch(_ee_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, eb_wp, self._edges_wp,
                        pairs.edge_a, pairs.edge_b,
                        counts_arg, stride, self.gamma, self._fractions_wp])
            # 3) 应用截断比例并进行接触半径预算限制，写出最终位置。
            self.launcher.launch(_apply_truncation, len(current), [
                (snapshot.reference, wp.vec3), origin_arg, self._disp_wp, self._fractions_wp,
                self.radius, (positions, wp.vec3), self.radius * (1 - 1e-6),
                track_moved_from, refresh])
        return Projection(positions, refresh)
