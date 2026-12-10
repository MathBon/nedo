# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

# 分离方向（separator）与 division plane 计算，供 DAT 的 divide 阶段使用。
# 给定两簇顶点及各自位移，先在候选轴集合上找一个把两簇严格分开的平面法线，
# 认证其 max-min 间隙 > 0；再用两侧沿法线的接近速度决定平面在间隙中的位置，
# 使运动更快的一侧获得更大空间。候选轴包括最近点方向、面法线及其与边的叉积、
# 端点-最近点连线等；所有轴都会尝试正反两个方向。
import warp as wp

from .body import triangle_closest_point

# 本模块 kernel 只做前向几何计算，关闭反向传播。
wp.set_module_options({"enable_backward": False})

_SMALL_LEN_EPS = wp.constant(1.0e-9)
SEPARATION_EPS = wp.constant(1.0e-6)
_FP32_EPS = wp.constant(1.1920929e-7)
# SEPARATION_EPS 为绝对最小间隙；ULP_FACTOR*_FP32_EPS*scale 提供随坐标量级的
# 相对容差；_SMALL_LEN_EPS 用于判定零长/退化向量（轴、边）。
# 它们共同避免在退化几何上产生方向不确定的分割平面。
ULP_FACTOR = wp.constant(4.0)


@wp.func
# 按坐标尺度计算间隙容差：max(1e-6, 4 * eps_float32 * scale)。
def separation_eps(scale: float):
    return wp.max(SEPARATION_EPS, ULP_FACTOR * _FP32_EPS * scale)


@wp.func
# 用候选法线 raw_n 认证两簇顶点是否可被分离平面分开。
# 归一化 n 后，以负簇第一个点为参考原点，计算正簇的最小投影 pos_min 与
# 负簇的最大投影 neg_max，gap = pos_min - neg_max。
# gap > 0 表示沿 n 存在严格分离。退化法线（长度 <= _SMALL_LEN_EPS）返回无效。
def _certify_separator(raw_n: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    # 法线过短：方向不可靠，判定无效。
    length = wp.length(raw_n)
    if length <= _SMALL_LEN_EPS:
        return False, wp.vec3(0.0), neg_verts[0], float(0.0)
    n = raw_n / length

    # 以负簇首点为参考原点；下面计算正簇沿 n 的最小投影。
    origin = neg_verts[0]
    pos_min = wp.dot(n, pos_verts[0] - origin)
    for i in range(1, pos_n):
        proj = wp.dot(n, pos_verts[i] - origin)
        if proj < pos_min:
            pos_min = proj

    # 负簇沿 n 的最大投影及其支撑点（作为分割平面的基准：plane = support + ratio*gap*n）。
    neg_support = neg_verts[0]
    neg_max = float(0.0)
    for i in range(1, neg_n):
        v = neg_verts[i]
        proj = wp.dot(n, v - origin)
        if proj > neg_max:
            neg_max = proj
            neg_support = v

    # 间隙为正才有效；n 指向正簇一侧。
    gap = pos_min - neg_max
    return gap > 0.0, n, neg_support, gap


@wp.func
# 候选轴方向未定，先试 raw 方向，失败再试反方向。
def _certify_unoriented(axis: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    valid, n, support, gap = _certify_separator(axis, pos_verts, pos_n, neg_verts, neg_n)
    if valid:
        return valid, n, support, gap
    return _certify_separator(-axis, pos_verts, pos_n, neg_verts, neg_n)


@wp.func
# 返回单位化叉积作为候选轴；任一向量退化（长度过小）或两者近似平行
# （叉积平方 <= 1e-8*|u|^2*|v|^2）时返回零向量，表示该轴不可用。
def _feature_cross(u: wp.vec3, v: wp.vec3):
    u2 = wp.length_sq(u)
    v2 = wp.length_sq(v)
    if u2 <= _SMALL_LEN_EPS * _SMALL_LEN_EPS or v2 <= _SMALL_LEN_EPS * _SMALL_LEN_EPS:
        return wp.vec3(0.0)
    c = wp.cross(u, v)
    c2 = wp.length_sq(c)
    if c2 <= 1.0e-8 * u2 * v2:
        return wp.vec3(0.0)
    return c / wp.sqrt(c2)


@wp.func
# 返回线段 ab 上距 p 最近的点；投影参数 clamp 到 [0,1]，退化线段返回 a。
# 根据 p 更靠近哪个端点选择参数化方向，减少数值误差。
def _closest_on_segment(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    d2 = wp.length_sq(d)
    if d2 <= _SMALL_LEN_EPS * _SMALL_LEN_EPS:
        return a
    if wp.length_sq(p - a) <= wp.length_sq(p - b):
        t = wp.clamp(wp.dot(p - a, d) / d2, 0.0, 1.0)
        return a + t * d
    t = wp.clamp(wp.dot(p - b, -d) / d2, 0.0, 1.0)
    return b - t * d


@wp.func
# 为点-三角形对寻找分离轴：
#   1) 以“点 - 三角形最近点”方向作为首选轴；
#   2) 若无效或间隙 < 2*eps，再枚举面法线以及面法线与三条边的叉积（共 4 个候选）；
#   3) 取间隙最大的有效轴。
# 返回 (best_n, best_support, best_gap)；找不到分离方向时 gap <= 0。
def vt_separator(v: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, eps: float):
    pv = wp.mat33(0.0)
    pv[0] = v
    tri = wp.mat33(0.0)
    tri[0] = a
    tri[1] = b
    tri[2] = c

    # 首选轴：点到三角形的最近点方向。
    closest, _ = triangle_closest_point(a, b, c, v)
    axis0 = v - closest
    valid, best_n, best_support, best_gap = _certify_unoriented(axis0, pv, 1, tri, 3)
    # 间隙足够大就直接采用；否则继续尝试其他轴。
    if valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not valid:
        best_n, best_support, best_gap = wp.vec3(0.0), a, float(0.0)

    # 面法线与“面法线×边方向”给出可能的边-点分离轴。
    face_n = _feature_cross(b - a, c - a)
    for i in range(4):
        axis = face_n
        if i == 1:
            axis = wp.cross(face_n, b - a)
        elif i == 2:
            axis = wp.cross(face_n, c - a)
        elif i == 3:
            axis = wp.cross(face_n, c - b)
        valid, n, support, gap = _certify_unoriented(axis, pv, 1, tri, 3)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap
    return best_n, best_support, best_gap


@wp.func
# 为边-边对寻找分离轴：
#   1) 以两条线段最近点连线为首选轴；
#   2) 枚举两方向叉积、四个端点到另一条线段的最近点连线、
#      以及最近点连线在两条边方向上的正交分量；
#   3) 取间隙最大的有效轴。
# 返回 (best_n, best_support, best_gap)；找不到时 gap <= 0。
def ee_separator(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3, eps: float = SEPARATION_EPS):
    ea = wp.mat33(0.0)
    ea[0] = a0
    ea[1] = a1
    eb = wp.mat33(0.0)
    eb[0] = b0
    eb[1] = b1

    da, db = a1 - a0, b1 - b0
    # st 为两线段最近点参数；axis0 为两条线段上最近点之差。
    st = wp.closest_point_edge_edge(a0, a1, b0, b1, _SMALL_LEN_EPS * _SMALL_LEN_EPS)
    axis0 = a0 + st[0] * da - b0 - st[1] * db

    # 首选轴认证；间隙足够大即可提前返回。
    best_valid, best_n, best_support, best_gap = _certify_unoriented(axis0, ea, 2, eb, 2)
    if best_valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not best_valid:
        best_gap = float(0.0)

    da2, db2 = wp.length_sq(da), wp.length_sq(db)
    cross_axis = _feature_cross(db, da)

    # 其他候选轴：叉积、端点-线段连线、最近点连线的正交分量。
    for i in range(1, 8):
        axis = cross_axis
        if i == 2:
            axis = a0 - _closest_on_segment(a0, b0, b1)
        elif i == 3:
            axis = a1 - _closest_on_segment(a1, b0, b1)
        elif i == 4:
            axis = _closest_on_segment(b0, a0, a1) - b0
        elif i == 5:
            axis = _closest_on_segment(b1, a0, a1) - b1
        elif i == 6:
            axis = wp.vec3(0.0)
            if da2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS:
                axis = axis0 - wp.dot(axis0, da) / da2 * da
        elif i == 7:
            axis = wp.vec3(0.0)
            if db2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS:
                axis = axis0 - wp.dot(axis0, db) / db2 * db

        valid, n, support, gap = _certify_unoriented(axis, ea, 2, eb, 2)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap

    return best_n, best_support, best_gap


@wp.func
# 在分离轴 n 上确定分割平面位置：平面经过 neg_support + ratio*gap*n。
# ratio 默认 0.5；间隙足够大时按两侧接近速度分配：
#   ratio = neg_approach / (pos_approach + neg_approach)
# 并 clamp 到 [lo, 1-lo]，lo = max(0.05, eps/gap)，避免平面贴近某一侧。
# 返回 (plane_point, ratio)。
def division_plane(n: wp.vec3, neg_support: wp.vec3, gap: float,
                   pos_approach: float, neg_approach: float, eps: float = SEPARATION_EPS):
    ratio = float(0.5)
    # 按接近速度给运动更快的一侧留出更多空间（负侧速度大 -> 平面更靠正侧）。
    if gap >= 2.0 * eps:
        total = pos_approach + neg_approach
        if total > 0.0:
            ratio = neg_approach / total
        lo = wp.max(0.05, eps / gap)
        ratio = wp.clamp(ratio, lo, 1.0 - lo)
    return neg_support + (ratio * gap) * n, ratio


@wp.func
# 计算顶点 v 沿位移 dv 到达平面（法线 n，经过点 d，最小间距 min_dist）的截断比例 t。
#   s0 = n·(v-d) - min_dist，s1 = s0 + n·dv；
#   - 起点已在负侧：若不再加深（s1>=s0）允许整步，否则完全截断；
#   - 起点在正侧且终点仍非负：允许整步；
#   - 否则按线性插值 s0/(s0-s1) 到达平面，再乘 gamma 保守收缩并 clamp 到 [0,1]。
def plane_truncation_t(v: wp.vec3, dv: wp.vec3, n: wp.vec3, d: wp.vec3,
                       gamma: float, min_dist: float = 0.0):
    s0 = wp.dot(n, v - d) - min_dist
    s1 = s0 + wp.dot(n, dv)
    if s0 < 0.0:
        if s1 >= s0:
            return 1.0
        return 0.0
    if s1 >= 0.0:
        return 1.0
    return wp.clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0)


@wp.func
# 按该对四个顶点的最大坐标绝对值计算分离容差（尺度至少取 1）。
def _pair_eps(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    first = wp.max(wp.max(wp.abs(a)), wp.max(wp.abs(b)))
    second = wp.max(wp.max(wp.abs(c)), wp.max(wp.abs(d)))
    return separation_eps(wp.max(1.0, wp.max(first, second)))


@wp.func
# 点-三角形对的 division plane。
# 先求分离轴与间隙；gap<=0 返回无效。然后计算点沿 n 的接近速度与三角形三个
# 顶点沿 n 的最大接近速度，用 division_plane 得到平面点。返回 (valid,n,plane,eps)。
def vt_division_plane(v: wp.vec3, dv: wp.vec3, t0: wp.vec3, dt0: wp.vec3,
                      t1: wp.vec3, dt1: wp.vec3, t2: wp.vec3, dt2: wp.vec3):
    eps = _pair_eps(v, t0, t1, t2)
    # 分离轴认证；找不到正间隙就无法分割。
    n, support, gap = vt_separator(v, t0, t1, t2, eps)
    if gap <= 0.0:
        return False, wp.vec3(0.0), v, eps
    # 接近速度只取朝向对方的分量（点：-n·dv；三角形：n·dti 的最大值）。
    v_approach = wp.max(-wp.dot(n, dv), 0.0)
    t_approach = wp.max(wp.vec4(wp.dot(n, dt0), wp.dot(n, dt1), wp.dot(n, dt2), 0.0))
    plane, _ = division_plane(n, support, gap, v_approach, t_approach, eps)
    return True, n, plane, eps


@wp.func
# 边-边对的 division plane。流程同 vt_division_plane：
# a_approach 为边 A 端点沿 -n 的最大接近速度，b_approach 为边 B 沿 +n 的最大值。
def ee_division_plane(a0: wp.vec3, da0: wp.vec3, a1: wp.vec3, da1: wp.vec3,
                      b0: wp.vec3, db0: wp.vec3, b1: wp.vec3, db1: wp.vec3):
    eps = _pair_eps(a0, a1, b0, b1)
    # 分离轴认证。
    n, support, gap = ee_separator(a0, a1, b0, b1, eps)
    if gap <= 0.0:
        return False, wp.vec3(0.0), a0, eps
    # 两边的接近速度。
    a_approach = wp.max(wp.vec3(-wp.dot(n, da0), -wp.dot(n, da1), 0.0))
    b_approach = wp.max(wp.vec3(wp.dot(n, db0), wp.dot(n, db1), 0.0))
    plane, _ = division_plane(n, support, gap, a_approach, b_approach, eps)
    return True, n, plane, eps
