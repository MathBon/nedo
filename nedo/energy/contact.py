# 布料与刚体之间的交叉接触（cross contact）能量与解析梯度。
# 与 kernels.py 中的“布料自接触”不同，这里的接触对来自 joint body 的跨集合接触检测（BodyDAT.detect）：
# 包含刚体顶点-布料三角形、布料边-刚体边两类配对面；
# 还包含跨集合 bucket 分区与漂移统计辅助函数。
# contact_potential/friction_work 是共用的接触/摩擦本构；
# _cross_contact_pair 计算单个配对面的能量与广义力；
# cross_contact 是 Python 入口，按 gradient 标志选择梯度或标量能量 kernel。
import torch
import warp as wp

from ..collision.body import triangle_closest_point
from ..warp_utils import warp_stream

# Warp 自动微分关闭：梯度由下面的解析公式给出。
wp.set_module_options({"enable_backward": False})


# 重置交叉接触漂移统计缓冲：d2 最大值与 x/y/z 位移包围盒（有序 int 编码）。
@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    if (tid == 0) {
        stats.data[0] = 0;          // d_max_sq_ord
        stats.data[1] = 0x7FFFFFFF; // lo_x_ord
        stats.data[2] = 0x7FFFFFFF; // lo_y_ord
        stats.data[3] = 0x7FFFFFFF; // lo_z_ord
        stats.data[4] = (int)0x80000000u; // hi_x_ord
        stats.data[5] = (int)0x80000000u; // hi_y_ord
        stats.data[6] = (int)0x80000000u; // hi_z_ord
    }
#else
    if (tid == 0) {
        stats.data[0] = 0;
        stats.data[1] = 0x7FFFFFFF;
        stats.data[2] = 0x7FFFFFFF;
        stats.data[3] = 0x7FFFFFFF;
        stats.data[4] = (int)0x80000000u;
        stats.data[5] = (int)0x80000000u;
        stats.data[6] = (int)0x80000000u;
    }
#endif
""")
def _reset_cross_stats_impl(tid: wp.int32, stats: wp.array[wp.int32]): ...


# kernel 入口：单线程重置漂移统计。
@wp.kernel
def _reset_cross_stats(stats: wp.array[wp.int32]):
    _reset_cross_stats_impl(wp.tid(), stats)


# 收集 current 相对 reference 的位移统计：最大位移平方，以及各轴位移的 min/max
# （浮点有序化后用原子操作归约），用于估算按 bucket 分区的有效截断。
@wp.func_native(r"""
    auto f2o = [](float f) -> int {
        uint32_t u = __float_as_uint(f);
        uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return (int)((u ^ mask) - 0x80000000u);
    };
#if defined(__CUDA_ARCH__)
    __shared__ float s_d2[8], s_lx[8], s_ly[8], s_lz[8], s_hx[8], s_hy[8], s_hz[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    float d2 = 0.0f;
    float lx = 1.0e30f, ly = 1.0e30f, lz = 1.0e30f;
    float hx = -1.0e30f, hy = -1.0e30f, hz = -1.0e30f;
    if (i < n) {
        wp::vec3 p = current.data[i];
        wp::vec3 r = reference.data[i];
        float dx = p[0] - r[0], dy = p[1] - r[1], dz = p[2] - r[2];
        d2 = dx * dx + dy * dy + dz * dz;
        lx = hx = dx; ly = hy = dy; lz = hz = dz;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d2 = fmaxf(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, off));
        lx = fminf(lx, __shfl_xor_sync(0xFFFFFFFFu, lx, off));
        ly = fminf(ly, __shfl_xor_sync(0xFFFFFFFFu, ly, off));
        lz = fminf(lz, __shfl_xor_sync(0xFFFFFFFFu, lz, off));
        hx = fmaxf(hx, __shfl_xor_sync(0xFFFFFFFFu, hx, off));
        hy = fmaxf(hy, __shfl_xor_sync(0xFFFFFFFFu, hy, off));
        hz = fmaxf(hz, __shfl_xor_sync(0xFFFFFFFFu, hz, off));
    }
    if (lane == 0) {
        s_d2[wid] = d2; s_lx[wid] = lx; s_ly[wid] = ly; s_lz[wid] = lz;
        s_hx[wid] = hx; s_hy[wid] = hy; s_hz[wid] = hz;
    }
    __syncthreads();
    if (wid == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        d2 = (lane < nwarps) ? s_d2[lane] : 0.0f;
        lx = (lane < nwarps) ? s_lx[lane] : 1.0e30f;
        ly = (lane < nwarps) ? s_ly[lane] : 1.0e30f;
        lz = (lane < nwarps) ? s_lz[lane] : 1.0e30f;
        hx = (lane < nwarps) ? s_hx[lane] : -1.0e30f;
        hy = (lane < nwarps) ? s_hy[lane] : -1.0e30f;
        hz = (lane < nwarps) ? s_hz[lane] : -1.0e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            d2 = fmaxf(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, off));
            lx = fminf(lx, __shfl_xor_sync(0xFFFFFFFFu, lx, off));
            ly = fminf(ly, __shfl_xor_sync(0xFFFFFFFFu, ly, off));
            lz = fminf(lz, __shfl_xor_sync(0xFFFFFFFFu, lz, off));
            hx = fmaxf(hx, __shfl_xor_sync(0xFFFFFFFFu, hx, off));
            hy = fmaxf(hy, __shfl_xor_sync(0xFFFFFFFFu, hy, off));
            hz = fmaxf(hz, __shfl_xor_sync(0xFFFFFFFFu, hz, off));
        }
        if (lane == 0 && lx <= hx) {
            int d2i = __float_as_int(d2);
            if (d2i > stats.data[0]) atomicMax(stats.data + 0, d2i);
            int v;
            v = f2o(lx); if (v < stats.data[1]) atomicMin(stats.data + 1, v);
            v = f2o(ly); if (v < stats.data[2]) atomicMin(stats.data + 2, v);
            v = f2o(lz); if (v < stats.data[3]) atomicMin(stats.data + 3, v);
            v = f2o(hx); if (v > stats.data[4]) atomicMax(stats.data + 4, v);
            v = f2o(hy); if (v > stats.data[5]) atomicMax(stats.data + 5, v);
            v = f2o(hz); if (v > stats.data[6]) atomicMax(stats.data + 6, v);
        }
    }
#else
    if (i < n) {
        wp::vec3 p = current.data[i];
        wp::vec3 r = reference.data[i];
        float dx = p[0] - r[0], dy = p[1] - r[1], dz = p[2] - r[2];
        float d2 = dx * dx + dy * dy + dz * dz;
        int d2i; memcpy(&d2i, &d2, 4);
        wp::atomic_max(stats, 0, d2i);
    }
#endif
""")
# native 函数声明：遍历前 n 个元素统计位移。
def _cross_drift_stats_impl(i: wp.int32, n: wp.int32,
                            current: wp.array[wp.vec3], reference: wp.array[wp.vec3],
                            stats: wp.array[wp.int32]): ...


# kernel 入口：以线程索引作为 i 统计位移。
@wp.kernel(grid_stride=False)
def _cross_drift_stats(current: wp.array[wp.vec3], reference: wp.array[wp.vec3],
                       stats: wp.array[wp.int32], n: int):
    _cross_drift_stats_impl(wp.tid(), n, current, reference, stats)


# 把 cloth 与 body 拼接到 combined，同时统计联合顶点相对 reference 的位移（含义同上）。
@wp.func_native(r"""
    auto f2o = [](float f) -> int {
        uint32_t u = __float_as_uint(f);
        uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return (int)((u ^ mask) - 0x80000000u);
    };
#if defined(__CUDA_ARCH__)
    __shared__ float s_d2[8], s_lx[8], s_ly[8], s_lz[8], s_hx[8], s_hy[8], s_hz[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    float d2 = 0.0f;
    float lx = 1.0e30f, ly = 1.0e30f, lz = 1.0e30f;
    float hx = -1.0e30f, hy = -1.0e30f, hz = -1.0e30f;
    if (i < n) {
        wp::vec3 p = (i < nv) ? cloth.data[i] : body.data[i - nv];
        combined.data[i] = p;
        wp::vec3 r = reference.data[i];
        float dx = p[0] - r[0], dy = p[1] - r[1], dz = p[2] - r[2];
        d2 = dx * dx + dy * dy + dz * dz;
        lx = hx = dx; ly = hy = dy; lz = hz = dz;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d2 = fmaxf(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, off));
        lx = fminf(lx, __shfl_xor_sync(0xFFFFFFFFu, lx, off));
        ly = fminf(ly, __shfl_xor_sync(0xFFFFFFFFu, ly, off));
        lz = fminf(lz, __shfl_xor_sync(0xFFFFFFFFu, lz, off));
        hx = fmaxf(hx, __shfl_xor_sync(0xFFFFFFFFu, hx, off));
        hy = fmaxf(hy, __shfl_xor_sync(0xFFFFFFFFu, hy, off));
        hz = fmaxf(hz, __shfl_xor_sync(0xFFFFFFFFu, hz, off));
    }
    if (lane == 0) {
        s_d2[wid] = d2; s_lx[wid] = lx; s_ly[wid] = ly; s_lz[wid] = lz;
        s_hx[wid] = hx; s_hy[wid] = hy; s_hz[wid] = hz;
    }
    __syncthreads();
    if (wid == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        d2 = (lane < nwarps) ? s_d2[lane] : 0.0f;
        lx = (lane < nwarps) ? s_lx[lane] : 1.0e30f;
        ly = (lane < nwarps) ? s_ly[lane] : 1.0e30f;
        lz = (lane < nwarps) ? s_lz[lane] : 1.0e30f;
        hx = (lane < nwarps) ? s_hx[lane] : -1.0e30f;
        hy = (lane < nwarps) ? s_hy[lane] : -1.0e30f;
        hz = (lane < nwarps) ? s_hz[lane] : -1.0e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            d2 = fmaxf(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, off));
            lx = fminf(lx, __shfl_xor_sync(0xFFFFFFFFu, lx, off));
            ly = fminf(ly, __shfl_xor_sync(0xFFFFFFFFu, ly, off));
            lz = fminf(lz, __shfl_xor_sync(0xFFFFFFFFu, lz, off));
            hx = fmaxf(hx, __shfl_xor_sync(0xFFFFFFFFu, hx, off));
            hy = fmaxf(hy, __shfl_xor_sync(0xFFFFFFFFu, hy, off));
            hz = fmaxf(hz, __shfl_xor_sync(0xFFFFFFFFu, hz, off));
        }
        if (lane == 0 && lx <= hx) {
            int d2i = __float_as_int(d2);
            if (d2i > stats.data[0]) atomicMax(stats.data + 0, d2i);
            int v;
            v = f2o(lx); if (v < stats.data[1]) atomicMin(stats.data + 1, v);
            v = f2o(ly); if (v < stats.data[2]) atomicMin(stats.data + 2, v);
            v = f2o(lz); if (v < stats.data[3]) atomicMin(stats.data + 3, v);
            v = f2o(hx); if (v > stats.data[4]) atomicMax(stats.data + 4, v);
            v = f2o(hy); if (v > stats.data[5]) atomicMax(stats.data + 5, v);
            v = f2o(hz); if (v > stats.data[6]) atomicMax(stats.data + 6, v);
        }
    }
#else
    if (i < n) {
        wp::vec3 p = (i < nv) ? cloth.data[i] : body.data[i - nv];
        combined.data[i] = p;
    }
#endif
""")
# native 函数声明：拼接 cloth/body 并收集漂移统计。
def _pack_and_drift_impl(i: wp.int32, n: wp.int32, nv: wp.int32,
                         cloth: wp.array[wp.vec3], body: wp.array[wp.vec3],
                         reference: wp.array[wp.vec3], combined: wp.array[wp.vec3],
                         stats: wp.array[wp.int32]): ...


# kernel 入口：nv 为布料顶点数，n 为联合顶点总数。
@wp.kernel(grid_stride=False)
def _pack_and_drift(cloth: wp.array[wp.vec3], body: wp.array[wp.vec3],
                    reference: wp.array[wp.vec3], combined: wp.array[wp.vec3],
                    stats: wp.array[wp.int32], nv: int, n: int):
    _pack_and_drift_impl(wp.tid(), n, nv, cloth, body, reference, combined, stats)


# 根据漂移统计与半径选择 bucket 档位 k（0..15）：
# cutoff = (radius + 位移界) / bucket_radius，取 FRACS 中不超过 cutoff 的最大档索引。
@wp.func_native(r"""
    auto o2f = [](int o) -> float {
        uint32_t v = (uint32_t)o + 0x80000000u;
        uint32_t mask = (v & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
        return __uint_as_float(v ^ mask);
    };
    float d_max = sqrtf(__int_as_float(stats.data[0]));
    float d_bound = 2.0f * d_max;
    int lox_o = stats.data[1], hix_o = stats.data[4];
    if (lox_o <= hix_o) {
        float wx = o2f(hix_o) - o2f(lox_o);
        float wy = o2f(stats.data[5]) - o2f(stats.data[2]);
        float wz = o2f(stats.data[6]) - o2f(stats.data[3]);
        float w_rel = sqrtf(wx * wx + wy * wy + wz * wz);
        if (w_rel < d_bound) d_bound = w_rel;
    }
    float cutoff = (radius + d_bound + 1.0e-5f) / bucket_radius;
    static const float FRACS[16] = {
        0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
        0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
    };
    int k = 15;
    for (int b = 1; b < 16; ++b) {
        if (FRACS[b] >= cutoff) {
            k = b - 1;
            break;
        }
    }
    return k;
""")
# native 函数声明：由漂移统计计算 bucket 档位。
def _cross_bucket_k(stats: wp.array[wp.int32], radius: wp.float32, bucket_radius: wp.float32) -> wp.int32: ...


# 法向接触势能与载荷。penetration = max(radius - distance, 0)；
# load = stiffness * (penetration/radius) * penetration（关于 penetration 的二次形式）；
# 能量 = load*penetration/3 = stiffness*penetration^3/(3*radius)，是立方屏障。
# 返回 (能量, 载荷)；distance >= radius 时 penetration 为 0，二者均为 0。
@wp.func
def contact_potential(distance: float, radius: float, stiffness: float):
    penetration = wp.max(radius - distance, 0.0)
    load = stiffness * (penetration / radius) * penetration
    return load * penetration / 3.0, load


# 正则化库仑摩擦功与对相对滑移的梯度。
# tangent = relative 去掉法向分量后的切向滑移；distance = |tangent|。
# ratio = min(distance/epsilon, 1)：distance >= epsilon 时为线性区，
#   value = load*(distance - epsilon/3)，导数 derivative = load；
# distance < epsilon 时为二次平滑区，
#   value = load*distance*ratio*(1 - ratio/3)，导数 load*ratio*(2-ratio)，
#   两段在 distance = epsilon 处的值和一阶导数连续。
# 返回 (value, 梯度)；梯度为 derivative * tangent/distance，并再次投影到切平面。
@wp.func
def friction_work(relative: wp.vec3, normal: wp.vec3, load: float, epsilon: float):
    tangent = relative - wp.dot(relative, normal) * normal
    distance = wp.length(tangent)
    ratio = wp.min(distance / epsilon, 1.0)
    value = load * (distance - epsilon / 3.0)
    derivative = load
    if distance < epsilon:
        value = load * distance * ratio * (1.0 - ratio / 3.0)
        derivative = load * ratio * (2.0 - ratio)
    gradient = wp.vec3(0.0)
    if distance > 0.0:
        gradient = derivative * (tangent / distance)
        #前面 gradient = derivative * (tangent / distance) 里的 tangent 已经垂直于 normal（前面构造时减过法向分量），
        # 所以这行结果基本不变；它主要防止浮点误差在法向留下极小的分量，保证摩擦只作用在切平面内。
        gradient -= wp.dot(gradient, normal) * normal
    return value, gradient


# 计算第 pair 个交叉接触对（n_vt 为 VT 对数量）。
# pair < n_vt 时是刚体顶点-布料三角形：
#   ids = (顶点, 三角形三个顶点)，先用 AABB 间隙平方与 radius^2 比较做宽相剔除，
#   再取最近点和重心坐标，separation = p - closest，权重 (1, -b0, -b1, -b2)。
# 否则是边-边对：row = pair - n_vt，ids 为两条边端点；
#   同样先做 AABB 剔除，再用 closest_point_edge_edge 得参数 (s,t)，
#   权重 (1-s, s, t-1, -t)，separation 为两最近点之差。
# 距离 <= 1e-9（退化/重合）或 >= radius 时视为未接触。
# 返回 (active, ids, weights, 总能量=接触+摩擦, 广义力=slip_gradient - load*normal)。
@wp.func
def _cross_contact_pair(
    pair: int,
    n_vt: int,
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    radius: float,
    stiffness: float,
    friction: float,
    smoothing: float,
    edge_epsilon: float,
):
    zero3 = wp.vec3(0.0)
    ids = wp.vec4i(0)
    weights = wp.vec4(0.0)
    separation = zero3
    if pair < n_vt:
        face = int(face_ids[pair])
        ids = wp.vec4i(int(vertices[pair]), faces[face, 0], faces[face, 1], faces[face, 2])
        p = current[ids[0]]
        a = current[ids[1]]
        b = current[ids[2]]
        c = current[ids[3]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        gap_v = wp.max(wp.max(lo - p, p - hi), zero3)
        if wp.dot(gap_v, gap_v) >= radius * radius:
            return False, ids, weights, float(0.0), zero3
        closest, bary = triangle_closest_point(a, b, c, p)
        separation = p - closest
        weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    else:
        row = pair - n_vt
        first = int(first_edges[row])
        second = int(second_edges[row])
        ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
        a = current[ids[0]]
        b = current[ids[1]]
        c = current[ids[2]]
        d = current[ids[3]]
        lo0 = wp.min(a, b)
        hi0 = wp.max(a, b)
        lo1 = wp.min(c, d)
        hi1 = wp.max(c, d)
        gap_v = wp.max(wp.max(lo0 - hi1, lo1 - hi0), zero3)
        if wp.dot(gap_v, gap_v) >= radius * radius:
            return False, ids, weights, float(0.0), zero3
        parameters = wp.closest_point_edge_edge(a, b, c, d, edge_epsilon)
        s = parameters[0]
        t = parameters[1]
        weights = wp.vec4(1.0 - s, s, t - 1.0, -t)
        separation = (a + s * (b - a)) - (c + t * (d - c))

    distance = wp.length(separation)
    if distance <= 1.0e-9 or distance >= radius:
        return False, ids, weights, float(0.0), zero3
    normal = separation / distance
    value, load = contact_potential(distance, radius, stiffness)
    slip = zero3
    for corner in range(4):
        slip += weights[corner] * (current[ids[corner]] - previous[ids[corner]])
    work, slip_gradient = friction_work(slip, normal, friction * load, smoothing)
    return True, ids, weights, value + work, slip_gradient - load * normal


# 每个线程以 stride 步进处理多个接触对，把广义力按权重散射到梯度；
# 支持通过 bucket_ends 只处理选定 bucket 档位内的 VT/EE 对。
# 仅对 ids < cloth_vertices 的布料顶点累加，刚体顶点被跳过
# （按调用方式推断：刚体位置由 joint body 单独维护，不在这里求梯度）。
@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cross_contact_gradient(
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32],
    drift_stats: wp.array[wp.int32],
    bucket_radius: float,
    cloth_vertices: int,
    radius: float,
    stiffness: float,
    friction: float,
    smoothing: float,
    edge_epsilon: float,
    stride: int,
    output: wp.array[wp.vec3],
):
    if bucket_ends.shape[0] >= 32:
        if bucket_radius > 0.0:
            k = _cross_bucket_k(drift_stats, radius, bucket_radius)
            n_vt = bucket_ends[k]
            n_ee = bucket_ends[16 + k]
        else:
            n_vt = bucket_ends[15]
            n_ee = bucket_ends[31]
    else:
        n_vt = vertices.shape[0]
        n_ee = first_edges.shape[0]
    total = n_vt + n_ee
    pair = wp.tid()
    while pair < total:
        active, ids, weights, _, force = _cross_contact_pair(
            pair, n_vt, current, previous, faces, edges, vertices, face_ids,
            first_edges, second_edges, radius, stiffness, friction, smoothing, edge_epsilon)
        if active:
            for corner in range(4):
                if ids[corner] < cloth_vertices:
                    wp.atomic_add(output, ids[corner], weights[corner] * force)
        pair += stride


# 每个线程处理一个接触对；若该对激活，则把“接触能量+摩擦功”写入 output[pair]。
# 未激活的对保持 output 初始值 0（由 Python 侧分配为零）。
@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cross_contact_value(
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    cloth_vertices: int,
    radius: float,
    stiffness: float,
    friction: float,
    smoothing: float,
    edge_epsilon: float,
    output: wp.array[wp.float32],
):
    pair = wp.tid()
    n_vt = vertices.shape[0]
    active, _ids, _weights, total, _force = _cross_contact_pair(
        pair, n_vt, current, previous, faces, edges, vertices, face_ids,
        first_edges, second_edges, radius, stiffness, friction, smoothing, edge_epsilon)
    if active:
        output[pair] = total


# Python 入口：joint 为 BodyDAT（提供 model/faces_wp/edges_wp/cross_pairs/snapshot/pressure_launcher/solver_config），
# cloth、body 为布料与刚体位置；current 缺省时拼接为 [cloth; body]。
# previous 缺省等于 current（即视为无滑移）。
# radius 缺省为 model.config.body_contact_radius。
# gradient=True 时返回形状同 cloth 的梯度张量（可直接累加进候选梯度）；
# gradient=False 时返回所有接触对能量之和的标量。
# smoothing 取 friction_eps*dt，edge_epsilon 取 solver_config.edge_eps。
# out 可传入以复用梯度缓冲；调用方需保证其中已有值符合累加语义（例如预置物理梯度，或自行清零）。
# pairs 可覆盖默认的 joint.cross_pairs；reference 缺省取 joint.snapshot.reference。
# fixed_grid>0 时使用固定启动网格；precomputed_drift=True 表示漂移统计已由外部计算（如 graph 路径）。
# 无接触对且未指定 fixed_grid 时不写入贡献：gradient=True 时 out 为 None 返回零张量、否则原样返回 out；gradient=False 返回零标量。
@torch.no_grad()
def cross_contact(joint, cloth, body, stiffness, *, gradient: bool,
                  previous=None, radius=None, friction=0.0, current=None, out=None,
                  pairs=None, reference=None, fixed_grid: int = 0, precomputed_drift: bool = False):
    model = joint.model
    if pairs is None:
        pairs = joint.cross_pairs
    count = len(pairs.vertex_ids) + len(pairs.edge_a)
    if not count and not fixed_grid:
        if gradient:
            return torch.zeros_like(cloth) if out is None else out
        return cloth.new_zeros(())
    if current is None:
        current = torch.cat((cloth, body))
    if previous is None:
        previous = current
    if radius is None:
        radius = model.config.body_contact_radius
    if reference is None and joint.snapshot is not None:
        reference = joint.snapshot.reference

    st = warp_stream(cloth.device)
    if gradient:
        output = torch.zeros_like(cloth) if out is None else out
        bends = pairs.bucket_ends
        use_buckets = bends is not None and len(bends) >= 32
        b_rad = float(pairs.bucket_radius) if (use_buckets and reference is not None and pairs.bucket_radius > 0.0) else 0.0
        if not hasattr(joint, "_cross_drift_stats"):
            joint._cross_drift_stats = torch.zeros(8, dtype=torch.int32, device=cloth.device)
            joint._cross_empty_i32 = torch.empty(0, dtype=torch.int32, device=cloth.device)
        bends_arg = bends if use_buckets else joint._cross_empty_i32
        with wp.ScopedStream(st, sync_enter=False, sync_exit=False):
            if b_rad > 0.0 and not precomputed_drift:
                n_all = len(current)
                joint.pressure_launcher.launch(_reset_cross_stats, 1, [joint._cross_drift_stats])
                joint.pressure_launcher.launch(
                    _cross_drift_stats, ((n_all + 255) // 256) * 256,
                    [(current, wp.vec3), (reference, wp.vec3), joint._cross_drift_stats, n_all],
                )
            launch_n = fixed_grid if fixed_grid > 0 else min(count, 84 * 4 * 256)
            inputs = [
                (current, wp.vec3),
                (previous, wp.vec3),
                joint.faces_wp,
                joint.edges_wp,
                pairs.vertex_ids,
                pairs.face_ids,
                pairs.edge_a,
                pairs.edge_b,
                bends_arg,
                joint._cross_drift_stats,
                b_rad,
                len(cloth),
                radius,
                stiffness,
                friction,
                model.config.friction_eps * model.config.dt,
                joint.solver_config.edge_eps,
                launch_n,
                (output, wp.vec3),
            ]
            joint.pressure_launcher.launch(_cross_contact_gradient, launch_n, inputs)
        return output

    output = cloth.new_zeros(count)
    inputs = [
        (current, wp.vec3),
        (previous, wp.vec3),
        joint.faces_wp,
        joint.edges_wp,
        pairs.vertex_ids,
        pairs.face_ids,
        pairs.edge_a,
        pairs.edge_b,
        len(cloth),
        radius,
        stiffness,
        friction,
        model.config.friction_eps * model.config.dt,
        joint.solver_config.edge_eps,
        (output, wp.float32),
    ]
    with wp.ScopedStream(st, sync_enter=False, sync_exit=False):
        joint.pressure_launcher.launch(_cross_contact_value, count, inputs)
    return output.sum()
