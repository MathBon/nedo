"""Decoupled two-stage GPU spatial-hash collision detection (VT + undirected EE).

Stage 0 (Fused Build):
  Packs vertex positions into L2-friendly float4, computes Tier-0 0.675x tight spatial hash
  keys + outward-rounded 12-byte FP16 AABBs in a single fused pass, hashes only the small
  Tier-1 overflow list into a compact 16^3 grid, scans combined offsets, and scatters compact
  cell-sorted int4 metadata plus FP16 AABBs without re-reading positions.
Stage 1 (Lean Broad-Phase, 1 warp/query, <=56 regs):
  Traverses guaranteed <=16 neighbor cell strips via warp-shuffle binary search, rejects by
  4B X-first + 8B YZ FP16 AABB + exact sphere gap, shared-vertex check, L1-cached 1-ring
  vertex adjacency, and 128-bit Bloom + sorted CSR residual filters, emitting flat (src, j)
  cell-sorted candidate indices.
Stage 2 (Dense Grid-Stride Narrow-Phase + 16-Bucket Distance Tagging):
  Evaluates branchless Voronoi triangle distance and fast segment-segment distance (with
  exact IEEE boundary fallbacks) directly from L2-resident float4 positions and 16B cell-sorted
  metadata with warp-uniform query broadcast. Tags each hit with a conservative 4-bit distance
  bucket so output scatter partitions pairs into 16 contiguous distance buckets for exact
  early-cutoff pruning in DAT and cloth contact gradients.
"""
import torch
import triton
import warp as wp

from ..state import ContactPairs
from ..warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False, "fast_math": False})

# Conservative lower-bound distance fractions (as multiples of query_radius) for the 16 output buckets.
# Every pair placed in bucket b (0..15) is guaranteed to satisfy d_ref >= BUCKET_FRACS[b] * query_radius.
BUCKET_FRACS = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.36, 0.42,
                0.48, 0.54, 0.60, 0.66, 0.72, 0.78, 0.85, 0.92)
NUM_BUCKETS = 16

_CUDA_COMMON = r"""
struct _CH {
    static __device__ __forceinline__ uint16_t rd_h(float v) {
        uint16_t r;
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(r) : "f"(v));
        return r;
    }
    static __device__ __forceinline__ uint16_t ru_h(float v) {
        uint16_t r;
        asm("cvt.rp.f16.f32 %0, %1;" : "=h"(r) : "f"(v));
        return r;
    }
    static __device__ __forceinline__ float h_to_f(uint16_t h) {
        float r;
        asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
        return r;
    }
    static __device__ __forceinline__ float sqrt_approx(float x) {
        float r;
        asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
    }
    static __device__ __forceinline__ float div_full(float a, float b) {
        float r;
        asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
        return r;
    }

    static __device__ __forceinline__ bool in_adj8(int v, const int4* __restrict__ adj8, int row) {
        int4 a0 = __ldg(adj8 + row * 2);
        if (v == a0.x || v == a0.y || v == a0.z || v == a0.w) return true;
        int4 a1 = __ldg(adj8 + row * 2 + 1);
        return v == a1.x || v == a1.y || v == a1.z || v == a1.w;
    }

    static __device__ __forceinline__ bool in_sorted_i64(const int64_t* __restrict__ arr, int len, int64_t key) {
        int lo = 0, hi = len;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            int64_t val = __ldg(arr + mid);
            if (val < key) lo = mid + 1;
            else if (val > key) hi = mid;
            else return true;
        }
        return false;
    }

    static __device__ __forceinline__ bool is_filtered(
        int src, int other, uint64_t b0, uint64_t b1,
        const int* __restrict__ flt_off, const int* __restrict__ flt_col
    ) {
        uint32_t u = (uint32_t)other;
        if ((b0 & (1ULL << (u & 63u))) == 0ULL) return false;
        uint32_t h = (u * 2654435761u) >> 26u;
        if ((b1 & (1ULL << (h & 63u))) == 0ULL) return false;
        int lo = __ldg(flt_off + src);
        int hi = __ldg(flt_off + src + 1);
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            int val = __ldg(flt_col + mid);
            if (val < other) lo = mid + 1;
            else if (val > other) hi = mid;
            else return true;
        }
        return false;
    }

    static __device__ __forceinline__ int map_strip_idx(int strip_start, int strip_prefix, int idx) {
        int g = 0;
        #pragma unroll
        for (int shift = 4; shift >= 0; --shift) {
            int probe = g + (1 << shift);
            int bound = __shfl_sync(0xFFFFFFFFu, strip_prefix, probe - 1);
            if (bound <= idx) g = probe;
        }
        int prev = __shfl_sync(0xFFFFFFFFu, strip_prefix, max(g - 1, 0));
        if (g == 0) prev = 0;
        int st = __shfl_sync(0xFFFFFFFFu, strip_start, g);
        return st + (idx - prev);
    }

    static __device__ __forceinline__ uint32_t dist_bucket(float d2, float radius) {
        // Conservative lower bounds matching 16-bucket BUCKET_FRACS.
        const float d = sqrtf(fmaxf(d2, 0.0f));
        const float r = radius * 1.002f;
        static const float fracs[16] = {
            0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
            0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
        };
        int b = 0;
        if (d >= fracs[b + 8] * r + 2.0e-5f) b += 8;
        if (d >= fracs[b + 4] * r + 2.0e-5f) b += 4;
        if (d >= fracs[b + 2] * r + 2.0e-5f) b += 2;
        if (d >= fracs[b + 1] * r + 2.0e-5f) b += 1;
        return (uint32_t)b;
    }

    static __device__ __forceinline__ float dot_rn(float ax, float ay, float az, float bx, float by, float bz) {
        return fmaf(ax, bx, fmaf(ay, by, __fmul_rn(az, bz)));
    }

    static __device__ __forceinline__ float point_seg_sq_exact(float3 p, float3 a, float3 b) {
        float dx = __fsub_rn(b.x, a.x), dy = __fsub_rn(b.y, a.y), dz = __fsub_rn(b.z, a.z);
        float denom = dot_rn(dx, dy, dz, dx, dy, dz);
        float t = (denom > 0.0f) ? fminf(1.0f, fmaxf(0.0f,
            div_full(dot_rn(__fsub_rn(p.x, a.x), __fsub_rn(p.y, a.y), __fsub_rn(p.z, a.z), dx, dy, dz), denom))) : 0.0f;
        float x = __fsub_rn(p.x, fmaf(t, dx, a.x));
        float y = __fsub_rn(p.y, fmaf(t, dy, a.y));
        float z = __fsub_rn(p.z, fmaf(t, dz, a.z));
        return dot_rn(x, y, z, x, y, z);
    }

    static __device__ __noinline__ float tri_dist_exact_lt(float3 p, float3 a, float3 b, float3 c, float radius) {
        float ux = __fsub_rn(b.x, a.x), uy = __fsub_rn(b.y, a.y), uz = __fsub_rn(b.z, a.z);
        float vx = __fsub_rn(c.x, a.x), vy = __fsub_rn(c.y, a.y), vz = __fsub_rn(c.z, a.z);
        float nx = __fsub_rn(__fmul_rn(uy, vz), __fmul_rn(uz, vy));
        float ny = __fsub_rn(__fmul_rn(uz, vx), __fmul_rn(ux, vz));
        float nz = __fsub_rn(__fmul_rn(ux, vy), __fmul_rn(uy, vx));
        float area = dot_rn(nx, ny, nz, nx, ny, nz);
        float rx = __fsub_rn(p.x, a.x), ry = __fsub_rn(p.y, a.y), rz = __fsub_rn(p.z, a.z);
        float v = div_full(dot_rn(
            __fsub_rn(__fmul_rn(ry, vz), __fmul_rn(rz, vy)),
            __fsub_rn(__fmul_rn(rz, vx), __fmul_rn(rx, vz)),
            __fsub_rn(__fmul_rn(rx, vy), __fmul_rn(ry, vx)), nx, ny, nz), area);
        float w = div_full(dot_rn(
            __fsub_rn(__fmul_rn(uy, rz), __fmul_rn(uz, ry)),
            __fsub_rn(__fmul_rn(uz, rx), __fmul_rn(ux, rz)),
            __fsub_rn(__fmul_rn(ux, ry), __fmul_rn(uy, rx)), nx, ny, nz), area);
        bool inside = (area > 0.0f) && (v >= 0.0f) && (w >= 0.0f) && (__fsub_rn(__fsub_rn(1.0f, v), w) >= 0.0f);
        float best = 1.0e38f;
        if (inside) {
            float x = __fsub_rn(p.x, __fadd_rn(__fadd_rn(a.x, __fmul_rn(v, ux)), __fmul_rn(w, vx)));
            float y = __fsub_rn(p.y, __fadd_rn(__fadd_rn(a.y, __fmul_rn(v, uy)), __fmul_rn(w, vy)));
            float z = __fsub_rn(p.z, __fadd_rn(__fadd_rn(a.z, __fmul_rn(v, uz)), __fmul_rn(w, vz)));
            best = dot_rn(x, y, z, x, y, z);
        }
        best = fminf(best, point_seg_sq_exact(p, a, b));
        best = fminf(best, point_seg_sq_exact(p, a, c));
        best = fminf(best, point_seg_sq_exact(p, b, c));
        return (sqrt_approx(best) < radius) ? best : -1.0f;
    }

    // Returns exact squared distance >= 0 if within radius, or -1.0f if outside radius.
    static __device__ __forceinline__ float tri_within_radius_d2(
        float3 p, float3 a, float3 b, float3 c, float radius, float r2
    ) {
        float3 ab = make_float3(b.x - a.x, b.y - a.y, b.z - a.z);
        float3 ac = make_float3(c.x - a.x, c.y - a.y, c.z - a.z);
        float3 ap = make_float3(p.x - a.x, p.y - a.y, p.z - a.z);
        float nx = ab.y * ac.z - ab.z * ac.y;
        float ny = ab.z * ac.x - ab.x * ac.z;
        float nz = ab.x * ac.y - ab.y * ac.x;
        float nn = fmaf(nx, nx, fmaf(ny, ny, nz * nz));
        float d_plane = fmaf(ap.x, nx, fmaf(ap.y, ny, ap.z * nz));
        if (nn > 0.0f && d_plane * d_plane >= r2 * nn * 1.0005f) return -1.0f;

        float3 bp = make_float3(p.x - b.x, p.y - b.y, p.z - b.z);
        float3 cp = make_float3(p.x - c.x, p.y - c.y, p.z - c.z);
        float d1 = fmaf(ab.x, ap.x, fmaf(ab.y, ap.y, ab.z * ap.z));
        float d2 = fmaf(ac.x, ap.x, fmaf(ac.y, ap.y, ac.z * ap.z));
        float d3 = fmaf(ab.x, bp.x, fmaf(ab.y, bp.y, ab.z * bp.z));
        float d4 = fmaf(ac.x, bp.x, fmaf(ac.y, bp.y, ac.z * bp.z));
        float d5 = fmaf(ab.x, cp.x, fmaf(ab.y, cp.y, ab.z * cp.z));
        float d6 = fmaf(ac.x, cp.x, fmaf(ac.y, cp.y, ac.z * cp.z));
        float vc = d1 * d4 - d3 * d2;
        float vb = d5 * d2 - d1 * d6;
        float va = d3 * d6 - d5 * d4;
        float e43 = d4 - d3, e56 = d5 - d6;

        bool rA  = (d1 <= 0.0f) & (d2 <= 0.0f);
        bool rB  = (d3 >= 0.0f) & (d4 <= d3);
        bool rAB = (vc <= 0.0f) & (d1 >= 0.0f) & (d3 <= 0.0f);
        bool rC  = (d6 >= 0.0f) & (d5 <= d6);
        bool rAC = (vb <= 0.0f) & (d2 >= 0.0f) & (d6 <= 0.0f);
        bool rBC = (va <= 0.0f) & (e43 >= 0.0f) & (e56 >= 0.0f);

        float3 orig = bp;
        float3 dir  = make_float3(c.x - b.x, c.y - b.y, c.z - b.z);
        float num   = e43;
        float den   = e43 + e56;
        if (rAC) { orig = ap; dir = ac; num = d2; den = d2 - d6; }
        if (rC)  { orig = cp; num = 0.0f; den = 1.0f; }
        if (rAB) { orig = ap; dir = ab; num = d1; den = d1 - d3; }
        if (rB)  { orig = bp; num = 0.0f; den = 1.0f; }
        if (rA)  { orig = ap; num = 0.0f; den = 1.0f; }

        float d2_out;
        if (rA | rB | rC | rAB | rAC | rBC) {
            float t = (den != 0.0f) ? (num / den) : 0.0f;
            float dx = fmaf(-t, dir.x, orig.x);
            float dy = fmaf(-t, dir.y, orig.y);
            float dz = fmaf(-t, dir.z, orig.z);
            d2_out = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        } else if (nn > 0.0f) {
            d2_out = (d_plane * d_plane) / nn;
        } else {
            return tri_dist_exact_lt(p, a, b, c, radius);
        }
        if (d2_out < r2 * 0.9995f) return d2_out;
        if (d2_out > r2 * 1.0005f) return -1.0f;
        return tri_dist_exact_lt(p, a, b, c, radius);
    }

    static __device__ __forceinline__ float diff_product(float a, float b, float c, float d) {
        float cd = __fmul_rn(c, d);
        return __fadd_rn(fmaf(a, b, -cd), fmaf(-c, d, cd));
    }

    static __device__ __noinline__ bool seg_dist_exact_lt(
        float3 p0, float3 p1, float3 c0, float3 c1,
        int src, int dst, float max_ext, float radius, float eps
    ) {
        float cell = __fadd_rn(__fmul_rn(__fadd_rn(radius, max_ext), 1.001f), 1.0e-6f);
        auto key_of = [cell](float3 a, float3 b) {
            int kx = ((int)floorf(div_full(__fmul_rn(__fadd_rn(fminf(a.x, b.x), fmaxf(a.x, b.x)), 0.5f), cell))) & 63;
            int ky = ((int)floorf(div_full(__fmul_rn(__fadd_rn(fminf(a.y, b.y), fmaxf(a.y, b.y)), 0.5f), cell))) & 63;
            int kz = ((int)floorf(div_full(__fmul_rn(__fadd_rn(fminf(a.z, b.z), fmaxf(a.z, b.z)), 0.5f), cell))) & 63;
            return kx + 64 * ky + 4096 * kz;
        };
        int ka = key_of(p0, p1), kb = key_of(c0, c1);
        bool flip = (ka > kb) || (ka == kb && src > dst);
        float3 p = flip ? c0 : p0, q = flip ? c1 : p1;
        float3 c = flip ? p0 : c0, d = flip ? p1 : c1;
        float3 u = make_float3(__fsub_rn(q.x, p.x), __fsub_rn(q.y, p.y), __fsub_rn(q.z, p.z));
        float3 v = make_float3(__fsub_rn(d.x, c.x), __fsub_rn(d.y, c.y), __fsub_rn(d.z, c.z));
        float3 r = make_float3(__fsub_rn(p.x, c.x), __fsub_rn(p.y, c.y), __fsub_rn(p.z, c.z));
        float a = dot_rn(u.x, u.y, u.z, u.x, u.y, u.z);
        float e = dot_rn(v.x, v.y, v.z, v.x, v.y, v.z);
        float f = dot_rn(v.x, v.y, v.z, r.x, r.y, r.z);
        float c_dot = dot_rn(u.x, u.y, u.z, r.x, r.y, r.z);
        float b = dot_rn(u.x, u.y, u.z, v.x, v.y, v.z);
        float denom = diff_product(a, e, b, b);
        float s = (denom > 0.0f) ? fminf(1.0f, fmaxf(0.0f, div_full(diff_product(b, f, c_dot, e), denom))) : 0.0f;
        float t = div_full(__fadd_rn(__fmul_rn(b, s), f), e);
        if (t < 0.0f) s = fminf(1.0f, fmaxf(0.0f, div_full(-c_dot, a)));
        else if (t > 1.0f) s = fminf(1.0f, fmaxf(0.0f, div_full(__fsub_rn(b, c_dot), a)));
        t = fminf(1.0f, fmaxf(0.0f, t));
        if (e <= eps) s = fminf(1.0f, fmaxf(0.0f, div_full(-c_dot, a)));
        if (a <= eps) { s = 0.0f; t = fminf(1.0f, fmaxf(0.0f, div_full(f, e))); }
        if (e <= eps) t = 0.0f;
        float dx = fmaf(t, v.x, fmaf(-s, u.x, -r.x));
        float dy = fmaf(t, v.y, fmaf(-s, u.y, -r.y));
        float dz = fmaf(t, v.z, fmaf(-s, u.z, -r.z));
        return sqrt_approx(dot_rn(dx, dy, dz, dx, dy, dz)) < radius;
    }

    static __device__ __forceinline__ float seg_dist_sq_fast(
        float3 p, float3 u, float a, float inv_a, float3 c, float3 d, float eps
    ) {
        float3 v = make_float3(d.x - c.x, d.y - c.y, d.z - c.z);
        float3 r = make_float3(p.x - c.x, p.y - c.y, p.z - c.z);
        float e = fmaf(v.x, v.x, fmaf(v.y, v.y, v.z * v.z));
        float f = fmaf(v.x, r.x, fmaf(v.y, r.y, v.z * r.z));
        float c_dot = fmaf(u.x, r.x, fmaf(u.y, r.y, u.z * r.z));
        float b = fmaf(u.x, v.x, fmaf(u.y, v.y, u.z * v.z));
        float denom = diff_product(a, e, b, b);
        float s = (denom > 0.0f) ? __saturatef(diff_product(b, f, c_dot, e) / denom) : 0.0f;
        float t;
        if (e > eps) {
            float t_num = fmaf(b, s, f);
            if (t_num <= 0.0f) {
                t = 0.0f;
                s = (a > eps) ? __saturatef(-c_dot * inv_a) : 0.0f;
            } else if (t_num >= e) {
                t = 1.0f;
                s = (a > eps) ? __saturatef((b - c_dot) * inv_a) : 0.0f;
            } else {
                t = t_num / e;
            }
        } else {
            t = 0.0f;
            s = (a > eps) ? __saturatef(-c_dot * inv_a) : 0.0f;
        }
        if (a <= eps) {
            s = 0.0f;
            t = (e > eps) ? __saturatef(f / e) : 0.0f;
        }
        float dx = fmaf(t, v.x, fmaf(-s, u.x, -r.x));
        float dy = fmaf(t, v.y, fmaf(-s, u.y, -r.y));
        float dz = fmaf(t, v.z, fmaf(-s, u.z, -r.z));
        return fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    }
};
"""


@wp.func_native(r"""
    int i = gid;
    int r = rows.data[i];
    uint32_t u = (uint32_t)cols.data[i];
    uint32_t h = (u * 2654435761u) >> 26u;
    atomicOr((unsigned long long*)(b0.data + r), 1ULL << (u & 63u));
    atomicOr((unsigned long long*)(b1.data + r), 1ULL << (h & 63u));
""")
def _build_bloom_impl(gid: wp.int32, rows: wp.array[wp.int32], cols: wp.array[wp.int32],
                      b0: wp.array[wp.uint64], b1: wp.array[wp.uint64]): ...


@wp.func_native(_CUDA_COMMON + r"""
    int u = gid;
    if (u >= n_verts || !ok_flag.data[0]) return;
    const int* adj = adj8.data + u * 8;
    const int* faces_p = faces.data;
    const int* off = v2f_off.data;
    const int* fid = v2f_id.data;
    const int64_t* flt = flt_sorted.data;
    for (int k = 0; k < 8; ++k) {
        int w = adj[k];
        if (w < 0) break;
        int lo = off[w], hi = off[w + 1];
        for (int p = lo; p < hi; ++p) {
            int f = fid[p];
            if (src_split >= 0 && u >= src_split && f >= dst_split) continue;
            int v0 = faces_p[f * 3], v1 = faces_p[f * 3 + 1], v2 = faces_p[f * 3 + 2];
            if (u == v0 || u == v1 || u == v2) continue;
            int64_t key = (int64_t)u * (int64_t)nf + (int64_t)f;
            if (!_CH::in_sorted_i64(flt, n_flt, key)) {
                ok_flag.data[0] = 0;
                return;
            }
        }
    }
""")
def _verify_adj8_vt_impl(gid: wp.int32, n_verts: wp.int32, nf: wp.int32, n_flt: wp.int32,
                         adj8: wp.array[wp.int32], faces: wp.array[wp.int32],
                         v2f_off: wp.array[wp.int32], v2f_id: wp.array[wp.int32],
                         flt_sorted: wp.array[wp.int64], ok_flag: wp.array[wp.int32],
                         src_split: wp.int32, dst_split: wp.int32): ...


@wp.func_native(_CUDA_COMMON + r"""
    int e = gid;
    if (e >= ne || !ok_flag.data[0]) return;
    int2 ep = ((const int2*)edges.data)[e];
    int verts[2] = {ep.x, ep.y};
    const int* adj_all = adj8.data;
    const int2* edges_p = (const int2*)edges.data;
    const int* off = v2e_off.data;
    const int* eid = v2e_id.data;
    const int64_t* flt = flt_sorted.data;
    for (int side = 0; side < 2; ++side) {
        const int* adj = adj_all + verts[side] * 8;
        for (int k = 0; k < 8; ++k) {
            int w = adj[k];
            if (w < 0) break;
            int lo = off[w], hi = off[w + 1];
            for (int p = lo; p < hi; ++p) {
                int e2 = eid[p];
                if (src_split >= 0 && e >= src_split && e2 >= dst_split) continue;
                int2 ep2 = edges_p[e2];
                if (ep.x == ep2.x || ep.x == ep2.y || ep.y == ep2.x || ep.y == ep2.y) continue;
                int64_t key = (int64_t)e * (int64_t)ne + (int64_t)e2;
                if (!_CH::in_sorted_i64(flt, n_flt, key)) {
                    ok_flag.data[0] = 0;
                    return;
                }
            }
        }
    }
""")
def _verify_adj8_ee_impl(gid: wp.int32, ne: wp.int32, n_flt: wp.int32,
                         adj8: wp.array[wp.int32], edges: wp.array[wp.int32],
                         v2e_off: wp.array[wp.int32], v2e_id: wp.array[wp.int32],
                         flt_sorted: wp.array[wp.int64], ok_flag: wp.array[wp.int32],
                         src_split: wp.int32, dst_split: wp.int32): ...


@wp.func_native(_CUDA_COMMON + r"""
    int i = gid;
    if (i < V) {
        const float* xd = (const float*)x.data;
        ((float4*)pos4.data)[i] = make_float4(__ldg(xd + i * 3), __ldg(xd + i * 3 + 1), __ldg(xd + i * 3 + 2), 0.0f);
    }
    if (i < nb2) counts_both.data[i] = 0;
    if (i < 40) scalars.data[i] = 0;
""")
def _reset_pack_impl(gid: wp.int32, x: wp.array[wp.vec3], pos4: wp.array[wp.vec4],
                     counts_both: wp.array[wp.int32], scalars: wp.array[wp.int32],
                     V: wp.int32, nb2: wp.int32): ...


@wp.func_native(_CUDA_COMMON + r"""
    int lane = threadIdx.x & 31;
    int tg = blockIdx.x;
    int f_blocks = (nf + 255) >> 8;
    bool is_f = (tg < f_blocks);
    int i = (is_f ? tg : (tg - f_blocks)) * 256 + threadIdx.x;
    int N = is_f ? nf : ne;
    float ext = 0.0f;
    if (i < N) {
        const float4* p4 = (const float4*)pos4.data;
        float lx, hx, ly, hy, lz, hz;
        if (is_f) {
            const int* pr = faces.data + i * 3;
            float4 a = __ldg(p4 + __ldg(pr)), b = __ldg(p4 + __ldg(pr + 1)), c = __ldg(p4 + __ldg(pr + 2));
            lx = fminf(a.x, fminf(b.x, c.x)); hx = fmaxf(a.x, fmaxf(b.x, c.x));
            ly = fminf(a.y, fminf(b.y, c.y)); hy = fmaxf(a.y, fmaxf(b.y, c.y));
            lz = fminf(a.z, fminf(b.z, c.z)); hz = fmaxf(a.z, fmaxf(b.z, c.z));
            f_hx_raw.data[i] = (uint32_t)_CH::rd_h(lx) | ((uint32_t)_CH::ru_h(hx) << 16);
            ((uint2*)f_hyz_raw.data)[i] = make_uint2(
                (uint32_t)_CH::rd_h(ly) | ((uint32_t)_CH::ru_h(hy) << 16),
                (uint32_t)_CH::rd_h(lz) | ((uint32_t)_CH::ru_h(hz) << 16));
        } else {
            int2 e = __ldg(((const int2*)edges.data) + i);
            float4 a = __ldg(p4 + e.x), b = __ldg(p4 + e.y);
            lx = fminf(a.x, b.x); hx = fmaxf(a.x, b.x);
            ly = fminf(a.y, b.y); hy = fmaxf(a.y, b.y);
            lz = fminf(a.z, b.z); hz = fmaxf(a.z, b.z);
            e_hx_raw.data[i] = (uint32_t)_CH::rd_h(lx) | ((uint32_t)_CH::ru_h(hx) << 16);
            ((uint2*)e_hyz_raw.data)[i] = make_uint2(
                (uint32_t)_CH::rd_h(ly) | ((uint32_t)_CH::ru_h(hy) << 16),
                (uint32_t)_CH::rd_h(lz) | ((uint32_t)_CH::ru_h(hz) << 16));
        }
        ext = fmaxf(hx - lx, fmaxf(hy - ly, hz - lz));
        float cx = 0.5f * (lx + hx), cy = 0.5f * (ly + hy), cz = 0.5f * (lz + hz);
        float thr = is_f ? f_thr : e_thr;
        if (ext <= thr) {
            float inv_cell = is_f ? f_inv_c0 : e_inv_c0;
            int dst_split = is_f ? f_split : e_split;
            int is_body = (dst_split >= 0 && i >= dst_split) ? 1 : 0;
            int mask = side0 - 1;
            int kx = ((int)floorf(cx * inv_cell)) & mask;
            int ky = ((int)floorf(cy * inv_cell)) & mask;
            int kz = ((int)floorf(cz * inv_cell)) & mask;
            int key = is_body * (side0 * side0 * side0) + kx + side0 * (ky + side0 * kz);
            if (is_f) { f_keys.data[i] = key; f_ranks.data[i] = atomicAdd(counts_both.data + key, 1); }
            else { e_keys.data[i] = key; e_ranks.data[i] = atomicAdd(counts_both.data + nb + key, 1); }
        } else {
            int slot = atomicAdd(scalars.data + (is_f ? 6 : 7), 1);
            if (is_f) {
                f_large_id.data[slot] = i;
                ((float*)f_large_ctr.data)[slot * 3 + 0] = cx;
                ((float*)f_large_ctr.data)[slot * 3 + 1] = cy;
                ((float*)f_large_ctr.data)[slot * 3 + 2] = cz;
            } else {
                e_large_id.data[slot] = i;
                ((float*)e_large_ctr.data)[slot * 3 + 0] = cx;
                ((float*)e_large_ctr.data)[slot * 3 + 1] = cy;
                ((float*)e_large_ctr.data)[slot * 3 + 2] = cz;
            }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) ext = fmaxf(ext, __shfl_down_sync(0xFFFFFFFFu, ext, offset));
    if (lane == 0) atomicMax(scalars.data + (is_f ? 0 : 1), __float_as_int(ext));
""")
def _prep_count_t0_impl(
    gid: wp.int32, pos4: wp.array[wp.vec4], faces: wp.array[wp.int32], edges: wp.array[wp.int32],
    f_hx_raw: wp.array[wp.uint32], f_hyz_raw: wp.array[wp.vec2ui],
    e_hx_raw: wp.array[wp.uint32], e_hyz_raw: wp.array[wp.vec2ui],
    counts_both: wp.array[wp.int32], f_keys: wp.array[wp.int32], f_ranks: wp.array[wp.int32],
    e_keys: wp.array[wp.int32], e_ranks: wp.array[wp.int32],
    f_large_id: wp.array[wp.int32], f_large_ctr: wp.array[wp.vec3],
    e_large_id: wp.array[wp.int32], e_large_ctr: wp.array[wp.vec3],
    scalars: wp.array[wp.int32], nf: wp.int32, ne: wp.int32, nb: wp.int32,
    f_thr: wp.float32, e_thr: wp.float32, f_inv_c0: wp.float32, e_inv_c0: wp.float32,
    side0: wp.int32, f_split: wp.int32, e_split: wp.int32,
): ...


@wp.func_native(_CUDA_COMMON + r"""
    int n_lf = scalars.data[6], n_le = scalars.data[7];
    int stride = gridDim.x * blockDim.x;
    int s0_vol = side0 * side0 * side0;
    const int s1 = 16;
    const int s1_vol = 4096;
    const int mask = 15;
    if (n_lf > 0) {
        float bound = __int_as_float(scalars.data[0]);
        float inv_cell = 1.0f / ((radius + 0.5f * bound) * 0.675f * 1.001f + 1.0e-6f);
        int base_off = (f_split >= 0 ? 2 : 1) * s0_vol;
        for (int k = gid; k < n_lf; k += stride) {
            int i = f_large_id.data[k];
            const float* ctr = (const float*)f_large_ctr.data + k * 3;
            int is_body = (f_split >= 0 && i >= f_split) ? 1 : 0;
            int kx = ((int)floorf(ctr[0] * inv_cell)) & mask;
            int ky = ((int)floorf(ctr[1] * inv_cell)) & mask;
            int kz = ((int)floorf(ctr[2] * inv_cell)) & mask;
            int key = base_off + is_body * s1_vol + kx + s1 * (ky + s1 * kz);
            f_keys.data[i] = key;
            f_ranks.data[i] = atomicAdd(counts_both.data + key, 1);
        }
    }
    if (n_le > 0) {
        float bound = __int_as_float(scalars.data[1]);
        float inv_cell = 1.0f / ((radius + bound) * 0.675f * 1.001f + 1.0e-6f);
        int base_off = (e_split >= 0 ? 2 : 1) * s0_vol;
        for (int k = gid; k < n_le; k += stride) {
            int i = e_large_id.data[k];
            const float* ctr = (const float*)e_large_ctr.data + k * 3;
            int is_body = (e_split >= 0 && i >= e_split) ? 1 : 0;
            int kx = ((int)floorf(ctr[0] * inv_cell)) & mask;
            int ky = ((int)floorf(ctr[1] * inv_cell)) & mask;
            int kz = ((int)floorf(ctr[2] * inv_cell)) & mask;
            int key = base_off + is_body * s1_vol + kx + s1 * (ky + s1 * kz);
            e_keys.data[i] = key;
            e_ranks.data[i] = atomicAdd(counts_both.data + nb + key, 1);
        }
    }
""")
def _count_t1_impl(
    gid: wp.int32, scalars: wp.array[wp.int32], counts_both: wp.array[wp.int32],
    f_keys: wp.array[wp.int32], f_ranks: wp.array[wp.int32],
    e_keys: wp.array[wp.int32], e_ranks: wp.array[wp.int32],
    f_large_id: wp.array[wp.int32], f_large_ctr: wp.array[wp.vec3],
    e_large_id: wp.array[wp.int32], e_large_ctr: wp.array[wp.vec3],
    nb: wp.int32, radius: wp.float32, side0: wp.int32, f_split: wp.int32, e_split: wp.int32,
): ...


@wp.func_native(_CUDA_COMMON + r"""
    int tg = blockIdx.x;
    int f_blocks = (nf + 255) >> 8;
    bool is_f = (tg < f_blocks);
    int i = (is_f ? tg : (tg - f_blocks)) * 256 + threadIdx.x;
    int N = is_f ? nf : ne;
    if (i >= N) return;
    if (is_f) {
        int dst = offsets_both.data[f_keys.data[i]] + f_ranks.data[i];
        const int* pr = faces.data + i * 3;
        ((int4*)f_meta.data)[dst] = make_int4(__ldg(pr), __ldg(pr + 1), __ldg(pr + 2), i);
        f_hx.data[dst] = f_hx_raw.data[i];
        ((uint2*)f_hyz.data)[dst] = ((const uint2*)f_hyz_raw.data)[i];
    } else {
        int e_base = offsets_both.data[nb];
        int dst = (offsets_both.data[nb + e_keys.data[i]] - e_base) + e_ranks.data[i];
        int2 ev = __ldg(((const int2*)edges.data) + i);
        ((int4*)e_meta.data)[dst] = make_int4(ev.x, ev.y, i, 0);
        e_hx.data[dst] = e_hx_raw.data[i];
        ((uint2*)e_hyz.data)[dst] = ((const uint2*)e_hyz_raw.data)[i];
    }
""")
def _scatter_both_impl(
    gid: wp.int32, faces: wp.array[wp.int32], edges: wp.array[wp.int32],
    offsets_both: wp.array[wp.int32],
    f_keys: wp.array[wp.int32], f_ranks: wp.array[wp.int32],
    f_hx_raw: wp.array[wp.uint32], f_hyz_raw: wp.array[wp.vec2ui],
    f_meta: wp.array[wp.vec4i], f_hx: wp.array[wp.uint32], f_hyz: wp.array[wp.vec2ui],
    e_keys: wp.array[wp.int32], e_ranks: wp.array[wp.int32],
    e_hx_raw: wp.array[wp.uint32], e_hyz_raw: wp.array[wp.vec2ui],
    e_meta: wp.array[wp.vec4i], e_hx: wp.array[wp.uint32], e_hyz: wp.array[wp.vec2ui],
    nf: wp.int32, ne: wp.int32, nb: wp.int32,
): ...


def _make_broad_vt_code(side0: int) -> str:
    s0_bits = 6 if side0 == 64 else 5
    s0_vol = side0 ** 3
    return _CUDA_COMMON + f"""
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    __shared__ int s_dst[4 * 64];
    const int wbase = warp_in_blk * 64;
    const int src = gid >> 5;
    if (src >= nrows) return;

    const float4 pv4 = __ldg(((const float4*)pos4.data) + src);
    const float px = pv4.x, py = pv4.y, pz = pv4.z;
    const float r_aabb = radius + 1.0e-6f;
    const float r_aabb_sq = r_aabb * r_aabb;

    const uint64_t b0 = has_res ? __ldg(bloom0.data + src) : 0ULL;
    const uint64_t b1 = (b0 != 0ULL) ? __ldg(bloom1.data + src) : 0ULL;
    const int4* adj_p = (const int4*)adj8.data;
    const int* off = offsets.data;
    const int4* meta = (const int4*)f_meta.data;
    const uint32_t* hx_p = p_hx.data;
    const uint2* hyz_p = (const uint2*)p_hyz.data;

    const int groups = (dst_split >= 0) ? 4 : 2;
    const float max_ext = __int_as_float(scalars.data[0]);
    int buf_n = 0;

    for (int group = 0; group < groups; ++group) {{
        int tier = (dst_split >= 0) ? (group >> 1) : group;
        int part = (dst_split >= 0) ? (group & 1) : 0;
        int s = tier ? 16 : {side0};
        int vol = tier ? 4096 : {s0_vol};
        int g_off = tier ? ((dst_split >= 0 ? 2 : 1) * {s0_vol} + part * 4096) : (part * {s0_vol});
        if (__ldg(off + g_off + vol) <= __ldg(off + g_off)) continue;
        if (dst_split >= 0 && part == 1 && src >= src_split) continue;

        int mask = s - 1;
        float bound = tier ? max_ext : threshold;
        float cell = (radius + 0.5f * bound) * 0.675f * 1.001f + 1.0e-6f;
        float inv_cell = 1.0f / cell;
        float margin = (radius + 0.5f * bound) * 1.0001f + 1.0e-7f;

        int x0 = (int)floorf((px - margin) * inv_cell), x1 = (int)floorf((px + margin) * inv_cell);
        int y0 = (int)floorf((py - margin) * inv_cell), y1 = (int)floorf((py + margin) * inv_cell);
        int z0 = (int)floorf((pz - margin) * inv_cell), z1 = (int)floorf((pz + margin) * inv_cell);

        int sx = min(x1 - x0 + 1, s), sy = min(y1 - y0 + 1, s), sz = min(z1 - z0 + 1, s);
        int fx0 = x0 & mask, x_end0 = min(fx0 + sx, s), x_wrap = max(fx0 + sx - s, 0);

        int s_start = 0, s_len = 0, half_lane = lane >> 1, seg = lane & 1;
        if (half_lane < sy * sz) {{
            int dy = half_lane % sy, dz = half_lane / sy;
            int yz_base = g_off + ((((z0 + dz) & mask) << (tier ? 4 : {s0_bits})) + ((y0 + dy) & mask)) * s;
            if (seg == 0) {{ s_start = __ldg(off + yz_base + fx0); s_len = __ldg(off + yz_base + x_end0) - s_start; }}
            else if (x_wrap > 0) {{ s_start = __ldg(off + yz_base); s_len = __ldg(off + yz_base + x_wrap) - s_start; }}
        }}
        int prefix = s_len;
        #pragma unroll
        for (int shift = 1; shift < 32; shift <<= 1) {{
            int n = __shfl_up_sync(0xFFFFFFFFu, prefix, shift);
            if (lane >= shift) prefix += n;
        }}
        int total = __shfl_sync(0xFFFFFFFFu, prefix, 31);

        for (int base = 0; base < total; base += 32) {{
            int idx = base + lane;
            bool ok = (idx < total);
            int j = _CH::map_strip_idx(s_start, prefix, ok ? idx : 0);
            if (ok) {{
                uint32_t hx = __ldg(hx_p + j);
                float lx = _CH::h_to_f((uint16_t)(hx & 0xFFFFu)), ux = _CH::h_to_f((uint16_t)(hx >> 16));
                if (px + r_aabb < lx || px - r_aabb > ux) ok = false;
                else {{
                    uint2 hyz = __ldg(hyz_p + j);
                    float ly = _CH::h_to_f((uint16_t)(hyz.x & 0xFFFFu)), uy = _CH::h_to_f((uint16_t)(hyz.x >> 16));
                    float lz = _CH::h_to_f((uint16_t)(hyz.y & 0xFFFFu)), uz = _CH::h_to_f((uint16_t)(hyz.y >> 16));
                    if (py + r_aabb < ly || py - r_aabb > uy || pz + r_aabb < lz || pz - r_aabb > uz) ok = false;
                    else {{
                        float gx = fmaxf(fmaxf(lx - px, px - ux), 0.0f);
                        float gy = fmaxf(fmaxf(ly - py, py - uy), 0.0f);
                        float gz = fmaxf(fmaxf(lz - pz, pz - uz), 0.0f);
                        if (fmaf(gx, gx, fmaf(gy, gy, gz * gz)) >= r_aabb_sq) ok = false;
                    }}
                }}
            }}
            if (ok) {{
                int4 fm = __ldg(meta + j);
                int v0 = fm.x, v1 = fm.y, v2 = fm.z;
                if (src == v0 || src == v1 || src == v2) ok = false;
                else if (use_adj8 && (
                    _CH::in_adj8(v0, adj_p, src) ||
                    _CH::in_adj8(v1, adj_p, src) ||
                    _CH::in_adj8(v2, adj_p, src))) ok = false;
                else if (b0 != 0ULL && _CH::is_filtered(src, fm.w, b0, b1, flt_off.data, flt_col.data)) ok = false;
            }}
            unsigned ok_mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok_mask) {{
                int k = __popc(ok_mask);
                int r = __popc(ok_mask & ((1u << lane) - 1u));
                if (ok) s_dst[wbase + buf_n + r] = j;
                buf_n += k;
                if (buf_n >= 32) {{
                    int slot_base = 0;
                    if (lane == 0) slot_base = atomicAdd(scalars.data + 2, 32);
                    slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
                    if (slot_base + lane < cand_cap) {{
                        cand_src.data[slot_base + lane] = src;
                        cand_dst.data[slot_base + lane] = s_dst[wbase + lane];
                    }}
                    buf_n -= 32;
                    if (lane < buf_n) s_dst[wbase + lane] = s_dst[wbase + 32 + lane];
                }}
            }}
        }}
    }}
    if (buf_n > 0) {{
        int slot_base = 0;
        if (lane == 0) slot_base = atomicAdd(scalars.data + 2, buf_n);
        slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
        if (lane < buf_n && slot_base + lane < cand_cap) {{
            cand_src.data[slot_base + lane] = src;
            cand_dst.data[slot_base + lane] = s_dst[wbase + lane];
        }}
    }}
"""


def _make_broad_ee_code(side0: int) -> str:
    s0_bits = 6 if side0 == 64 else 5
    s0_vol = side0 ** 3
    return _CUDA_COMMON + f"""
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    __shared__ int s_dst[4 * 64];
    const int wbase = warp_in_blk * 64;
    const int row = gid >> 5;
    if (row >= nrows) return;

    const int* off = offsets.data + nb;
    const int e_base = offsets.data[nb];
    const int4* meta = (const int4*)e_meta.data;
    const uint32_t* hx_p = p_hx.data;
    const uint2* hyz_p = (const uint2*)p_hyz.data;

    const int4 qm = __ldg(meta + row);
    const int ea = qm.x, eb = qm.y, src = qm.z;
    const float4* p4 = (const float4*)pos4.data;
    const float4 pa = __ldg(p4 + ea), pb = __ldg(p4 + eb);
    const float qlx = fminf(pa.x, pb.x), qhx_f = fmaxf(pa.x, pb.x);
    const float qly = fminf(pa.y, pb.y), qhy_f = fmaxf(pa.y, pb.y);
    const float qlz = fminf(pa.z, pb.z), qhz_f = fmaxf(pa.z, pb.z);

    const float r_aabb = radius + 1.0e-6f;
    const float r_aabb_sq = r_aabb * r_aabb;

    const uint64_t b0 = has_res ? __ldg(bloom0.data + src) : 0ULL;
    const uint64_t b1 = (b0 != 0ULL) ? __ldg(bloom1.data + src) : 0ULL;
    const int4* adj_p = (const int4*)adj8.data;

    const int groups = (dst_split >= 0) ? 4 : 2;
    const float max_ext = __int_as_float(scalars.data[1]);
    int buf_n = 0;

    for (int group = 0; group < groups; ++group) {{
        int tier = (dst_split >= 0) ? (group >> 1) : group;
        int part = (dst_split >= 0) ? (group & 1) : 0;
        int s = tier ? 16 : {side0};
        int vol = tier ? 4096 : {s0_vol};
        int g_off = tier ? ((dst_split >= 0 ? 2 : 1) * {s0_vol} + part * 4096) : (part * {s0_vol});
        int g_end = __ldg(off + g_off + vol) - e_base;
        if (g_end <= (__ldg(off + g_off) - e_base) || row >= g_end) continue;
        if (dst_split >= 0 && part == 1 && src >= src_split) continue;

        int mask = s - 1;
        float bound = tier ? max_ext : threshold;
        float cell = (radius + bound) * 0.675f * 1.001f + 1.0e-6f;
        float inv_cell = 1.0f / cell;
        float margin = (radius + 0.5f * bound) * 1.0001f + 1.0e-7f;

        int x0 = (int)floorf((qlx - margin) * inv_cell), x1 = (int)floorf((qhx_f + margin) * inv_cell);
        int y0 = (int)floorf((qly - margin) * inv_cell), y1 = (int)floorf((qhy_f + margin) * inv_cell);
        int z0 = (int)floorf((qlz - margin) * inv_cell), z1 = (int)floorf((qhz_f + margin) * inv_cell);

        int sx = min(x1 - x0 + 1, s), sy = min(y1 - y0 + 1, s), sz = min(z1 - z0 + 1, s);
        int fx0 = x0 & mask, x_end0 = min(fx0 + sx, s), x_wrap = max(fx0 + sx - s, 0);

        int s_start = 0, s_len = 0, half_lane = lane >> 1, seg = lane & 1;
        if (half_lane < sy * sz) {{
            int dy = half_lane % sy, dz = half_lane / sy;
            int yz_base = g_off + ((((z0 + dz) & mask) << (tier ? 4 : {s0_bits})) + ((y0 + dy) & mask)) * s;
            if (seg == 0) {{
                s_start = max(__ldg(off + yz_base + fx0) - e_base, row + 1);
                s_len = max((__ldg(off + yz_base + x_end0) - e_base) - s_start, 0);
            }} else if (x_wrap > 0) {{
                s_start = max(__ldg(off + yz_base) - e_base, row + 1);
                s_len = max((__ldg(off + yz_base + x_wrap) - e_base) - s_start, 0);
            }}
        }}
        int prefix = s_len;
        #pragma unroll
        for (int shift = 1; shift < 32; shift <<= 1) {{
            int n = __shfl_up_sync(0xFFFFFFFFu, prefix, shift);
            if (lane >= shift) prefix += n;
        }}
        int total = __shfl_sync(0xFFFFFFFFu, prefix, 31);

        for (int base = 0; base < total; base += 32) {{
            int idx = base + lane;
            bool ok = (idx < total);
            int j = _CH::map_strip_idx(s_start, prefix, ok ? idx : 0);
            if (ok) {{
                uint32_t hx = __ldg(hx_p + j);
                float lx = _CH::h_to_f((uint16_t)(hx & 0xFFFFu)), ux = _CH::h_to_f((uint16_t)(hx >> 16));
                if (qhx_f + r_aabb < lx || qlx - r_aabb > ux) ok = false;
                else {{
                    uint2 hyz = __ldg(hyz_p + j);
                    float ly = _CH::h_to_f((uint16_t)(hyz.x & 0xFFFFu)), uy = _CH::h_to_f((uint16_t)(hyz.x >> 16));
                    float lz = _CH::h_to_f((uint16_t)(hyz.y & 0xFFFFu)), uz = _CH::h_to_f((uint16_t)(hyz.y >> 16));
                    if (qhy_f + r_aabb < ly || qly - r_aabb > uy || qhz_f + r_aabb < lz || qlz - r_aabb > uz) ok = false;
                    else {{
                        float gx = fmaxf(fmaxf(lx - qhx_f, qlx - ux), 0.0f);
                        float gy = fmaxf(fmaxf(ly - qhy_f, qly - uy), 0.0f);
                        float gz = fmaxf(fmaxf(lz - qhz_f, qlz - uz), 0.0f);
                        if (fmaf(gx, gx, fmaf(gy, gy, gz * gz)) >= r_aabb_sq) ok = false;
                    }}
                }}
            }}
            if (ok) {{
                int4 cm = __ldg(meta + j);
                int c0 = cm.x, c1 = cm.y;
                if (ea == c0 || ea == c1 || eb == c0 || eb == c1) ok = false;
                else if (use_adj8 && (
                    _CH::in_adj8(c0, adj_p, ea) || _CH::in_adj8(c1, adj_p, ea) ||
                    _CH::in_adj8(c0, adj_p, eb) || _CH::in_adj8(c1, adj_p, eb))) ok = false;
                else if (b0 != 0ULL && _CH::is_filtered(src, cm.z, b0, b1, flt_off.data, flt_col.data)) ok = false;
            }}
            unsigned ok_mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok_mask) {{
                int k = __popc(ok_mask);
                int r = __popc(ok_mask & ((1u << lane) - 1u));
                if (ok) s_dst[wbase + buf_n + r] = j;
                buf_n += k;
                if (buf_n >= 32) {{
                    int slot_base = 0;
                    if (lane == 0) slot_base = atomicAdd(scalars.data + 3, 32);
                    slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
                    if (slot_base + lane < cand_cap) {{
                        cand_src.data[slot_base + lane] = row;
                        cand_dst.data[slot_base + lane] = s_dst[wbase + lane];
                    }}
                    buf_n -= 32;
                    if (lane < buf_n) s_dst[wbase + lane] = s_dst[wbase + 32 + lane];
                }}
            }}
        }}
    }}
    if (buf_n > 0) {{
        int slot_base = 0;
        if (lane == 0) slot_base = atomicAdd(scalars.data + 3, buf_n);
        slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
        if (lane < buf_n && slot_base + lane < cand_cap) {{
            cand_src.data[slot_base + lane] = row;
            cand_dst.data[slot_base + lane] = s_dst[wbase + lane];
        }}
    }}
"""


@wp.func_native(_make_broad_vt_code(64))
def _broad_vt64_impl(
    gid: wp.int32, nrows: wp.int32,
    pos4: wp.array[wp.vec4], scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32], f_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32], p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32], bloom0: wp.array[wp.uint64], bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32], flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32],
    cand_cap: wp.int32, radius: wp.float32, threshold: wp.float32,
    use_adj8: wp.int32, has_res: wp.int32, src_split: wp.int32, dst_split: wp.int32,
): ...


@wp.func_native(_make_broad_vt_code(32))
def _broad_vt32_impl(
    gid: wp.int32, nrows: wp.int32,
    pos4: wp.array[wp.vec4], scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32], f_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32], p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32], bloom0: wp.array[wp.uint64], bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32], flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32],
    cand_cap: wp.int32, radius: wp.float32, threshold: wp.float32,
    use_adj8: wp.int32, has_res: wp.int32, src_split: wp.int32, dst_split: wp.int32,
): ...


@wp.func_native(_make_broad_ee_code(64))
def _broad_ee64_impl(
    gid: wp.int32, nrows: wp.int32, nb: wp.int32,
    pos4: wp.array[wp.vec4], scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32], e_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32], p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32], bloom0: wp.array[wp.uint64], bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32], flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32],
    cand_cap: wp.int32, radius: wp.float32, threshold: wp.float32,
    use_adj8: wp.int32, has_res: wp.int32, src_split: wp.int32, dst_split: wp.int32,
): ...


@wp.func_native(_make_broad_ee_code(32))
def _broad_ee32_impl(
    gid: wp.int32, nrows: wp.int32, nb: wp.int32,
    pos4: wp.array[wp.vec4], scalars: wp.array[wp.int32],
    offsets: wp.array[wp.int32], e_meta: wp.array[wp.vec4i],
    p_hx: wp.array[wp.uint32], p_hyz: wp.array[wp.vec2ui],
    adj8: wp.array[wp.int32], bloom0: wp.array[wp.uint64], bloom1: wp.array[wp.uint64],
    flt_off: wp.array[wp.int32], flt_col: wp.array[wp.int32],
    cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32],
    cand_cap: wp.int32, radius: wp.float32, threshold: wp.float32,
    use_adj8: wp.int32, has_res: wp.int32, src_split: wp.int32, dst_split: wp.int32,
): ...


@wp.func_native(_CUDA_COMMON + r"""
    __shared__ int s_bcnt[16];
    if (threadIdx.x < 16) s_bcnt[threadIdx.x] = 0;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int n_cand = min(scalars.data[2], cand_cap);
    const int n_warps = (gridDim.x * blockDim.x) >> 5;
    const int warp_id = gid >> 5;
    const int total_chunks = (n_cand + 31) >> 5;
    const int c_per_warp = (total_chunks + n_warps - 1) / n_warps;
    const int c_start = warp_id * c_per_warp;
    const int c_end = min(c_start + c_per_warp, total_chunks);
    const float4* p4 = (const float4*)pos4.data;
    const int4* meta = (const int4*)f_meta.data;
    const float r2 = radius * radius;
    for (int chunk = c_start; chunk < c_end; ++chunk) {
        int i = (chunk << 5) + lane;
        bool ok = (i < n_cand);
        int src = ok ? __ldg(cand_src.data + i) : -1;
        int j   = ok ? __ldg(cand_dst.data + i) : 0;
        int src0 = __shfl_sync(0xFFFFFFFFu, src, 0);
        bool all_same = (__all_sync(0xFFFFFFFFu, !ok || src == src0) != 0);
        float4 pv;
        if (all_same) {
            if (lane == 0 && src0 >= 0) pv = __ldg(p4 + src0);
            pv.x = __shfl_sync(0xFFFFFFFFu, pv.x, 0);
            pv.y = __shfl_sync(0xFFFFFFFFu, pv.y, 0);
            pv.z = __shfl_sync(0xFFFFFFFFu, pv.z, 0);
        } else if (ok) {
            pv = __ldg(p4 + src);
        }
        int dst = 0;
        uint32_t bkt = 0u;
        if (ok) {
            int4 fm = __ldg(meta + j);
            dst = fm.w;
            float4 pa = __ldg(p4 + fm.x), pb = __ldg(p4 + fm.y), pc = __ldg(p4 + fm.z);
            float d2 = _CH::tri_within_radius_d2(
                make_float3(pv.x, pv.y, pv.z),
                make_float3(pa.x, pa.y, pa.z),
                make_float3(pb.x, pb.y, pb.z),
                make_float3(pc.x, pc.y, pc.z),
                radius, r2);
            ok = (d2 >= 0.0f);
            if (ok) bkt = _CH::dist_bucket(d2, radius);
        }
        unsigned hit_mask = __ballot_sync(0xFFFFFFFFu, ok);
        if (hit_mask) {
            int n_hits = __popc(hit_mask);
            int r = __popc(hit_mask & ((1u << lane) - 1u));
            int slot_base = 0;
            if (lane == 0) slot_base = atomicAdd(scalars.data + 4, n_hits);
            slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
            if (ok && slot_base + r < out_cap) {
                out_src.data[slot_base + r] = src;
                out_dst.data[slot_base + r] = (int)(((uint32_t)dst & 0x0FFFFFFFu) | (bkt << 28u));
                atomicAdd(&s_bcnt[bkt], 1);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16 && s_bcnt[threadIdx.x] > 0) {
        atomicAdd(scalars.data + 8 + threadIdx.x, s_bcnt[threadIdx.x]);
    }
""")
def _narrow_vt_impl(
    gid: wp.int32, pos4: wp.array[wp.vec4], f_meta: wp.array[wp.vec4i],
    cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32], scalars: wp.array[wp.int32],
    cand_cap: wp.int32, out_src: wp.array[wp.int32], out_dst: wp.array[wp.int32],
    out_cap: wp.int32, radius: wp.float32,
): ...


@wp.func_native(_CUDA_COMMON + r"""
    __shared__ int s_bcnt[16];
    if (threadIdx.x < 16) s_bcnt[threadIdx.x] = 0;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int n_cand = min(scalars.data[3], cand_cap);
    const int n_warps = (gridDim.x * blockDim.x) >> 5;
    const int warp_id = gid >> 5;
    const int total_chunks = (n_cand + 31) >> 5;
    const int c_per_warp = (total_chunks + n_warps - 1) / n_warps;
    const int c_start = warp_id * c_per_warp;
    const int c_end = min(c_start + c_per_warp, total_chunks);
    const float4* p4 = (const float4*)pos4.data;
    const int4* meta = (const int4*)e_meta.data;
    const float r2 = radius * radius;
    const float max_ext = __int_as_float(scalars.data[1]);
    for (int chunk = c_start; chunk < c_end; ++chunk) {
        int i = (chunk << 5) + lane;
        bool ok = (i < n_cand);
        int row = ok ? __ldg(cand_src.data + i) : -1;
        int j   = ok ? __ldg(cand_dst.data + i) : 0;
        int row0 = __shfl_sync(0xFFFFFFFFu, row, 0);
        bool all_same = (__all_sync(0xFFFFFFFFu, !ok || row == row0) != 0);
        float3 p0, p1, u;
        float a = 0.0f, inv_a = 0.0f;
        int src = 0;
        if (all_same) {
            if (lane == 0 && row0 >= 0) {
                int4 qm = __ldg(meta + row0);
                src = qm.z;
                float4 pa0 = __ldg(p4 + qm.x), pa1 = __ldg(p4 + qm.y);
                p0 = make_float3(pa0.x, pa0.y, pa0.z); p1 = make_float3(pa1.x, pa1.y, pa1.z);
                u = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
                a = fmaf(u.x, u.x, fmaf(u.y, u.y, u.z * u.z));
                inv_a = (a > eps) ? (1.0f / a) : 0.0f;
            }
            src  = __shfl_sync(0xFFFFFFFFu, src, 0);
            p0.x = __shfl_sync(0xFFFFFFFFu, p0.x, 0); p0.y = __shfl_sync(0xFFFFFFFFu, p0.y, 0); p0.z = __shfl_sync(0xFFFFFFFFu, p0.z, 0);
            p1.x = __shfl_sync(0xFFFFFFFFu, p1.x, 0); p1.y = __shfl_sync(0xFFFFFFFFu, p1.y, 0); p1.z = __shfl_sync(0xFFFFFFFFu, p1.z, 0);
            u.x  = __shfl_sync(0xFFFFFFFFu, u.x, 0);  u.y  = __shfl_sync(0xFFFFFFFFu, u.y, 0);  u.z  = __shfl_sync(0xFFFFFFFFu, u.z, 0);
            a    = __shfl_sync(0xFFFFFFFFu, a, 0);    inv_a = __shfl_sync(0xFFFFFFFFu, inv_a, 0);
        } else if (ok) {
            int4 qm = __ldg(meta + row);
            src = qm.z;
            float4 pa0 = __ldg(p4 + qm.x), pa1 = __ldg(p4 + qm.y);
            p0 = make_float3(pa0.x, pa0.y, pa0.z); p1 = make_float3(pa1.x, pa1.y, pa1.z);
            u = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
            a = fmaf(u.x, u.x, fmaf(u.y, u.y, u.z * u.z));
            inv_a = (a > eps) ? (1.0f / a) : 0.0f;
        }
        int dst = 0;
        uint32_t bkt = 0u;
        if (ok) {
            int4 cm = __ldg(meta + j);
            dst = cm.z;
            float4 pb0 = __ldg(p4 + cm.x), pb1 = __ldg(p4 + cm.y);
            float3 c0 = make_float3(pb0.x, pb0.y, pb0.z), c1 = make_float3(pb1.x, pb1.y, pb1.z);
            float d2 = _CH::seg_dist_sq_fast(p0, u, a, inv_a, c0, c1, eps);
            if (d2 < r2 * 0.9995f) {
                ok = true;
            } else if (d2 > r2 * 1.0005f) {
                ok = false;
            } else {
                ok = _CH::seg_dist_exact_lt(p0, p1, c0, c1, src, dst, max_ext, radius, eps);
            }
            if (ok) {
                // When edge length^2 <= eps (e.g. fine tet meshes), seg_dist_sq_fast matches grid's
                // endpoint fallback for inclusion, while DAT/Energy use true geometric distance.
                // Compute true geometric d2 for the conservative distance bucket lower bound.
                float3 v = make_float3(c1.x - c0.x, c1.y - c0.y, c1.z - c0.z);
                float e_len2 = fmaf(v.x, v.x, fmaf(v.y, v.y, v.z * v.z));
                float d2_bkt = d2;
                if (a <= eps || e_len2 <= eps) {
                    float inv_a_g = (a > 1.0e-24f) ? (1.0f / a) : 0.0f;
                    float d2_g = _CH::seg_dist_sq_fast(p0, u, a, inv_a_g, c0, c1, 1.0e-24f);
                    if (d2_g < d2_bkt) d2_bkt = d2_g;
                }
                bkt = _CH::dist_bucket(d2_bkt, radius);
            }
        }
        unsigned hit_mask = __ballot_sync(0xFFFFFFFFu, ok);
        if (hit_mask) {
            int n_hits = __popc(hit_mask);
            int r = __popc(hit_mask & ((1u << lane) - 1u));
            int slot_base = 0;
            if (lane == 0) slot_base = atomicAdd(scalars.data + 5, n_hits);
            slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
            if (ok && slot_base + r < out_cap) {
                int lo = min(src, dst), hi = max(src, dst);
                out_src.data[slot_base + r] = lo;
                out_dst.data[slot_base + r] = (int)(((uint32_t)hi & 0x0FFFFFFFu) | (bkt << 28u));
                atomicAdd(&s_bcnt[bkt], 1);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 16 && s_bcnt[threadIdx.x] > 0) {
        atomicAdd(scalars.data + 24 + threadIdx.x, s_bcnt[threadIdx.x]);
    }
""")
def _narrow_ee_impl(
    gid: wp.int32, pos4: wp.array[wp.vec4], e_meta: wp.array[wp.vec4i],
    cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32], scalars: wp.array[wp.int32],
    cand_cap: wp.int32, out_src: wp.array[wp.int32], out_dst: wp.array[wp.int32],
    out_cap: wp.int32, radius: wp.float32, eps: wp.float32,
): ...


@wp.func_native(r"""
    if (gid == 0) {
        int vt_cand = scalars.data[2], ee_cand = scalars.data[3];
        int vt_out = scalars.data[4], ee_out = scalars.data[5];
        summary.data[0] = (int64_t)vt_out;
        summary.data[1] = (int64_t)((vt_cand > cand_cap) ? vt_cand : vt_out);
        summary.data[2] = (int64_t)ee_out;
        summary.data[3] = (int64_t)((ee_cand > cand_cap) ? ee_cand : ee_out);
    }
""")
def _write_summary_impl(gid: wp.int32, scalars: wp.array[wp.int32], summary: wp.array[wp.int64], cand_cap: wp.int32): ...


@wp.func_native(r"""
    if (gid == 0) {
        int acc = 0;
        for (int b = 0; b < 16; ++b) {
            bcur.data[b] = acc;
            acc += scalars.data[8 + b];
            bucket_ends.data[b] = acc;
        }
        acc = 0;
        for (int b = 0; b < 16; ++b) {
            bcur.data[16 + b] = acc;
            acc += scalars.data[24 + b];
            bucket_ends.data[16 + b] = acc;
        }
    }
""")
def _bucket_prefix_impl(gid: wp.int32, scalars: wp.array[wp.int32],
                        bcur: wp.array[wp.int32], bucket_ends: wp.array[wp.int32]): ...


# Coalesced block-radix 16-bucket scatter for VT and EE pairs (replaces plain copy_pairs/copy_exact).
@wp.func_native(r"""
    __shared__ int s_cnt[16], s_off[16], s_gbase[16];
    __shared__ int s_src[256], s_dst[256];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int n_vt = (use_status ? status.data[4] : n_vt_arg);
    const int n_ee = (use_status ? status.data[5] : n_ee_arg);

    for (int base = blockIdx.x * 256; base < n_vt; base += stride) {
        if (tid < 16) s_cnt[tid] = 0;
        __syncthreads();
        int i = base + tid;
        bool valid = (i < n_vt);
        int src = 0, dst = 0;
        uint32_t bkt = 0u;
        int lr = 0;
        if (valid) {
            src = vt_osrc.data[i];
            uint32_t raw = (uint32_t)vt_odst.data[i];
            bkt = raw >> 28u;
            dst = (int)(raw & 0x0FFFFFFFu);
            lr = atomicAdd(&s_cnt[bkt], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int b = 0; b < 16; ++b) {
                s_off[b] = acc;
                acc += s_cnt[b];
                s_gbase[b] = (s_cnt[b] > 0) ? atomicAdd(bcur.data + b, s_cnt[b]) : 0;
            }
        }
        __syncthreads();
        if (valid) {
            int pos = s_off[bkt] + lr;
            s_src[pos] = remap ? surface_ids.data[src] : src;
            s_dst[pos] = dst;
        }
        __syncthreads();
        if (valid) {
            int b = 0;
            if (tid >= s_off[b + 8]) b += 8;
            if (tid >= s_off[b + 4]) b += 4;
            if (tid >= s_off[b + 2]) b += 2;
            if (tid >= s_off[b + 1]) b += 1;
            int gpos = s_gbase[b] + (tid - s_off[b]);
            dst_v.data[gpos] = s_src[tid];
            dst_f.data[gpos] = s_dst[tid];
        }
        __syncthreads();
    }

    for (int base = blockIdx.x * 256; base < n_ee; base += stride) {
        if (tid < 16) s_cnt[tid] = 0;
        __syncthreads();
        int i = base + tid;
        bool valid = (i < n_ee);
        int src = 0, dst = 0;
        uint32_t bkt = 0u;
        int lr = 0;
        if (valid) {
            src = ee_osrc.data[i];
            uint32_t raw = (uint32_t)ee_odst.data[i];
            bkt = raw >> 28u;
            dst = (int)(raw & 0x0FFFFFFFu);
            lr = atomicAdd(&s_cnt[bkt], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int b = 0; b < 16; ++b) {
                s_off[b] = acc;
                acc += s_cnt[b];
                s_gbase[b] = (s_cnt[b] > 0) ? atomicAdd(bcur.data + 16 + b, s_cnt[b]) : 0;
            }
        }
        __syncthreads();
        if (valid) {
            int pos = s_off[bkt] + lr;
            s_src[pos] = src;
            s_dst[pos] = dst;
        }
        __syncthreads();
        if (valid) {
            int b = 0;
            if (tid >= s_off[b + 8]) b += 8;
            if (tid >= s_off[b + 4]) b += 4;
            if (tid >= s_off[b + 2]) b += 2;
            if (tid >= s_off[b + 1]) b += 1;
            int gpos = s_gbase[b] + (tid - s_off[b]);
            dst_a.data[gpos] = s_src[tid];
            dst_b.data[gpos] = s_dst[tid];
        }
        __syncthreads();
    }
""")
def _scatter_bucketed_impl(
    gid: wp.int32, use_status: wp.int32, status: wp.array[wp.int32], n_vt_arg: wp.int32, n_ee_arg: wp.int32,
    bcur: wp.array[wp.int32],
    vt_osrc: wp.array[wp.int32], vt_odst: wp.array[wp.int32],
    ee_osrc: wp.array[wp.int32], ee_odst: wp.array[wp.int32],
    dst_v: wp.array[wp.int32], dst_f: wp.array[wp.int32],
    dst_a: wp.array[wp.int32], dst_b: wp.array[wp.int32],
    surface_ids: wp.array[wp.int32], remap: wp.int32,
): ...


@wp.func_native(r"""
    __shared__ int s_cnt[96];
    const int tid = threadIdx.x;
    if (tid < 96) s_cnt[tid] = 0;
    __syncthreads();

    int vt_cand = scalars.data[2], ee_cand = scalars.data[3];
    int n_vt = scalars.data[4], n_ee = scalars.data[5];
    if (vt_cand > cand_cap || ee_cand > cand_cap || n_vt > eng_vt_cap || n_ee > eng_ee_cap) return;

    const int stride = gridDim.x * blockDim.x;
    for (int i = gid; i < n_vt; i += stride) {
        int v = vt_osrc.data[i];
        if (has_unused && surf_mask.data[v] == 0) continue;
        uint32_t raw = (uint32_t)vt_odst.data[i];
        int bkt = (int)(raw >> 28u);
        int f = (int)(raw & 0x0FFFFFFFu);
        atomicAdd(&s_cnt[bkt], 1);
        if (f < nf) {
            if (v < nv) atomicAdd(&s_cnt[32 + bkt], 1);
            else        atomicAdd(&s_cnt[64 + bkt], 1);
        }
    }
    for (int i = gid; i < n_ee; i += stride) {
        int ea = ee_osrc.data[i];
        uint32_t raw = (uint32_t)ee_odst.data[i];
        int bkt = (int)(raw >> 28u);
        int eb = (int)(raw & 0x0FFFFFFFu);
        atomicAdd(&s_cnt[16 + bkt], 1);
        if (ea < ne) {
            if (eb < ne) atomicAdd(&s_cnt[48 + bkt], 1);
            else         atomicAdd(&s_cnt[80 + bkt], 1);
        }
    }
    __syncthreads();
    if (tid < 96 && s_cnt[tid] > 0) {
        atomicAdd(jbcnt.data + tid, s_cnt[tid]);
    }
""")
def _joint_count_impl(
    gid: wp.int32, scalars: wp.array[wp.int32],
    vt_osrc: wp.array[wp.int32], vt_odst: wp.array[wp.int32],
    ee_osrc: wp.array[wp.int32], ee_odst: wp.array[wp.int32],
    surf_mask: wp.array[wp.int32], jbcnt: wp.array[wp.int32],
    nv: wp.int32, nf: wp.int32, ne: wp.int32, has_unused: wp.int32,
    cand_cap: wp.int32, eng_vt_cap: wp.int32, eng_ee_cap: wp.int32,
): ...


@wp.func_native(r"""
    if (gid == 0) {
        int vt_cand = scalars.data[2], ee_cand = scalars.data[3];
        int vt_out = scalars.data[4], ee_out = scalars.data[5];
        bool eng_ok = (vt_cand <= cand_cap && ee_cand <= cand_cap &&
                       vt_out <= eng_vt_cap && ee_out <= eng_ee_cap);
        int tot[6];
        for (int g = 0; g < 6; ++g) {
            int acc = 0;
            for (int b = 0; b < 16; ++b) {
                int idx = g * 16 + b;
                int c = jbcnt.data[idx];
                jbcnt.data[idx] = 0;
                jbcur.data[idx] = acc;
                acc += c;
                if (g == 0) all_bends.data[b] = acc;
                else if (g == 1) all_bends.data[16 + b] = acc;
                else if (g == 2) cloth_bends.data[b] = acc;
                else if (g == 3) cloth_bends.data[16 + b] = acc;
                else if (g == 4) cross_bends.data[b] = acc;
                else cross_bends.data[16 + b] = acc;
            }
            tot[g] = acc;
        }
        if (eng_ok) {
            bool cap_ok = (tot[0] <= all_vt_cap && tot[1] <= all_ee_cap &&
                           tot[2] <= cloth_vt_cap && tot[3] <= cloth_ee_cap &&
                           tot[4] <= cross_vt_cap && tot[5] <= cross_ee_cap);
            for (int g = 0; g < 6; ++g) jcounts.data[g] = tot[g];
            safe.data[0] = cap_ok ? 1 : 0;
        } else {
            jcounts.data[0] = (vt_cand > vt_out) ? vt_cand : vt_out;
            jcounts.data[1] = (ee_cand > ee_out) ? ee_cand : ee_out;
            jcounts.data[2] = 0;
            jcounts.data[3] = 0;
            jcounts.data[4] = 0;
            jcounts.data[5] = 0;
            safe.data[0] = 0;
        }
    }
""")
def _joint_prefix_impl(
    gid: wp.int32, scalars: wp.array[wp.int32], jbcnt: wp.array[wp.int32],
    jbcur: wp.array[wp.int32],
    all_bends: wp.array[wp.int32], cloth_bends: wp.array[wp.int32], cross_bends: wp.array[wp.int32],
    jcounts: wp.array[wp.int32], safe: wp.array[wp.int32],
    cand_cap: wp.int32, eng_vt_cap: wp.int32, eng_ee_cap: wp.int32,
    all_vt_cap: wp.int32, all_ee_cap: wp.int32,
    cloth_vt_cap: wp.int32, cloth_ee_cap: wp.int32,
    cross_vt_cap: wp.int32, cross_ee_cap: wp.int32,
): ...


@wp.func_native(r"""
    if (safe.data[0] == 0) return;
    __shared__ int s_cnt_a[16], s_off_a[16], s_gb_a[16];
    __shared__ int s_cnt_s[32], s_off_s[32], s_gb_s[32];
    __shared__ int s_tot[2];
    __shared__ int s_asrc[256], s_adst[256], s_ssrc[256], s_sdst[256];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;
    const int n_vt = scalars.data[4];
    const int n_ee = scalars.data[5];

    for (int base = blockIdx.x * 256; base < n_vt; base += stride) {
        if (tid < 16) s_cnt_a[tid] = 0;
        if (tid < 32) s_cnt_s[tid] = 0;
        __syncthreads();
        int i = base + tid;
        bool valid_a = false;
        int sub_b = -1;
        int v = 0, f = 0, bkt = 0, lr_a = 0, lr_s = 0;
        if (i < n_vt) {
            v = vt_osrc.data[i];
            if (!has_unused || surf_mask.data[v] != 0) {
                uint32_t raw = (uint32_t)vt_odst.data[i];
                bkt = (int)(raw >> 28u);
                f = (int)(raw & 0x0FFFFFFFu);
                valid_a = true;
                lr_a = atomicAdd(&s_cnt_a[bkt], 1);
                if (f < nf) {
                    sub_b = (v < nv) ? bkt : (16 + bkt);
                    lr_s = atomicAdd(&s_cnt_s[sub_b], 1);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int b = 0; b < 16; ++b) {
                s_off_a[b] = acc;
                acc += s_cnt_a[b];
                s_gb_a[b] = (s_cnt_a[b] > 0) ? atomicAdd(jbcur.data + b, s_cnt_a[b]) : 0;
            }
            s_tot[0] = acc;
            acc = 0;
            for (int b = 0; b < 16; ++b) {
                s_off_s[b] = acc;
                acc += s_cnt_s[b];
                s_gb_s[b] = (s_cnt_s[b] > 0) ? atomicAdd(jbcur.data + 32 + b, s_cnt_s[b]) : 0;
            }
            for (int b = 0; b < 16; ++b) {
                s_off_s[16 + b] = acc;
                acc += s_cnt_s[16 + b];
                s_gb_s[16 + b] = (s_cnt_s[16 + b] > 0) ? atomicAdd(jbcur.data + 64 + b, s_cnt_s[16 + b]) : 0;
            }
            s_tot[1] = acc;
        }
        __syncthreads();
        if (valid_a) {
            int pos = s_off_a[bkt] + lr_a;
            s_asrc[pos] = v;
            s_adst[pos] = f;
        }
        if (sub_b >= 0) {
            int pos = s_off_s[sub_b] + lr_s;
            s_ssrc[pos] = v;
            s_sdst[pos] = f;
        }
        __syncthreads();
        if (tid < s_tot[0]) {
            int b = 0;
            if (tid >= s_off_a[b + 8]) b += 8;
            if (tid >= s_off_a[b + 4]) b += 4;
            if (tid >= s_off_a[b + 2]) b += 2;
            if (tid >= s_off_a[b + 1]) b += 1;
            int gpos = s_gb_a[b] + (tid - s_off_a[b]);
            all_v.data[gpos] = s_asrc[tid];
            all_f.data[gpos] = s_adst[tid];
        }
        if (tid < s_tot[1]) {
            int b = 0;
            if (tid >= s_off_s[b + 16]) b += 16;
            if (tid >= s_off_s[b + 8])  b += 8;
            if (tid >= s_off_s[b + 4])  b += 4;
            if (tid >= s_off_s[b + 2])  b += 2;
            if (tid >= s_off_s[b + 1])  b += 1;
            int gpos = s_gb_s[b] + (tid - s_off_s[b]);
            if (b < 16) {
                cloth_v.data[gpos] = s_ssrc[tid];
                cloth_f.data[gpos] = s_sdst[tid];
            } else {
                cross_v.data[gpos] = s_ssrc[tid];
                cross_f.data[gpos] = s_sdst[tid];
            }
        }
        __syncthreads();
    }

    for (int base = blockIdx.x * 256; base < n_ee; base += stride) {
        if (tid < 16) s_cnt_a[tid] = 0;
        if (tid < 32) s_cnt_s[tid] = 0;
        __syncthreads();
        int i = base + tid;
        bool valid_a = false;
        int sub_b = -1;
        int ea = 0, eb = 0, bkt = 0, lr_a = 0, lr_s = 0;
        if (i < n_ee) {
            ea = ee_osrc.data[i];
            uint32_t raw = (uint32_t)ee_odst.data[i];
            bkt = (int)(raw >> 28u);
            eb = (int)(raw & 0x0FFFFFFFu);
            valid_a = true;
            lr_a = atomicAdd(&s_cnt_a[bkt], 1);
            if (ea < ne) {
                sub_b = (eb < ne) ? bkt : (16 + bkt);
                lr_s = atomicAdd(&s_cnt_s[sub_b], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int b = 0; b < 16; ++b) {
                s_off_a[b] = acc;
                acc += s_cnt_a[b];
                s_gb_a[b] = (s_cnt_a[b] > 0) ? atomicAdd(jbcur.data + 16 + b, s_cnt_a[b]) : 0;
            }
            s_tot[0] = acc;
            acc = 0;
            for (int b = 0; b < 16; ++b) {
                s_off_s[b] = acc;
                acc += s_cnt_s[b];
                s_gb_s[b] = (s_cnt_s[b] > 0) ? atomicAdd(jbcur.data + 48 + b, s_cnt_s[b]) : 0;
            }
            for (int b = 0; b < 16; ++b) {
                s_off_s[16 + b] = acc;
                acc += s_cnt_s[16 + b];
                s_gb_s[16 + b] = (s_cnt_s[16 + b] > 0) ? atomicAdd(jbcur.data + 80 + b, s_cnt_s[16 + b]) : 0;
            }
            s_tot[1] = acc;
        }
        __syncthreads();
        if (valid_a) {
            int pos = s_off_a[bkt] + lr_a;
            s_asrc[pos] = ea;
            s_adst[pos] = eb;
        }
        if (sub_b >= 0) {
            int pos = s_off_s[sub_b] + lr_s;
            s_ssrc[pos] = ea;
            s_sdst[pos] = eb;
        }
        __syncthreads();
        if (tid < s_tot[0]) {
            int b = 0;
            if (tid >= s_off_a[b + 8]) b += 8;
            if (tid >= s_off_a[b + 4]) b += 4;
            if (tid >= s_off_a[b + 2]) b += 2;
            if (tid >= s_off_a[b + 1]) b += 1;
            int gpos = s_gb_a[b] + (tid - s_off_a[b]);
            all_a.data[gpos] = s_asrc[tid];
            all_b.data[gpos] = s_adst[tid];
        }
        if (tid < s_tot[1]) {
            int b = 0;
            if (tid >= s_off_s[b + 16]) b += 16;
            if (tid >= s_off_s[b + 8])  b += 8;
            if (tid >= s_off_s[b + 4])  b += 4;
            if (tid >= s_off_s[b + 2])  b += 2;
            if (tid >= s_off_s[b + 1])  b += 1;
            int gpos = s_gb_s[b] + (tid - s_off_s[b]);
            if (b < 16) {
                cloth_a.data[gpos] = s_ssrc[tid];
                cloth_b.data[gpos] = s_sdst[tid];
            } else {
                cross_a.data[gpos] = s_ssrc[tid];
                cross_b.data[gpos] = s_sdst[tid];
            }
        }
        __syncthreads();
    }
""")
def _joint_scatter_impl(
    gid: wp.int32, scalars: wp.array[wp.int32], safe: wp.array[wp.int32],
    jbcur: wp.array[wp.int32],
    vt_osrc: wp.array[wp.int32], vt_odst: wp.array[wp.int32],
    ee_osrc: wp.array[wp.int32], ee_odst: wp.array[wp.int32],
    surf_mask: wp.array[wp.int32],
    all_v: wp.array[wp.int32], all_f: wp.array[wp.int32],
    all_a: wp.array[wp.int32], all_b: wp.array[wp.int32],
    cloth_v: wp.array[wp.int32], cloth_f: wp.array[wp.int32],
    cloth_a: wp.array[wp.int32], cloth_b: wp.array[wp.int32],
    cross_v: wp.array[wp.int32], cross_f: wp.array[wp.int32],
    cross_a: wp.array[wp.int32], cross_b: wp.array[wp.int32],
    nv: wp.int32, nf: wp.int32, ne: wp.int32, has_unused: wp.int32,
): ...


@wp.kernel(grid_stride=False)
def _k_joint_count(
    scalars: wp.array[wp.int32],
    vt_osrc: wp.array[wp.int32], vt_odst: wp.array[wp.int32],
    ee_osrc: wp.array[wp.int32], ee_odst: wp.array[wp.int32],
    surf_mask: wp.array[wp.int32], jbcnt: wp.array[wp.int32],
    nv: int, nf: int, ne: int, has_unused: int,
    cand_cap: int, eng_vt_cap: int, eng_ee_cap: int,
):
    _joint_count_impl(wp.tid(), scalars, vt_osrc, vt_odst, ee_osrc, ee_odst,
                      surf_mask, jbcnt, nv, nf, ne, has_unused, cand_cap, eng_vt_cap, eng_ee_cap)


@wp.kernel(grid_stride=False)
def _k_joint_prefix(
    scalars: wp.array[wp.int32], jbcnt: wp.array[wp.int32], jbcur: wp.array[wp.int32],
    all_bends: wp.array[wp.int32], cloth_bends: wp.array[wp.int32], cross_bends: wp.array[wp.int32],
    jcounts: wp.array[wp.int32], safe: wp.array[wp.int32],
    cand_cap: int, eng_vt_cap: int, eng_ee_cap: int,
    all_vt_cap: int, all_ee_cap: int,
    cloth_vt_cap: int, cloth_ee_cap: int,
    cross_vt_cap: int, cross_ee_cap: int,
):
    _joint_prefix_impl(wp.tid(), scalars, jbcnt, jbcur,
                       all_bends, cloth_bends, cross_bends, jcounts, safe,
                       cand_cap, eng_vt_cap, eng_ee_cap,
                       all_vt_cap, all_ee_cap, cloth_vt_cap, cloth_ee_cap, cross_vt_cap, cross_ee_cap)


@wp.kernel(grid_stride=False)
def _k_joint_scatter(
    scalars: wp.array[wp.int32], safe: wp.array[wp.int32], jbcur: wp.array[wp.int32],
    vt_osrc: wp.array[wp.int32], vt_odst: wp.array[wp.int32],
    ee_osrc: wp.array[wp.int32], ee_odst: wp.array[wp.int32],
    surf_mask: wp.array[wp.int32],
    all_v: wp.array[wp.int32], all_f: wp.array[wp.int32],
    all_a: wp.array[wp.int32], all_b: wp.array[wp.int32],
    cloth_v: wp.array[wp.int32], cloth_f: wp.array[wp.int32],
    cloth_a: wp.array[wp.int32], cloth_b: wp.array[wp.int32],
    cross_v: wp.array[wp.int32], cross_f: wp.array[wp.int32],
    cross_a: wp.array[wp.int32], cross_b: wp.array[wp.int32],
    nv: int, nf: int, ne: int, has_unused: int,
):
    _joint_scatter_impl(wp.tid(), scalars, safe, jbcur,
                        vt_osrc, vt_odst, ee_osrc, ee_odst, surf_mask,
                        all_v, all_f, all_a, all_b,
                        cloth_v, cloth_f, cloth_a, cloth_b,
                        cross_v, cross_f, cross_a, cross_b,
                        nv, nf, ne, has_unused)


@wp.kernel(grid_stride=False)
def _k_build_bloom(rows: wp.array[wp.int32], cols: wp.array[wp.int32],
                   b0: wp.array[wp.uint64], b1: wp.array[wp.uint64]):
    _build_bloom_impl(wp.tid(), rows, cols, b0, b1)


@wp.kernel(grid_stride=False)
def _k_verify_adj8_vt(n_verts: int, nf: int, n_flt: int, adj8: wp.array[wp.int32], faces: wp.array[wp.int32],
                      v2f_off: wp.array[wp.int32], v2f_id: wp.array[wp.int32], flt_sorted: wp.array[wp.int64],
                      ok_flag: wp.array[wp.int32], src_split: int, dst_split: int):
    _verify_adj8_vt_impl(wp.tid(), n_verts, nf, n_flt, adj8, faces, v2f_off, v2f_id, flt_sorted, ok_flag,
                         src_split, dst_split)


@wp.kernel(grid_stride=False)
def _k_verify_adj8_ee(ne: int, n_flt: int, adj8: wp.array[wp.int32], edges: wp.array[wp.int32],
                      v2e_off: wp.array[wp.int32], v2e_id: wp.array[wp.int32], flt_sorted: wp.array[wp.int64],
                      ok_flag: wp.array[wp.int32], src_split: int, dst_split: int):
    _verify_adj8_ee_impl(wp.tid(), ne, n_flt, adj8, edges, v2e_off, v2e_id, flt_sorted, ok_flag,
                         src_split, dst_split)


@wp.kernel(grid_stride=False)
def _k_reset_pack(x: wp.array[wp.vec3], pos4: wp.array[wp.vec4], counts_both: wp.array[wp.int32],
                  scalars: wp.array[wp.int32], V: int, nb2: int):
    _reset_pack_impl(wp.tid(), x, pos4, counts_both, scalars, V, nb2)


@wp.kernel(grid_stride=False)
def _k_prep_count_t0(pos4: wp.array[wp.vec4], faces: wp.array[wp.int32], edges: wp.array[wp.int32],
                     f_hx_raw: wp.array[wp.uint32], f_hyz_raw: wp.array[wp.vec2ui],
                     e_hx_raw: wp.array[wp.uint32], e_hyz_raw: wp.array[wp.vec2ui],
                     counts_both: wp.array[wp.int32], f_keys: wp.array[wp.int32], f_ranks: wp.array[wp.int32],
                     e_keys: wp.array[wp.int32], e_ranks: wp.array[wp.int32],
                     f_large_id: wp.array[wp.int32], f_large_ctr: wp.array[wp.vec3],
                     e_large_id: wp.array[wp.int32], e_large_ctr: wp.array[wp.vec3],
                     scalars: wp.array[wp.int32], nf: int, ne: int, nb: int,
                     f_thr: float, e_thr: float, f_inv_c0: float, e_inv_c0: float,
                     side0: int, f_split: int, e_split: int):
    _prep_count_t0_impl(wp.tid(), pos4, faces, edges, f_hx_raw, f_hyz_raw, e_hx_raw, e_hyz_raw,
                        counts_both, f_keys, f_ranks, e_keys, e_ranks,
                        f_large_id, f_large_ctr, e_large_id, e_large_ctr,
                        scalars, nf, ne, nb, f_thr, e_thr, f_inv_c0, e_inv_c0, side0, f_split, e_split)


@wp.kernel(grid_stride=False)
def _k_count_t1(scalars: wp.array[wp.int32], counts_both: wp.array[wp.int32],
                f_keys: wp.array[wp.int32], f_ranks: wp.array[wp.int32],
                e_keys: wp.array[wp.int32], e_ranks: wp.array[wp.int32],
                f_large_id: wp.array[wp.int32], f_large_ctr: wp.array[wp.vec3],
                e_large_id: wp.array[wp.int32], e_large_ctr: wp.array[wp.vec3],
                nb: int, radius: float, side0: int, f_split: int, e_split: int):
    _count_t1_impl(wp.tid(), scalars, counts_both, f_keys, f_ranks, e_keys, e_ranks,
                   f_large_id, f_large_ctr, e_large_id, e_large_ctr, nb, radius, side0, f_split, e_split)


@wp.kernel(grid_stride=False)
def _k_scatter_both(faces: wp.array[wp.int32], edges: wp.array[wp.int32],
                    offsets_both: wp.array[wp.int32],
                    f_keys: wp.array[wp.int32], f_ranks: wp.array[wp.int32],
                    f_hx_raw: wp.array[wp.uint32], f_hyz_raw: wp.array[wp.vec2ui],
                    f_meta: wp.array[wp.vec4i], f_hx: wp.array[wp.uint32], f_hyz: wp.array[wp.vec2ui],
                    e_keys: wp.array[wp.int32], e_ranks: wp.array[wp.int32],
                    e_hx_raw: wp.array[wp.uint32], e_hyz_raw: wp.array[wp.vec2ui],
                    e_meta: wp.array[wp.vec4i], e_hx: wp.array[wp.uint32], e_hyz: wp.array[wp.vec2ui],
                    nf: int, ne: int, nb: int):
    _scatter_both_impl(wp.tid(), faces, edges, offsets_both,
                       f_keys, f_ranks, f_hx_raw, f_hyz_raw, f_meta, f_hx, f_hyz,
                       e_keys, e_ranks, e_hx_raw, e_hyz_raw, e_meta, e_hx, e_hyz, nf, ne, nb)


@wp.kernel(grid_stride=False)
def _k_broad_vt64(nrows: int, pos4: wp.array[wp.vec4], scalars: wp.array[wp.int32],
                  offsets: wp.array[wp.int32], f_meta: wp.array[wp.vec4i],
                  p_hx: wp.array[wp.uint32], p_hyz: wp.array[wp.vec2ui],
                  adj8: wp.array[wp.int32], bloom0: wp.array[wp.uint64], bloom1: wp.array[wp.uint64],
                  flt_off: wp.array[wp.int32], flt_col: wp.array[wp.int32],
                  cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32],
                  cand_cap: int, radius: float, threshold: float,
                  use_adj8: int, has_res: int, src_split: int, dst_split: int):
    _broad_vt64_impl(wp.tid(), nrows, pos4, scalars, offsets, f_meta, p_hx, p_hyz,
                     adj8, bloom0, bloom1, flt_off, flt_col, cand_src, cand_dst,
                     cand_cap, radius, threshold, use_adj8, has_res, src_split, dst_split)


@wp.kernel(grid_stride=False)
def _k_broad_vt32(nrows: int, pos4: wp.array[wp.vec4], scalars: wp.array[wp.int32],
                  offsets: wp.array[wp.int32], f_meta: wp.array[wp.vec4i],
                  p_hx: wp.array[wp.uint32], p_hyz: wp.array[wp.vec2ui],
                  adj8: wp.array[wp.int32], bloom0: wp.array[wp.uint64], bloom1: wp.array[wp.uint64],
                  flt_off: wp.array[wp.int32], flt_col: wp.array[wp.int32],
                  cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32],
                  cand_cap: int, radius: float, threshold: float,
                  use_adj8: int, has_res: int, src_split: int, dst_split: int):
    _broad_vt32_impl(wp.tid(), nrows, pos4, scalars, offsets, f_meta, p_hx, p_hyz,
                     adj8, bloom0, bloom1, flt_off, flt_col, cand_src, cand_dst,
                     cand_cap, radius, threshold, use_adj8, has_res, src_split, dst_split)


@wp.kernel(grid_stride=False)
def _k_broad_ee64(nrows: int, nb: int, pos4: wp.array[wp.vec4], scalars: wp.array[wp.int32],
                  offsets: wp.array[wp.int32], e_meta: wp.array[wp.vec4i],
                  p_hx: wp.array[wp.uint32], p_hyz: wp.array[wp.vec2ui],
                  adj8: wp.array[wp.int32], bloom0: wp.array[wp.uint64], bloom1: wp.array[wp.uint64],
                  flt_off: wp.array[wp.int32], flt_col: wp.array[wp.int32],
                  cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32],
                  cand_cap: int, radius: float, threshold: float,
                  use_adj8: int, has_res: int, src_split: int, dst_split: int):
    _broad_ee64_impl(wp.tid(), nrows, nb, pos4, scalars, offsets, e_meta, p_hx, p_hyz,
                     adj8, bloom0, bloom1, flt_off, flt_col, cand_src, cand_dst,
                     cand_cap, radius, threshold, use_adj8, has_res, src_split, dst_split)


@wp.kernel(grid_stride=False)
def _k_broad_ee32(nrows: int, nb: int, pos4: wp.array[wp.vec4], scalars: wp.array[wp.int32],
                  offsets: wp.array[wp.int32], e_meta: wp.array[wp.vec4i],
                  p_hx: wp.array[wp.uint32], p_hyz: wp.array[wp.vec2ui],
                  adj8: wp.array[wp.int32], bloom0: wp.array[wp.uint64], bloom1: wp.array[wp.uint64],
                  flt_off: wp.array[wp.int32], flt_col: wp.array[wp.int32],
                  cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32],
                  cand_cap: int, radius: float, threshold: float,
                  use_adj8: int, has_res: int, src_split: int, dst_split: int):
    _broad_ee32_impl(wp.tid(), nrows, nb, pos4, scalars, offsets, e_meta, p_hx, p_hyz,
                     adj8, bloom0, bloom1, flt_off, flt_col, cand_src, cand_dst,
                     cand_cap, radius, threshold, use_adj8, has_res, src_split, dst_split)


@wp.kernel(grid_stride=False)
def _k_narrow_vt(pos4: wp.array[wp.vec4], f_meta: wp.array[wp.vec4i],
                 cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32], scalars: wp.array[wp.int32],
                 cand_cap: int, out_src: wp.array[wp.int32], out_dst: wp.array[wp.int32],
                 out_cap: int, radius: float):
    _narrow_vt_impl(wp.tid(), pos4, f_meta, cand_src, cand_dst, scalars, cand_cap,
                    out_src, out_dst, out_cap, radius)


@wp.kernel(grid_stride=False)
def _k_narrow_ee(pos4: wp.array[wp.vec4], e_meta: wp.array[wp.vec4i],
                 cand_src: wp.array[wp.int32], cand_dst: wp.array[wp.int32], scalars: wp.array[wp.int32],
                 cand_cap: int, out_src: wp.array[wp.int32], out_dst: wp.array[wp.int32],
                 out_cap: int, radius: float, eps: float):
    _narrow_ee_impl(wp.tid(), pos4, e_meta, cand_src, cand_dst, scalars, cand_cap,
                    out_src, out_dst, out_cap, radius, eps)


@wp.kernel(grid_stride=False)
def _k_write_summary(scalars: wp.array[wp.int32], summary: wp.array[wp.int64], cand_cap: int):
    _write_summary_impl(wp.tid(), scalars, summary, cand_cap)


@wp.kernel(grid_stride=False)
def _k_bucket_prefix(scalars: wp.array[wp.int32], bcur: wp.array[wp.int32], bucket_ends: wp.array[wp.int32]):
    _bucket_prefix_impl(wp.tid(), scalars, bcur, bucket_ends)


@wp.kernel(grid_stride=False)
def _k_scatter_bucketed(use_status: int, status: wp.array[wp.int32], n_vt_arg: int, n_ee_arg: int,
                        bcur: wp.array[wp.int32],
                        vt_osrc: wp.array[wp.int32], vt_odst: wp.array[wp.int32],
                        ee_osrc: wp.array[wp.int32], ee_odst: wp.array[wp.int32],
                        dst_v: wp.array[wp.int32], dst_f: wp.array[wp.int32],
                        dst_a: wp.array[wp.int32], dst_b: wp.array[wp.int32],
                        surface_ids: wp.array[wp.int32], remap: int):
    _scatter_bucketed_impl(wp.tid(), use_status, status, n_vt_arg, n_ee_arg, bcur,
                           vt_osrc, vt_odst, ee_osrc, ee_odst,
                           dst_v, dst_f, dst_a, dst_b, surface_ids, remap)


def _vertex_adj8(edges: torch.Tensor, n_verts: int) -> torch.Tensor:
    """Build fixed-width (n_verts, 8) 1-ring neighbor table padded with -1."""
    device = edges.device
    if not len(edges) or not n_verts:
        return torch.full((max(n_verts, 1), 8), -1, dtype=torch.int32, device=device)
    e0, e1 = edges[:, 0].long(), edges[:, 1].long()
    u = torch.cat((e0, e1))
    v = torch.cat((e1, e0))
    order = (u * n_verts + v).argsort()
    u, v = u[order], v[order]
    # Deduplicate parallel edges so each slot holds a distinct neighbor.
    uniq = torch.ones(len(u), dtype=torch.bool, device=device)
    if len(u) > 1:
        uniq[1:] = (u[1:] != u[:-1]) | (v[1:] != v[:-1])
    u, v = u[uniq], v[uniq]
    deg = torch.bincount(u, minlength=n_verts)
    starts = torch.zeros(n_verts + 1, dtype=torch.long, device=device)
    torch.cumsum(deg, 0, out=starts[1:])
    pos = torch.arange(len(u), device=device) - starts[u]
    keep = pos < 8
    adj8 = torch.full((n_verts, 8), -1, dtype=torch.int32, device=device)
    adj8[u[keep], pos[keep]] = v[keep].to(torch.int32)
    return adj8


def _vertex_to_prim_csr(prim: torch.Tensor, n_verts: int):
    device = prim.device
    n, k = prim.shape
    v_flat = prim.reshape(-1).long()
    p_ids = torch.arange(n, dtype=torch.int32, device=device).repeat_interleave(k)
    order = v_flat.argsort()
    v_sorted = v_flat[order]
    p_sorted = p_ids[order].contiguous()
    deg = torch.bincount(v_sorted, minlength=n_verts)
    off = torch.zeros(n_verts + 1, dtype=torch.int32, device=device)
    torch.cumsum(deg, 0, dtype=torch.int32, out=off[1:])
    return off, p_sorted


def build_filter_tables(kind: str, prim: torch.Tensor, edges: torch.Tensor, flt: torch.Tensor,
                        n_verts: int, nrows: int, adj8: torch.Tensor | None = None,
                        splits: tuple[int, int] = (-1, -1)):
    """Build exact 1-ring vertex adjacency flag + 128-bit Bloom/CSR residual filter tables.

    Any pair excluded by `adj8` is verified to be present in `flt` (modulo `splits` body-body
    pruning), so `adj8` + residual Bloom/CSR matches `flt` with zero false positives or misses.
    """
    device = prim.device
    n = len(prim)
    is_vt = kind == "vt"
    empty_adj = torch.full((1, 8), -1, dtype=torch.int32, device=device)
    empty_b = torch.zeros(1, dtype=torch.int64, device=device)
    empty_i = torch.zeros(1, dtype=torch.int32, device=device)
    if not flt.numel() or not n or not nrows:
        return empty_adj, 0, 0, empty_b, empty_b, empty_i, empty_i

    flt_sorted = flt.long().unique(sorted=True).contiguous()
    first = flt_sorted // n
    second = flt_sorted % n
    if is_vt:
        extra = (first[:, None] != prim[second]).all(dim=1)
    else:
        a, b = prim[first].unbind(1)
        c, d = prim[second].unbind(1)
        extra = (a != c) & (a != d) & (b != c) & (b != d)
    if not extra.any():
        return empty_adj, 0, 0, empty_b, empty_b, empty_i, empty_i

    use_adj8 = 0
    if len(edges) > 0:
        wp.init()
        if adj8 is None:
            adj8 = _vertex_adj8(edges, n_verts)
        v2p_off, v2p_id = _vertex_to_prim_csr(prim, n_verts)
        ok_flag = torch.ones(1, dtype=torch.int32, device=device)
        st = warp_stream(device)
        if is_vt:
            wp.launch(_k_verify_adj8_vt, n_verts, block_dim=256, inputs=[
                n_verts, n, len(flt_sorted), from_torch(adj8.reshape(-1)),
                from_torch(prim.reshape(-1)), from_torch(v2p_off), from_torch(v2p_id),
                from_torch(flt_sorted), from_torch(ok_flag), splits[0], splits[1],
            ], stream=st)
        else:
            wp.launch(_k_verify_adj8_ee, n, block_dim=256, inputs=[
                n, len(flt_sorted), from_torch(adj8.reshape(-1)),
                from_torch(prim.reshape(-1)), from_torch(v2p_off), from_torch(v2p_id),
                from_torch(flt_sorted), from_torch(ok_flag), splits[0], splits[1],
            ], stream=st)
        use_adj8 = int(ok_flag.item())

    rows_ex = first[extra]
    cols_ex = second[extra]
    if use_adj8:
        if is_vt:
            fa, fb, fc = prim[cols_ex].unbind(1)
            ar = adj8[rows_ex]
            covered = ((ar == fa[:, None]) | (ar == fb[:, None]) | (ar == fc[:, None])).any(dim=1)
        else:
            ea, eb = prim[rows_ex].unbind(1)
            ec, ed = prim[cols_ex].unbind(1)
            aa, ab = adj8[ea], adj8[eb]
            covered = (
                (aa == ec[:, None]) | (aa == ed[:, None]) |
                (ab == ec[:, None]) | (ab == ed[:, None])
            ).any(dim=1)
        keep = ~covered
        rows_ex = rows_ex[keep]
        cols_ex = cols_ex[keep]
    else:
        adj8 = empty_adj

    has_res = 1 if rows_ex.numel() else 0
    if not has_res:
        return adj8, use_adj8, 0, empty_b, empty_b, empty_i, empty_i

    r32 = rows_ex.to(torch.int32).contiguous()
    c32 = cols_ex.to(torch.int32).contiguous()
    wp.init()
    cnts = torch.bincount(r32.long(), minlength=nrows)
    flt_off = torch.zeros(nrows + 1, dtype=torch.int32, device=device)
    torch.cumsum(cnts, 0, dtype=torch.int32, out=flt_off[1:])
    bloom0 = torch.zeros(nrows, dtype=torch.int64, device=device)
    bloom1 = torch.zeros(nrows, dtype=torch.int64, device=device)
    wp.launch(
        _k_build_bloom, len(r32), block_dim=256,
        inputs=[from_torch(r32), from_torch(c32),
                from_torch(bloom0, dtype=wp.uint64), from_torch(bloom1, dtype=wp.uint64)],
        stream=warp_stream(device),
    )
    return adj8, use_adj8, has_res, bloom0, bloom1, flt_off, c32


def _extent_threshold(positions: torch.Tensor, prim: torch.Tensor) -> float:
    if not len(prim):
        return 1.0e-6
    pts = positions[prim]
    ext = (pts.amax(1) - pts.amin(1)).amax(1)
    if ext.numel() > 1_000_000:
        ext = ext[:: max(ext.numel() // 1_000_000, 1)]
    return max(1.0e-6, float(ext.quantile(0.95)) * 1.15)


class CountingEngine:
    """Fused two-stage VT + EE spatial-hash detector with 8-bucket distance-sorted output."""

    def __init__(self, positions: torch.Tensor, faces: torch.Tensor, edges: torch.Tensor,
                 vt_filters: torch.Tensor, ee_filters: torch.Tensor,
                 radius: float, epsilon: float, capacities: tuple[int, int],
                 cloth_counts: tuple[int, int, int] | None = None,
                 cached_filters: tuple | None = None):
        wp.init()
        device = positions.device
        self.device = device
        self.radius = float(radius)
        self.epsilon = float(epsilon)
        self.V = len(positions)
        self.faces = faces.int().contiguous()
        self.edges = edges.int().contiguous()
        self.nf = len(self.faces)
        self.ne = len(self.edges)

        self.vt_splits = (-1, -1) if cloth_counts is None else (cloth_counts[0], cloth_counts[1])
        self.ee_splits = (-1, -1) if cloth_counts is None else (cloth_counts[2], cloth_counts[2])
        self.side = 64 if max(self.nf, self.ne) >= 8192 else 32
        self._k_broad_vt = _k_broad_vt64 if self.side == 64 else _k_broad_vt32
        self._k_broad_ee = _k_broad_ee64 if self.side == 64 else _k_broad_ee32
        n_parts = 1 if cloth_counts is None else 2
        self.nb = n_parts * (self.side ** 3 + 4096)
        self.nb2 = 2 * self.nb

        self.f_thr = _extent_threshold(positions, self.faces)
        self.e_thr = _extent_threshold(positions, self.edges)
        self.f_inv_c0 = 1.0 / ((self.radius + 0.5 * self.f_thr) * 0.675 * 1.001 + 1.0e-6)
        self.e_inv_c0 = 1.0 / ((self.radius + self.e_thr) * 0.675 * 1.001 + 1.0e-6)
        self.both_blocks = ((self.nf + 255) // 256) + ((self.ne + 255) // 256)
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 1
        self.narrow_threads = max(sm_count * 6 * 256, 256)

        self.pos4 = torch.empty((max(self.V, 1), 4), dtype=torch.float32, device=device)
        # scalars[0..1]=max_ext, [2..3]=cand, [4..5]=out, [6..7]=large_cnt, [8..23]=vt_bcnt, [24..39]=ee_bcnt
        self.scalars = torch.zeros(40, dtype=torch.int32, device=device)
        self.bcur = torch.zeros(32, dtype=torch.int32, device=device)
        self.summary = torch.zeros(4, dtype=torch.int64, device=device)
        self.counts_both = torch.empty(self.nb2, dtype=torch.int32, device=device)
        self.offsets_both = torch.zeros(self.nb2 + 1, dtype=torch.int32, device=device)

        nf_alloc = max(self.nf, 1)
        ne_alloc = max(self.ne, 1)
        self.f_hx_raw = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_hyz_raw = torch.empty((nf_alloc, 2), dtype=torch.int32, device=device)
        self.f_large_id = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_large_ctr = torch.empty((nf_alloc, 3), dtype=torch.float32, device=device)
        self.f_keys = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_ranks = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_meta = torch.empty((nf_alloc, 4), dtype=torch.int32, device=device)
        self.f_hx = torch.empty(nf_alloc, dtype=torch.int32, device=device)
        self.f_hyz = torch.empty((nf_alloc, 2), dtype=torch.int32, device=device)

        self.e_hx_raw = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_hyz_raw = torch.empty((ne_alloc, 2), dtype=torch.int32, device=device)
        self.e_large_id = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_large_ctr = torch.empty((ne_alloc, 3), dtype=torch.float32, device=device)
        self.e_keys = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_ranks = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_meta = torch.empty((ne_alloc, 4), dtype=torch.int32, device=device)
        self.e_hx = torch.empty(ne_alloc, dtype=torch.int32, device=device)
        self.e_hyz = torch.empty((ne_alloc, 2), dtype=torch.int32, device=device)

        vt_cap, ee_cap = capacities
        self.vt_cap = max(vt_cap, 1)
        self.ee_cap = max(ee_cap, 1)
        # VT completes broad+narrow before EE begins, so both share one candidate buffer.
        self.cand_cap = max(2 * max(self.vt_cap, self.ee_cap), 65536)
        self.cand_src = torch.empty(self.cand_cap, dtype=torch.int32, device=device)
        self.cand_dst = torch.empty(self.cand_cap, dtype=torch.int32, device=device)
        self.vt_osrc = torch.empty(self.vt_cap, dtype=torch.int32, device=device)
        self.vt_odst = torch.empty(self.vt_cap, dtype=torch.int32, device=device)
        self.ee_osrc = torch.empty(self.ee_cap, dtype=torch.int32, device=device)
        self.ee_odst = torch.empty(self.ee_cap, dtype=torch.int32, device=device)
        self._empty_i32 = torch.empty(1, dtype=torch.int32, device=device)
        self._bucket_ends_tmp = torch.zeros(32, dtype=torch.int32, device=device)
        self._jbcnt = torch.zeros(96, dtype=torch.int32, device=device)
        self._jbcur = torch.zeros(96, dtype=torch.int32, device=device)

        if cached_filters is not None:
            self.vt_flt, self.ee_flt = cached_filters
        else:
            shared_adj8 = _vertex_adj8(self.edges, self.V) if (vt_filters.numel() or ee_filters.numel()) else None
            self.vt_flt = build_filter_tables("vt", self.faces, self.edges, vt_filters,
                                              self.V, self.V, shared_adj8, self.vt_splits)
            self.ee_flt = build_filter_tables("ee", self.edges, self.edges, ee_filters,
                                              self.V, self.ne, shared_adj8, self.ee_splits)

    def run(self, positions: torch.Tensor) -> torch.Tensor:
        if self.both_blocks == 0:
            self.summary.zero_()
            return self.summary
        st = warp_stream(self.device)
        p4_wp = from_torch(self.pos4, dtype=wp.vec4)
        scalars_wp = from_torch(self.scalars)

        wp.launch(_k_reset_pack, max(self.V, self.nb2, 40), block_dim=256, inputs=[
            from_torch(positions, dtype=wp.vec3), p4_wp,
            from_torch(self.counts_both), scalars_wp, self.V, self.nb2,
        ], stream=st)
        wp.launch(_k_prep_count_t0, self.both_blocks * 256, block_dim=256, inputs=[
            p4_wp, from_torch(self.faces.reshape(-1)), from_torch(self.edges.reshape(-1)),
            from_torch(self.f_hx_raw, dtype=wp.uint32), from_torch(self.f_hyz_raw, dtype=wp.vec2ui),
            from_torch(self.e_hx_raw, dtype=wp.uint32), from_torch(self.e_hyz_raw, dtype=wp.vec2ui),
            from_torch(self.counts_both), from_torch(self.f_keys), from_torch(self.f_ranks),
            from_torch(self.e_keys), from_torch(self.e_ranks),
            from_torch(self.f_large_id), from_torch(self.f_large_ctr, dtype=wp.vec3),
            from_torch(self.e_large_id), from_torch(self.e_large_ctr, dtype=wp.vec3),
            scalars_wp, self.nf, self.ne, self.nb, self.f_thr, self.e_thr,
            self.f_inv_c0, self.e_inv_c0, self.side, self.vt_splits[1], self.ee_splits[1],
        ], stream=st)
        wp.launch(_k_count_t1, 32 * 256, block_dim=256, inputs=[
            scalars_wp, from_torch(self.counts_both),
            from_torch(self.f_keys), from_torch(self.f_ranks),
            from_torch(self.e_keys), from_torch(self.e_ranks),
            from_torch(self.f_large_id), from_torch(self.f_large_ctr, dtype=wp.vec3),
            from_torch(self.e_large_id), from_torch(self.e_large_ctr, dtype=wp.vec3),
            self.nb, self.radius, self.side, self.vt_splits[1], self.ee_splits[1],
        ], stream=st)
        torch.cumsum(self.counts_both, 0, dtype=torch.int32, out=self.offsets_both[1:])
        wp.launch(_k_scatter_both, self.both_blocks * 256, block_dim=256, inputs=[
            from_torch(self.faces.reshape(-1)), from_torch(self.edges.reshape(-1)),
            from_torch(self.offsets_both),
            from_torch(self.f_keys), from_torch(self.f_ranks),
            from_torch(self.f_hx_raw, dtype=wp.uint32), from_torch(self.f_hyz_raw, dtype=wp.vec2ui),
            from_torch(self.f_meta, dtype=wp.vec4i),
            from_torch(self.f_hx, dtype=wp.uint32), from_torch(self.f_hyz, dtype=wp.vec2ui),
            from_torch(self.e_keys), from_torch(self.e_ranks),
            from_torch(self.e_hx_raw, dtype=wp.uint32), from_torch(self.e_hyz_raw, dtype=wp.vec2ui),
            from_torch(self.e_meta, dtype=wp.vec4i),
            from_torch(self.e_hx, dtype=wp.uint32), from_torch(self.e_hyz, dtype=wp.vec2ui),
            self.nf, self.ne, self.nb,
        ], stream=st)

        if self.nf > 0 and self.V > 0:
            adj8, use_adj8, has_res, b0, b1, fo, fc = self.vt_flt
            wp.launch(self._k_broad_vt, self.V * 32, block_dim=128, inputs=[
                self.V, p4_wp, scalars_wp, from_torch(self.offsets_both),
                from_torch(self.f_meta, dtype=wp.vec4i),
                from_torch(self.f_hx, dtype=wp.uint32), from_torch(self.f_hyz, dtype=wp.vec2ui),
                from_torch(adj8.reshape(-1)), from_torch(b0, dtype=wp.uint64), from_torch(b1, dtype=wp.uint64),
                from_torch(fo), from_torch(fc), from_torch(self.cand_src), from_torch(self.cand_dst),
                self.cand_cap, self.radius, self.f_thr, use_adj8, has_res,
                self.vt_splits[0], self.vt_splits[1],
            ], stream=st)
            wp.launch(_k_narrow_vt, self.narrow_threads, block_dim=256, inputs=[
                p4_wp, from_torch(self.f_meta, dtype=wp.vec4i),
                from_torch(self.cand_src), from_torch(self.cand_dst), scalars_wp,
                self.cand_cap, from_torch(self.vt_osrc), from_torch(self.vt_odst),
                self.vt_cap, self.radius,
            ], stream=st)

        if self.ne > 0:
            adj8, use_adj8, has_res, b0, b1, fo, fc = self.ee_flt
            wp.launch(self._k_broad_ee, self.ne * 32, block_dim=128, inputs=[
                self.ne, self.nb, p4_wp, scalars_wp, from_torch(self.offsets_both),
                from_torch(self.e_meta, dtype=wp.vec4i),
                from_torch(self.e_hx, dtype=wp.uint32), from_torch(self.e_hyz, dtype=wp.vec2ui),
                from_torch(adj8.reshape(-1)), from_torch(b0, dtype=wp.uint64), from_torch(b1, dtype=wp.uint64),
                from_torch(fo), from_torch(fc), from_torch(self.cand_src), from_torch(self.cand_dst),
                self.cand_cap, self.radius, self.e_thr, use_adj8, has_res,
                self.ee_splits[0], self.ee_splits[1],
            ], stream=st)
            wp.launch(_k_narrow_ee, self.narrow_threads, block_dim=256, inputs=[
                p4_wp, from_torch(self.e_meta, dtype=wp.vec4i),
                from_torch(self.cand_src), from_torch(self.cand_dst), scalars_wp,
                self.cand_cap, from_torch(self.ee_osrc), from_torch(self.ee_odst),
                self.ee_cap, self.radius, self.epsilon,
            ], stream=st)

        wp.launch(_k_write_summary, 1, block_dim=32, inputs=[
            scalars_wp, from_torch(self.summary), self.cand_cap,
        ], stream=st)
        return self.summary

    def pairs(self, vt_total: int, ee_total: int) -> ContactPairs:
        vt_storage = self.vt_osrc.new_empty((2, triton.next_power_of_2(max(vt_total, 1))), dtype=torch.int32)
        v_ids, f_ids = vt_storage[:, :vt_total].unbind()
        ee_storage = self.ee_osrc.new_empty((2, triton.next_power_of_2(max(ee_total, 1))), dtype=torch.int32)
        e_a, e_b = ee_storage[:, :ee_total].unbind()
        bucket_ends = torch.zeros(32, dtype=torch.int32, device=self.device)
        if vt_total or ee_total:
            st = warp_stream(self.device)
            wp.launch(_k_bucket_prefix, 1, block_dim=32, inputs=[
                from_torch(self.scalars), from_torch(self.bcur), from_torch(bucket_ends),
            ], stream=st)
            wp.launch(_k_scatter_bucketed, self.narrow_threads, block_dim=256, inputs=[
                0, from_torch(self._empty_i32), vt_total, ee_total, from_torch(self.bcur),
                from_torch(self.vt_osrc), from_torch(self.vt_odst),
                from_torch(self.ee_osrc), from_torch(self.ee_odst),
                from_torch(vt_storage[0]), from_torch(vt_storage[1]),
                from_torch(ee_storage[0]), from_torch(ee_storage[1]),
                from_torch(self._empty_i32), 0,
            ], stream=st)
        return ContactPairs(v_ids, f_ids, e_a, e_b, bucket_ends=bucket_ends, bucket_radius=self.radius)

    def copy_pairs_into(self, dst: ContactPairs, status_wp, surface_ids_wp=None, bucket_ends_wp=None):
        st = warp_stream(self.device)
        surf_wp = from_torch(self._empty_i32) if surface_ids_wp is None else surface_ids_wp
        bends_wp = from_torch(self._bucket_ends_tmp) if bucket_ends_wp is None else bucket_ends_wp
        wp.launch(_k_bucket_prefix, 1, block_dim=32, inputs=[
            from_torch(self.scalars), from_torch(self.bcur), bends_wp,
        ], stream=st)
        wp.launch(_k_scatter_bucketed, self.narrow_threads, block_dim=256, inputs=[
            1, status_wp, 0, 0, from_torch(self.bcur),
            from_torch(self.vt_osrc), from_torch(self.vt_odst),
            from_torch(self.ee_osrc), from_torch(self.ee_odst),
            from_torch(dst.vertex_ids), from_torch(dst.face_ids),
            from_torch(dst.edge_a), from_torch(dst.edge_b),
            surf_wp, int(surface_ids_wp is not None),
        ], stream=st)

    def partition_joint_into(
        self,
        all_dst: ContactPairs, cloth_dst: ContactPairs, cross_dst: ContactPairs,
        all_bends: torch.Tensor, cloth_bends: torch.Tensor, cross_bends: torch.Tensor,
        jcounts: torch.Tensor, safe: torch.Tensor,
        nv: int, nf: int, ne: int,
        surf_mask: torch.Tensor | None = None,
    ):
        st = warp_stream(self.device)
        scalars_wp = from_torch(self.scalars)
        smask_wp = from_torch(self._empty_i32) if surf_mask is None else from_torch(surf_mask)
        has_unused = int(surf_mask is not None)
        wp.launch(_k_joint_count, self.narrow_threads, block_dim=256, inputs=[
            scalars_wp,
            from_torch(self.vt_osrc), from_torch(self.vt_odst),
            from_torch(self.ee_osrc), from_torch(self.ee_odst),
            smask_wp, from_torch(self._jbcnt),
            nv, nf, ne, has_unused, self.cand_cap, self.vt_cap, self.ee_cap,
        ], stream=st)
        wp.launch(_k_joint_prefix, 1, block_dim=32, inputs=[
            scalars_wp, from_torch(self._jbcnt), from_torch(self._jbcur),
            from_torch(all_bends), from_torch(cloth_bends), from_torch(cross_bends),
            from_torch(jcounts), from_torch(safe),
            self.cand_cap, self.vt_cap, self.ee_cap,
            len(all_dst.vertex_ids), len(all_dst.edge_a),
            len(cloth_dst.vertex_ids), len(cloth_dst.edge_a),
            len(cross_dst.vertex_ids), len(cross_dst.edge_a),
        ], stream=st)
        wp.launch(_k_joint_scatter, self.narrow_threads, block_dim=256, inputs=[
            scalars_wp, from_torch(safe), from_torch(self._jbcur),
            from_torch(self.vt_osrc), from_torch(self.vt_odst),
            from_torch(self.ee_osrc), from_torch(self.ee_odst),
            smask_wp,
            from_torch(all_dst.vertex_ids), from_torch(all_dst.face_ids),
            from_torch(all_dst.edge_a), from_torch(all_dst.edge_b),
            from_torch(cloth_dst.vertex_ids), from_torch(cloth_dst.face_ids),
            from_torch(cloth_dst.edge_a), from_torch(cloth_dst.edge_b),
            from_torch(cross_dst.vertex_ids), from_torch(cross_dst.face_ids),
            from_torch(cross_dst.edge_a), from_torch(cross_dst.edge_b),
            nv, nf, ne, has_unused,
        ], stream=st)
