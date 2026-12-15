# 网格拓扑与接触过滤键工具。
#   mesh_topology              —— 从三角面提取唯一边、hinge 边及其两侧面。
#   contact_filter_keys        —— 按顶点邻域生成需要排除的 VT/EE 过滤键。
#   stitch_contact_filter_keys —— 缝合场景下把缝合顶点视为同一组后重新计算过滤键。
#   morton_mesh_permutation    —— 按 Morton 码重排顶点/面以改善空间局部性。
from itertools import chain

import numpy as np
from scipy import sparse
import torch
from trimesh.graph import connected_component_labels


# 把二元组列表转换为 (n,2) 的 long 张量；空列表也能得到形状 (0,2)。
def _pair_tensor(items, device) -> torch.Tensor:
    return torch.tensor(items, dtype=torch.long, device=device).reshape(-1, 2)


# 从三角面构建无向边拓扑。
# 对每个面的三条边按端点排序归并，记录每条边所属的面：
#   - 一条边最多属于两个面，否则不是合法流形三角网格；
#   - 恰有两个面的边为 hinge（弯曲边）。
# 返回 (edges, face_pairs, shared_edges)：edges 按边字典序排序，face_pairs/shared_edges
# 按 hinge 发现顺序彼此对应（与 edges 的行顺序不一致，需按 shared_edges 对齐）。
def mesh_topology(faces: torch.Tensor):
    device = faces.device
    if not len(faces):
        empty = torch.empty((0, 2), dtype=torch.long, device=device)
        return empty, empty.clone(), empty.clone()
    f = faces.detach().cpu().numpy().astype(np.int64, copy=False)
    nf = len(f)
    # 用长度优先的 (u, v) 键把所有有向半边归并成无向边：
    # u < v 为排序后的端点，stride 保证不同边的键互不冲突。
    e0 = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    e1 = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    u = np.minimum(e0, e1)
    v = np.maximum(e0, e1)
    face_ids = np.tile(np.arange(nf, dtype=np.int64), 3)
    stride = int(v.max()) + 1
    keys = u * stride + v
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    u_s = u[order]
    v_s = v[order]
    f_s = face_ids[order]
    first = np.empty(len(keys_s), dtype=bool)
    first[0] = True
    first[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, len(keys_s)))
    # 非流形保护：一条边最多被两个三角形共享。
    if counts.max() > 2:
        raise ValueError("cloth edges must belong to at most two triangles")
    edges_np = np.stack((u_s[starts], v_s[starts]), axis=1)
    # 分离 hinge 边及其两侧面；edges 覆盖所有边。
    hinge_pos = starts[counts == 2]
    if len(hinge_pos):
        f0 = f_s[hinge_pos]
        f1 = f_s[hinge_pos + 1]
        face_pairs_np = np.stack((np.minimum(f0, f1), np.maximum(f0, f1)), axis=1)
        shared_edges_np = np.stack((u_s[hinge_pos], v_s[hinge_pos]), axis=1)
    else:
        face_pairs_np = np.empty((0, 2), dtype=np.int64)
        shared_edges_np = np.empty((0, 2), dtype=np.int64)
    return (
        torch.from_numpy(edges_np).to(device),
        torch.from_numpy(face_pairs_np).to(device),
        torch.from_numpy(shared_edges_np).to(device),
    )


# 构造 (len(elements), vertices) 的布尔 CSR 关联矩阵。
# elements 支持两种形式：
#   - ndarray：每行等长（faces/edges），直接重复行号并展平列；
#   - 集合列表：每行不等长（邻接顶点集合），按长度重复行号。
def vertex_incidence(elements, vertices):
    if isinstance(elements, np.ndarray):
        rows = np.repeat(np.arange(len(elements), dtype=np.int64), elements.shape[1])
        cols = elements.ravel()
    else:
        counts = np.fromiter(map(len, elements), dtype=np.int64)
        rows = np.repeat(np.arange(len(elements), dtype=np.int64), counts)
        cols = np.fromiter(chain.from_iterable(elements), dtype=np.int64)
    return sparse.csr_matrix((np.ones(len(cols), dtype=bool), (rows, cols)),
                             shape=(len(elements), vertices))


# 把布尔稀疏矩阵的非零 (row,col) 编码为 row*shape[1]+col 的 int64 张量。
# 先去掉显式零并排序索引，保证键有序且无重复。
def sparse_pair_keys(matrix):
    matrix.eliminate_zeros()
    matrix.sort_indices()
    entries = matrix.tocoo()
    return torch.from_numpy(entries.row.astype(np.int64) * matrix.shape[1] + entries.col)


# 按顶点邻域生成需要排除的接触对键。
#   face_vertices/edge_vertices 为面/边到顶点的关联矩阵；
#   adjacent = E^T E 得到顶点-顶点邻接；
#   near 从单位阵出发做 rings-1 次布尔稀疏乘法（bool 语义为 AND 乘积、OR 求和），
#        因此表示至多 rings-1 跳的顶点可达关系（adjacent 含自环，故包含 0 跳）；
#   vt = near @ face_vertices^T：面中某顶点与源顶点至多相距 rings-1 跳的 (vertex, face) 对；
#   ee = edge_vertices @ near @ edge_vertices^T：两条边各有一端点至多相距 rings-1 跳的边对，
#        去掉对角线（同一条边自身）。
# 0 跳（共享顶点）的对也会进入键，与 kernel 中的显式顶点判等重复但无害。
# 返回按行主序编码的 (vt, ee) 键，已搬到 faces 的设备。
def contact_filter_keys(faces, edges, vertex_count, rings):
    face_vertices = vertex_incidence(faces.detach().cpu().numpy(), vertex_count)
    edge_vertices = vertex_incidence(edges.detach().cpu().numpy(), vertex_count)
    adjacent = edge_vertices.T @ edge_vertices
    # near 表示顶点至多相距 rings-1 跳的可达关系（含 0 跳）；先初始化单位阵并迭代。
    near = sparse.eye(vertex_count, dtype=bool, format="csr")
    for _ in range(rings - 1):
        near = near @ adjacent
    # 顶点邻域与面/边关联矩阵相乘，得到需要排除的 VT/EE 对。
    vt = near @ face_vertices.T
    ee = edge_vertices @ near @ edge_vertices.T
    ee.setdiag(False)
    return tuple(sparse_pair_keys(matrix.tocsr()).to(faces.device) for matrix in (vt, ee))


# 缝合网格的接触过滤键。
# stitches 用 (i,j,k) 与 ratio 描述：ratio==0/1 时顶点 i 与端点 j/k 合并；
# 0<ratio<1 时 i 是边 (j,k) 上的新插入顶点。步骤：
#   1) 端点合并关系用连通分量得到顶点分组 groups；
#   2) 记录每条边上插入顶点所属的组；
#   3) 构造每条边/面涉及的组集合（端点组 + 边上插入组）；
#   4) 组级邻接按 rings 累积扩张（near 用加法，包含 <=rings-1 跳）；
#   5) vt = near[groups] @ fv^T，ee = ev @ near @ ev^T（去掉对角线）。
# 返回按行主序编码的 (vt, ee) 键。
def stitch_contact_filter_keys(faces, edges, vertex_count, rings, indices, ratios):
    f = faces.detach().cpu().numpy()
    e = edges.detach().cpu().numpy()
    s = indices.detach().cpu().numpy()
    r = ratios.detach().cpu().numpy()
    nv = int(vertex_count)

    # ratio 为 0 或 1 表示端点缝合：vertex_i 与 j（ratio=0）或 k（ratio=1）合并。
    endpoint_mask = (r == 0) | (r == 1)
    endpoints = s[endpoint_mask]
    partners = np.where(r[endpoint_mask] == 0, endpoints[:, 1], endpoints[:, 2])
    # 用“vertex_i -- partner”的连通分量得到合并分组。
    groups = connected_component_labels(np.column_stack((endpoints[:, 0], partners)), node_count=nv)
    inserted = {}
    # 0<ratio<1：记录插入顶点 i 位于组 (groups[j],groups[k]) 对应的边上。
    for (i, j, k), ratio in zip(s, r):
        if 0 < ratio < 1:
            inserted.setdefault(tuple(sorted((groups[j], groups[k]))), set()).add(groups[i])

    # 合并后顶点等价于组；neighbors 记录组之间的邻接。
    edge_vertices = []
    neighbors = [set() for _ in range(nv)]
    # 每条边的组集合 = 两个端点组 + 边上插入顶点组。
    for j, k in e:
        gj, gk = groups[j], groups[k]
        verts = {gj, gk} | inserted.get(tuple(sorted((gj, gk))), set())
        edge_vertices.append(verts)
        for v in verts:
            neighbors[v].update(verts - {v})
    # 每个面的组集合 = 三个顶点组 + 三条边上的插入组。
    face_vertices = []
    for a, b, c in f:
        ga, gb, gc = groups[a], groups[b], groups[c]
        verts = {ga, gb, gc}
        for pair in ((ga, gb), (gb, gc), (gc, ga)):
            verts.update(inserted.get(tuple(sorted(pair)), set()))
        face_vertices.append(verts)
    # 组级邻接扩张：near = I + A + A^2 + ...，即包含 <=rings-1 跳。
    adjacent = vertex_incidence(neighbors, nv)
    near = sparse.eye(nv, dtype=bool, format="csr")
    for _ in range(int(rings) - 1):
        near = near + near @ adjacent
    fv = vertex_incidence(face_vertices, nv)
    ev = vertex_incidence(edge_vertices, nv)
    # 通过 groups 把原始顶点映射到组，再与面/边组集合相乘得到键。
    vt = near[groups] @ fv.T
    ee = ev @ near @ ev.T
    ee.setdiag(False)
    return sparse_pair_keys(vt).to(faces.device), sparse_pair_keys(ee).to(faces.device)


# Morton 码的位分散：把 10 位整数每隔 3 位插入一个空位，得到 30 位整数。
# 对应经典的 part1by2（位交错）操作。
def _spread_bits_10(n: torch.Tensor) -> torch.Tensor:
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


# 按 Morton 码重排网格顶点与面。
#   1) 把 rest 坐标归一化并量化到 [0,1023]；
#   2) 交错 XYZ 位得到 30 位 Morton 码，argsort 得到顶点置换 perm 与逆置换 inv_perm；
#   3) 面按其三个顶点的最小重排索引排序，使空间相邻的面也相邻。
# 返回 (perm, inv_perm, face_order)。
def morton_mesh_permutation(rest: torch.Tensor, faces: torch.Tensor):
    lo = rest.amin(0)
    # 归一化到 [0,1] 后量化为 10 位整数；span 取 clamp_min(1e-6) 避免除零。
    span = (rest.amax(0) - lo).clamp_min(1e-6)
    q = ((rest - lo) / span * 1023.0).clamp(0, 1023).to(torch.int64)
    # 三个轴各分散 10 位，再分别放在 3i 位上交错。
    code = _spread_bits_10(q[:, 0]) | (_spread_bits_10(q[:, 1]) << 1) | (_spread_bits_10(q[:, 2]) << 2)
    perm = torch.argsort(code)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(len(perm), device=rest.device)
    # 面顺序由三个顶点中最小的重排索引决定；inv_perm[faces] 是重排后的顶点 id。
    face_order = torch.argsort(inv_perm[faces].amin(1))
    return perm, inv_perm, face_order
