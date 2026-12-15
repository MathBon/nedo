# 布料-刚体联合碰撞与 DAT 投影。
# BodyDAT 把布料与刚体表面网格合并成统一的顶点/面/边集合：
#   - Detector 在联合集合上做空间哈希自碰撞检测；
#   - DAT 在联合网格上做无穿透投影；
#   - 相对布料尺寸过大的刚体原语（如地面）不放入细网格，改用 query_bipartite 单独检测。
# 检测结果保存在 snapshot / cloth_snapshot / cross_pairs 等属性上。
from dataclasses import dataclass, replace

import torch
import triton

from ..state import ContactPairs, ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch
from .dat import DAT
from .hash import Detector, GridQuery, _next_capacity, query_bipartite
from .topology import contact_filter_keys, mesh_topology


# 联合求解的碰撞配置：
#   refresh_interval —— 每执行多少次投影后自动重新检测（None 表示不自动刷新）；
#   self_contact     —— 是否保留全部 EE 对及表面顶点的 VT 对（含刚体内部/刚体-刚体）；
#   pair_contact_stiffness/radius —— 跨集合 pair 接触力的刚度与半径（stiffness=0 关闭；radius=None 回退到 body_contact_radius）。
@dataclass(frozen=True)
class JointBodyConfig:
    refresh_interval: int | None = 1
    self_contact: bool = False
    pair_contact_stiffness: float = 0.0
    pair_contact_radius: float | None = None


# 联合网格的轻量描述：rest 为拼接后的静止顶点（布料 + 刚体），
# faces/edges 为拼接后的面/边（刚体索引统一加 nv），
# 可选 int32 副本与 VT/EE 过滤键，cloth_counts 记录联合网格中布料部分的 (nv, nf, ne)。
# config 沿用布料的物理配置。
@dataclass(frozen=True)
class _JointMesh:
    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    config: object
    faces_i32: torch.Tensor | None = None
    edges_i32: torch.Tensor | None = None
    vertex_triangle_filter: torch.Tensor | None = None
    edge_edge_filter: torch.Tensor | None = None
    cloth_counts: tuple[int, int, int] | None = None


# 计算每个原语（面或边）AABB 的最大轴长，返回形状 (n_primitives,)。
def _primitive_extents(positions, primitives):
    pts = positions[primitives]
    return (pts.max(1).values - pts.min(1).values).max(1).values


# 把列主序编码键 row*old_cols+col 重映射到新的行列偏移空间：
# row -> row+row_offset，col -> col+col_offset，再乘 new_cols。
# 用于把布料与刚体的过滤键合并到联合模型的编号中。
def _remap_keys(keys, old_cols, new_cols, row_offset=0, col_offset=0):
    return (keys // old_cols + row_offset) * new_cols + (keys % old_cols + col_offset)


# 布料-刚体联合 DAT 封装。构造时：
#   1) 标记刚体表面顶点，拼接 rest/faces/edges 得到联合网格；
#   2) 构造检测模型：合并布料与刚体的过滤键；若刚体存在超大原语，则把它们
#      排除出空间哈希网格，改用 query_bipartite 单独检测；
#   3) 分别创建 Detector 与 DAT。
# detect() 在联合顶点集上生成 ContactSnapshot；project() 在 DAT 投影后按需刷新快照。
class BodyDAT:
    # 参数：
    #   cloth         —— 布料 Model（rest/faces/edges/config）；
    #   body          —— 刚体顶点位置 (n_body, 3)；
    #   body_faces    —— 刚体表面三角面 (n_faces, 3)，索引到 body；
    #   solver_config —— SolverConfig（query_radius/dat_gamma/filter_rings 等）；
    #   config        —— JointBodyConfig。
    def __init__(self, cloth, body, body_faces, solver_config, config: JointBodyConfig):
        # 联合索引约定：布料顶点 [0,nv)，刚体顶点 [nv,nv+n_body)；
        # 面/边也先布料后刚体，其中的刚体顶点索引统一加 nv（过滤键重映射中面列偏移 nf、边行列偏移 ne）。
        self.nv = len(cloth.rest)
        self.nf = len(cloth.faces)
        self.ne = len(cloth.edges)
        self.config = config
        # 刚体表面顶点掩码：body_faces 中出现过的顶点。
        self.body_surface = torch.zeros(len(body), dtype=torch.bool, device=body.device)
        self.body_surface[body_faces.flatten()] = True
        # 是否存在不参与任何面的刚体顶点（碰撞体内部/孤立点）。
        # 这些顶点不参与碰撞，投影后需要回退为原始提议位置。
        self.has_unused_vertices = not bool(self.body_surface.all())
        # 联合表面顶点掩码：布料顶点全部参与，刚体顶点继承 body_surface。
        self.surface_vertices = torch.cat((torch.ones(self.nv, dtype=torch.bool, device=body.device),
                                           self.body_surface))

        # 从刚体面提取唯一边（无向、去重）。
        body_edges, _, _ = mesh_topology(body_faces)
        # 拼接联合面/边：刚体索引统一加 nv；rest 也拼接起来供 DAT 使用。
        faces = torch.cat((cloth.faces, body_faces + self.nv))
        edges = torch.cat((cloth.edges, body_edges + self.nv))
        rest = torch.cat((cloth.rest, body))
        self.model = _JointMesh(
            rest=rest,
            faces=faces,
            edges=edges,
            config=cloth.config,
            faces_i32=faces.int().contiguous(),
            edges_i32=edges.int().contiguous(),
        )
        # 检测器配置不限制每行缓冲（None），避免联合场景下候选被截断。
        self.solver_config = replace(solver_config, vt_buffer_size=None, ee_buffer_size=None)

        # 检测模型可能排除超大刚体原语；DAT 始终使用完整联合网格。
        det_model = self._build_detector_mesh(cloth, body, body_faces, body_edges, solver_config.filter_rings)
        # 非 self_contact 时记录布料部分的计数，供 counting 后端在 GPU 上直接划分接触对。
        if not config.self_contact:
            det_model = replace(det_model, cloth_counts=(self.nv, self.nf, self.ne))
        self.detector = Detector(det_model, self.solver_config)
        self.dat = DAT(self.model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)
        self.faces_wp = from_torch(self.model.faces_i32)
        self.edges_wp = from_torch(self.model.edges_i32)
        self.pressure_launcher = KernelLauncher()
        # 复用缓冲：pack()/project() 每步都向其中拼接，避免反复分配。
        self._current_buf = torch.empty_like(rest)
        self._proposal_buf = torch.empty_like(rest)
        # 存在未使用顶点时提供 surface 掩码的 int32 副本，以及 GPU 划分用的计数/安全缓冲。
        self.surface_mask_i32 = self.surface_vertices.to(torch.int32).contiguous() if self.has_unused_vertices else None
        self._jcounts = torch.zeros(6, dtype=torch.int32, device=body.device)
        self._jsafe = torch.zeros(1, dtype=torch.int32, device=body.device)
        # snapshot 为最近一次检测结果；updates 用于 refresh_interval 门控，detections 仅统计累计检测次数。
        self.snapshot = None
        self.cloth_snapshot = None
        self.updates = 0
        self.detections = 0

    # 构造检测器使用的网格与过滤键。
    # 若存在相对布料尺寸过大的刚体原语，则把它们从细网格中拆出（避免一个巨大三角形
    # 让空间哈希 cell 尺寸爆炸），并为细网格中的局部原语 id 建立到联合 id 的映射。
    # 否则直接把布料与刚体的过滤键合并到联合编号。
    def _build_detector_mesh(self, cloth, body, body_faces, body_edges, filter_rings):
        # Keep oversized collider primitives (e.g. ground planes) out of the fine spatial hash grid.
        # 超大原语阈值：布料面 AABB 最大轴长的 4 倍，且至少 0.08。
        cloth_ext = float(_primitive_extents(cloth.rest, cloth.faces).max()) if self.nf else 0.0
        large_thresh = max(4.0 * cloth_ext, 0.08)
        bf_large = None
        be_large = None
        # 只有非 self_contact 模式才拆分大原语；self_contact 时全部保留在网格中。
        if not self.config.self_contact:
            if len(body_faces):
                bf_large = _primitive_extents(body, body_faces) > large_thresh
            if len(body_edges):
                be_large = _primitive_extents(body, body_edges) > large_thresh
        # 任一类原语存在超大项即走拆分路径。
        self.has_large = bf_large is not None and bool(bf_large.any() or be_large.any())
        # counting 后端下，若超大原语占比很小（<=8%），留在细网格中更划算，取消拆分。
        if (self.has_large and self.solver_config.collision_backend == "counting"
                and not self.config.self_contact):
            large_f = int(bf_large.sum()) if bf_large is not None else 0
            large_e = int(be_large.sum()) if be_large is not None else 0
            if (large_f <= 0.08 * max(len(self.model.faces), 1)
                    and large_e <= 0.08 * max(len(self.model.edges), 1)):
                self.has_large = False

        if self.has_large:
        # 拆分后：原语 id 分为 small/large 两组，分别建立映射。
            small_bf_ids = (~bf_large).nonzero().flatten()
            large_bf_ids = bf_large.nonzero().flatten()
            small_be_ids = (~be_large).nonzero().flatten()
            large_be_ids = be_large.nonzero().flatten()
        # 细网格 = 全部布料原语 + 小型刚体原语（刚体索引加 nv）。
            small_faces = torch.cat((cloth.faces, body_faces[small_bf_ids] + self.nv))
            small_edges = torch.cat((cloth.edges, body_edges[small_be_ids] + self.nv))
        # small_*_map 把细网格中的局部原语 id 映射回联合模型 id。
            self.small_face_map = torch.cat((
                torch.arange(self.nf, dtype=torch.int32, device=body.device),
                (small_bf_ids + self.nf).to(torch.int32),
            ))
            self.small_edge_map = torch.cat((
                torch.arange(self.ne, dtype=torch.int32, device=body.device),
                (small_be_ids + self.ne).to(torch.int32),
            ))
        # 大原语保持联合编号；large_*_map 用于把双端查询结果映射回联合 id。
            self.large_faces = (body_faces[large_bf_ids] + self.nv).int().contiguous()
            self.large_edges = (body_edges[large_be_ids] + self.nv).int().contiguous()
            self.large_face_map = (large_bf_ids + self.nf).to(torch.int32)
            self.large_edge_map = (large_be_ids + self.ne).to(torch.int32)
        # 布料过滤键的列数从联合面/边数改为细网格原语数。
            self.cloth_edges_i32 = cloth.edges.int().contiguous()
            vt = _remap_keys(cloth.vertex_triangle_filter, self.nf, len(small_faces)).sort().values
            ee = _remap_keys(cloth.edge_edge_filter, self.ne, len(small_edges)).sort().values
            return _JointMesh(
                rest=self.model.rest,
                faces=small_faces,
                edges=small_edges,
                config=cloth.config,
                vertex_triangle_filter=vt,
                edge_edge_filter=ee,
            )

        # 无大原语：把布料与刚体的接触过滤键合并。
        vt = _remap_keys(cloth.vertex_triangle_filter, self.nf, len(self.model.faces))
        ee = _remap_keys(cloth.edge_edge_filter, self.ne, len(self.model.edges))
        # counting 后端在非 self_contact 模式下会在窄相前裁剪刚体-刚体对，无需合并刚体过滤键；
        # 其余情况仍需合并，且两类键序列均已排序、刚体行接在布料行之后。
        if self.config.self_contact or self.solver_config.collision_backend != "counting":
            body_vt, body_ee = contact_filter_keys(body_faces, body_edges, len(body), filter_rings)
            # Both CSR key sequences are sorted, and body rows follow cloth rows.
            # body_vt/body_ee 使用刚体局部编号；重映射时加上布料的行列偏移。
            vt = torch.cat((vt, _remap_keys(body_vt, len(body_faces), len(self.model.faces),
                                            row_offset=self.nv, col_offset=self.nf)))
            ee = torch.cat((ee, _remap_keys(body_ee, len(body_edges), len(self.model.edges),
                                            row_offset=self.ne, col_offset=self.ne)))
        return replace(self.model, vertex_triangle_filter=vt, edge_edge_filter=ee)

    # 把布料与刚体位置拼接到复用缓冲，返回联合位置 (nv+n_body, 3)。
    def pack(self, cloth: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        return torch.cat((cloth, body), out=self._current_buf)

    # 是否可在 GPU 上直接做接触对划分：无大原语、非 self_contact、counting 后端且数据在 CUDA 上。
    @property
    def can_gpu_partition(self) -> bool:
        return (not self.has_large and not self.config.self_contact
                and self.solver_config.collision_backend == "counting"
                and self.model.rest.is_cuda)

    # 在联合位置集上执行一次检测，并生成三类快照/接触对：
    #   - snapshot：完整快照（供 DAT）；
    #   - cloth_snapshot：仅布料自碰撞子集；
    #   - cross_pairs：刚体顶点-布料面、跨布料/刚体的 EE（供 pair 接触力）。
    # 参数 positions 为联合位置 (nv+n_body, 3)。
    @torch.no_grad()
    def detect(self, positions):
        # 检测使用位置副本作为参考；DAT 的球面预算以该参考为中心，AABB 则由 project 的 current/origin 与位移扩张。
        reference = positions.clone()
        # GPU 划分快路径：直接运行 counting 查询，并在 GPU 上把接触对分成 all/cloth/cross 三组。
        if self.can_gpu_partition:
            query = self.detector.get_query(reference, self.dat.query_radius, self.solver_config.edge_eps, True)
            summary = query.run(reference).tolist()
            _, vt_max, _, ee_max = summary
            # 按实际需求重新分配缓冲区容量；容量不足时重建查询。
            capacities = (_next_capacity(query.vt, vt_max), _next_capacity(query.ee, ee_max))
            if capacities != query.capacities:
                query = GridQuery(
                    self.detector, query.positions, query.radius, query.epsilon, capacities,
                    capture=query.graph is not None,
                )
                self.detector.captured_query = query
                summary = query.run(query.positions).tolist()
            vt_tot, _, ee_tot, _ = summary
            dev = reference.device
            vt_cap = triton.next_power_of_2(max(vt_tot, 1))
            ee_cap = triton.next_power_of_2(max(ee_tot, 1))
            # 为 all/cloth/cross 三组输出各分配一对 VT/EE 缓冲区。
            def _alloc_pairs(vc, ec):
                v_buf = torch.empty((2, vc), dtype=torch.int32, device=dev)
                e_buf = torch.empty((2, ec), dtype=torch.int32, device=dev)
                return ContactPairs(v_buf[0], v_buf[1], e_buf[0], e_buf[1])
            all_buf = _alloc_pairs(vt_cap, ee_cap)
            cloth_buf = _alloc_pairs(vt_cap, ee_cap)
            cross_buf = _alloc_pairs(vt_cap, ee_cap)
            all_bends = torch.zeros(32, dtype=torch.int32, device=dev)
            cloth_bends = torch.zeros(32, dtype=torch.int32, device=dev)
            cross_bends = torch.zeros(32, dtype=torch.int32, device=dev)
            # 调用 counting 内核在 GPU 上完成三组接触对的划分与计数。
            query.counting.partition_joint_into(
                all_buf, cloth_buf, cross_buf,
                all_bends, cloth_bends, cross_bends,
                self._jcounts, self._jsafe,
                self.nv, self.nf, self.ne, self.surface_mask_i32,
            )
            av, ae, cv, ce, xv, xe = self._jcounts.tolist()
            rad = self.dat.query_radius
            all_pairs = ContactPairs(all_buf.vertex_ids[:av], all_buf.face_ids[:av],
                                     all_buf.edge_a[:ae], all_buf.edge_b[:ae],
                                     bucket_ends=all_bends, bucket_radius=rad)
            cloth_pairs = ContactPairs(cloth_buf.vertex_ids[:cv], cloth_buf.face_ids[:cv],
                                       cloth_buf.edge_a[:ce], cloth_buf.edge_b[:ce],
                                       bucket_ends=cloth_bends, bucket_radius=rad)
            cross_pairs = ContactPairs(cross_buf.vertex_ids[:xv], cross_buf.face_ids[:xv],
                                       cross_buf.edge_a[:xe], cross_buf.edge_b[:xe],
                                       bucket_ends=cross_bends, bucket_radius=rad)
            # 保存完整快照、布料自碰撞快照与跨集合接触对。
            self.snapshot = ContactSnapshot(reference, all_pairs)
            self.cloth_snapshot = ContactSnapshot(reference[:self.nv], cloth_pairs)
            self.cross_pairs = cross_pairs
            self.updates = 0
            self.detections += 1
            return

        # 在联合顶点集上执行检测，得到候选接触对。
        pairs = self.detector.detect(reference, self.dat.query_radius, capture=positions.is_cuda)
        # The counting search prunes body-only pairs before its narrow phase.
        # Only pay for a second compaction when this mesh needs further filtering.
        # self_contact 时保留所有 EE 对及源顶点为表面顶点的 VT 对；
        # 否则 VT 还必须涉及布料，EE 至少有一条边属于布料。
        # counting 后端已经在窄相前裁剪刚体-刚体对，仅当非 counting 后端时才需要额外过滤。
        if not self.config.self_contact and self.solver_config.collision_backend != "counting":
            keep_vt = self.surface_vertices[pairs.vertex_ids] & ((pairs.vertex_ids < self.nv) | (pairs.face_ids < self.nf))
            keep_ee = (pairs.edge_a < self.ne) | (pairs.edge_b < self.ne)
            pairs = pairs.select(keep_vt, keep_ee)
        elif self.has_unused_vertices:
            # 否则仅剔除源顶点不是表面顶点的 VT 对。
            vt_idx = self.surface_vertices[pairs.vertex_ids].nonzero().flatten()
            pairs = ContactPairs(pairs.vertex_ids[vt_idx], pairs.face_ids[vt_idx], pairs.edge_a, pairs.edge_b)

        vt_v = pairs.vertex_ids
        vt_f = pairs.face_ids
        ee_a = pairs.edge_a
        ee_b = pairs.edge_b
        # 拆分大原语时，细网格返回的是局部 id，需要映射回联合 id。
        if self.has_large:
            vt_f = self.small_face_map[vt_f]
            ee_a = self.small_edge_map[ee_a]
            ee_b = self.small_edge_map[ee_b]
            # 大原语双端查询：布料顶点/边 vs 大型刚体面/边。
            lv, lf, lea, leb = query_bipartite(
                reference, self.nv, self.cloth_edges_i32, self.large_faces, self.large_edges,
                self.dat.query_radius, self.solver_config.edge_eps)
            # 把大原语命中并回联合接触对（lv/lea 已是联合编号；lf/leb 为局部索引，需经 large_*_map 映射）。
            if lv.numel():
                vt_v = torch.cat((vt_v, lv))
                vt_f = torch.cat((vt_f, self.large_face_map[lf]))
            if lea.numel():
                ee_a = torch.cat((ee_a, lea))
                ee_b = torch.cat((ee_b, self.large_edge_map[leb]))

        # 拆分大原语后需要重建接触对（无 bucket 元数据）；否则保留原 bucket 信息。
        if self.has_large:
            pairs = ContactPairs(vt_v, vt_f, ee_a, ee_b)
        else:
            pairs = ContactPairs(
                vt_v, vt_f, ee_a, ee_b,
                bucket_ends=pairs.bucket_ends,
                bucket_radius=pairs.bucket_radius,
            )
        # 保存完整快照与布料自碰撞快照，供投影与能量计算使用。
        self.snapshot = ContactSnapshot(reference, pairs)

        # 布料自碰撞：VT 两端都属于布料；EE 两条边都属于布料。
        cloth_vt = (pairs.vertex_ids < self.nv) & (pairs.face_ids < self.nf)
        cloth_ee = (pairs.edge_a < self.ne) & (pairs.edge_b < self.ne)
        self.cloth_snapshot = ContactSnapshot(reference[:self.nv], pairs.select(cloth_vt, cloth_ee))

        # Cloth vertices already get nearest-body forces; keep body-vertex/cloth-face and cross EE pairs.
        # cross pairs：刚体顶点-布料面（VT）与跨布料/刚体的边对（EE）。
        # 布料顶点-刚体面由 body_query 的最近点力处理，不在此重复。
        cross_vt = (pairs.vertex_ids >= self.nv) & (pairs.face_ids < self.nf)
        cross_ee = (pairs.edge_a < self.ne) & (pairs.edge_b >= self.ne)
        self.cross_pairs = pairs.select(cross_vt, cross_ee)
        # 重置迭代计数；detections 用于统计本帧检测次数。
        self.updates = 0
        self.detections += 1

    # 在联合网格上执行 DAT 投影。
    # 参数：
    #   cloth/body                   —— 当前布料与刚体位置；
    #   cloth_proposal/body_proposal —— 本步提议位置；
    #   current                      —— 可选联合当前位置（缺省用 cloth/body 拼接）。
    # 返回 (布料位置, 刚体位置)。
    @torch.no_grad()
    def project(self, cloth, body, cloth_proposal, body_proposal, *, current=None):
        if current is None:
            current = torch.cat((cloth, body), out=self._current_buf)
        # 快照缺失或达到 refresh_interval 时，先对当前位置重新检测。
        if self.snapshot is None or (self.config.refresh_interval is not None
                                      and self.updates >= self.config.refresh_interval):
            self.detect(current)
        # 拼接提议位置；DAT 需要完整的联合位移。
        proposal = torch.cat((cloth_proposal, body_proposal), out=self._proposal_buf)
        # 存在未使用刚体顶点时关闭内核里的刚体位移动跟踪，改为下面单独比较。
        track_from = -1 if self.has_unused_vertices else self.nv
        # 执行 DAT 投影；track_moved_from=nv 表示从刚体顶点开始跟踪移动。
        result = self.dat.project(self.snapshot, proposal, current, track_moved_from=track_from)
        positions = result.positions
        self.updates += 1
        # 未使用顶点不参与碰撞：回退为提议位置，并用最终位置与当前位置比较判断
        # 刚体是否移动（未使用顶点的提议位移也计入）。
        if self.has_unused_vertices:
            positions[self.nv:] = torch.where(self.body_surface[:, None], positions[self.nv:], body_proposal)
            body_moved = (positions[self.nv:] != body).any().to(torch.int32)
        # refresh（内核刷新标记）决定是否基于投影结果重新检测；moved 仅记录到 last_body_moved。
            refresh, moved = torch.stack((result.needs_refresh[0], body_moved)).tolist()
        else:
            refresh, moved = result.needs_refresh.tolist()
        # 需要刷新时基于投影后的位置重新检测。
        if refresh:
            self.detect(positions)
        # last_body_moved 供联合求解器决定下一步是否需要 refit 刚体 BVH。
        self.last_body_moved = bool(moved)
        return positions[:self.nv], positions[self.nv:]
