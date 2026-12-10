from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .collision.topology import contact_filter_keys, mesh_topology, stitch_contact_filter_keys
from .config import Material, PhysicsConfig, TetMaterial


# 本模块负责“静止几何 -> 可复用 Model”的预计算：布料三角网格的静止形状、
# 边/弯曲拓扑、顶点质量与碰撞过滤器；以及可选的四面体体积网格版本。
# 预计算在 ModelBuilder/TetModelBuilder 中完成并缓存；build() 组合材质/配置与缓存几何，并计算质量、弯曲权重与碰撞过滤器。
# 产出的 Model 被 solver 读取用于计算弹性/弯曲能量与碰撞过滤。
# 预计算后的模型数据。cloth 版必须有三角面/边/弯曲数据；
# 四面体版额外填充 tets 及以 tet_ 开头的字段，并把布料弯曲字段置空。
@dataclass
class Model:
    # 静止顶点位置 [V,3]。
    rest: torch.Tensor
    # 三角面索引 [F,3]。
    faces: torch.Tensor
    # 网格边索引 [E,2]。
    edges: torch.Tensor
    # 弯曲（hinge）项涉及的 4 个顶点索引 [Hb,4]：两个相对顶点 + 共享边两端。
    bending_indices: torch.Tensor
    # 每条弯曲项的权重 [Hb]（已乘静止边长）。
    bending_weight: torch.Tensor
    # 每个三角面静止形状矩阵的逆 [F,2,2]，用于计算变形梯度（四面体模型为单位矩阵占位）。
    dm_inverse: torch.Tensor
    # 每个三角面的面积 [F]（四面体模型为全零占位）。
    face_area: torch.Tensor
    # 每个顶点的质量 [V]。
    vertex_mass: torch.Tensor
    # 静止状态下每条边的长度 [E]。
    rest_edge_length: torch.Tensor
    # 固定顶点掩码 [V]（bool）。
    pinned: torch.Tensor
    # 点-三角形碰撞过滤键：排除拓扑邻近对。
    vertex_triangle_filter: torch.Tensor
    # 边-边碰撞过滤键：排除拓扑邻近对。
    edge_edge_filter: torch.Tensor
    # 布料材质参数。
    material: Material
    # 物理参数。
    config: PhysicsConfig
    # 四面体单元索引 [T,4]（体积网格）。
    tets: torch.Tensor | None = None
    # 每个四面体静止形状矩阵的逆 [T,3,3]。
    tet_dm_inverse: torch.Tensor | None = None
    # 每个四面体的静止体积 [T]。
    tet_volume: torch.Tensor | None = None
    # 每个四面体的刚度缩放 [T]。
    tet_stiffness_scale: torch.Tensor | None = None
    # 四面体材质参数。
    tet_material: TetMaterial | None = None
    # 边界三角面所属的四面体编号 [Fb]。
    face_tet_ids: torch.Tensor | None = None
    # 四面体图（用于神经网络消息传递）的唯一边 [Eg,2]。
    graph_edges: torch.Tensor | None = None

    # 计算当前边长与静止边长之比（拉伸比，非应变），形状 [..., E]。
    # positions 末尾两维为 [V,3]，前面可带 batch 维。
    def edge_ratios(self, positions: torch.Tensor) -> torch.Tensor:
        start, end = self.edges.T
        return (positions[..., end, :] - positions[..., start, :]).norm(dim=-1) / self.rest_edge_length


# 布料网格构建器：缓存与材质无关的静止几何和拓扑，多次 build() 时复用。
class ModelBuilder:
    """Precompute cloth rest geometry, topology, and collision filters for reusable Model builds."""

    # rest [V,3] 静止位置；faces [F,3] 三角面；pinned [V] 可选固定掩码；
    # stitches 为可选的缝合张量元组，仅当第一个张量非空时启用。
    # _geometry/_filters 分别惰性缓存几何结果与按 filter_rings 键控的碰撞过滤器。
    def __init__(self, rest, faces, *, pinned=None, stitches=None):
        self.rest = rest
        self.faces = faces
        self.pinned = pinned
        has_stitches = stitches is not None and stitches[0].numel() > 0
        self._stitches = tuple(t.detach().clone() for t in stitches) if has_stitches else None
        self._geometry = None
        self._filters = {}

    # 组合材质/配置与缓存的几何，返回可分发的 Model。
    # filter_rings 控制碰撞过滤的拓扑环数；过滤器按该值缓存，几何只计算一次。
    # 顶点质量 = 顶点面积 * 密度；弯曲权重 = edge_ke * 静止边长。
    def build(self, material=None, config=None, *, filter_rings: int = 2) -> Model:
        material = material or Material()
        config = config or PhysicsConfig()
        if self._geometry is None:
            self._geometry = self._build_geometry()
        geometry, vertex_area, hinge_length = self._geometry
        if filter_rings not in self._filters:
            # mesh 元组统一为 (面, 边, 顶点数, 环数)；有缝合时额外传入缝合约束。
            mesh = (geometry["faces"], geometry["edges"], len(geometry["rest"]), filter_rings)
            if self._stitches is None:
                self._filters[filter_rings] = contact_filter_keys(*mesh)
            else:
                self._filters[filter_rings] = stitch_contact_filter_keys(*mesh, *self._stitches)
        vt_filter, ee_filter = self._filters[filter_rings]
        return Model(
            **geometry,
            vertex_mass=vertex_area * material.density,
            bending_weight=material.edge_ke * hinge_length,
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=material,
            config=config,
        )

    # 预计算布料静止几何：面面积、每面 2x2 形状矩阵及其逆、顶点面积、
    # 边与弯曲（hinge）拓扑、静止边长和固定掩码。返回 (geometry, 顶点面积, hinge 长度)。
    def _build_geometry(self):
        rest = self.rest.detach().clone()
        faces = self.faces.to(device=rest.device, dtype=torch.long).clone()
        # 每个三角形的三个角点 [F,3,3]；用两条边叉积得到面法向与面积。
        triangles = rest[faces]
        first = triangles[:, 1] - triangles[:, 0]
        second = triangles[:, 2] - triangles[:, 0]
        cross = torch.cross(first, second, dim=-1)
        area = 0.5 * cross.norm(dim=-1)
        if (area <= 1e-12).any():
            raise ValueError("rest triangles must have positive area")

        # 构造每个面的局部正交基 (basis0, basis1)，并把两条边投影到该基上得到 2x2 形状矩阵 dm。
        # dm 的逆用于在仿真中由当前位置恢复 2D 变形梯度。
        basis0 = F.normalize(first, dim=-1)
        basis1 = F.normalize(torch.cross(F.normalize(cross, dim=-1), basis0, dim=-1), dim=-1)
        dm = torch.stack((basis0, basis1), dim=-2) @ torch.stack((first, second), dim=-1)

        # 顶点面积：每个三角形面积三等分后累加到三个顶点。
        vertex_area = rest.new_zeros(len(rest))
        for corner in range(3):
            vertex_area.index_add_(0, faces[:, corner], area / 3)

        # 由公共边构造弯曲项：每条内部边对应一对相邻面，取各自不属于该边的“相对顶点”，
        # 加上共享边两端，得到 hinge 的 4 个顶点；权重与共享边静止长度成比例。
        edges, face_pairs, shared_edges = mesh_topology(faces)
        hinge_faces = faces[face_pairs]
        opposite = hinge_faces[
            (hinge_faces != shared_edges[:, None, :1]) & (hinge_faces != shared_edges[:, None, 1:])
        ].reshape(-1, 2)
        bending_indices = torch.cat((opposite, shared_edges), dim=-1)
        hinge_length = (rest[shared_edges[:, 1]] - rest[shared_edges[:, 0]]).norm(dim=-1)

        # 固定掩码：未提供时默认全部不固定。
        if self.pinned is None:
            pinned = torch.zeros(len(rest), dtype=torch.bool, device=rest.device)
        else:
            pinned = self.pinned.to(device=rest.device, dtype=torch.bool).clone()

        geometry = {
            "rest": rest,
            "faces": faces,
            "edges": edges,
            "bending_indices": bending_indices,
            "dm_inverse": torch.linalg.inv(dm),
            "face_area": area,
            "rest_edge_length": (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1),
            "pinned": pinned,
        }
        return geometry, vertex_area, hinge_length


# 从单元（三角形/四面体）顶点索引中提取唯一边：枚举每个单元内所有顶点对，
# 把每对端点排序后按行去重。cells 形状 [C,n]，返回 [E,2]。
def _unique_edges(cells: torch.Tensor) -> torch.Tensor:
    n = cells.shape[1]
    pairs = torch.cat([cells[:, [i, j]] for i in range(n) for j in range(i + 1, n)])
    return pairs.sort(dim=1).values.unique(dim=0)


# 四面体网格构建器：与 ModelBuilder 类似，但几何来自体积单元 tets [T,4]，
# 表面三角面由四面体边界自动提取，并额外生成用于图网络的边。
class TetModelBuilder:
    """Precompute tetrahedral rest geometry, surface topology, and collision filters."""

    # rest [V,3]；tets [T,4]；pinned [V] 可选；tet_density/tet_stiffness_scale 为可选的逐单元参数。
    # 同样惰性缓存几何与按 filter_rings 键控的过滤器。
    def __init__(self, rest, tets, *, pinned=None, tet_density=None, tet_stiffness_scale=None):
        self.rest = rest
        self.tets = tets
        self.pinned = pinned
        self.tet_density = tet_density
        self.tet_stiffness_scale = tet_stiffness_scale
        self._geometry = None
        self._filters = {}

    # 组合材质/配置与缓存的四面体几何，返回 Model。
    # 顶点质量优先使用逐四面体密度：tet_volume*density/4 均分到 4 个角点；
    # 否则用预计算的 vertex_volume * material.density。
    # 同时构造一个共享摩擦参数的布料 Material，供表面接触逻辑复用。
    def build(self, material=None, config=None, *, filter_rings: int = 2) -> Model:
        material = material or TetMaterial()
        config = config or PhysicsConfig()
        if self._geometry is None:
            self._geometry = self._build_geometry()
        geometry, vertex_volume = self._geometry
        if filter_rings not in self._filters:
            self._filters[filter_rings] = contact_filter_keys(
                geometry["faces"], geometry["edges"], len(geometry["rest"]), filter_rings,
            )
        vt_filter, ee_filter = self._filters[filter_rings]
        cloth_material = Material(friction=material.friction, cloth_friction=material.cloth_friction)
        if self.tet_density is not None:
            density = self.tet_density.to(device=geometry["rest"].device, dtype=geometry["rest"].dtype)
            vertex_mass = geometry["rest"].new_zeros(len(geometry["rest"]))
            tet_mass = geometry["tet_volume"] * density / 4.0
            for corner in range(4):
                vertex_mass.index_add_(0, geometry["tets"][:, corner], tet_mass)
        else:
            vertex_mass = vertex_volume * material.density
        # 可选：逐四面体的刚度缩放，转为连续张量后原样挂到 Model。
        stiffness_scale = None
        if self.tet_stiffness_scale is not None:
            stiffness_scale = self.tet_stiffness_scale.to(
                device=geometry["rest"].device, dtype=geometry["rest"].dtype,
            ).contiguous()
        return Model(
            **geometry,
            vertex_mass=vertex_mass,
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=cloth_material,
            config=config,
            tet_stiffness_scale=stiffness_scale,
            tet_material=material,
        )

    # 预计算四面体静止几何：单元体积、顶点体积、边界表面三角形及所属单元、
    # 表面边与图边、固定掩码。返回 (geometry, 顶点体积)。
    # 布料专用的弯曲/面面积字段以空/零张量与单位矩阵占位，保证 Model 字段齐全。
    def _build_geometry(self):
        rest = self.rest.detach().clone()
        tets = self.tets.to(device=rest.device, dtype=torch.long).clone()
        # corners [T,4,3]；三条边向量作为矩阵列，行列式/6 即四面体有向体积。
        corners = rest[tets]
        dm = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
        volume = torch.linalg.det(dm.double()).to(rest.dtype) / 6.0
        if (volume <= 0).any():
            raise ValueError("rest tetrahedra must have positive volume")

        # 顶点体积：每个四面体体积四等分累加到四个角点，并校验每个顶点至少属于一个单元。
        vertex_volume = rest.new_zeros(len(rest))
        for corner in range(4):
            vertex_volume.index_add_(0, tets[:, corner], volume / 4.0)
        if (vertex_volume <= 0).any():
            raise ValueError("every vertex must belong to a tetrahedron")

        # Boundary triangles belong to a single tetrahedron; winding points outward.
        # 每个四面体拆出 4 个外法向一致的面；按顶点集合去重后，只出现一次的即为边界三角面。
        faces = tets[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
        _, inverse, counts = faces.sort(dim=1).values.unique(dim=0, return_inverse=True, return_counts=True)
        boundary = counts[inverse] == 1
        faces = faces[boundary]
        # 展平后的第 i 个面属于第 i//4 个四面体；筛选出边界面对应的单元编号。
        face_tet_ids = torch.arange(len(tets), device=rest.device).repeat_interleave(4)[boundary]
        edges = _unique_edges(faces)
        graph_edges = _unique_edges(tets)

        # 固定掩码：未提供时默认全部不固定。
        if self.pinned is None:
            pinned = torch.zeros(len(rest), dtype=torch.bool, device=rest.device)
        else:
            pinned = self.pinned.to(device=rest.device, dtype=torch.bool).clone()

        geometry = {
            "rest": rest,
            "faces": faces,
            "edges": edges,
            # 四面体版本没有 hinge 弯曲项，用空数组占位。
            "bending_indices": tets.new_empty((0, 4)),
            "bending_weight": rest.new_empty(0),
            # 四面体版本不使用布料 2x2 变形梯度，用单位矩阵占位。
            "dm_inverse": torch.eye(2, dtype=rest.dtype, device=rest.device).expand(len(faces), 2, 2).contiguous(),
            "face_area": rest.new_zeros(len(faces)),
            "rest_edge_length": (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1),
            "pinned": pinned,
            "tets": tets,
            # 每个四面体的 3x3 静止形状矩阵逆（双精度求逆后转回原 dtype）。
            "tet_dm_inverse": torch.linalg.inv(dm.double()).to(rest.dtype).contiguous(),
            "tet_volume": volume,
            "face_tet_ids": face_tet_ids,
            "graph_edges": graph_edges,
        }
        return geometry, vertex_volume
