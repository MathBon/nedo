from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


# 本模块定义仿真场景 Scene：静态网格几何、刚体轨迹、缝合/附着约束与可选四面体数据。
# 它把磁盘上的 npz 资产（或调用方直接给出的数组）整理成统一的张量结构，
# 供 infer.py / 训练 pool 构建 Model，并在每步读取 body_at/pins_at/targets 组装 Control；Solver 本身不直接读取 Scene。
# 把 numpy 数组转成连续内存的 Torch 张量（默认 float32）。先 ascontiguousarray 以保证布局。
def _to_tensor(value, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=device)


# 用 Kabsch/SVD 为每个连通面板（component）求一个刚体变换，
# 把静止姿态 rest 对齐到初始 3D 摆放 initial，返回对齐后的 rest。
# 仅使用旋转（不允许镜像），对 det<0 的情况翻转 SVD 右矩阵的最后一列修正。
def place_panels(rest, initial, components):
    """Rigidly align each rest panel to its initial 3D placement via Kabsch SVD."""
    result = np.empty_like(rest)
    for component in np.unique(components):
        ids = np.flatnonzero(components == component)
        source = rest[ids]
        target = initial[ids]
        centered = source - source.mean(0)
        left, _, right = np.linalg.svd(centered.T @ (target - target.mean(0)))
        rotation = right.T @ left.T
        if np.linalg.det(rotation) < 0:
            right[-1] *= -1
            rotation = right.T @ left.T
        result[ids] = centered @ rotation.T + target.mean(0)
    return result


# 根据刚体当前位置计算布料附着点目标。
# body [B,3] 为刚体顶点；ids [A,3] 为每个附着点所在三角形；barycentric [A,3] 为重心坐标；
# offsets [A,3] 为在三角形局部坐标系（边切向、面内正交方向、法向）下的偏移。
# 返回重心插值位置 + 局部偏移旋转后的世界坐标 [A,3]。
def attachment_targets(body, ids, barycentric, offsets):
    triangles = body[ids]
    first = F.normalize(triangles[:, 1] - triangles[:, 0], dim=-1)
    normal = F.normalize(torch.linalg.cross(first, triangles[:, 2] - triangles[:, 0]), dim=-1)
    basis = torch.stack((first, torch.linalg.cross(normal, first), normal), dim=-1)
    return (triangles * barycentric[..., None]).sum(1) + (basis @ offsets[..., None]).squeeze(-1)


# 场景描述：布料网格 + 刚体（body）轨迹 + 可选约束/四面体数据。
# 张量字段默认在构造时已放到目标 device 上；times 为 numpy 数组。
@dataclass
class Scene:
    """Simulation scene containing mesh geometry, collider trajectory, and optional constraints."""

    # 布料静止位置 [V,3]。
    rest: torch.Tensor
    # 布料三角面 [F,3]。
    faces: torch.Tensor
    # 布料初始位置 [V,3]。
    positions: torch.Tensor
    # 布料初始速度 [V,3]。
    velocity: torch.Tensor
    # 每个顶点所属面板编号 [V]（用于缝合前的面板刚体对齐）。
    components: np.ndarray
    # 刚体表面三角形 [Fb,3]。
    body_faces: torch.Tensor
    # 刚体轨迹的时间戳 [T]。
    times: np.ndarray
    # 缝合约束：每条缝合涉及的顶点/索引 [S,3]。
    stitch_indices: torch.Tensor
    # 每条缝合的目标比例 [S]。
    stitch_ratios: torch.Tensor
    # 布料侧附着点顶点编号 [A]。
    attachment_ids: torch.Tensor
    # 附着点对应的刚体三角形顶点编号 [A,3]。
    attachment_body_ids: torch.Tensor
    # 附着点在三角形内的重心坐标 [A,3]。
    attachment_barycentric: torch.Tensor
    # 附着点在三角形局部坐标系中的偏移 [A,3]。
    attachment_offsets: torch.Tensor
    # 刚体顶点逐帧轨迹 [T,B,3]；None 表示由 body_fn 提供。
    bodies: torch.Tensor | None = None
    # 去掉手部三角形后的刚体表面（用于避免手部误碰撞）。
    body_faces_without_hands: torch.Tensor | None = None
    # 固定顶点掩码 [V]；None 表示没有固定点。
    pin_mask: torch.Tensor | None = None
    # 是否在每步预处理（刚体接触查询）前直接把固定点位置改写为控制目标；不涉及速度。
    prescribe_before_step: bool = False
    # 以时间->刚体顶点位置 [B,3] 的函数替代 bodies 轨迹。
    body_fn: Callable[[float], torch.Tensor] | None = None
    # 以时间->固定点目标位置 [P,3] 的函数，为 pin_mask 选出的顶点提供逐帧目标。
    pins_fn: Callable[[float], torch.Tensor] | None = None
    # 四面体单元 [T,4]（体积网格场景）。
    tets: torch.Tensor | None = None
    # 每个四面体的密度 [T]。
    tet_density: torch.Tensor | None = None
    # 每个四面体的刚度缩放 [T]。
    tet_stiffness_scale: torch.Tensor | None = None
    # 每个四面体所属部件/条带编号 [T]（layered_beam 中为 band%2）。
    tet_components: np.ndarray | None = None
    # 每个表面顶点绑定的 K 个四面体顶点索引 [Vs,K]。
    skin_tets: torch.Tensor | None = None
    # 蒙皮权重。
    skin_weights: torch.Tensor | None = None
    # 蒙皮表面三角形。
    skin_faces: torch.Tensor | None = None

    # 从目录读取 garment.npz 与 body.npz 构造场景。
    # 可选键（缝合、无手部刚体面、附着点）缺失时会退化为空张量或 None；
    # 若存在缝合，则先用 place_panels 把各面板静止姿态对齐到初始摆放。
    @classmethod
    def from_dir(cls, path: str | Path, device="cuda") -> "Scene":
        path = Path(path)
        with np.load(path / "garment.npz") as garment, np.load(path / "body.npz") as body:
            positions = garment["cloth_positions"]
            components = garment["component_id"]
            if "stitch_indices" in garment:
                stitches = garment["stitch_indices"]
            else:
                stitches = np.empty((0, 3))
            rest = garment["rest"]
            # 有缝合时，静止姿态需要按面板对齐到初始世界摆放，否则直接用 rest。
            if stitches.size:
                rest = place_panels(rest, positions, components)
                stitch_ratios = _to_tensor(garment["stitch_ratio"], device)
            else:
                stitch_ratios = _to_tensor(np.empty(0), device)

            # 可选：去掉手部三角形后的刚体表面。
            if "body_triangles_without_hands" in body:
                body_faces_without_hands = _to_tensor(body["body_triangles_without_hands"], device, torch.long)
            else:
                body_faces_without_hands = None

            # 可选：布料顶点到刚体三角形的附着约束。
            if "cloth_vertex_ids" in garment:
                attachment_ids = _to_tensor(garment["cloth_vertex_ids"], device, torch.long)
                attachment_body_ids = _to_tensor(garment["body_vertex_ids"], device, torch.long)
                attachment_barycentric = _to_tensor(garment["barycentric"], device)
                attachment_offsets = _to_tensor(garment["local_offset"], device)
            else:
                attachment_ids = torch.empty(0, dtype=torch.long, device=device)
                attachment_body_ids = torch.empty((0, 3), dtype=torch.long, device=device)
                attachment_barycentric = torch.empty((0, 3), device=device)
                attachment_offsets = torch.empty((0, 3), device=device)

            return cls(
                rest=_to_tensor(rest, device),
                faces=_to_tensor(garment["triangles"], device, torch.long),
                positions=_to_tensor(positions, device),
                velocity=_to_tensor(garment["cloth_velocities"], device),
                components=components,
                body_faces=_to_tensor(body["body_triangles"], device, torch.long),
                times=np.array(body["timestamps"], copy=True),
                stitch_indices=_to_tensor(stitches, device, torch.long),
                stitch_ratios=stitch_ratios,
                attachment_ids=attachment_ids,
                attachment_body_ids=attachment_body_ids,
                attachment_barycentric=attachment_barycentric,
                attachment_offsets=attachment_offsets,
                bodies=_to_tensor(body["vertices"], device),
                body_faces_without_hands=body_faces_without_hands,
            )

    # 程序化构造场景：直接接收内存中的网格/轨迹/约束数据，不依赖 npz 文件。
    # body_at 未提供时使用一个始终返回空刚体顶点的函数；faces/body_faces 缺省为空三角面。
    @classmethod
    def procedural(cls, *, rest, positions, velocity, components, times, device,
                   faces=None, body_faces=None, body_at=None,
                   pin_mask=None, pins_at=None, prescribe_before_step=False,
                   tets=None, tet_density=None, tet_stiffness_scale=None, tet_components=None,
                   skin_tets=None, skin_weights=None, skin_faces=None) -> "Scene":
        empty_faces = torch.empty((0, 3), dtype=torch.long, device=device)
        if body_at is None:
            empty_body = torch.empty((0, 3), dtype=torch.float32, device=device)
            body_at = lambda _t: empty_body
        return cls(
            rest=rest,
            faces=empty_faces if faces is None else faces,
            positions=positions,
            velocity=velocity,
            components=components,
            body_faces=empty_faces if body_faces is None else body_faces,
            times=times,
            stitch_indices=torch.empty((0, 3), dtype=torch.long, device=device),
            stitch_ratios=torch.empty(0, device=device),
            attachment_ids=torch.empty(0, dtype=torch.long, device=device),
            attachment_body_ids=torch.empty((0, 3), dtype=torch.long, device=device),
            attachment_barycentric=torch.empty((0, 3), device=device),
            attachment_offsets=torch.empty((0, 3), device=device),
            pin_mask=pin_mask,
            prescribe_before_step=prescribe_before_step,
            body_fn=body_at,
            pins_fn=pins_at,
            tets=tets,
            tet_density=tet_density,
            tet_stiffness_scale=tet_stiffness_scale,
            tet_components=tet_components,
            skin_tets=skin_tets,
            skin_weights=skin_weights,
            skin_faces=skin_faces,
        )

    # 查询 time 时刻的刚体顶点位置 [B,3]；time 是相对 times[0] 的偏移。
    # 优先级：body_fn 回调 > 单帧 bodies > 在相邻时间戳间线性插值（超出范围时钳制）。
    def body_at(self, time: float) -> torch.Tensor:
        if self.body_fn is not None:
            return self.body_fn(time)
        if len(self.bodies) == 1:
            return self.bodies[0]
        time = self.times[0] + time
        # 找到 time 所在区间下标，并保证 index+1 不越界。
        index = min(max(int(np.searchsorted(self.times, time, side="right")) - 1, 0), len(self.times) - 2)
        span = float(self.times[index + 1] - self.times[index])
        # 区间长度为 0 时取左端点；否则计算 [0,1] 内的插值系数。
        fraction = 0.0 if span <= 0.0 else min(max(float(time - self.times[index]) / span, 0.0), 1.0)
        return torch.lerp(self.bodies[index], self.bodies[index + 1], fraction)

    # 查询 time 时刻的固定点目标位置；未提供 pins_fn 时返回 None。
    def pins_at(self, time: float) -> torch.Tensor | None:
        return None if self.pins_fn is None else self.pins_fn(time)

    # 用给定刚体顶点位置计算所有布料附着点的世界目标位置 [A,3]。
    def targets(self, body: torch.Tensor) -> torch.Tensor:
        return attachment_targets(
            body, self.attachment_body_ids, self.attachment_barycentric, self.attachment_offsets,
        )
