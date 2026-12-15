from dataclasses import dataclass
import math

import torch


# 把一组接触统一表示为“平面集合”：每个接触点对应一个带位移的平面，供碰撞约束使用。
# 三个张量形状均为 [..., 3]，第一维为参与查询的顶点/候选数（未命中项也占位）。
@dataclass(frozen=True)
class ContactPlanes:
    # 接触点在世界坐标系中的位置。
    collision_points: torch.Tensor
    # 刚体接触点在 current→next 运动中的位移，用于摩擦相对滑移。
    collision_displacement: torch.Tensor
    # 每个平面的单位法向。
    collision_normals: torch.Tensor

    # 返回三个张量的显式深拷贝，避免与上游缓存共享存储。
    def clone(self) -> "ContactPlanes":
        return ContactPlanes(
            self.collision_points.clone(),
            self.collision_displacement.clone(),
            self.collision_normals.clone(),
        )


# 布料顶点与刚体（body）表面的接触信息。
# 同时保存单平面接触几何（points 等 [K,3]）与多平面碰撞表示
# collision_*（形状 [K,P,3]，P 为每个接触的平面数）。
@dataclass(frozen=True)
class BodyContact:
    # 刚体表面上的最近接触点 [K,3]。
    points: torch.Tensor
    # 刚体接触点在 current→next 的位移（用于摩擦）。
    displacement: torch.Tensor
    # 接触到的刚体三角形编号 [K]。
    face_ids: torch.Tensor
    # 接触点在三角形内的重心坐标 [K,3]。
    barycentric: torch.Tensor
    # 刚体表面向外的单位法向 [K,3]。
    outward_normals: torch.Tensor
    # 带符号距离：正值间隙，负值穿透。
    clearance: torch.Tensor
    # 多平面碰撞表示的接触点 [K,P,3]。
    collision_points: torch.Tensor
    # 多平面表示的位移 [K,P,3]。
    collision_displacement: torch.Tensor
    # 多平面表示的法向 [K,P,3]。
    collision_normals: torch.Tensor

    # 构造“每个接触仅一个平面”的简化表示：把单平面张量扩成 [K,1,3]。
    @classmethod
    def single(cls, points, displacement, face_ids, barycentric, outward_normals, clearance):
        return cls(points, displacement, face_ids, barycentric, outward_normals, clearance,
                   points[:, None], displacement[:, None], outward_normals[:, None])

    # 把内部的多平面碰撞表示包装为 ContactPlanes（共享底层张量，不做拷贝）。
    def planes(self) -> ContactPlanes:
        return ContactPlanes(self.collision_points, self.collision_displacement, self.collision_normals)


# 候选接触对：点-三角形（vertex-triangle）与边-边（edge-edge）两种类型。
# 存储的是候选索引，具体是否作为接触由上层根据过滤器和间隙决定。
@dataclass(frozen=True)
class ContactPairs:
    # 点-三角形对中的顶点编号。
    vertex_ids: torch.Tensor
    # 点-三角形对中的三角形编号。
    face_ids: torch.Tensor
    # 边-边对中第一条边的编号。
    edge_a: torch.Tensor
    # 边-边对中第二条边的编号。
    edge_b: torch.Tensor
    bucket_ends: torch.Tensor | None = None
    bucket_radius: float = 0.0

    # 按固定顺序返回四个索引张量，便于作为内核参数批量传递。
    def tensors(self):
        return (self.vertex_ids, self.face_ids, self.edge_a, self.edge_b)

    # 用两个布尔掩码分别筛选点-三角形对与边-边对，返回新的 ContactPairs。
    def select(self, vt_mask: torch.Tensor, ee_mask: torch.Tensor) -> "ContactPairs":
        vt_idx = vt_mask.nonzero().flatten()
        ee_idx = ee_mask.nonzero().flatten()
        return ContactPairs(self.vertex_ids[vt_idx], self.face_ids[vt_idx],
                            self.edge_a[ee_idx], self.edge_b[ee_idx])


# 单步求解的控制输入：当前/下一步的刚体姿态，以及可选的固定点与附着目标。
@dataclass(frozen=True)
class Control:
    # 当前时刻刚体顶点位置 [B,3]。
    body_current: torch.Tensor
    # 下一时刻刚体顶点位置 [B,3]。
    body_next: torch.Tensor
    # 被固定顶点的目标位置（可选）。
    pin_targets: torch.Tensor | None = None
    # 布料附着点的目标位置（可选）。
    attachment_targets: torch.Tensor | None = None


# 优化器跨迭代/跨帧保留的历史量，作为网络的额外输入特征。
# last_gradient/last_update 与输入位置同形（推理为 [B,V,3]，packed 训练为 [N,3]）；log_scale 为对数步长 [B,1,3]。
@dataclass
class History:
    # 上一次（或上一次迭代）的梯度。
    last_gradient: torch.Tensor
    # 上一次（或上一次迭代）产生的更新量。
    last_update: torch.Tensor
    # 每个坐标轴的对数步长（在对数空间累加，输出时取 exp）。
    log_scale: torch.Tensor

    # 按参考张量的形状/设备/dtype 创建全零历史；log_scale 初值取 log(initial_scale)。
    @classmethod
    def zeros(cls, like: torch.Tensor, initial_scale: float = 1e-4) -> "History":
        return cls(torch.zeros_like(like), torch.zeros_like(like),
                   like.new_full((*like.shape[:-2], 1, 3), math.log(initial_scale)))

    # 返回脱离计算图的历史（推理路径 Solver.accept 使用），共享底层数据。
    def detach(self) -> "History":
        return History(self.last_gradient.detach(), self.last_update.detach(),
                       self.log_scale.detach())

    # 返回三者的深拷贝，避免后续原地写入互相影响。
    def clone(self) -> "History":
        return History(self.last_gradient.clone(), self.last_update.clone(),
                       self.log_scale.clone())


# 某一时刻的接触快照：reference 为生成候选对时的参考位置，contacts 为对应候选对。
@dataclass(frozen=True)
class ContactSnapshot:
    # 生成接触候选时所依据的位置快照。
    reference: torch.Tensor
    # 该快照下的候选接触对。
    contacts: ContactPairs


# 求解器的完整可变状态：位置/速度为基本量，其余字段为单步中间量或跨帧历史状态。
@dataclass
class State:
    # 当前顶点位置 [V,3]。
    positions: torch.Tensor
    # 当前顶点速度 [V,3]。
    velocity: torch.Tensor
    # 上一帧速度，用于 adaptive 模式的竖直重力补偿。
    previous_velocity: torch.Tensor | None = None
    # 优化器历史量（可选）。
    history: History | None = None
    # 求解迭代中的候选位置（可选）。
    candidate: torch.Tensor | None = None
    # 惯性外推位置（用于初始化/惯性项，可选）。
    inertial: torch.Tensor | None = None
    # 当前迭代序号。
    iteration: int = 0
    # 当前帧序号。
    frame: int = 0
    # 当前碰撞候选快照（可选）。
    collision_snapshot: ContactSnapshot | None = None
    # 当前刚体接触（BodyContact 或已转换为平面集合的 ContactPlanes）。
    body_contact: BodyContact | ContactPlanes | None = None
