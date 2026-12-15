from dataclasses import dataclass, field
import os
from pathlib import Path

import torch
import yaml


# 学习优化器网络结构配置。
@dataclass(frozen=True)
class NetworkConfig:
    # 隐藏层通道数；Triton 融合内核只支持 96。
    width: int = 96
    # 图消息传递块（MeanGraphBlock）的层数；融合内核只支持 1。
    depth: int = 1
    # 初始步长；History 内部以 log(initial_scale) 初始化 log_scale。
    initial_scale: float = 1e-4


# 布料（三角网格）材质参数。
@dataclass(frozen=True)
class Material:
    # 面密度（单位：质量/面积）。
    density: float = 0.2
    # 三角形拉伸刚度（已含厚度），单位 N/m。
    tri_ke: float = 10.0  # N/m (includes thickness)
    # 附加的体积（bulk）刚度；与 tri_ke 相加得到 bulk=tri_ka+tri_ke，剪切刚度由 tri_ke 提供。
    tri_ka: float = 20.0
    # 弯曲刚度系数；弯曲能量形如 0.5 * edge_ke * rest_length * angle^2。
    edge_ke: float = 1e-3  # 0.5 * edge_ke * rest_length * angle^2
    # 刚体接触摩擦系数；同时作为布料-布料摩擦的默认回退。
    friction: float = 0.6
    # 布料-布料接触摩擦系数；None 时回退到 friction。
    cloth_friction: float | None = None


# 四面体（体积）材质参数，使用 Stable Neo-Hookean 超弹性；杨氏模量/泊松比用于换算 Lamé 参数。
@dataclass(frozen=True)
class TetMaterial:
    # 体积密度。
    density: float = 1000.0
    # 杨氏模量。
    young_modulus: float = 100000.0
    # 泊松比。
    poisson_ratio: float = 0.4
    # 与刚体接触的摩擦系数。
    friction: float = 0.6
    # 布料-布料接触摩擦系数；None 时回退到 friction。
    cloth_friction: float | None = None
    # 是否把 Lamé 第二参数平移为 (lambda + mu)，对应不同的弹性模型参数化。
    lame_shift: bool = True

    # 由杨氏模量与泊松比换算 Lamé 参数 (mu, lambda)。
    # lame_shift 为真时第二项返回 lambda+mu；此时 stretch 项为 J-1-mu/lam，常数项保证静止时能量与应力为零。
    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young_modulus, self.poisson_ratio
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, (lam + mu if self.lame_shift else lam)


# 物理仿真参数。
@dataclass(frozen=True)
class PhysicsConfig:
    # 时间步长（秒）。
    dt: float = 1 / 300
    # 重力加速度大小。
    gravity: float = 9.81
    # 速度阻尼率；每步速度乘以 exp(-damping_rate*dt) 衰减。
    damping_rate: float = 0.0
    # 布料-刚体接触的检测半径。
    body_contact_radius: float = 0.002
    # 布料-刚体接触的约束刚度。
    body_contact_stiffness: float = 1000.0
    # 布料-布料接触的检测半径。
    cloth_contact_radius: float = 0.002
    # 布料-布料接触的约束刚度。
    cloth_contact_stiffness: float = 1000.0
    # 摩擦正则化项，避免低速时数值不稳定。
    friction_eps: float = 0.01


# 求解器配置：迭代次数、加速开关与接触查询参数。
@dataclass(frozen=True)
class SolverConfig:
    # 每帧的求解迭代次数。
    iterations: int = 30
    # 是否用 CUDA Graph 捕获并复用整段求解计算图。
    cuda_graph: bool = True
    # 是否复用已有接触快照作为初始检测结果，避免每帧重新检测；投影/刷新需要时仍会重新查询。
    reuse_contacts: bool = False
    # 是否启用 Divide and Truncate（DAT）无穿透投影：先沿分离平面截断位移，再受 0.5*gamma*query_radius 球面预算限制。
    dat: bool = False
    # 接触查询的空间半径。
    query_radius: float = 0.02
    # DAT 的保守/松弛系数：单步位移预算为 0.5*gamma*query_radius，并参与截断比例计算。
    dat_gamma: float = 0.85
    # 初始位置估计方式：inertial（惯性外推）、adaptive（自适应）或 gravity（重力）。
    initialization: str = "adaptive"
    # 四面体 SurfaceDetector 在静止姿态下排除近邻接触的半径（布料 Detector 不使用）。
    rest_exclusion_radius: float = 0.0
    # 碰撞过滤器考虑的拓扑环数。
    filter_rings: int = 2
    # 边-边接触的数值容差。
    edge_eps: float = 1e-5
    # 点-三角形候选缓冲区大小；None 表示自动。
    vt_buffer_size: int | None = None
    # 边-边候选缓冲区大小；None 表示自动。
    ee_buffer_size: int | None = None
    # VT/EE 每行候选缓冲容量的下限 (vt, ee)；未显式设置 vt_buffer_size/ee_buffer_size 时与默认容量取较大者。
    grid_row_reserve: tuple[int, int] | None = None
    # CUDA Graph 常驻接触对缓冲的最小容量 (vt, ee)。
    graph_pair_reserve: tuple[int, int] | None = None
    collision_backend: str = "grid"

    # 构造后校验并规范化配置：检查初始化模式合法，把预留量统一转成 tuple。
    def __post_init__(self):
        if self.collision_backend not in ("grid", "counting"):
            raise ValueError(f"Unknown collision backend: {self.collision_backend!r}")
        if self.initialization not in ("inertial", "adaptive", "gravity"):
            raise ValueError(f"Unknown initialization mode: {self.initialization!r}")
        if self.grid_row_reserve is not None:
            object.__setattr__(self, "grid_row_reserve", tuple(self.grid_row_reserve))
        if self.graph_pair_reserve is not None:
            object.__setattr__(self, "graph_pair_reserve", tuple(self.graph_pair_reserve))


# 汇总所有子配置的顶层配置对象。
@dataclass(frozen=True)
class Config:
    # 网络结构配置。
    network: NetworkConfig = field(default_factory=NetworkConfig)
    # 布料材质配置。
    material: Material = field(default_factory=Material)
    # 物理参数配置。
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    # 求解器配置。
    solver: SolverConfig = field(default_factory=SolverConfig)


# 从 YAML 文件读取配置；缺失的 section/字段使用默认值。
# 注意：文件里各 section 的键会原样作为对应 dataclass 的构造参数。
def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    sections = {"network": NetworkConfig, "material": Material,
                "physics": PhysicsConfig, "solver": SolverConfig}
    return Config(**{name: cls(**(raw.get(name) or {})) for name, cls in sections.items()})


# 返回当前 CUDA 设备；NeDO 只支持 CUDA，无 GPU 时直接报错。
def resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("NeDO requires a CUDA GPU")
    return torch.device("cuda", torch.cuda.current_device())


# 从训练检查点中提取推理所需的最小负载：网络权重（转到 CPU）与网络配置。
def inference_weights(checkpoint):
    network = {key: value.detach().cpu() for key, value in checkpoint["network"].items()}
    return {"network": network, "config": {"network": checkpoint["config"]["network"]}}


# 原子化保存检查点：先写临时文件再 os.replace，避免中途失败留下半成品。
# path 的父目录不存在时会自动创建（任意深度）。
def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        torch.save(payload, handle)
    os.replace(tmp, path)


# 加载检查点到 CPU，并使用 weights_only=True 限制反序列化为纯张量/基础类型。
def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)
