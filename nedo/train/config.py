# 模块说明：
# 定义 NeDO 训练专用的分层配置数据类，并实现从 YAML 加载/合并配置的逻辑。
# 配置分为四层：
#   DataConfig     —— 数据集路径、garment 列表、体型采样范围；
#   TrainConfig    —— 训练调度、回合池、课程学习、材质随机化、日志与保存；
#   TrainingConfig —— 汇总 data/network/material/physics/solver/train 的顶层配置；
#   load_train_config —— 读取 YAML，支持 base_config 继承与相对路径解析。
# network/material/physics/solver 复用 nedo/config.py 中的推理配置类型，保证训练与推理一致。
# 所有 dataclass 均为 frozen，字段不可重新赋值；但嵌套的 list/dict 内容仍可原地修改。
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml

from ..config import Material, NetworkConfig, PhysicsConfig, SolverConfig, load_config

# 训练时每个回合随机采样的材质参数范围（下限, 上限）。
# 这些键与 nedo.config.Material 的字段同名；pool.py 会按此范围生成材质。
# edge_ke 在 pool.py 中按对数均匀采样，其余按均匀采样。
DEFAULT_MATERIAL_RANGES = {
    # 面密度（单位面积质量）的采样范围。
    "density": (0.1, 1.0),
    # 三角面拉伸刚度；同时参与体积项系数计算。
    "tri_ke": (5.0, 25.0),
    # 附加的体积（bulk）刚度；bulk = tri_ka + tri_ke。
    "tri_ka": (10.0, 50.0),
    # 弯曲（边）刚度；取值范围跨多个数量级，因此采用对数均匀采样。
    "edge_ke": (1e-6, 0.005),
    # 摩擦系数。
    "friction": (0.1, 1.5),
}


# 数据相关配置。路径字段在 load_train_config 中会解析为绝对路径。
@dataclass(frozen=True)
class DataConfig:
    # 解包后的 SMPL 模型目录（内含 basicmodel_*_lbs_*.pkl），也可直接给 .pkl 路径。
    smpl_root: str = "../datasets/SMPL_python_v.1.1.0"
    # HOOD 数据集根目录，需包含 aux_data/garments_dict.pkl。
    hood_root: str = "../datasets/hood_data"
    # C-CRAFT 数据集根目录，需包含 aux_data/garment_dicts 与 aux_data/body_models。
    ccraft_root: str = "../datasets/ccraft_data"
    # VTO 数据集根目录，动作文件位于 simulations/ 子目录。
    vto_root: str = "../datasets/vto-dataset/dress"
    # prepare_data.py 生成的 30 Hz 动作 .npz 缓存目录。
    motion_root: str = "../datasets/vto-dataset/motions_dress_shape01_30hz"
    # 参与训练的 HOOD garment 名称；对应 nedo_garments/{name}.pt。
    hood_garments: list[str] = field(default_factory=lambda: [
        "tshirt", "dress", "longsleeve", "pants", "shorts", "tank", "tshirt_unzipped"])
    # 参与训练的 C-CRAFT garment 名称；对应 nedo_garments/{name}.pt。
    ccraft_garments: list[str] = field(default_factory=list)
    # SMPL 体型参数 beta 的采样范围；采样得到的 beta 形状为 [1, 10]。
    body_shape_range: list[float] = field(default_factory=lambda: [-3.0, 3.0])


# 训练调度与回合池配置。字段含义见各字段注释。
@dataclass(frozen=True)
class TrainConfig:
    # 总训练步数（每个 step 尝试更新一次网络参数）。
    steps: int = 500000
    # 同时维护的 episode（衣橱/动作片段）数量；每个 episode 独立推进物理仿真。
    pool_size: int = 12
    # 每个训练 step 从池中采样并前向/反向的 episode 数，必须 <= pool_size。
    batch_size: int = 8
    # 动作上采样倍数的候选集合。源数据为 30 Hz，factor=10 时仿真步长为 1/300 s。
    dt_subdivisions: list[int] = field(default_factory=lambda: [10])
    # 每个 episode 内层物理优化迭代次数的候选集合；None 表示固定使用 solver.iterations。
    iteration_budgets: list[int] | None = field(default_factory=lambda: [10, 20, 30])
    # 优化器类型；muon 表示二维权重（方向头/尺度头最后一层除外）使用 Muon、其余参数使用 AdamW。
    optimizer: str = "muon"
    # 优化器权重衰减系数。
    weight_decay: float = 1e-6
    # 学习率分段调度：每个节点包含 step、rate 和到达该节点所用的 interpolation。
    # 相邻节点之间按区间右端节点的 interpolation 插值；超出最后节点后保持最后的学习率。
    lr_schedule: list = field(default_factory=lambda: [
        {"step": 0, "rate": 1e-4, "interpolation": "linear"},
        {"step": 500000, "rate": 1e-7, "interpolation": "cosine"},
    ])
    # 课程学习可用的 episode 时间长度（仿真步数）集合，按从短到长解锁。
    horizons: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64, 128])
    # 特定 horizon 允许同时存在的 episode 数量上限；未列出的 horizon 默认上限为 pool_size。
    horizon_caps: dict[int, int] = field(default_factory=lambda: {32: 2, 64: 2, 128: 2})
    # 每隔多少训练 step 解锁下一个（更长的）horizon；0 表示一次性全部解锁。
    horizon_unlock_steps: int = 5000
    # 同时激活的 horizon 数量上限；horizons 列表尾部的一段窗口处于激活状态。
    horizon_max_active: int = 6
    # 接触刚度缩放系数的初始值；训练初期使用较小的接触刚度（推测：用于稳定优化）。
    contact_scale_start: float = 1 / 300
    # 接触刚度从 contact_scale_start 线性升到 1.0 所需的训练步数。
    contact_ramp_steps: int = 100000
    # 新建 episode 时启用布料-布料接触的概率；1.0 表示总是启用。
    cloth_contact_prob: float = 1.0
    # 材质参数随机化范围；键名对应 nedo.config.Material 字段。
    material_ranges: dict[str, list[float]] = field(default_factory=lambda: {
        name: list(bounds) for name, bounds in DEFAULT_MATERIAL_RANGES.items()})
    # 每帧结算时判定失效的最大边拉伸比：超过该比例的边占比超过
    # max_bad_edge_fraction 时，该 episode 会被重置，防止仿真爆炸样本进入训练。
    max_edge_ratio: float = 4.0
    # 允许的坏边比例上限，与 max_edge_ratio 配合使用。
    max_bad_edge_fraction: float = 0.05
    # 每隔多少 step 打印并写入一次日志。
    log_every: int = 100
    # 每隔多少 step 保存一次检查点与推理权重。
    save_every: int = 10000


# 顶层训练配置：把数据、网络结构、材质、物理、求解器与训练调度组合在一起。
# network/material/physics/solver 直接复用推理配置类型，训练时只覆盖需要随机的部分。
@dataclass(frozen=True)
class TrainingConfig:
    # 全局随机种子，同时用于 torch.manual_seed 与数据采样 Generator。
    seed: int = 317
    # 训练数据配置。
    data: DataConfig = field(default_factory=DataConfig)
    # 学习型优化器网络结构（宽度、深度、初始步长尺度）。
    network: NetworkConfig = field(default_factory=NetworkConfig)
    # 默认材质；每个 episode 会在此基础上按 material_ranges 随机化。
    material: Material = field(default_factory=Material)
    # 物理参数（dt、重力、阻尼、接触刚度/半径等）。
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    # 求解器参数（内层迭代数、初始化模式、接触检测缓冲等）。
    solver: SolverConfig = field(default_factory=SolverConfig)
    # 训练调度配置。
    train: TrainConfig = field(default_factory=TrainConfig)

    # 转为普通 dict，便于写入 checkpoint。
    def to_dict(self) -> dict:
        return asdict(self)


# 需要在 YAML 中按配置文件所在目录解析的相对路径字段。
_DATA_PATH_FIELDS = ("smpl_root", "hood_root", "ccraft_root", "vto_root", "motion_root")


# 从 YAML 文件加载 TrainingConfig，支持 base_config 继承与路径解析。
# 参数 path: 训练配置文件路径。
# 返回: 合并后的 TrainingConfig（frozen，已解析路径）。
# 规则：
#   - 若顶层含 base_config，加载父配置（训练父配置递归加载，否则用 load_config）；
#   - 父配置若也含 data/train/base_config，则视为训练配置，直接继承；
#   - 否则视为推理配置，只继承 network/material/physics/solver；
#   - data 中的路径字段相对于“当前配置文件所在目录”解析；
#   - 非训练父配置或没有 base_config 时，data 的默认相对路径也按当前文件目录解析。
# 推测：这样设计是为了让 train.yaml 复用 config.yaml 的物理/网络参数，同时单独维护训练数据路径。
def load_train_config(path: str | Path) -> TrainingConfig:
    # 统一转为绝对路径，后续所有读写都不依赖当前工作目录。
    path = Path(path).resolve()
    # YAML 中相对路径的基准目录。
    root = path.parent
    # 空文件视为空 dict，全部使用默认值。
    raw = yaml.safe_load(path.read_text()) or {}

    # is_train_parent 标记父配置是否本身也是训练配置（含 data/train/base_config）。
    is_train_parent = False
    # 处理配置继承。
    if "base_config" in raw:
        # base_config 路径同样相对于当前配置文件解析。
        base_path = (root / raw["base_config"]).resolve()
        # 读取父配置原始 YAML。
        base_raw = yaml.safe_load(base_path.read_text()) or {}
        # 若父配置含训练专属段，则按训练配置递归加载，继承包括 data 在内的全部字段。
        is_train_parent = any(k in base_raw for k in ("data", "train", "base_config"))
        if is_train_parent:
            # 递归加载训练父配置。
            parent = load_train_config(base_path)
        else:
            # 否则父配置是推理配置：只复用网络/材质/物理/求解器，训练数据与调度使用默认值。
            # load_config 返回 nedo.config.Config。
            base = load_config(base_path)
            # 包装成 TrainingConfig，data/train 使用默认值。
            parent = TrainingConfig(
                network=base.network, material=base.material,
                physics=base.physics, solver=base.solver,
            )
    # 没有 base_config 时从全默认配置开始。
    else:
        parent = TrainingConfig()

    # 复制 data 段，避免修改 YAML 解析出的原始 dict。
    raw_data = dict(raw.get("data") or {})
    # 仅对出现的路径字段做“相对当前配置文件”的解析。
    for key in _DATA_PATH_FIELDS:
        if key in raw_data:
            # 展开为绝对路径字符串。
            raw_data[key] = str((root / raw_data[key]).resolve())
    # 先继承父配置的 data，再覆盖当前文件中的字段。
    data = replace(parent.data, **raw_data)
    # 若父配置不是训练配置，其 data 使用默认相对路径（尚未解析）；
    # 这里统一按当前文件目录重新解析一次，保证默认值也指向正确位置。
    if not is_train_parent:
        data = replace(data, **{key: str((root / getattr(data, key)).resolve()) for key in _DATA_PATH_FIELDS})

    # 逐段合并：当前 YAML 中出现的字段覆盖父配置，未出现的保持继承值。
    return TrainingConfig(
        seed=raw.get("seed", parent.seed),
        data=data,
        # 网络结构按字段覆盖。
        network=replace(parent.network, **(raw.get("network") or {})),
        # 材质默认值按字段覆盖。
        material=replace(parent.material, **(raw.get("material") or {})),
        # 物理参数按字段覆盖。
        physics=replace(parent.physics, **(raw.get("physics") or {})),
        # 求解器参数按字段覆盖。
        solver=replace(parent.solver, **(raw.get("solver") or {})),
        # 训练调度按字段覆盖。
        train=replace(parent.train, **(raw.get("train") or {})),
    )
