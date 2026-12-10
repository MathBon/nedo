# 模块说明：
# 定义训练用的 garment 数据集与动作采样逻辑。
# GarmentDataset 负责：
#   - 读取 prepare_data.py 生成的 garment .pt 资产（静止网格、面、LBS 参数、pin 标记）；
#   - 读取 30 Hz 人体动作 .npz 缓存；
#   - 每个 episode 采样一个动作窗口、一种 garment、一组体型 beta，并用 SMPL LBS
#     生成逐帧人体网格、初始 garment 顶点以及（可选的）固定点轨迹。
# Sequence 是采样结果在训练循环中使用的不可变快照。
# 数据流：原始动作 pose/translation -> 可选时间上采样 -> SMPL 人体顶点 -> garment LBS 顶点。
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

# 这些 SMPL 辅助函数位于本包 smpl.py：body_vertices 做人体的标准 LBS，
# garment_vertices 用同一套关节变换驱动 garment 模板。
from .smpl import body_vertices, garment_vertices


# 将 30 Hz 的 SMPL 动作按整数 factor 上采样到更高帧率。
# 参数：
#   pose:        [T, 72] 轴角表示的 24 关节姿态；
#   translation: [T, 3] 根节点平移；
#   factor:      上采样倍数，factor=1 或 T<2 时原样返回。
# 返回：上采样后的 (pose, translation)，帧数恰为 (T-1)*factor + 1。
# 姿态使用四元数球面线性插值（SLERP），平移使用线性插值。
def resample(pose, translation, factor):
    """SLERP-resample SMPL axis-angle poses and linearly interpolate translations."""
    # 无需插值或样本不足时直接返回原张量。
    if factor == 1 or len(pose) < 2:
        return pose, translation

    # 把 72 维轴角 reshape 成 [T, 24, 3]，每个关节一个旋转向量。
    joints = pose.reshape(-1, 24, 3)
    # 轴角 -> 四元数：q = (cos(θ/2), sin(θ/2) * axis)，利用 sinc 数值稳定地处理 θ->0。
    half_angle = joints.norm(dim=-1, keepdim=True) / 2
    imaginary = 0.5 * torch.sinc(half_angle / torch.pi) * joints
    # 四元数按 (w, x, y, z) 排列。
    rotations = torch.cat((half_angle.cos(), imaginary), dim=-1)
    # 相邻帧四元数对；SLERP 需要在这两个端点之间插值。
    first, second = rotations[:-1], rotations[1:]
    # 若点积为负，说明四元数处于对跖半球；翻转第二个四元数，保证走最短弧。
    second = torch.where((first * second).sum(-1, keepdim=True) < 0, -second, second)

    # 两端点四元数向量夹角 Ω（等于相对旋转角的一半）；用于构造球面插值权重。
    angle = 2 * torch.atan2((first - second).norm(dim=-1, keepdim=True),
                            (first + second).norm(dim=-1, keepdim=True))
    # factor 个采样偏移；每个源帧间隔产生 factor 个采样点（含左端点，实际新增 factor-1 帧）。
    offsets = torch.arange(factor, device=pose.device)
    # 子帧比例 t ∈ [0, 1)，形状 [factor, 1, 1]，可广播到 [factor, T-1, 24]。
    fraction = (offsets.to(pose.dtype) / factor)[:, None, None]
    # 四元数向量夹角 Ω 归一化到 Ω/π，便于使用 sinc 形式避免除以 sin(Ω) 的数值问题。
    angle = angle[:, None] / torch.pi
    # 未归一化权重为 sin((1-t)α)/α 与 sin(tα)/α（用 sinc 重写），后续归一化等价于除以 sin(α)。
    left = (1 - fraction) * torch.sinc((1 - fraction) * angle)
    right = fraction * torch.sinc(fraction * angle)
    # 四元数线性组合后重新归一化；形状 [factor, T-1, 24, 4]。
    rotation = normalize(left * first[:, None] + right * second[:, None], dim=-1)
    # 统一四元数符号（w >= 0），避免同一旋转出现 q 与 -q 两种表示。
    rotation = torch.where(rotation[..., :1] < 0, -rotation, rotation)

    # 提取向量部分，转换回轴角。
    imaginary = rotation[..., 1:]
    # 半角 = atan2(|v|, w)。
    half_angle = torch.atan2(imaginary.norm(dim=-1, keepdim=True), rotation[..., :1])
    # 轴角 = 2 * v / sinc(半角/π)，最后 reshape 回 [T', 72]。
    blended = (2 * imaginary / torch.sinc(half_angle / torch.pi)).reshape(-1, 72)
    # 拼接最后一帧；上采样输出长度 = (T-1)*factor + 1。
    output = torch.cat((blended, pose[-1:]))
    # 用原始帧覆盖对应位置，保证整数倍位置与原始动作完全一致（避免浮点误差）。
    output[::factor] = pose

    # 平移按同样的子帧比例做线性插值。
    weight = (offsets.to(translation) / factor)[:, None]
    # torch.lerp 在相邻平移之间插值，得到 [T-1, factor, 3]。
    positions = torch.lerp(translation[:-1, None], translation[1:, None], weight)
    # 展平并拼接最后一帧，得到 [T', 3]。
    return output, torch.cat((positions.flatten(0, 1), translation[-1:]))


# 一个 episode 的不可变数据快照，由 GarmentDataset.sample 生成。
# 字段形状（T 为仿真帧数，N 为 garment 顶点数，V 为人体顶点数）：
#   rest:              [N, 3]     garment 静止姿态顶点；
#   faces:             [F, 3]     garment 三角面；
#   initial_positions: [N, 3]     第 0 帧的 garment 顶点（由 LBS 得到并加根平移）；
#   body_frames:       [T, V, 3]  每一帧的人体碰撞网格顶点；
#   body_faces:        [Fb, 3]    人体三角面（所有帧共享拓扑）；
#   pin_mask:          [N] bool   哪些 garment 顶点是固定点（pin）；
#   pin_frames:        [T, Np, 3] 或 None，固定点逐帧目标位置；
#   dt:                float      每个仿真步的秒数；
#   garment:           str        garment 名称（C-CRAFT 名称带 ccraft/ 前缀）。
@dataclass(frozen=True)
class Sequence:
    rest: torch.Tensor
    faces: torch.Tensor
    initial_positions: torch.Tensor
    body_frames: torch.Tensor
    body_faces: torch.Tensor
    pin_mask: torch.Tensor
    pin_frames: torch.Tensor | None
    dt: float
    garment: str = ""

    # 有效仿真步数：人体帧数减 1（相邻两帧之间执行一次时间步）。
    @property
    def num_steps(self) -> int:
        return len(self.body_frames) - 1

    # 返回第 step 帧的人体网格，形状 [V, 3]。
    def body_at(self, step: int) -> torch.Tensor:
        return self.body_frames[step]

    # 返回第 step 帧的固定点目标；没有固定点时返回 None。
    def pins_at(self, step: int) -> torch.Tensor | None:
        return None if self.pin_frames is None else self.pin_frames[step]


# 训练数据集合：持有所有 garment 资产和动作序列，并按需采样 episode。
class GarmentDataset:
    # 参数：
    #   config: DataConfig，提供路径、garment 列表与体型范围；
    #   device: 可选设备；为 None 时保持 CPU，否则把 garment 资产移到该设备（动作在 sample 时再移动）。
    def __init__(self, config, *, device=None):
        self.config = config
        # 记录配置与目标设备（None 表示纯 CPU 路径）。
        self.device = None if device is None else torch.device(device)
        # 加载 HOOD garment 资产；weights_only=True 表示只反序列化张量/基本类型，安全且快速。
        self.garments = {name: torch.load(Path(config.hood_root) / "nedo_garments" / f"{name}.pt",
                                         weights_only=True, map_location="cpu") for name in config.hood_garments}
        # 加载 C-CRAFT garment；名称加 ccraft/ 前缀，避免与 HOOD 同名资产冲突。
        self.garments.update({"ccraft/" + name: torch.load(Path(config.ccraft_root) / "nedo_garments" / f"{name}.pt",
                                                         weights_only=True, map_location="cpu")
                              for name in config.ccraft_garments})
        # 为每个 garment 预计算 pin 信息：pinned 掩码、是否存在 pin、pin 顶点索引。
        self._pin_info = {}
        for name, garment in self.garments.items():
            # node_type 展平后等于 3 表示固定点；展平兼容 [N] 与 [N,1] 两种存储。
            pinned = garment["node_type"].flatten() == 3
            # 布尔标量，便于后续快速分支。
            has_pins = bool(pinned.any())
            # 只保存 pin 顶点索引，采样时只需为这些顶点做 LBS。
            indices = pinned.nonzero().flatten() if has_pins else None
            # 在 CUDA 设备上时，把资产整体搬到显存，避免每次采样重复拷贝。
            if self.device is not None and self.device.type != "cpu":
                # 静止位置、面、类型标记搬到目标设备。
                for k in ("rest_pos", "faces", "node_type"):
                    garment[k] = garment[k].to(self.device)
                # LBS 参数（v/shapedirs/posedirs/lbs_weights）也搬到目标设备。
                garment["lbs"] = {k: v.to(self.device) for k, v in garment["lbs"].items()}
                # pin 掩码搬移。
                pinned = pinned.to(self.device)
                # 若存在 pin 索引，也搬移。
                if indices is not None:
                    indices = indices.to(self.device)
            # 缓存 (pinned, has_pins, indices)，key 为 garment 名称。
            self._pin_info[name] = (pinned, has_pins, indices)
        # 稳定的 garment 名称列表，用于随机选择。
        self.names = list(self.garments)
        # 动作缓存文件列表；按名称排序保证结果可复现。
        self.paths = sorted(Path(config.motion_root).glob("*.npz"))
        # 没有动作缓存通常意味着还没运行 prepare_data.py。
        if not self.paths:
            raise FileNotFoundError("motion cache is empty; run prepare_data.py first")
        # 把所有动作一次性读入内存，避免训练时反复磁盘 IO。
        self.motions = []
        for path in self.paths:
            # 每个 npz 含 pose [T,72] 与 translation [T,3]；allow_pickle=False 只读数组。
            with np.load(path, allow_pickle=False) as raw:
                # 保存为 (pose 张量, translation 张量) 元组；copy 确保数组可写。
                self.motions.append((torch.from_numpy(raw["pose"].copy()), torch.from_numpy(raw["translation"].copy())))
        # 动作索引队列：sample() 用无放回洗牌保证一个 epoch 内不重复取同一序列。
        self.queue = []

    # 数据集长度定义为动作序列数量。
    def __len__(self):
        return len(self.paths)

    # 采样一个训练 episode。
    # 参数：
    #   generator: torch.Generator，所有随机决策都由它驱动，保证可复现；
    #   steps:     期望的仿真步数（受动作长度限制会被截断）；
    #   factor:    时间上采样倍数（来自 config.train.dt_subdivisions）。
    # 返回: Sequence。
    # 采样策略：
    #   1. 用无放回队列选择动作序列；
    #   2. 随机选择一个 garment 和一组体型 beta；
    #   3. 在动作内部随机选择连续窗口，尽量跳过第 0 帧 T-pose；
    #   4. 对窗口做 SLERP/线性上采样；
    #   5. 用 SMPL LBS 生成人体帧与 garment 初始/固定点位置。
    def sample(self, generator, *, steps, factor: int):
        # 队列为空时重新洗牌，实现无放回采样的一轮。
        if not self.queue:
            self.queue = torch.randperm(len(self.paths), generator=generator).tolist()
        # 从队列中弹出一个动作索引。
        # 在全部 garment（含 ccraft/）中均匀选择。
        index = self.queue.pop()
        name = self.names[int(torch.randint(len(self.garments), (), generator=generator))]
        # 体型 beta 在配置范围内均匀采样，形状 [1, 10]。
        low, high = self.config.body_shape_range
        betas = low + (high - low) * torch.rand((1, 10), generator=generator)

        # 取出该动作的完整 pose/translation。
        pose, translation = self.motions[index]
        # 不能超过动作剩余长度：每个源帧间隔最多产生 factor 个仿真步。
        steps = min(steps, (len(pose) - 1) * factor)
        # 需要的源帧间隔数；窗口含 intervals+1 帧，上采样后约 steps+1 帧。
        intervals = math.ceil(steps / factor)
        # 窗口起点允许的最大值；为 0 表示动作太短，只能从第 0 帧开始。
        maximum = len(pose) - 1 - intervals
        # 因此 start 取 1..maximum 的随机整数；maximum==0 时只能取 0。
        # Skip frame 0 (initial T-pose) when the clip is long enough to sample interior windows.
        start = 0 if maximum == 0 else 1 + int(torch.randint(maximum, (), generator=generator))
        # 窗口包含 intervals+1 个源帧（含两端），slice 上界不包含。
        section = slice(start, start + intervals + 1)
        # 对窗口做上采样；输出帧数约为 intervals*factor+1。
        pose, translation = resample(pose[section], translation[section], factor)
        # 截断到期望步数，保证长度恰为 steps+1（含初始帧）。
        pose = pose[:steps + 1]
        # 平移同步截断，保持与 pose 对齐。
        translation = translation[:steps + 1]

        # 体型扩展到每一帧，形状 [T, 10]。
        shape = betas.expand(len(pose), -1)
        # 取出当前 garment 资产。
        garment = self.garments[name]
        # 选择与 garment 对应的 SMPL 性别模型。
        gender = garment["gender"]
        dev = self.device
        # 非 CPU 设备时把动作和体型移到设备，避免 LBS 内部反复拷贝。
        if dev is not None and dev.type != "cpu":
            pose = pose.to(dev)
            translation = translation.to(dev)
            shape = shape.to(dev)
        # body_vertices 返回 (人体顶点 [T,V,3], 共享的人体面 [Fb,3])。
        body, body_faces = body_vertices(Path(self.config.smpl_root), pose, shape, translation,
                                         gender=gender, device=dev)
        # 用第 0 帧的 pose/shape 对 garment 模板做 LBS，得到初始顶点；
        # 再加上第 0 帧根平移，形状 [N,3]。
        initial = garment_vertices(self.config.smpl_root, garment["lbs"], pose[:1], shape[:1],
                                   gender=gender, device=dev)[0] + translation[0]

        # 取出预计算的 pin 信息。
        pinned, has_pins, indices = self._pin_info[name]
        # 默认没有固定点。
        pins = None
        # 有固定点时，对 pin 索引对应的顶点做逐帧 LBS，得到固定点目标轨迹。
        if has_pins:
            # 只对 indices 指定的顶点计算；返回 [T, Np, 3]。
            # 再加上逐帧根平移，形状 [T, Np, 3]。
            pins = garment_vertices(self.config.smpl_root, garment["lbs"], pose, shape, indices,
                                    gender=gender, device=dev) + translation[:, None]
            # 强制第 0 帧固定点与初始 garment 顶点一致（推测：避免 LBS 数值差异造成初始跳变）。
            pins[0] = initial[indices]
        # dt = 1/(30*factor)：源动作 30 Hz，factor 倍上采样后每个仿真步的时长。
        return Sequence(garment["rest_pos"], garment["faces"], initial, body, body_faces,
                        pinned, pins, 1 / (30 * factor), name)
