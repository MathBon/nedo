# 模块说明：
# 提供 SMPL 模型参数加载、SMPL-X 标准网格读取、线性混合蒙皮（LBS）与 SMPL-X -> SMPL 的 garment 迁移。
# 训练数据流中的用途：
#   - body_vertices：由动作 pose/translation 生成逐帧人体碰撞网格；
#   - garment_vertices：用同一套 SMPL 关节变换驱动 garment 模板，得到初始顶点与 pin 轨迹；
#   - transfer_smplx：prepare_data.py 将 C-CRAFT 的 SMPL-X garment 资产迁移到 SMPL 拓扑，
#     使所有 garment 都能用同一套 SMPL 模型和 LBS 代码驱动。
# 所有前向计算都在 torch.no_grad 下执行，因为这里只生成训练数据，不参与反向传播。
from functools import lru_cache
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

# BodyContactQuery 用于把 garment 顶点投影到人体表面；resolve_device 选择 CUDA 设备。
from ..collision.body import BodyContactQuery
from ..config import resolve_device


# SMPL 官方发布文件按性别区分；文件名中的 10 表示 10 维体型参数，207 表示姿态 blendshape 维度。
_SMPL_FILES = {
    "female": "basicmodel_f_lbs_10_207_0_v1.1.0.pkl",
    "male": "basicmodel_m_lbs_10_207_0_v1.1.0.pkl",
    "neutral": "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl",
}


# chumpy.Ch 的轻量替代：旧版 SMPL pickle 中的 shapedirs 等字段是 chumpy 对象，
# 反序列化时只需要保留其属性字典（包括数组 x），不需要 chumpy 的运算逻辑。
class _ChumpyArray:
    def __setstate__(self, state):
        self.__dict__.update(state)


# 自定义 Unpickler：
#   - 把 chumpy.ch.Ch 映射为 _ChumpyArray，避免依赖 chumpy；
#   - 把旧路径 scipy.sparse.csc.csc_matrix 映射到当前 scipy 的 csc_matrix；
#   - 其余类型交给默认实现。
class _ModelUnpickler(pickle.Unpickler):
    # find_class 在反序列化每个全局对象时调用。
    def find_class(self, module, name):
        # 识别 (module, name) 对，兼容新旧 pickle 路径。
        if (module, name) == ("chumpy.ch", "Ch"):
            return _ChumpyArray
        if (module, name) == ("scipy.sparse.csc", "csc_matrix"):
            # J_regressor 在 SMPL pickle 中以 scipy 稀疏矩阵存储，代码用 .toarray() 转稠密。
            from scipy.sparse import csc_matrix
            return csc_matrix
        return super().find_class(module, name)


# 在可能嵌套的 SMPL 目录结构中查找指定性别的 .pkl 模型文件。
# 参数：
#   smpl_root: SMPL 解包目录，或直接指向 .pkl 文件；
#   gender:    female/male/neutral。
# 返回: 模型文件路径。
# 支持三种常见布局：根目录、smpl/models/、models/；最后递归搜索。
def resolve_smpl_file(smpl_root: Path, gender: str = "female") -> Path:
    """Locate the SMPL .pkl file inside an unpacked SMPL directory (or accept a direct .pkl path)."""
    # 允许调用方直接传 .pkl 路径。
    path = Path(smpl_root).resolve()
    # 不支持 .zip 压缩包，必须先解压。
    if path.suffix == ".zip":
        raise ValueError(f"smpl_root must be an unpacked directory (not a .zip archive): {path}")
    # 直接给文件时原样返回。
    if path.is_file():
        return path
    # 目录不存在时给出明确错误。
    if not path.is_dir():
        raise FileNotFoundError(f"SMPL directory not found: {path}")
    # 根据性别选择官方文件名。
    filename = _SMPL_FILES[gender]
    # 按常见目录布局依次尝试。
    for candidate in (path / filename, path / "smpl" / "models" / filename, path / "models" / filename):
        if candidate.is_file():
            return candidate
    # 兜底：递归搜索同名文件。
    matches = sorted(path.rglob(filename))
    if matches:
        return matches[0]
    # 找不到时抛错，提示具体目录。
    raise FileNotFoundError(f"Could not find '{filename}' under SMPL directory: {path}")


# 加载并缓存 SMPL 模型参数；lru_cache 避免不同 episode 重复读盘。
# 返回模型参数字典：除运行时 betas/pose 外的 lbs 模型参数，另含 faces。
#   v_template: [V, 3]       模板顶点；
#   shapedirs:  [V, 3, 10]   体型 blendshape 方向（只保留前 10 维）；
#   posedirs:   [207, 3V]    姿态 blendshape 方向；
#   J_regressor:[24, V]      关节回归矩阵；
#   parents:    [24]         运动学树父节点索引，根节点为 -1；
#   lbs_weights:[V, 24]      蒙皮权重；
#   faces:      [F, 3]       三角面。
@lru_cache(maxsize=4)
def _model(path: Path, gender="female") -> dict[str, torch.Tensor]:
    # 定位模型文件。
    model_file = resolve_smpl_file(path, gender)
    # 用自定义 Unpickler 读取旧格式 pickle；encoding=latin1 兼容 Python2 字符串。
    with model_file.open("rb") as handle:
        raw = _ModelUnpickler(handle, encoding="latin1").load()
    # shapedirs 可能是 chumpy 对象，取底层数组 .x。
    shape = raw["shapedirs"]
    if isinstance(shape, _ChumpyArray):
        shape = shape.x
    # kintree_table 第一行是父节点索引；转成 int64。
    parents = torch.tensor(np.asarray(raw["kintree_table"])[0].astype(np.int64))
    # SMPL 根关节没有父节点，约定为 -1。
    parents[0] = -1
    return {
        # 模板顶点。
        "v_template": torch.tensor(np.asarray(raw["v_template"]), dtype=torch.float32),
        # 只保留前 10 个体型维度，与 beta 的 10 维一致。
        "shapedirs": torch.tensor(np.asarray(shape)[:, :, :10], dtype=torch.float32),
        # 原始 posedirs 形状为 [3V, 207]（或等价），reshape 后转置成 [207, 3V]。
        "posedirs": torch.tensor(np.asarray(raw["posedirs"]).reshape(-1, 207).T.copy(), dtype=torch.float32),
        # 稀疏回归矩阵转稠密，形状 [24, V]。
        "J_regressor": torch.tensor(raw["J_regressor"].toarray(), dtype=torch.float32),
        # 父节点索引。
        "parents": parents,
        # 蒙皮权重。
        "lbs_weights": torch.tensor(np.asarray(raw["weights"]), dtype=torch.float32),
        # 面索引。
        "faces": torch.tensor(np.asarray(raw["f"]).astype(np.int64)),
    }


# 按设备缓存模型参数；CUDA 上训练时避免每次 LBS 都做 H2D 拷贝。
@lru_cache(maxsize=8)
# 参数为 (路径, 性别, 设备字符串)，设备字符串可哈希，适合 lru_cache。
def _model_on_device(path: Path, gender: str, device_str: str) -> dict[str, torch.Tensor]:
    # 先取 CPU 缓存。
    model = _model(path, gender)
    device = torch.device(device_str)
    if device.type == "cpu":
        # CPU 直接复用；其他设备拷贝一份。
        return model
    # 所有张量搬到目标设备。
    return {key: value.to(device) for key, value in model.items()}


# 用 SMPL 标准 LBS 计算人体顶点。
# 参数：
#   model_path: SMPL 模型目录或 .pkl 路径；
#   pose:        [T, 72] 轴角姿态；
#   shape:       [T, 10] 或可广播的体型 beta；
#   translation: [T, 3] 根平移；
#   gender:      选择模型文件；
#   device:      计算设备，None 表示 CPU。
# 返回: (顶点 [T, V, 3] + 平移, 面 [F, 3])。
@torch.no_grad()
def body_vertices(model_path: Path, pose: np.ndarray, shape: np.ndarray,
                  translation: np.ndarray, *, gender="female", device=None) -> tuple[torch.Tensor, torch.Tensor]:
    # smplx.lbs.lbs 接受形状 [T, 10] 的 betas 与 [T, 72] 的 pose，返回 [T, V, 3]。
    from smplx.lbs import lbs
    # 未指定设备时默认 CPU；否则使用给定设备。
    dev = torch.device("cpu") if device is None else torch.device(device)
    # 加载（或从缓存取）该设备上的模型参数。
    model = _model_on_device(model_path.resolve(), gender, str(dev))
    # faces 不参与 LBS，排除后其余键正好是 lbs 的关键字参数。
    arguments = {key: value for key, value in model.items() if key != "faces"}
    # 执行蒙皮；第二个返回值是关节位置，这里不需要。
    vertices, _ = lbs(torch.as_tensor(shape, dtype=torch.float32, device=dev),
                      torch.as_tensor(pose, dtype=torch.float32, device=dev), **arguments)
    # 加上根平移（广播到所有顶点），返回顶点与面。
    return vertices + torch.as_tensor(translation, dtype=torch.float32, device=dev)[:, None], model["faces"]


# 对 garment 模板做 LBS，使用 SMPL 的关节变换。
# 参数：
#   model_path: SMPL 模型路径；
#   garment:    dict，含 v [N,3]、shapedirs [N,3,10]、posedirs [207,3N]、lbs_weights [N,24]；
#   pose:       [T, 72]；
#   betas:      [T, 10] 或可广播；
#   indices:    可选 [Np] 顶点子集（用于只计算 pin 顶点）；
#   gender/device 同 body_vertices。
# 返回: [T, N, 3]（或 [T, Np, 3]）的 garment 顶点。
@torch.no_grad()
def garment_vertices(model_path, garment, pose, betas, indices=None, *, gender="female", device=None):
    # 工具函数从 smplx.lbs 导入，与人体 LBS 共享同一套旋转/关节变换实现。
    from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

    # 设备与模型参数准备。
    dev = torch.device("cpu") if device is None else torch.device(device)
    model = _model_on_device(Path(model_path).resolve(), gender, str(dev))
    # pose/betas 转成 float32 张量并放到目标设备。
    pose = torch.as_tensor(pose, dtype=torch.float32, device=dev)
    betas = torch.as_tensor(betas, dtype=torch.float32, device=dev)
    # 先算 SMPL 人体关节：模板 + 体型偏移，再用 J_regressor 回归关节位置。
    joints = vertices2joints(model["J_regressor"], model["v_template"] + blend_shapes(betas, model["shapedirs"]))
    # 每个关节的旋转向量 -> 旋转矩阵，形状 [T, 24, 3, 3]。
    rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(len(pose), 24, 3, 3)
    # 沿运动学树累积后返回相对根关节的刚体变换 rel_transforms [T, 24, 4, 4]（用于变换静止姿态顶点）。
    _, transforms = batch_rigid_transform(rotations, joints, model["parents"], dtype=pose.dtype)
    # 取 garment 自身的模板与 blendshape 参数。
    v = garment["v"].to(dev)
    shape = garment["shapedirs"].to(dev)
    pose_basis = garment["posedirs"].to(dev)
    weights = garment["lbs_weights"].to(dev)
    # 指定 indices 时只保留需要计算的顶点，减小 pin 轨迹计算量。
    if indices is not None:
        # 同步裁剪所有逐顶点参数，保持索引一致。
        indices = indices.to(dev)
        v = v[indices]
        shape = shape[indices]
        weights = weights[indices]
        # posedirs 原始布局为 [207, 3N]；按顶点索引后仍保持 [207, 3Np]。
        pose_basis = pose_basis.reshape(207, -1, 3)[:, indices].flatten(1)
    # 体型 blendshape：v + sum(beta_i * shapedirs_i)，形状 [T, N, 3]。
    shaped = v + blend_shapes(betas, shape)
    # 姿态 blendshape：207 个姿态基（24 关节 * 9 个旋转矩阵元素，去掉根关节）。
    # rotations[:,1:] 去掉根关节，减去单位矩阵得到旋转偏移，再与 posedirs 相乘。
    offsets = (rotations[:, 1:] - torch.eye(3, dtype=pose.dtype, device=dev)).reshape(len(pose), 207) @ pose_basis
    # 叠加姿态偏移。
    posed = shaped + offsets.reshape(len(pose), -1, 3)
    # 用蒙皮权重混合 24 个关节变换，得到每个顶点的 [T, N, 4, 4] 变换。
    transform = (weights @ transforms.reshape(len(pose), 24, 16)).reshape(len(pose), -1, 4, 4)
    # 齐次坐标，便于用 4x4 变换做批量矩阵乘法。
    homogeneous = torch.cat((posed, torch.ones_like(posed[..., :1])), -1)
    # 应用变换并取前三维，得到 [T, N, 3]。
    return (transform @ homogeneous[..., None])[..., :3, 0]


# 估计把 source 人体整体平移到 target 人体的平移量。
# 做法：用包围盒中心差作为初值，再用 KD-tree 最近邻迭代修正中位偏移。
def _body_translation(source, target):
    # 包围盒中心之差作为初始平移。
    shift = (target.amin(0) + target.amax(0) - source.amin(0) - source.amax(0)) / 2
    # 在 target 顶点上建 KD-tree，用于最近邻查询。
    tree = cKDTree(target.numpy())
    # 迭代 30 次或直到平移变化小于 1e-7。
    for _ in range(30):
        # 查询 source+shift 在 target 上的最近邻。
        _, indices = tree.query((source + shift).numpy())
        # 用最近邻残差的中位数更新平移，中位数对局部形状差异更鲁棒。
        delta = (target[indices] - source - shift).median(0).values
        # 累积平移。
        shift += delta
        # 收敛则提前退出。
        if delta.norm() < 1e-7:
            break
    # 返回最终平移。
    return shift


# 把 SMPL-X 的 55 关节蒙皮权重压缩到 SMPL 的 24 关节。
# SMPL-X 关节 0..21 为身体，22..24 为下颌/双眼，25..39 为左手手指，40..54 为右手手指。
# 映射规则：
#   - 身体关节 0..21 直接保留；
#   - 下颌与双眼权重并入头部关节 15；
#   - 左手手指权重并入左手关节 22；
#   - 右手手指权重并入右手关节 23；
#   - 最后按行归一化，保证权重和为 1。
def smpl_weights(weights):
    # 初始化 [N, 24] 的零权重。
    result = weights.new_zeros((len(weights), 24))
    # 身体关节直接对应。
    result[:, :22] = weights[:, :22]
    # 关节 22..24（jaw/eyes）并入头部关节 15。
    result[:, 15] += weights[:, 22:25].sum(1)
    # 关节 25..39（左手 15 个手指关节）并入 SMPL 左手关节 22。
    result[:, 22] = weights[:, 25:40].sum(1)
    # 关节 40..54（右手 15 个手指关节）并入 SMPL 右手关节 23。
    result[:, 23] = weights[:, 40:55].sum(1)
    # 行归一化，避免迁移后出现未归一化的权重。
    return result / result.sum(1, keepdim=True)


# 将 SMPL-X 拓扑的 garment 资产迁移到 SMPL 拓扑。
# 参数：
#   raw:            C-CRAFT 原始 garment 字典（需含 rest_pos、lbs.v、lbs.lbs_weights、gender）；
#   canonical_root: 含 smplx_{gender}.obj 标准人体网格的目录；
#   model_path:     SMPL 模型路径；
#   clearance:      顶点到人体表面的最小间隙。
# 返回: 新的 garment 字典，其中 rest_pos 与 lbs 已对应 SMPL 拓扑，model_type=smpl。
# 流程：
#   1. 估计 SMPL-X 标准人体到 SMPL 模板的整体平移；
#   2. 把 garment 顶点按“保持表面间隙”的方式投影到 SMPL 人体表面；
#   3. 在 SMPL 模型的最近三角面上重心插值 shapedirs/posedirs，并把 raw 的 55 关节权重映射到 24 关节；
#   4. 用投影位移修正 rest_pos。
@torch.no_grad()
def transfer_smplx(raw, canonical_root, model_path, clearance):
    # 读取目标 SMPL 模型参数；raw[gender] 决定使用哪个性别模型。
    model = _model(Path(model_path).resolve(), raw["gender"])
    # 读取 SMPL-X 标准人体网格；process=False 保留原始顶点/面顺序。
    source = trimesh.load(Path(canonical_root) / f"smplx_{raw['gender']}.obj", process=False)
    # 标准人体顶点与面转成张量。
    source_body = torch.tensor(np.asarray(source.vertices), dtype=torch.float32)
    source_faces = torch.tensor(np.asarray(source.faces), dtype=torch.long)
    # 目标 SMPL 模板顶点。
    target_body = model["v_template"]
    # 估计两个标准人体之间的整体平移，消除坐标系差异。
    shift = _body_translation(source_body, target_body)
    # garment 模板先整体平移，使其与 SMPL 人体大致对齐。
    template = torch.tensor(np.asarray(raw["lbs"]["v"]), dtype=torch.float32) + shift
    # 投影计算在 CUDA 上执行（BodyContactQuery 基于 Warp）。
    device = resolve_device()
    # 构造源 SMPL-X 人体表面查询器，用于读取原始间隙。
    source_query = BodyContactQuery(source_faces.to(device))
    # 构造目标 SMPL 人体表面查询器，用于投影和重心坐标。
    target_query = BodyContactQuery(model["faces"].to(device))
    # 原始投影：得到 garment 顶点在 SMPL-X 表面上的点、间隙等。
    old = source_query.query(template.to(device), (source_body + shift).to(device))
    # 目标投影：在 SMPL 表面上查询同一批顶点。
    target = target_query.query(template.to(device), target_body.to(device))
    # 保持原有间隙（至少 clearance），沿目标表面外法线偏移，得到拟合顶点。
    fitted = (target.points + old.clearance.clamp_min(clearance)[:, None] * target.outward_normals).cpu()
    # 对拟合后的顶点再做一次目标表面查询，得到最近面、重心坐标与间隙。
    contact = target_query.query(fitted.to(device), target_body.to(device))
    # 取最近三角面的三个顶点索引。
    indices = model["faces"][contact.face_ids.cpu()]
    # 重心坐标 reshape 成 [N,3,1,1]，便于广播到 [N,3,3,10] 和 [N,3,3,207]。
    barycentric = contact.barycentric.cpu()[..., None, None]
    # 重心插值 shapedirs：最近面三个顶点的 blendshape 按重心权重混合，形状 [N,3,10]。
    shape = (model["shapedirs"][indices] * barycentric).sum(1)
    # posedirs 从 [207, 3V] reshape 成 [V,3,207] 以便按顶点索引。
    body_pose = model["posedirs"].reshape(207, -1, 3).permute(1, 2, 0)
    # 重心插值姿态基：得到 [N,3,207]，再转成 [207,3N] 以匹配 LBS 布局。
    pose = (body_pose[indices] * barycentric).sum(1).permute(2, 0, 1).reshape(207, -1)
    # SMPL-X 55 关节权重压缩到 24 关节。
    weights = smpl_weights(torch.tensor(np.asarray(raw["lbs"]["lbs_weights"]), dtype=torch.float32))
    # rest_pos 通过加上 (fitted - 原始 lbs.v) 修正顶点位置；代码中的 shift 与 template 里的 shift 相互抵消。
    rest = torch.tensor(np.asarray(raw["rest_pos"]), dtype=torch.float32) + shift + fitted - template
    # 返回更新后的字典；保留 raw 中的其他字段（如 faces、node_type、gender）。
    return {
        **raw,
        "rest_pos": rest,
        # 标记迁移后的模型类型；当前训练代码未读取该字段。
        "model_type": "smpl",
        # 迁移后的 LBS 参数：
        #   v: 拟合到 SMPL 表面的模板顶点 [N,3]；
        #   shapedirs: [N,3,10]；
        #   posedirs: [207,3N]；
        #   lbs_weights: [N,24]。
        "lbs": {"v": fitted, "shapedirs": shape, "posedirs": pose, "lbs_weights": weights},
    }
