"""Prepare garment assets and cache 30 Hz source motions for training."""
# 模块说明：
# 本文件负责训练前的离线数据准备，不参与神经网络前向/反向。
# 主要工作：
#   1. 将 HOOD 与 C-CRAFT 数据集中原始的 garment 字典（pickle）转换为统一的 .pt 资产，
#      统一字段类型与 SMPL 参数（仅当缺少 SMPL 版本资产时，才把 C-CRAFT 的 SMPL-X 资产迁移到 SMPL 拓扑）。
#   2. 将 VTO 数据集中 30 Hz 的人体动作序列（pose/translation）缓存为压缩 .npz，
#      供 nedo/train/dataset.py 在训练时快速按窗口采样。
# 训练代码期望的目录结构由 nedo/train/config.py 的 DataConfig 定义。
# 通常在开始训练前运行一次：python prepare_data.py --config train.yaml

import argparse
from pathlib import Path
import pickle

import numpy as np
import torch

from nedo.train import load_train_config


# 将单个 garment 的原始字典保存为训练资产 .pt。
# 参数：
#   raw: 原始 pickle 中的 garment 字典，至少含 rest_pos、faces、node_type、lbs；
#        可选 gender（C-CRAFT SMPL-X 迁移路径必须提供）；lbs 至少含 v、shapedirs、posedirs、lbs_weights。
#   target: 输出 .pt 路径。
# 输出张量约定（与 nedo/train/smpl.py、dataset.py 一致）：
#   rest_pos: [N, 3] float32，静止姿态顶点位置；
#   faces:    [F, 3] int64，三角面索引；
#   node_type:[N, ...]，顶点类型标记，值为 3 的顶点被视为固定点（pin）；
#   gender:   female/male/neutral，用于选择 SMPL 模型；
#   lbs.v:          [N, 3]，绑定姿态模板顶点；
#   lbs.shapedirs:  [N, 3, 10]，10 维体型 blendshape 方向；
#   lbs.posedirs:   [207, 3N] 或可 reshape 为 (207, N, 3)，姿态 blendshape；
#   lbs.lbs_weights:[N, 24]（SMPL）或 [N, 55]（SMPL-X，仅在迁移前），线性混合蒙皮权重。
def save_garment(raw, target):
    # 只保留训练需要的字段，并复制底层数组，避免与原 pickle 对象共享可变内存。
    asset = {key: torch.as_tensor(np.asarray(raw[key]).copy()) for key in ("rest_pos", "faces", "node_type")}
    # 显式统一 dtype：位置为 float32，面索引为 int64。
    asset["rest_pos"] = asset["rest_pos"].float()
    asset["faces"] = asset["faces"].long()
    # 性别缺省为 female，与 SMPL 文件名选择逻辑对应。
    asset["gender"] = str(raw.get("gender", "female"))
    # LBS 四个数组统一转成 float32 张量；键名与 smpl.garment_vertices 的读取方式一致。
    asset["lbs"] = {key: torch.as_tensor(np.asarray(raw["lbs"][key]).copy()).float()
                    for key in ("v", "shapedirs", "posedirs", "lbs_weights")}
    # torch.save 生成的就是 GarmentDataset 用 torch.load(weights_only=True) 读取的格式。
    torch.save(asset, target)
    # 打印顶点数以确认转换结果；flush=True 便于在日志中实时看到进度。
    print(f"Prepared {target.stem}: {len(asset['rest_pos'])} vertices", flush=True)


# 准备所有 garment 资产。
# 参数 config: TrainingConfig，读取 config.data 中的路径与 garment 名称列表。
# 副作用：在 hood_root/nedo_garments 与 ccraft_root/nedo_garments 下写 {name}.pt。
def prepare_garments(config):
    # 数据路径与名称列表来自 DataConfig。
    data = config.data
    # HOOD 资产输出目录；exist_ok=True 允许重复运行覆盖。
    output = Path(data.hood_root) / "nedo_garments"
    output.mkdir(exist_ok=True)
    # HOOD 所有 garment 共用 aux_data/garments_dict.pkl，按名称索引。
    with (Path(data.hood_root) / "aux_data/garments_dict.pkl").open("rb") as handle:
        garments = pickle.load(handle)
    # 逐个转换 config.data.hood_garments 指定的 garment。
    for name in data.hood_garments:
        save_garment(garments[name], output / f"{name}.pt")
    # C-CRAFT 资产有独立的输出目录；ccraft_garments 为空时不创建目录。
    output = Path(data.ccraft_root) / "nedo_garments"
    # 仅当配置了 C-CRAFT garment 时才准备对应目录。
    if data.ccraft_garments:
        output.mkdir(exist_ok=True)
    # 逐个 C-CRAFT garment 转换。
    for name in data.ccraft_garments:
        # 优先使用 SMPL 版本；若不存在则退回 SMPL-X 版本并在下一步做拓扑迁移。
        source = Path(data.ccraft_root) / "aux_data/garment_dicts/smpl" / f"{name}.pkl"
        # SMPL 版本不存在时走 SMPL-X 迁移路径（若 SMPL-X 文件也缺失，open 会报错）。
        convert = not source.exists()
        if convert:
            # 切换到 SMPL-X pickle；按 latin1 解码，兼容可能由 Python2 生成的 pickle（推测）。
            source = Path(data.ccraft_root) / "aux_data/garment_dicts/smplx" / f"{name}.pkl"
        with source.open("rb") as handle:
            # 读取原始 C-CRAFT 字典；load 时同样使用 latin1。
            raw = pickle.load(handle, encoding="latin1")
        # 仅在需要时导入迁移函数；注意 nedo.train 已间接导入 smpl/trimesh/warp，延迟导入并不能避免这些依赖。
        if convert:
            # 把 SMPL-X 拓扑的 garment 迁移到 SMPL：对齐人体、投影到表面并重采样 blendshape/蒙皮权重。
            # canonical_meshes 提供 SMPL-X 标准人体网格，body_contact_radius 用作最小间隙。
            from nedo.train.smpl import transfer_smplx
            raw = transfer_smplx(raw, Path(data.ccraft_root) / "aux_data/body_models/canonical_meshes",
                                 data.smpl_root, config.physics.body_contact_radius)
        # 保存 SMPL 拓扑资产（SMPL-X 源会在此前完成迁移）。
        save_garment(raw, output / f"{name}.pt")


# 准备 30 Hz 的人体动作缓存。
# 参数 config: TrainingConfig，读取 data.vto_root 与 data.motion_root。
# 输入: vto_root/simulations/dress_shape01_*.pkl，每个含 pose [T,72] 与 translation [T,3]。
# 输出: motion_root/{stem}.npz，含 float32 的 pose 与 translation，供 GarmentDataset 采样。
def prepare_motions(config):
    # 读取数据路径配置。
    data = config.data
    # 动作缓存输出目录。
    output = Path(data.motion_root)
    output.mkdir(exist_ok=True)
    # 只选择 dress_shape01 系列模拟；排序保证不同机器上的文件顺序一致。
    paths = sorted((Path(data.vto_root) / "simulations").glob("dress_shape01_*.pkl"))
    # 逐个动作文件转换。
    for path in paths:
        # 原始 VTO pickle 按 latin1 解码，兼容可能由 Python2 生成的字符串（推测）。
        with path.open("rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        # 用 np.savez_compressed 压缩保存，减少磁盘占用；键名与 dataset.py 中读取的键一致。
        # pose 为 24 关节轴角，shape [T, 72]；translation 为根节点平移，shape [T, 3]。
        np.savez_compressed(output / (path.stem + ".npz"),
                            pose=np.asarray(raw["pose"], dtype=np.float32),
                            translation=np.asarray(raw["translation"], dtype=np.float32))
    # 打印转换的序列数量，便于确认数据准备完成。
    print(f"Prepared {len(paths)} motion sequences", flush=True)


# 数据准备总入口：先转换 garment 资产，再缓存动作序列。
def prepare(config):
    prepare_garments(config)
    prepare_motions(config)


# 命令行入口：--config 指定训练配置，路径解析逻辑与 train.py 相同。
if __name__ == "__main__":
    # 用模块 docstring 作为帮助信息。
    parser = argparse.ArgumentParser(description=__doc__)
    # 默认读取同目录 train.yaml。
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.yaml"))
    # 加载配置后执行完整的数据准备流程。
    prepare(load_train_config(parser.parse_args().config))
