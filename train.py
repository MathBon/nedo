"""Train nedo with gradients of the physical objective."""
# 模块说明：
# 本文件是 NeDO 训练流程的命令行入口。它只负责解析命令行参数、设置进程级环境变量，
# 然后把具体训练工作交给 nedo.train.train（由 nedo/train/runner.py 实现）。
# 典型调用方式：python train.py --config train.yaml --output outputs/train
# 可选 --resume 从检查点继续训练，--steps 临时覆盖配置中的总训练步数。
# 注意：环境变量必须在导入 nedo/train（进而导入 torch/warp）之前设置，才能生效。

import argparse
import os
from pathlib import Path

# 在导入 PyTorch 之前限制 OpenMP 线程数，避免数据/物理计算线程过多导致 CPU 争用。
os.environ.setdefault("OMP_NUM_THREADS", "4")
# 启用 PyTorch CUDA 可扩展显存分段，减少长训练中显存碎片导致的 OOM。
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# 训练逻辑与配置加载函数由 nedo.train 包统一导出。
from nedo.train import load_train_config, train


# 解析命令行参数并启动训练。
# 参数：
#   --config: 训练 YAML 配置路径，默认与本文件同目录的 train.yaml。
#   --output: 输出目录（检查点、日志、推理权重），默认 outputs/train。
#   --resume: 可选，从已有 checkpoint.pt 恢复网络、优化器、episode 池与采样器 RNG 状态（torch 全局 RNG 仅按 seed 重新设置）。
#   --steps:  可选，覆盖配置里的总训练步数，便于短程调试。
def main():
    # 以模块 docstring 作为 --help 描述。
    parser = argparse.ArgumentParser(description=__doc__)
    # 配置文件路径默认取 train.py 所在目录下的 train.yaml。
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("train.yaml"))
    # 训练产物（checkpoint.pt、weights_*.pt、train.jsonl）写入该目录。
    parser.add_argument("--output", type=Path, default=Path("outputs/train"))
    # 恢复训练时传入 checkpoint.pt 路径；为 None 表示从头开始。
    parser.add_argument("--resume", type=Path)
    # 只在本次运行中覆盖总步数，不写回配置文件。
    parser.add_argument("--steps", type=int, help="Override total training steps")
    args = parser.parse_args()
    # 加载分层配置并调用训练主函数；返回值是最终 checkpoint 路径（此处未使用）。
    train(load_train_config(args.config), args.output, resume=args.resume, steps=args.steps)


# 作为脚本直接运行时进入命令行入口。
if __name__ == "__main__":
    main()
