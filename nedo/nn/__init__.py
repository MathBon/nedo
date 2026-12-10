# nedo.nn 子包的公开入口：集中导出学习优化器网络与推理加速实现。
# FusedOptimizer 是只支持 width=96、depth=1 且 batch size=1 的 Triton 融合推理版本；
# LearnedOptimizer/MeshGraph 是通用 PyTorch 网络与网格图（CSR 邻接）结构。
from .fused import FusedOptimizer
from .network import LearnedOptimizer, MeshGraph

# 定义 `from nedo.nn import *` 时对外暴露的符号。
__all__ = ["FusedOptimizer", "LearnedOptimizer", "MeshGraph"]
