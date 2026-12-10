# nedo.collision 包入口：汇总碰撞相关的公开 API，供求解器、训练批处理等模块统一导入。
# 这里只做再导出（re-export），不改变任何子模块的行为；__all__ 决定
# `from nedo.collision import *` 暴露的名字。
# 各来源：
#   body.py        —— BodyContactQuery / triangle_closest_point（刚体网格最近点查询）
#   dat.py         —— DAT（Divide-and-Truncate 无穿透投影）
#   hash.py        —— Detector / GridQuery / SurfaceDetector（空间哈希自碰撞检测）
#   hash_kernels.py—— pack（把稀疏命中压缩成连续数组的 Triton kernel）
#   joint.py       —— BodyDAT / JointBodyConfig（布料-刚体联合检测与投影）
from .body import BodyContactQuery, triangle_closest_point
from .dat import DAT
from .hash import Detector, GridQuery, SurfaceDetector
from .hash_kernels import pack
from .joint import BodyDAT, JointBodyConfig

# 公开符号列表，与上方 import 一一对应。
__all__ = ["BodyContactQuery", "triangle_closest_point", "DAT", "Detector", "GridQuery",
           "SurfaceDetector", "pack", "BodyDAT", "JointBodyConfig"]
