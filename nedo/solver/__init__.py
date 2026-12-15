# nedo.solver 包的公共入口。
# 本包位于“模型/网络/能量/碰撞”之上、“训练与推理脚本”之下，提供单个时间步的求解能力：
#   - Solver：时间步进器，负责预测初值、接触检测、DAT 截断投影、学习式图优化器迭代，
#     以及（推理时）CUDA Graph 捕获与常驻重放。
#   - StepResult：一次优化迭代的输出快照（候选位置、更新后的历史、能量项）。
#   - DeformableBody / DeformableBodyConfig：可变形体的配置与步进封装。
#   - JointBody：布料与刚体（碰撞体）联合步进器，用联合 DAT 保证快速移动的碰撞体无穿透。
from .deformable_body import DeformableBody, DeformableBodyConfig
from .joint_body import JointBody
# Solver 提供单步 iterate/accept 接口与推理 step/step_many；训练批处理使用自有批量前向并调用 accept()。
from .solver import Solver, StepResult

# 显式声明包的公开符号，供 `from nedo.solver import *` 及文档/静态检查使用。
__all__ = ["DeformableBody", "DeformableBodyConfig", "JointBody", "Solver", "StepResult"]
