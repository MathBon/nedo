# nedo 顶层包入口：把构建/表示场景所需的公共类型集中导出，便于 `from nedo import ...`。
# Model 系列负责从静止几何预计算网格拓扑与碰撞过滤；
# State 系列描述仿真过程中的状态、历史与接触；LearnedOptimizer 是学习到的求解器网络。
from .model import Material, Model, ModelBuilder, PhysicsConfig, TetMaterial, TetModelBuilder
from .state import BodyContact, ContactPairs, ContactPlanes, Control, History, State
from .nn.network import LearnedOptimizer
from .solver.solver import Solver

# 对外公开的 API 名单。
__all__ = ["ModelBuilder", "TetModelBuilder", "Material", "TetMaterial", "Model", "PhysicsConfig",
           "History", "State", "Control", "BodyContact", "ContactPlanes", "ContactPairs",
           "LearnedOptimizer", "Solver"]
