# 能量项子包：聚合布料/四面体物理能量、缝合与附着约束、以及布料-刚体交叉接触。
# solver 层按模型类型组合使用这些符号：
# - Energy 提供基础增量势能与解析梯度；
# - TetEnergy 在其上追加四面体 Stable Neo-Hookean 弹性；
# - StitchEnergy 在其上追加缝合与刚体附着约束；
# - cross_contact 用于 joint body 的配对面与交叉边接触。
from .contact import cross_contact
# 基础增量势能：Energy 为装配/求值入口，TERM_NAMES 为 8 个能量项名称，
# scalar_terms 把项字典转换为 Python 标量字典。
from .physical import Energy, TERM_NAMES, scalar_terms
# 缝合/附着约束能量包装器。
from .stitch import StitchEnergy
# 四面体弹性能量包装器。
from .tet import TetEnergy

# 显式声明子包对外公开的符号，避免依赖隐式导入。
__all__ = ["Energy", "StitchEnergy", "TetEnergy", "TERM_NAMES", "scalar_terms", "cross_contact"]
