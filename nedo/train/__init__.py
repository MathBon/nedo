# 模块说明：
# nedo.train 是 NeDO 训练子包，对外暴露训练配置类型、配置加载函数与训练主函数。
# 训练入口 train.py 只依赖这里导出的 load_train_config 与 train；
# 具体实现分别位于 config.py（配置）与 runner.py（训练循环）。
# 重新导出配置相关类型，方便调用方 from nedo.train import ... 使用。
from .config import DataConfig, TrainConfig, TrainingConfig, load_train_config
# 训练主函数：构建网络/优化器/回合池并执行自监督训练循环。
from .runner import train

# 明确包的公开 API，避免通配符导入带出内部辅助符号。
__all__ = ["DataConfig", "TrainConfig", "TrainingConfig", "load_train_config", "train"]
