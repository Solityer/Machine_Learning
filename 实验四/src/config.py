"""
config.py
实验配置文件：定义四组 BN/Dropout 对比实验的超参数。
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ExperimentConfig:
    """单个实验配置"""
    name: str                   # 配置名称
    use_batchnorm: bool         # 是否使用 Batch Normalization
    dropout_rate: float         # Dropout 比率 (0.0 表示不使用)
    learning_rate: float        # 初始学习率
    optimizer: str              # 优化器类型: 'adam' 或 'sgd'
    scheduler: str              # 学习率调度策略: 'cosine' 或 'step' 或 'none'
    batch_size: int             # 批大小
    epochs: int                 # 训练轮数
    image_size: int             # 输入图像尺寸 (正方形)
    num_classes: int = 36       # 类别数
    input_channels: int = 3     # 输入通道数 (3=RGB)
    weight_decay: float = 1e-4  # L2 正则化系数


# ─────────────────────────────────────────
# 四组核心对比实验配置
# ─────────────────────────────────────────

EXPERIMENT_CONFIGS = [
    ExperimentConfig(
        name="baseline",
        use_batchnorm=False,
        dropout_rate=0.0,
        learning_rate=1e-3,
        optimizer="adam",
        scheduler="cosine",
        batch_size=64,
        epochs=20,
        image_size=64,
    ),
    ExperimentConfig(
        name="bn",
        use_batchnorm=True,
        dropout_rate=0.0,
        learning_rate=1e-3,
        optimizer="adam",
        scheduler="cosine",
        batch_size=64,
        epochs=20,
        image_size=64,
    ),
    ExperimentConfig(
        name="dropout",
        use_batchnorm=False,
        dropout_rate=0.4,
        learning_rate=1e-3,
        optimizer="adam",
        scheduler="cosine",
        batch_size=64,
        epochs=20,
        image_size=64,
    ),
    ExperimentConfig(
        name="bn_dropout",
        use_batchnorm=True,
        dropout_rate=0.4,
        learning_rate=1e-3,
        optimizer="adam",
        scheduler="cosine",
        batch_size=64,
        epochs=20,
        image_size=64,
    ),
]

# ─────────────────────────────────────────
# 全局默认路径（由 main.py 命令行参数覆盖）
# ─────────────────────────────────────────

DEFAULT_DATA_DIR = "dataset"
DEFAULT_OUT_DIR = "outputs"
DEFAULT_SEED = 42
