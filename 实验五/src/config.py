"""
config.py - 实验配置文件
定义三组对比实验的超参数配置：RNN / RNN-BN / RNN-LN
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ExperimentConfig:
    """单组实验的完整超参数配置"""
    # 实验名称
    name: str = "rnn_base"
    # 归一化类型: none / bn / ln
    norm_type: str = "none"

    # ---- 文本/词表参数 ----
    max_len: int = 100          # 序列最大长度（根据训练集95分位数确定）
    min_freq: int = 1           # 词表最小词频
    max_vocab_size: int = 10000 # 词表最大大小

    # ---- Embedding 参数 ----
    embedding_dim: int = 128    # 词向量维度
    # padding_idx = 0 (由 vocab 固定, 在 model 初始化时传入)

    # ---- RNN 参数 ----
    rnn_type: str = "LSTM"      # 循环单元类型: LSTM / GRU / RNN
    hidden_dim: int = 128       # 隐藏层维度
    num_layers: int = 2         # RNN 层数
    bidirectional: bool = True  # 是否双向
    dropout: float = 0.3        # Dropout 概率

    # ---- 训练参数 ----
    batch_size: int = 64        # 批大小
    learning_rate: float = 1e-3 # 初始学习率
    optimizer: str = "Adam"     # 优化器
    scheduler: str = "StepLR"  # 学习率调度器 (StepLR / ReduceLROnPlateau / None)
    scheduler_step_size: int = 5   # StepLR: 每隔多少 epoch 降低 lr
    scheduler_gamma: float = 0.5   # StepLR: lr 乘以的因子
    epochs: int = 15            # 训练轮数
    early_stopping_patience: int = 5  # 早停 patience
    use_pos_weight: bool = True  # 是否使用 pos_weight 处理类别不平衡

    # ---- 损失函数 ----
    loss_fn: str = "BCEWithLogitsLoss"  # 损失函数

    # ---- 随机种子 ----
    seed: int = 42

    # ---- 数据划分 ----
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15


# =====================
# 三组实验配置
# =====================

CONFIGS = {
    "rnn_base": ExperimentConfig(
        name="rnn_base",
        norm_type="none",
    ),
    "rnn_bn": ExperimentConfig(
        name="rnn_bn",
        norm_type="bn",
    ),
    "rnn_ln": ExperimentConfig(
        name="rnn_ln",
        norm_type="ln",
    ),
}
