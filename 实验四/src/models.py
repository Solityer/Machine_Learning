"""
models.py
CNN 分类器定义。

CNNClassifier 支持：
  - use_batchnorm : 是否在每个卷积块中插入 BatchNorm2d
  - dropout_rate  : 全连接层前的 Dropout 概率（0.0 表示不使用）
  - num_classes   : 分类类别数（默认 36）
  - input_channels: 输入通道数（默认 3，即 RGB）

网络结构（以 image_size=64 为例）：
  Conv Block 1: Conv2d(C,32,3,pad=1) -> [BN] -> ReLU -> MaxPool(2) => 32x32
  Conv Block 2: Conv2d(32,64,3,pad=1) -> [BN] -> ReLU -> MaxPool(2) => 16x16
  Conv Block 3: Conv2d(64,128,3,pad=1) -> [BN] -> ReLU -> MaxPool(2) => 8x8
  Conv Block 4: Conv2d(128,256,3,pad=1) -> [BN] -> ReLU -> MaxPool(2) => 4x4
  Flatten -> FC(256*4*4, 512) -> ReLU -> [Dropout] -> FC(512, num_classes)
"""

import math
from typing import Optional

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    一个卷积块：Conv2d -> [BatchNorm] -> ReLU -> MaxPool
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        use_batchnorm: bool = True,
        pool_size: int = 2,
    ):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=not use_batchnorm),
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(pool_size))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CNNClassifier(nn.Module):
    """
    手写字母 CNN 分类器。

    参数：
        input_channels : 输入通道数（3 for RGB）
        num_classes    : 分类类别数
        use_batchnorm  : 是否使用 Batch Normalization
        dropout_rate   : Dropout 概率（0.0 表示不使用）
        image_size     : 输入图像边长（正方形），默认 64
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 36,
        use_batchnorm: bool = True,
        dropout_rate: float = 0.0,
        image_size: int = 64,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.use_batchnorm = use_batchnorm
        self.dropout_rate = dropout_rate
        self.image_size = image_size

        # ── 卷积特征提取部分 ──────────────────────────
        # 经过 4 个 MaxPool(2)，特征图尺寸 = image_size // 16
        self.features = nn.Sequential(
            ConvBlock(input_channels, 32, use_batchnorm=use_batchnorm),   # -> /2
            ConvBlock(32, 64, use_batchnorm=use_batchnorm),               # -> /4
            ConvBlock(64, 128, use_batchnorm=use_batchnorm),              # -> /8
            ConvBlock(128, 256, use_batchnorm=use_batchnorm),             # -> /16
        )

        # 计算 Flatten 后的维度
        feat_size = image_size // 16  # 每次 MaxPool(2) 缩小 2 倍，共 4 次
        flatten_dim = 256 * feat_size * feat_size

        # ── 全连接分类部分 ────────────────────────────
        fc_layers = [
            nn.Flatten(),
            nn.Linear(flatten_dim, 512),
            nn.ReLU(inplace=True),
        ]
        if dropout_rate > 0.0:
            fc_layers.append(nn.Dropout(p=dropout_rate))
        fc_layers.append(nn.Linear(512, num_classes))

        self.classifier = nn.Sequential(*fc_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


# ─────────────────────────────────────────
# 参数量统计工具
# ─────────────────────────────────────────

def count_parameters(model: nn.Module) -> dict:
    """
    统计模型参数量。

    Returns:
        {
          'total'     : 总参数量,
          'trainable' : 可训练参数量,
        }
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def print_model_summary(model: nn.Module, config_name: str = "") -> None:
    """打印模型参数摘要"""
    params = count_parameters(model)
    print(f"\n[models] 模型配置: {config_name}")
    print(f"  use_batchnorm : {model.use_batchnorm}")
    print(f"  dropout_rate  : {model.dropout_rate}")
    print(f"  总参数量      : {params['total']:,}")
    print(f"  可训练参数量  : {params['trainable']:,}")

    # 逐层参数量
    print("  各层参数量：")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            p = sum(x.numel() for x in module.parameters())
            print(f"    {name:<40s} {p:>10,}")
