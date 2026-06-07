"""
normalization.py - 手写 Batch Normalization 和 Layer Normalization
-----------------------------------------------------------------
注意：本文件严格禁止使用以下 API：
  - torch.nn.BatchNorm1d / BatchNorm2d
  - torch.nn.LayerNorm
  - torch.nn.functional.batch_norm
  - torch.nn.functional.layer_norm

所有均值、方差、归一化、缩放平移均用基本张量运算手动实现。
-----------------------------------------------------------------

BatchNorm vs LayerNorm 的核心区别：
  - BatchNorm：对 (N, C) 数据，沿 batch 维度（N）计算每个特征 C 的均值/方差；
              训练时用当前 batch 统计量，推理时用 running mean/var。
              对 batch size 较小时不稳定；不适合序列长度变化的 RNN。
  - LayerNorm：对单个样本的所有特征维度 (C) 计算均值/方差；
              不依赖 batch 统计量，适合序列/RNN/NLP 任务。
"""

import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════
# 手写 Batch Normalization（1D，适用于全连接层输出）
# ═══════════════════════════════════════════════════════════

class CustomBatchNorm1d(nn.Module):
    """
    手写 Batch Normalization（1D版本），适用于形状 (N, C) 的输入。
    
    训练阶段：
      - 使用当前 batch 的均值和方差做归一化
      - 同时用 momentum 更新 running_mean 和 running_var（供推理使用）
    推理阶段（eval()）：
      - 使用保存的 running_mean 和 running_var 做归一化
    
    参数：
      num_features : 特征维度 C
      eps          : 防止除零的小量，默认 1e-5
      momentum     : running 统计量更新动量，默认 0.1
      affine       : 是否启用可学习的 gamma/beta 参数，默认 True
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine

        # 可学习的缩放因子 gamma（初始化为 1）和平移因子 beta（初始化为 0）
        if self.affine:
            self.gamma = nn.Parameter(torch.ones(num_features))
            self.beta  = nn.Parameter(torch.zeros(num_features))

        # 运行均值和方差（非可学习参数，用于推理阶段）
        # 注册为 buffer：随模型 save/load，但不参与梯度计算
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var",  torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入 x: shape (N, C)，N=batch size，C=特征维度
        """
        assert x.dim() == 2, f"CustomBatchNorm1d 期望 2D 输入 (N, C)，得到 {x.shape}"

        if self.training:
            # ── 训练阶段：使用当前 batch 的统计量 ──

            # 步骤 1：计算 batch 均值，shape (C,)
            batch_mean = x.mean(dim=0)

            # 步骤 2：计算 batch 方差（有偏估计，与 PyTorch 官方一致）
            batch_var  = x.var(dim=0, unbiased=False)

            # 步骤 3：归一化（减均值除标准差）
            x_norm = (x - batch_mean) / torch.sqrt(batch_var + self.eps)

            # 步骤 4：更新 running mean/var（用于推理阶段）
            # running = (1 - momentum) * running + momentum * batch_stat
            self.running_mean = (
                (1 - self.momentum) * self.running_mean
                + self.momentum * batch_mean.detach()
            )
            self.running_var = (
                (1 - self.momentum) * self.running_var
                + self.momentum * batch_var.detach()
            )
        else:
            # ── 推理阶段：使用保存的 running mean/var ──
            x_norm = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)

        # 步骤 5：缩放（gamma）+ 平移（beta）
        if self.affine:
            x_norm = x_norm * self.gamma + self.beta

        return x_norm

    def extra_repr(self) -> str:
        return (f"num_features={self.num_features}, "
                f"eps={self.eps}, momentum={self.momentum}, "
                f"affine={self.affine}")


# ═══════════════════════════════════════════════════════════
# 手写 Layer Normalization
# ═══════════════════════════════════════════════════════════

class CustomLayerNorm(nn.Module):
    """
    手写 Layer Normalization，适用于形状 (N, C) 的输入。
    
    特点（与 BN 的区别）：
      - 对每个样本独立地在特征维度 C 上计算均值和方差
      - 不依赖 batch 中其他样本，不需要 running 统计量
      - 对 batch size=1 也稳定
      - 适合 RNN/Transformer 等序列模型
    
    参数：
      normalized_shape : 归一化的特征维度，可以是 int 或 tuple
      eps              : 防止除零的小量，默认 1e-5
      affine           : 是否启用可学习的 gamma/beta 参数，默认 True
    """

    def __init__(
        self,
        normalized_shape,
        eps: float = 1e-5,
        affine: bool = True,
    ):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.affine = affine

        # 可学习的缩放因子 gamma（初始化为 1）和平移因子 beta（初始化为 0）
        if self.affine:
            self.gamma = nn.Parameter(torch.ones(self.normalized_shape))
            self.beta  = nn.Parameter(torch.zeros(self.normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入 x: shape (N, C) 或更高维
        归一化沿最后 len(normalized_shape) 个维度进行。
        """
        # 确定归一化的维度（最后 len(normalized_shape) 维）
        dims = tuple(range(-len(self.normalized_shape), 0))

        # 步骤 1：计算每个样本的均值（沿特征维度）
        mean = x.mean(dim=dims, keepdim=True)

        # 步骤 2：计算每个样本的方差（沿特征维度）
        var  = ((x - mean) ** 2).mean(dim=dims, keepdim=True)

        # 步骤 3：归一化（减均值除标准差）
        x_norm = (x - mean) / torch.sqrt(var + self.eps)

        # 步骤 4：缩放（gamma）+ 平移（beta）
        if self.affine:
            x_norm = x_norm * self.gamma + self.beta

        return x_norm

    def extra_repr(self) -> str:
        return (f"normalized_shape={self.normalized_shape}, "
                f"eps={self.eps}, affine={self.affine}")
