"""
models.py - 垃圾短信 RNN 分类器
---------------------------------
TextRNNClassifier 支持三种归一化方式（通过 norm_type 参数切换）：
  - none : 基础 RNN/LSTM，无 BN/LN
  - bn   : 在 FC 层前使用手写 BatchNorm（CustomBatchNorm1d）
  - ln   : 在 FC 层前使用手写 LayerNorm（CustomLayerNorm）

三种模型除归一化方式外结构完全相同，保证公平比较。

网络结构：
  Embedding → LSTM/GRU → 取最终 hidden state → [BN/LN] → Dropout → Linear → logits
"""

import torch
import torch.nn as nn
from typing import Optional

from src.normalization import CustomBatchNorm1d, CustomLayerNorm


class TextRNNClassifier(nn.Module):
    """
    基于 LSTM/GRU 的文本二分类模型。
    
    参数：
      vocab_size    : 词表大小（含 <pad>/<unk>）
      embedding_dim : 词向量维度
      hidden_dim    : RNN 隐藏层维度
      num_layers    : RNN 层数
      dropout       : Dropout 概率
      bidirectional : 是否使用双向 RNN
      rnn_type      : 循环单元类型，'LSTM' / 'GRU' / 'RNN'
      norm_type     : 归一化类型，'none' / 'bn' / 'ln'
      padding_idx   : embedding 的 padding 索引（通常为 0）
      num_classes   : 输出类别数，二分类输出 1 个 logit
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        rnn_type: str = "LSTM",
        norm_type: str = "none",
        padding_idx: int = 0,
        num_classes: int = 1,
    ):
        super().__init__()
        self.norm_type     = norm_type.lower()
        self.bidirectional = bidirectional
        self.hidden_dim    = hidden_dim
        self.num_directions = 2 if bidirectional else 1

        # ── 1. Embedding 层 ──────────────────────────────
        # 随机初始化，padding_idx=0 对应 <pad>，梯度为零
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )

        # ── 2. RNN 循环层 ────────────────────────────────
        rnn_dropout = dropout if num_layers > 1 else 0.0
        rnn_cls = {"LSTM": nn.LSTM, "GRU": nn.GRU, "RNN": nn.RNN}[rnn_type.upper()]
        self.rnn = rnn_cls(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=rnn_dropout,
        )

        # RNN 最后一层 hidden state 的特征维度
        fc_in_dim = hidden_dim * self.num_directions

        # ── 3. 归一化层（手写 BN 或 LN） ────────────────
        if self.norm_type == "bn":
            # CustomBatchNorm1d：对 batch 统计，适合固定序列
            self.norm = CustomBatchNorm1d(fc_in_dim)
        elif self.norm_type == "ln":
            # CustomLayerNorm：对每个样本的特征维度统计
            self.norm = CustomLayerNorm(fc_in_dim)
        else:
            self.norm = None

        # ── 4. Dropout ───────────────────────────────────
        self.dropout = nn.Dropout(p=dropout)

        # ── 5. 全连接输出层 ──────────────────────────────
        # 输出单个 logit，使用 BCEWithLogitsLoss
        self.fc = nn.Linear(fc_in_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths=None) -> torch.Tensor:
        """
        输入：
          input_ids : LongTensor (N, max_len)
          lengths   : 实际序列长度列表（可选，当前不使用 pack_padded_sequence）
        返回：
          logits : FloatTensor (N, 1)
        """
        # 1. Embedding: (N, max_len) -> (N, max_len, embed_dim)
        embedded = self.embedding(input_ids)

        # 2. RNN: (N, max_len, embed_dim) -> output, hidden
        rnn_out, hidden = self.rnn(embedded)

        # 3. 取最后一层的 hidden state
        #    对于 LSTM，hidden = (h_n, c_n)，h_n shape (num_layers * num_directions, N, hidden_dim)
        #    对于 GRU/RNN，hidden shape 同 h_n
        if isinstance(hidden, tuple):  # LSTM
            h_n = hidden[0]
        else:                          # GRU / RNN
            h_n = hidden

        # h_n shape: (num_layers * num_directions, N, hidden_dim)
        # 取最后一层（双向时取前向和后向各一个，然后拼接）
        if self.bidirectional:
            # 最后一层：h_n[-2] 为前向，h_n[-1] 为后向
            h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (N, hidden_dim*2)
        else:
            h_last = h_n[-1]  # (N, hidden_dim)

        # 4. 归一化（如有）
        if self.norm is not None:
            h_last = self.norm(h_last)

        # 5. Dropout
        h_last = self.dropout(h_last)

        # 6. 全连接输出 logit
        logits = self.fc(h_last)  # (N, 1)

        return logits

    def get_embedding_weight(self) -> torch.Tensor:
        """返回 embedding 权重矩阵"""
        return self.embedding.weight.data


# ─────────────────────────────────────────────
# 辅助函数：统计模型参数量
# ─────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    """统计可学习参数总量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: nn.Module, name: str = "") -> None:
    """打印模型结构和参数量"""
    n_params = count_parameters(model)
    print(f"[Model] {name or type(model).__name__} | 可训练参数: {n_params:,}")
    for n, p in model.named_parameters():
        if p.requires_grad:
            print(f"  {n}: {list(p.shape)} | {p.numel():,} 参数")
