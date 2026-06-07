"""
dataset.py - PyTorch Dataset / DataLoader 封装
功能：
  - SMSDataset: 继承 torch.utils.data.Dataset
    - 返回 (input_ids, length, label) 三元组
    - input_ids: LongTensor，shape (max_len,)
    - length: int，实际 token 数（截断前，<=max_len）
    - label: FloatTensor(0/1)，spam=1，ham=0
  - 词表由训练集预先构建后传入，不在 Dataset 内重建
"""

from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd

from src.text_preprocess import encode_text


LABEL2IDX = {"ham": 0, "spam": 1}


class SMSDataset(Dataset):
    """
    SMS 短信二分类 Dataset。
    参数：
      df       : 包含 'text' 和 'label' 列的 DataFrame
      word2idx : 词表 {word: idx}
      max_len  : 序列最大长度
    """

    def __init__(
        self,
        df: pd.DataFrame,
        word2idx: Dict[str, int],
        max_len: int = 100,
    ):
        self.max_len  = max_len
        self.word2idx = word2idx

        # 预处理所有样本
        self.input_ids_list: List[List[int]] = []
        self.lengths: List[int] = []
        self.labels: List[int]  = []

        for _, row in df.iterrows():
            ids, length = encode_text(row["text"], word2idx, max_len)
            self.input_ids_list.append(ids)
            self.lengths.append(length)
            self.labels.append(LABEL2IDX[row["label"]])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        """
        返回:
          input_ids : LongTensor (max_len,)
          length    : int
          label     : FloatTensor scalar（0.0 or 1.0）
        """
        input_ids = torch.tensor(self.input_ids_list[idx], dtype=torch.long)
        length    = self.lengths[idx]
        label     = torch.tensor(self.labels[idx], dtype=torch.float)
        return input_ids, length, label


# ─────────────────────────────────────────────
# 构建 DataLoader 的辅助函数
# ─────────────────────────────────────────────

def build_dataloader(
    df: pd.DataFrame,
    word2idx: Dict[str, int],
    max_len: int,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """构建 SMSDataset 并包装为 DataLoader"""
    dataset = SMSDataset(df, word2idx, max_len)
    loader  = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
    )
    return loader
