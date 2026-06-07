"""
text_preprocess.py - 文本预处理、词表构建、序列编码
功能：
  - clean_text: 文本清洗（小写、去除特殊字符、数字替换等）
  - tokenize: 简单分词（空格分词）
  - build_vocab: 基于训练集构建词表
  - encode_text: 将文本转换为 token id 序列
  - pad_or_truncate: 对序列进行 padding/truncation
  - compute_length_stats: 统计文本长度，选择合理 max_len
  - 保存 vocab.json、token_freq.json、text_length_stats.json
"""

import re
import json
from pathlib import Path
from collections import Counter
from typing import List, Dict, Tuple, Optional

import numpy as np


# ─────────────────────────────────────────────
# 1. 文本清洗
# ─────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    文本清洗：
      1. 转换为小写
      2. 将数字替换为特殊 token <num>
      3. 去除多余空白和非字母/数字字符（保留空格）
      4. 去除首尾空格
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()                             # 转小写
    text = re.sub(r"\d+", " <num> ", text)          # 数字替换
    text = re.sub(r"[^a-z\s<>]", " ", text)         # 去除特殊字符（保留字母、空格、<>）
    text = re.sub(r"\s+", " ", text).strip()         # 合并多余空格
    return text


# ─────────────────────────────────────────────
# 2. 分词
# ─────────────────────────────────────────────

def tokenize(text: str) -> List[str]:
    """
    简单空格分词，不依赖外部 NLP 库。
    对短英文短信效果已足够好。
    """
    return text.split()


# ─────────────────────────────────────────────
# 3. 统计文本长度，选择 max_len
# ─────────────────────────────────────────────

def compute_length_stats(
    texts: List[str],
    percentile: float = 95,
    out_dir: Optional[str] = None,
) -> dict:
    """
    统计分词后的文本 token 长度分布。
    推荐 max_len = 95 分位数。
    """
    lengths = [len(tokenize(clean_text(t))) for t in texts]
    stats = {
        "count":  len(lengths),
        "mean":   float(np.mean(lengths)),
        "std":    float(np.std(lengths)),
        "min":    int(np.min(lengths)),
        "max":    int(np.max(lengths)),
        "p50":    int(np.percentile(lengths, 50)),
        "p75":    int(np.percentile(lengths, 75)),
        "p90":    int(np.percentile(lengths, 90)),
        "p95":    int(np.percentile(lengths, 95)),
        "p99":    int(np.percentile(lengths, 99)),
        f"p{int(percentile)}": int(np.percentile(lengths, percentile)),
        "recommended_max_len": int(np.percentile(lengths, percentile)),
    }
    print(f"[TextPrep] 文本长度统计：{stats}")

    if out_dir:
        out_path = Path(out_dir) / "text_length_stats.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"[TextPrep] text_length_stats.json 已保存到 {out_path}")

    return stats


# ─────────────────────────────────────────────
# 4. 构建词表（仅基于训练集）
# ─────────────────────────────────────────────

SPECIAL_TOKENS = ["<pad>", "<unk>"]


def build_vocab(
    texts: List[str],
    min_freq: int = 1,
    max_vocab_size: int = 10000,
    out_dir: Optional[str] = None,
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    仅基于训练集文本构建词表。
    返回:
      word2idx: {word: idx}  (pad=0, unk=1)
      idx2word: {idx: word}
    """
    # 统计词频
    counter = Counter()
    for text in texts:
        tokens = tokenize(clean_text(text))
        counter.update(tokens)

    # 保存 token 频次
    if out_dir:
        freq_path = Path(out_dir) / "token_freq.json"
        freq_path.parent.mkdir(parents=True, exist_ok=True)
        freq_dict = dict(counter.most_common())
        with open(freq_path, "w", encoding="utf-8") as f:
            json.dump(freq_dict, f, ensure_ascii=False, indent=2)
        print(f"[TextPrep] token_freq.json 已保存到 {freq_path}")

    # 过滤低频词，限制词表大小
    vocab_tokens = [w for w, c in counter.most_common()
                    if c >= min_freq]
    # 最多取 max_vocab_size - len(SPECIAL_TOKENS) 个词
    max_regular = max_vocab_size - len(SPECIAL_TOKENS)
    vocab_tokens = vocab_tokens[:max_regular]

    # 构建映射
    word2idx = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    for tok in vocab_tokens:
        if tok not in word2idx:
            word2idx[tok] = len(word2idx)
    idx2word = {idx: word for word, idx in word2idx.items()}

    print(f"[TextPrep] 词表大小: {len(word2idx)} "
          f"(min_freq={min_freq}, max_vocab_size={max_vocab_size})")

    # 保存词表
    if out_dir:
        vocab_path = Path(out_dir) / "vocab.json"
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(word2idx, f, ensure_ascii=False, indent=2)
        print(f"[TextPrep] vocab.json 已保存到 {vocab_path}")

    return word2idx, idx2word


# ─────────────────────────────────────────────
# 5. 文本编码
# ─────────────────────────────────────────────

def encode_text(
    text: str,
    word2idx: Dict[str, int],
    max_len: int,
) -> Tuple[List[int], int]:
    """
    将清洗后的文本转换为 token id 序列，并 pad/truncate 到 max_len。
    返回:
      ids:    长度为 max_len 的 token id 列表（pad=0）
      length: 实际有效 token 数（截断前，但不超过 max_len）
    """
    tokens = tokenize(clean_text(text))
    unk_idx = word2idx.get("<unk>", 1)
    pad_idx = word2idx.get("<pad>", 0)

    ids = [word2idx.get(tok, unk_idx) for tok in tokens]
    # 记录真实长度（不超过 max_len）
    length = min(len(ids), max_len)
    # 截断
    ids = ids[:max_len]
    # Padding
    ids = ids + [pad_idx] * (max_len - len(ids))

    return ids, length


# ─────────────────────────────────────────────
# 6. padding / truncation（兼容 batch 调用）
# ─────────────────────────────────────────────

def pad_or_truncate(ids: List[int], max_len: int, pad_idx: int = 0) -> List[int]:
    """将 id 列表截断或 padding 到 max_len"""
    if len(ids) >= max_len:
        return ids[:max_len]
    return ids + [pad_idx] * (max_len - len(ids))
