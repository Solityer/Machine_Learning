"""
data_utils.py - 数据扫描、读取、清洗、划分工具
功能：
  1. 自动扫描 dataset 目录下的 csv/tsv/txt 文件
  2. 自动尝试多种编码读取
  3. 自动识别标签列和文本列
  4. 数据清洗：去空、去重、统一标签
  5. 分层划分 train/val/test（train <= 70%）
  6. 保存 dataset_summary.json
"""

import os
import json
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────
# 1. 自动扫描 dataset 目录
# ─────────────────────────────────────────────

def scan_dataset_files(data_dir: str) -> list:
    """扫描 data_dir 下的 csv/tsv/txt 文件，返回文件路径列表"""
    data_dir = Path(data_dir)
    supported = [".csv", ".tsv", ".txt"]
    found = []
    for f in data_dir.iterdir():
        if f.suffix.lower() in supported:
            found.append(f)
    if not found:
        raise FileNotFoundError(f"在 {data_dir} 下未找到任何 csv/tsv/txt 文件")
    print(f"[DataUtils] 发现数据文件：{[str(f) for f in found]}")
    return found


# ─────────────────────────────────────────────
# 2. 自动读取 CSV（尝试多种编码和分隔符）
# ─────────────────────────────────────────────

def try_read_csv(filepath: Path) -> Optional[pd.DataFrame]:
    """
    尝试用 utf-8、latin-1、ISO-8859-1 编码，
    以及逗号、制表符、分号分隔符读取文件。
    返回第一个成功读取的 DataFrame。
    """
    encodings = ["utf-8", "latin-1", "ISO-8859-1", "cp1252"]
    separators = [",", "\t", ";"]

    for enc in encodings:
        for sep in separators:
            try:
                df = pd.read_csv(filepath, encoding=enc, sep=sep,
                                 on_bad_lines="skip")
                if df.shape[1] >= 2:
                    print(f"  [DataUtils] 成功读取 {filepath.name} | "
                          f"encoding={enc} | sep={repr(sep)} | "
                          f"shape={df.shape}")
                    return df
            except Exception:
                continue
    print(f"  [DataUtils] 无法读取文件 {filepath}")
    return None


# ─────────────────────────────────────────────
# 3. 自动识别标签列和文本列
# ─────────────────────────────────────────────

LABEL_CANDIDATES = ["v1", "label", "Label", "category", "Category",
                    "class", "Class", "target", "Target"]
TEXT_CANDIDATES  = ["v2", "text", "Text", "message", "Message",
                    "sms", "SMS", "body", "Body"]


def identify_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """
    自动识别标签列和文本列。
    优先按名称匹配，若失败则按内容启发式判断。
    返回 (label_col, text_col)。
    """
    cols = list(df.columns)

    label_col = None
    for cand in LABEL_CANDIDATES:
        if cand in cols:
            label_col = cand
            break

    text_col = None
    for cand in TEXT_CANDIDATES:
        if cand in cols:
            text_col = cand
            break

    # 启发式兜底：标签列 = 唯一值 <= 10 的列；文本列 = 平均长度最长的列
    if label_col is None or text_col is None:
        for col in cols:
            if df[col].dtype == object:
                n_unique = df[col].dropna().nunique()
                if n_unique <= 10 and label_col is None:
                    label_col = col
                elif label_col is not None and text_col is None:
                    avg_len = df[col].dropna().astype(str).str.len().mean()
                    if avg_len > 20:
                        text_col = col

    if label_col is None or text_col is None:
        print("[DataUtils] 列名识别失败，打印所有列名和前3行：")
        print(f"  Columns: {cols}")
        print(df.head(3).to_string())
        raise ValueError(
            f"无法自动识别标签列或文本列。"
            f"已知标签列候选：{LABEL_CANDIDATES}，文本列候选：{TEXT_CANDIDATES}。"
            f"请检查数据文件列名。"
        )

    print(f"[DataUtils] 识别到 label_col='{label_col}', text_col='{text_col}'")
    return label_col, text_col


# ─────────────────────────────────────────────
# 4. 数据清洗
# ─────────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame,
                    label_col: str, text_col: str) -> pd.DataFrame:
    """
    数据清洗：
      - 删除全空列（Unnamed: 2/3/4 等无关列）
      - 统一标签为小写
      - 删除文本/标签为空的行
      - 去除重复短信
      - 只保留 ham/spam 样本
    """
    # 删除全空列
    before_shape = df.shape
    all_na_cols = [c for c in df.columns
                   if c not in (label_col, text_col)
                   and df[c].isna().all()]
    df = df.drop(columns=all_na_cols)
    print(f"[DataUtils] 删除空列 {all_na_cols}，shape: {before_shape} -> {df.shape}")

    # 只保留需要的两列
    df = df[[label_col, text_col]].copy()
    df.columns = ["label", "text"]

    # 统一标签为小写
    df["label"] = df["label"].str.strip().str.lower()

    # 删除 text/label 为空的行
    before = len(df)
    df = df.dropna(subset=["label", "text"])
    df = df[df["text"].str.strip() != ""]
    print(f"[DataUtils] 删除空行：{before} -> {len(df)}")

    # 只保留 ham/spam
    valid_labels = {"ham", "spam"}
    others = df[~df["label"].isin(valid_labels)]["label"].unique()
    if len(others) > 0:
        print(f"[DataUtils] 发现无效标签 {others}，将其删除")
    df = df[df["label"].isin(valid_labels)]

    # 去重（基于 text+label）
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["text"])
    print(f"[DataUtils] 去重：{before_dedup} -> {len(df)}")

    df = df.reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# 5. 分层划分 train / val / test
# ─────────────────────────────────────────────

def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    分层划分 train/val/test，保持 spam/ham 比例。
    train_ratio <= 0.70，即训练集不超过 70%。
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "三个比例之和必须为 1"
    assert train_ratio <= 0.70, "训练集比例不得超过 70%"

    rng = np.random.default_rng(seed)

    # 按标签分组，分别划分
    ham_df  = df[df["label"] == "ham"].copy()
    spam_df = df[df["label"] == "spam"].copy()

    def split_group(group_df):
        n = len(group_df)
        idx = rng.permutation(n)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)
        train_idx = idx[:n_train]
        val_idx   = idx[n_train:n_train + n_val]
        test_idx  = idx[n_train + n_val:]
        return (group_df.iloc[train_idx],
                group_df.iloc[val_idx],
                group_df.iloc[test_idx])

    ham_train,  ham_val,  ham_test  = split_group(ham_df)
    spam_train, spam_val, spam_test = split_group(spam_df)

    train_df = pd.concat([ham_train, spam_train]).sample(
        frac=1, random_state=seed).reset_index(drop=True)
    val_df   = pd.concat([ham_val, spam_val]).sample(
        frac=1, random_state=seed).reset_index(drop=True)
    test_df  = pd.concat([ham_test, spam_test]).sample(
        frac=1, random_state=seed).reset_index(drop=True)

    total = len(df)
    print(f"[DataUtils] 数据划分：")
    print(f"  train: {len(train_df)} ({len(train_df)/total:.1%})")
    print(f"  val:   {len(val_df)}   ({len(val_df)/total:.1%})")
    print(f"  test:  {len(test_df)}  ({len(test_df)/total:.1%})")
    assert len(train_df) / total <= 0.705, "训练集超过 70%！"

    return train_df, val_df, test_df


# ─────────────────────────────────────────────
# 6. 保存 dataset_summary.json
# ─────────────────────────────────────────────

def save_dataset_summary(
    df_all: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: str,
    text_stats: dict = None,
) -> None:
    """将数据集摘要保存到 out_dir/dataset_summary.json"""
    out_path = Path(out_dir) / "dataset_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def label_dist(split_df):
        vc = split_df["label"].value_counts().to_dict()
        return {k: int(v) for k, v in vc.items()}

    summary = {
        "total_samples": int(len(df_all)),
        "label_distribution": label_dist(df_all),
        "splits": {
            "train": {
                "n": int(len(train_df)),
                "ratio": round(len(train_df) / len(df_all), 4),
                "label_dist": label_dist(train_df),
            },
            "val": {
                "n": int(len(val_df)),
                "ratio": round(len(val_df) / len(df_all), 4),
                "label_dist": label_dist(val_df),
            },
            "test": {
                "n": int(len(test_df)),
                "ratio": round(len(test_df) / len(df_all), 4),
                "label_dist": label_dist(test_df),
            },
        },
    }
    if text_stats:
        summary["text_length_stats"] = text_stats

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[DataUtils] dataset_summary.json 已保存到 {out_path}")


# ─────────────────────────────────────────────
# 7. 统一入口：加载整个数据集
# ─────────────────────────────────────────────

def load_dataset(
    data_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    out_dir: str = "outputs/results",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    一站式加载、清洗、划分数据集。
    返回 (train_df, val_df, test_df)，每个 DataFrame 包含 'label' 和 'text' 列。
    """
    files = scan_dataset_files(data_dir)

    df = None
    for f in files:
        candidate = try_read_csv(f)
        if candidate is not None:
            df = candidate
            print(f"[DataUtils] 使用文件: {f.name}")
            break

    if df is None:
        raise RuntimeError("无法读取任何数据文件，请检查 dataset 目录。")

    # 打印列名和前几行
    print(f"[DataUtils] 原始列名: {list(df.columns)}")
    print(df.head(3).to_string())
    print()

    label_col, text_col = identify_columns(df)
    df_clean = clean_dataframe(df, label_col, text_col)

    # 标签编码说明（后续由 dataset.py 处理）
    spam_count = (df_clean["label"] == "spam").sum()
    ham_count  = (df_clean["label"] == "ham").sum()
    print(f"[DataUtils] 标签分布: ham={ham_count}, spam={spam_count}, "
          f"spam率={spam_count/(spam_count+ham_count):.2%}")

    train_df, val_df, test_df = stratified_split(
        df_clean, train_ratio, val_ratio, test_ratio, seed)

    return train_df, val_df, test_df


# ─────────────────────────────────────────────
# 8. 计算 pos_weight（类别不平衡处理）
# ─────────────────────────────────────────────

def compute_pos_weight(train_df: pd.DataFrame) -> float:
    """
    计算 BCEWithLogitsLoss 的 pos_weight = ham数 / spam数。
    用于处理类别不平衡（spam 样本远少于 ham）。
    """
    ham_count  = (train_df["label"] == "ham").sum()
    spam_count = (train_df["label"] == "spam").sum()
    pos_weight = ham_count / spam_count
    print(f"[DataUtils] pos_weight = {ham_count}/{spam_count} = {pos_weight:.4f}")
    return float(pos_weight)
