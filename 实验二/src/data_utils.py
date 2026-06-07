"""
data_utils.py - 数据加载、预处理与划分工具

功能：
1. 扫描 CSV 文件，自动检测分隔符
2. 自动识别目标列
3. 特征预处理（缺失值填充、One-Hot 编码、标准化）
4. 标签编码（yes -> +1，no -> -1）
5. 分层 train/test 划分
6. 分层抽样（控制 SVM 训练规模）

重要：所有统计量（均值、标准差、类别映射）只在训练集上计算，
      再应用到验证集和测试集，避免数据泄露。
"""

import os
import csv
from pathlib import Path

import numpy as np
import pandas as pd


# ──────────────────────── 文件扫描与读取 ────────────────────────

def detect_separator(filepath: str) -> str:
    """通过检测首行的逗号/分号数量来判断 CSV 分隔符。"""
    with open(filepath, "r", encoding="utf-8") as f:
        first_line = f.readline()
    n_comma = first_line.count(",")
    n_semi  = first_line.count(";")
    return ";" if n_semi > n_comma else ","


def read_csv_robust(filepath: str | Path, sep: str) -> pd.DataFrame:
    """
    Read migrated CSV files robustly.

    The bank dataset in this workspace is a truncated CSV copy whose final
    record may contain an unmatched quote.  The Python parser with
    on_bad_lines="skip" keeps all complete records and drops only malformed
    lines, which is preferable to failing before the experiment can run.
    """
    return pd.read_csv(
        str(filepath),
        sep=sep,
        engine="python",
        on_bad_lines="skip",
    )


def scan_csv_files(data_dir: str) -> list:
    """
    扫描目录下所有 CSV 文件，打印每个文件的形状和列名。
    返回列表，每项：{'path', 'name', 'sep', 'shape', 'columns'}
    """
    data_dir = Path(data_dir)
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"目录 {data_dir} 下没有 CSV 文件")

    file_info = []
    print("\n=== 扫描数据文件 ===")
    for f in csv_files:
        sep = detect_separator(str(f))
        df  = read_csv_robust(f, sep)
        info = {
            "path":    str(f),
            "name":    f.name,
            "sep":     sep,
            "shape":   df.shape,
            "columns": list(df.columns),
        }
        file_info.append(info)
        print(f"  [{f.name}]  shape={df.shape}  sep={sep!r}")
        print(f"  columns: {list(df.columns)}")
    return file_info


def load_best_dataset(data_dir: str) -> tuple:
    """
    从 data_dir 中加载样本量最大的 CSV 文件。
    返回 (df, filepath_str)。
    """
    file_info = scan_csv_files(data_dir)
    # 按行数降序选最大文件
    file_info.sort(key=lambda x: x["shape"][0], reverse=True)
    best = file_info[0]
    print(f"\n选择数据集：{best['name']}  ({best['shape'][0]} 行 × {best['shape'][1]} 列)")
    df = read_csv_robust(best["path"], best["sep"])
    return df, best["path"]


# ──────────────────────── 目标列识别 ────────────────────────

CANDIDATE_TARGET_COLS = ["y", "deposit", "subscribed", "subscription", "label", "target"]


def find_target_column(df: pd.DataFrame) -> str:
    """
    识别目标列。
    优先匹配 'y'，否则按 CANDIDATE_TARGET_COLS 顺序匹配。
    """
    cols_lower = {c.lower().strip(): c for c in df.columns}
    for cand in CANDIDATE_TARGET_COLS:
        if cand.lower() in cols_lower:
            found = cols_lower[cand.lower()]
            print(f"目标列识别：'{found}'  唯一值：{sorted(df[found].unique().tolist())}")
            return found
    print(f"ERROR: 无法识别目标列。可用列名：{list(df.columns)}")
    raise ValueError(
        f"找不到目标列。可用列：{list(df.columns)}。"
        f"期望候选名称之一：{CANDIDATE_TARGET_COLS}"
    )


# ──────────────────────── 标签编码 ────────────────────────

def encode_labels(series: pd.Series) -> np.ndarray:
    """
    将 yes/no 标签编码为 SVM 需要的 {+1, -1}。
      yes  ->  +1（正类：办理存款）
      no   ->  -1（负类：未办理）
    """
    vals = series.astype(str).str.lower().str.strip()
    result = np.where(vals == "yes", 1.0, -1.0)
    # 检查是否存在未知值
    unknown_mask = (vals != "yes") & (vals != "no")
    if unknown_mask.any():
        print(f"  警告：标签列含未知值 {series[unknown_mask].unique()}，已编码为 -1")
    print(
        "  标签编码：{'yes': 1, 'no': -1}  "
        f"(+1={int(np.sum(result==1))}, -1={int(np.sum(result==-1))})"
    )
    return result


# ──────────────────────── 特征类型识别 ────────────────────────

def identify_feature_types(df: pd.DataFrame, target_col: str) -> tuple:
    """
    区分数值特征和类别特征。
    返回 (numerical_cols, categorical_cols)。
    """
    feature_cols = [c for c in df.columns if c != target_col]
    numerical_cols   = []
    categorical_cols = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            numerical_cols.append(col)
        else:
            categorical_cols.append(col)
    print(f"\n数值特征 ({len(numerical_cols)}): {numerical_cols}")
    print(f"类别特征 ({len(categorical_cols)}): {categorical_cols}")
    return numerical_cols, categorical_cols


# ──────────────────────── 预处理器 ────────────────────────

class DataPreprocessor:
    """
    数据预处理流水线（fit 只能在训练集上调用）：
    1. 数值列：中位数填充缺失值，然后标准化（均值=0，标准差=1）
    2. 类别列：众数填充缺失值，然后 One-Hot 编码
       - 'unknown' 被视为普通类别保留（不删除）
       - One-Hot 类别仅由训练集决定；测试集中未见类别用 0 填充
    """

    def __init__(self):
        self.numerical_cols   = None
        self.categorical_cols = None
        # 数值：缺失值填充 & 标准化参数（只在训练集计算）
        self.num_medians: dict = {}
        self.num_means:   dict = {}
        self.num_stds:    dict = {}
        # 类别：众数填充 & One-Hot 类别列表
        self.cat_modes:       dict = {}
        self.onehot_categories: dict = {}  # col -> [cat1, cat2, ...]
        self.feature_names: list = []
        self.fitted = False

    def fit(self, df: pd.DataFrame,
            numerical_cols: list,
            categorical_cols: list) -> "DataPreprocessor":
        """在训练集上拟合预处理参数。"""
        self.numerical_cols   = list(numerical_cols)
        self.categorical_cols = list(categorical_cols)

        # ---- 数值列：计算中位数、均值、标准差 ----
        for col in numerical_cols:
            series = pd.to_numeric(df[col], errors="coerce")
            med = series.median()
            self.num_medians[col] = med if pd.notna(med) else 0.0
            filled = series.fillna(self.num_medians[col])
            self.num_means[col] = float(filled.mean())
            std = float(filled.std(ddof=0))  # 总体标准差
            self.num_stds[col]  = std if std > 1e-10 else 1.0

        # ---- 类别列：计算众数 & One-Hot 类别列表 ----
        for col in categorical_cols:
            mode_vals = df[col].mode()
            self.cat_modes[col] = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "unknown"
            filled = df[col].fillna(self.cat_modes[col]).astype(str)
            # 排序以保证可复现
            self.onehot_categories[col] = sorted(filled.unique().tolist())

        # ---- 构建特征名称列表 ----
        self.feature_names = []
        for col in numerical_cols:
            self.feature_names.append(col)
        for col in categorical_cols:
            for cat in self.onehot_categories[col]:
                self.feature_names.append(f"{col}_{cat}")

        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """将 DataFrame 转换为特征矩阵。"""
        if not self.fitted:
            raise RuntimeError("预处理器未拟合，请先调用 fit()")

        parts = []

        # ---- 数值列：填充 + 标准化 ----
        for col in self.numerical_cols:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(self.num_medians[col]).values.astype(float)
            vals = (vals - self.num_means[col]) / self.num_stds[col]
            parts.append(vals.reshape(-1, 1))

        # ---- 类别列：填充 + One-Hot ----
        for col in self.categorical_cols:
            filled = df[col].fillna(self.cat_modes[col]).astype(str)
            for cat in self.onehot_categories[col]:
                indicator = (filled == cat).astype(float).values
                parts.append(indicator.reshape(-1, 1))

        return np.hstack(parts)

    def fit_transform(self, df: pd.DataFrame,
                      numerical_cols: list,
                      categorical_cols: list) -> np.ndarray:
        """一步完成 fit + transform。"""
        self.fit(df, numerical_cols, categorical_cols)
        return self.transform(df)


# ──────────────────────── 分层划分 ────────────────────────

def stratified_train_test_split(X: np.ndarray, y: np.ndarray,
                                 test_size: float = 0.2,
                                 random_state: int = 42) -> tuple:
    """
    分层 train/test 划分，保证正负样本比例相近。
    返回 (X_train, X_test, y_train, y_test)。
    """
    rng = np.random.default_rng(random_state)
    classes = np.unique(y)
    train_idx, test_idx = [], []

    for cls in classes:
        cls_idx = np.where(y == cls)[0].copy()
        rng.shuffle(cls_idx)
        n_test = max(1, int(len(cls_idx) * test_size))
        test_idx.extend(cls_idx[:n_test].tolist())
        train_idx.extend(cls_idx[n_test:].tolist())

    train_idx = np.array(train_idx)
    test_idx  = np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def stratified_sample(X: np.ndarray, y: np.ndarray,
                       n_samples: int,
                       random_state: int = 42) -> tuple:
    """
    分层抽样，保持类别比例。用于控制 SVM 训练规模（SMO 在大数据集上较慢）。
    若 n_samples >= len(X)，直接返回副本。
    """
    if n_samples >= len(X):
        return X.copy(), y.copy()

    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    sampled = []

    for cls, cnt in zip(classes, counts):
        cls_idx = np.where(y == cls)[0].copy()
        rng.shuffle(cls_idx)
        # 按比例计算该类应抽多少
        n_cls = max(1, int(round(n_samples * cnt / len(y))))
        n_cls = min(n_cls, len(cls_idx))
        sampled.extend(cls_idx[:n_cls].tolist())

    # 若因取整略超 n_samples，截断
    sampled = np.array(sampled[:n_samples])
    rng.shuffle(sampled)

    print(f"  分层抽样: {len(X)} -> {len(sampled)} 样本 "
          f"(+1:{int(np.sum(y[sampled]==1))}, -1:{int(np.sum(y[sampled]==-1))})")
    return X[sampled], y[sampled]


# ──────────────────────── 主流水线 ────────────────────────

def preprocess_dataset(data_dir: str,
                        test_size: float = 0.2,
                        random_state: int = 42) -> dict:
    """
    完整数据预处理流水线。

    步骤：
    1. 扫描并加载最优数据文件
    2. 去除重复行
    3. 识别目标列和特征类型
    4. 分层 train/test 划分（在原始 DataFrame 级别，避免泄露）
    5. 在训练集上 fit 预处理器，再 transform 训练/测试集

    返回包含所有必要数据和元信息的 dict。
    """
    # 1. 加载
    df, filepath = load_best_dataset(data_dir)
    original_size = len(df)

    # 2. 去重
    df = df.drop_duplicates().reset_index(drop=True)
    deduplicated_size = len(df)
    print(f"\n去重：{original_size} -> {deduplicated_size} 行 "
          f"（删除 {original_size - deduplicated_size} 重复行）")

    # 3. 目标列 & 类别分布
    target_col = find_target_column(df)
    y_all = encode_labels(df[target_col])

    n_pos = int(np.sum(y_all == 1))
    n_neg = int(np.sum(y_all == -1))
    print(f"\n类别分布：")
    print(f"  正类 (+1, 办理): {n_pos}  ({100*n_pos/len(y_all):.1f}%)")
    print(f"  负类 (-1, 未办): {n_neg}  ({100*n_neg/len(y_all):.1f}%)")
    print(f"  不平衡比例: {n_neg/n_pos:.1f}:1")

    # 4. 特征类型识别
    numerical_cols, categorical_cols = identify_feature_types(df, target_col)

    # 5. 分层划分索引（在原始 df 上操作）
    rng = np.random.default_rng(random_state)
    classes = np.unique(y_all)
    train_idx_list, test_idx_list = [], []
    for cls in classes:
        cls_idx = np.where(y_all == cls)[0].copy()
        rng.shuffle(cls_idx)
        n_test = max(1, int(len(cls_idx) * test_size))
        test_idx_list.extend(cls_idx[:n_test].tolist())
        train_idx_list.extend(cls_idx[n_test:].tolist())

    train_idx = np.array(train_idx_list)
    test_idx  = np.array(test_idx_list)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    df_features = df.drop(columns=[target_col])
    df_train = df_features.iloc[train_idx].reset_index(drop=True)
    df_test  = df_features.iloc[test_idx].reset_index(drop=True)
    y_train  = y_all[train_idx]
    y_test   = y_all[test_idx]

    print(f"\n数据划分 (test_size={test_size})：")
    print(f"  训练集: {len(df_train)} 样本  "
          f"(+1:{int(np.sum(y_train==1))}, -1:{int(np.sum(y_train==-1))})")
    print(f"  测试集: {len(df_test)} 样本  "
          f"(+1:{int(np.sum(y_test==1))}, -1:{int(np.sum(y_test==-1))})")

    # 6. 预处理（只在训练集 fit）
    preprocessor = DataPreprocessor()
    X_train = preprocessor.fit_transform(df_train, numerical_cols, categorical_cols)
    X_test  = preprocessor.transform(df_test)

    print(f"\n预处理后特征维度：")
    print(f"  训练集: {X_train.shape}")
    print(f"  测试集: {X_test.shape}")
    print(f"  总特征数: {len(preprocessor.feature_names)}")

    return {
        "X_train":           X_train,
        "X_test":            X_test,
        "y_train":           y_train,
        "y_test":            y_test,
        "preprocessor":      preprocessor,
        "feature_names":     preprocessor.feature_names,
        "target_col":        target_col,
        "numerical_cols":    numerical_cols,
        "categorical_cols":  categorical_cols,
        "class_counts":      {"pos": n_pos, "neg": n_neg},
        "original_size":     original_size,
        "deduplicated_size": deduplicated_size,
        "n_features":        X_train.shape[1],
        "data_file":         str(Path(filepath).name),
    }
