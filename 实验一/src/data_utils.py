"""
data_utils.py
=============
数据加载、预处理、划分、标准化和标签编码工具模块。

支持自动扫描 CSV 文件、合并、目标列识别、特征筛选、
缺失值填充、重复值去除、stratified 划分、标准化。
"""

import os
import re
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter


# ─── 候选目标列名关键词 ───────────────────────────────────────────────────────
ROAD_SURFACE_KEYWORDS = [
    "roadsurface", "road_surface", "roadcondition", "road_condition",
    "surfacecondition", "surface_condition", "road surface condition",
]
DRIVING_STYLE_KEYWORDS = [
    "drivingstyle", "driving_style", "driverstyle", "driver_style",
    "style",
]
# 明显需要排除的列名（ID、时间戳、文件名等，以及其他路况/交通标签列）
EXCLUDE_KEYWORDS = [
    "id", "timestamp", "time", "date", "filename", "file",
    "index", "unnamed", "traffic", "congestion",
]


def find_target_column(columns: list[str], keywords: list[str], task_name: str) -> str:
    """
    在列名列表中，按关键词匹配目标列名（不区分大小写）。
    匹配失败时打印所有列名并抛出 ValueError。
    """
    col_lower_map = {c.lower().replace(" ", "").replace("_", ""): c for c in columns}
    for kw in keywords:
        kw_clean = kw.lower().replace(" ", "").replace("_", "")
        for col_clean, col_orig in col_lower_map.items():
            if kw_clean in col_clean or col_clean in kw_clean:
                return col_orig
    # 匹配失败
    print(f"[ERROR] 无法自动识别 '{task_name}' 目标列。所有列名如下：")
    for c in columns:
        print(f"  - {c}")
    raise ValueError(
        f"找不到与 '{task_name}' 匹配的目标列，请检查数据列名。"
        f"\n候选关键词: {keywords}"
    )


def is_id_or_timestamp_column(col: str) -> bool:
    """判断列名是否疑似 ID 列或时间戳列（需排除）。"""
    col_clean = col.lower().replace(" ", "").replace("_", "")
    for kw in EXCLUDE_KEYWORDS:
        kw_clean = kw.lower().replace(" ", "").replace("_", "")
        if kw_clean == col_clean or col_clean.startswith(kw_clean):
            return True
    return False


def parse_numeric_column(series: pd.Series) -> pd.Series:
    """
    将字符串列转为浮点型：
    - 将欧洲格式逗号小数点替换为句点 (e.g. "1,23" → 1.23)
    - 无法解析的值设为 NaN
    支持 pandas 2.0+ 的 StringDtype（dtype 显示为 'str'）和传统 object dtype。
    """
    if pd.api.types.is_numeric_dtype(series.dtype):
        return series.astype(float)
    # 对字符串类型（object/StringDtype）做逗号→句点替换后再转数值
    converted = series.astype(str).str.replace(",", ".", regex=False)
    return pd.to_numeric(converted, errors="coerce")


def scan_and_load(data_dir: str | Path) -> pd.DataFrame:
    """
    扫描 data_dir 下所有 CSV 文件，自动检测分隔符，合并列结构一致的文件。

    返回合并后的 DataFrame。
    """
    data_dir = Path(data_dir)
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"在 {data_dir} 中未找到任何 CSV 文件。")

    print(f"[INFO] 发现 {len(csv_files)} 个 CSV 文件：")
    for f in csv_files:
        print(f"  - {f.name}")

    # 检测分隔符：尝试 ';' 和 ','
    def detect_sep(filepath: Path) -> str:
        with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
            first_line = fh.readline()
        return ";" if first_line.count(";") > first_line.count(",") else ","

    dfs = []
    columns_set = None
    for fp in csv_files:
        sep = detect_sep(fp)
        df = pd.read_csv(fp, sep=sep)
        # 清理列名空白
        df.columns = [c.strip() for c in df.columns]
        print(f"  [LOAD] {fp.name}: shape={df.shape}, sep='{sep}'")

        if columns_set is None:
            columns_set = set(df.columns)
        elif set(df.columns) != columns_set:
            print(f"  [WARN] {fp.name} 列结构与其他文件不同，打印列名：{list(df.columns)}")
            print(f"  [WARN] 参考列名：{sorted(columns_set)}")
            # 仅保留公共列
            common_cols = list(columns_set & set(df.columns))
            df = df[common_cols]
            if dfs:
                dfs = [d[common_cols] for d in dfs]
            columns_set = set(common_cols)
            print(f"  [WARN] 仅保留公共列（{len(common_cols)} 列）进行合并。")

        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    print(f"[INFO] 合并后 shape: {merged.shape}")
    return merged


def fix_numeric_columns(df: pd.DataFrame, exclude_cols: list[str]) -> pd.DataFrame:
    """
    将除 exclude_cols 外的非数值列尝试转为数值型（处理欧洲逗号小数）。
    兼容 pandas 2.0+ 的 StringDtype（dtype 显示为 'str'）和传统 object dtype。
    """
    df = df.copy()
    for col in df.columns:
        if col in exclude_cols:
            continue
        # 对所有非数值列（包括 StringDtype 和 object）做转换
        if not pd.api.types.is_numeric_dtype(df[col].dtype):
            df[col] = parse_numeric_column(df[col])
    return df


def select_features(
    df: pd.DataFrame,
    road_col: str,
    style_col: str,
    extra_exclude: list[str] | None = None,
) -> list[str]:
    """
    选择用于模型训练的特征列：
    - 排除目标列（roadSurface, drivingStyle）
    - 排除 ID、时间戳等无关列
    - 排除纯字符串的非目标列（非数值传感器列）
    """
    exclude = {road_col, style_col}
    if extra_exclude:
        exclude.update(extra_exclude)

    feature_cols = []
    for col in df.columns:
        if col in exclude:
            continue
        if is_id_or_timestamp_column(col):
            print(f"  [EXCLUDE] 排除疑似 ID/时间列: {col}")
            continue
        if not pd.api.types.is_numeric_dtype(df[col].dtype):
            # 仍为字符串列（非目标列）：跳过
            print(f"  [EXCLUDE] 排除非数值列: {col}")
            continue
        feature_cols.append(col)

    print(f"[INFO] 选择 {len(feature_cols)} 个数值特征列: {feature_cols}")
    return feature_cols


def encode_labels(series: pd.Series) -> tuple[np.ndarray, dict]:
    """
    将字符串标签编码为整数，返回 (encoded_array, label_to_int 映射)。
    """
    unique_labels = sorted(series.dropna().unique())
    label_to_int = {lbl: i for i, lbl in enumerate(unique_labels)}
    encoded = series.map(label_to_int).values.astype(int)
    return encoded, label_to_int


def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_seed: int = 42,
) -> tuple:
    """
    按标签分布进行分层划分，比例 train/val/test。

    返回 (X_train, X_val, X_test, y_train, y_val, y_test)。
    """
    rng = np.random.default_rng(random_seed)
    classes = np.unique(y)

    train_idx, val_idx, test_idx = [], [], []
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        cls_idx = rng.permutation(cls_idx)
        n = len(cls_idx)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_idx.extend(cls_idx[:n_train])
        val_idx.extend(cls_idx[n_train: n_train + n_val])
        test_idx.extend(cls_idx[n_train + n_val:])

    # 打乱索引顺序
    train_idx = rng.permutation(train_idx)
    val_idx = rng.permutation(val_idx)
    test_idx = rng.permutation(test_idx)

    return (
        X[train_idx], X[val_idx], X[test_idx],
        y[train_idx], y[val_idx], y[test_idx],
    )


class StandardScaler:
    """
    数值特征标准化（z-score）。
    fit 只在训练集上计算均值和标准差，transform 应用到所有集合。
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        # 避免除零：对标准差为 0 的列设为 1
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def fill_missing(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    用训练集的均值填充数值缺失值（val/test 也用训练集统计量）。
    若某列训练集均值仍为 NaN（该列全为空），则用 0 兜底填充并给出警告。
    """
    fill_values = df_train[feature_cols].mean()
    # 兜底：若均值为 NaN（列全缺失），用 0 填充
    nan_fill_cols = fill_values[fill_values.isna()].index.tolist()
    if nan_fill_cols:
        print(f"[WARN] 以下列在训练集中全为 NaN，用 0 兜底填充: {nan_fill_cols}")
        fill_values = fill_values.fillna(0.0)
    df_train = df_train.copy()
    df_val = df_val.copy()
    df_test = df_test.copy()
    df_train[feature_cols] = df_train[feature_cols].fillna(fill_values)
    df_val[feature_cols] = df_val[feature_cols].fillna(fill_values)
    df_test[feature_cols] = df_test[feature_cols].fillna(fill_values)
    return df_train, df_val, df_test


def load_and_prepare(
    data_dir: str | Path,
    road_target_keywords: list[str] | None = None,
    style_target_keywords: list[str] | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_seed: int = 42,
) -> dict:
    """
    完整数据准备流水线。

    返回包含以下键的字典：
      - X_train, X_val, X_test          : 标准化后的特征矩阵 (numpy)
      - y_road_train/val/test            : 路面情况标签 (int)
      - y_style_train/val/test           : 驾驶风格二分类标签 (int, AggressiveStyle=1)
      - feature_cols                     : 特征列名列表
      - road_label_map, style_label_map  : 标签映射 dict
      - scaler                           : 已 fit 的 StandardScaler
      - stats                            : 数据集统计信息 dict
    """
    road_kws = road_target_keywords or ROAD_SURFACE_KEYWORDS
    style_kws = style_target_keywords or DRIVING_STYLE_KEYWORDS

    # 1. 扫描并加载 CSV
    df = scan_and_load(data_dir)

    # 2. 识别目标列
    road_col = find_target_column(list(df.columns), road_kws, "路面情况 (road surface)")
    style_col = find_target_column(list(df.columns), style_kws, "驾驶风格 (driving style)")
    print(f"[INFO] 路面情况列: '{road_col}', 驾驶风格列: '{style_col}'")

    # 3. 转换数值列（处理欧洲逗号小数）
    df = fix_numeric_columns(df, exclude_cols=[road_col, style_col])

    # 4. 去除重复样本
    n_before = len(df)
    df = df.drop_duplicates()
    print(f"[INFO] 去重: {n_before} → {len(df)} 行 (删除 {n_before - len(df)} 条重复)")

    # 5. 选择特征列
    feature_cols = select_features(df, road_col, style_col)
    if not feature_cols:
        raise ValueError("未选出任何有效数值特征列，请检查数据。")

    # 6. 标签编码
    y_road_all, road_label_map = encode_labels(df[road_col])
    # 驾驶风格二分类：AggressiveStyle=1, 其余=0
    aggressive_kw = "aggressive"
    style_binary = (
        df[style_col].str.lower().str.contains(aggressive_kw).astype(int).values
    )
    style_label_map = {"other": 0, "AggressiveStyle": 1}
    print(f"[INFO] 路面情况标签映射: {road_label_map}")
    print(f"[INFO] 驾驶风格二分类: AggressiveStyle=1, 其他=0")

    # 7. 分层划分（按路面情况标签分层）
    # 用 pandas 逐列转 float，避免混合 dtype 导致的 numpy 对象数组
    X_all = df[feature_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)
    (X_train, X_val, X_test,
     y_road_train, y_road_val, y_road_test) = stratified_split(
        X_all, y_road_all, train_ratio, val_ratio, random_seed
    )

    # 按相同索引划分驾驶风格标签（需重建索引）
    (_, _, _,
     y_style_train, y_style_val, y_style_test) = stratified_split(
        X_all, style_binary, train_ratio, val_ratio, random_seed
    )

    # 注意：两次分层划分使用相同的 random_seed，但是按不同标签分层，
    # 所以 X 索引可能略有不同。为了保持 X 和 y 对齐，我们需要重新做一次：
    # 实际上我们只分层一次，用路面情况标签（更多类别，分层更有代表性），
    # 然后直接用同一组索引取驾驶风格标签。
    rng = np.random.default_rng(random_seed)
    classes_road = np.unique(y_road_all)
    train_idx_list, val_idx_list, test_idx_list = [], [], []
    for cls in classes_road:
        cls_idx = np.where(y_road_all == cls)[0]
        cls_idx = rng.permutation(cls_idx)
        n = len(cls_idx)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_idx_list.extend(cls_idx[:n_train])
        val_idx_list.extend(cls_idx[n_train: n_train + n_val])
        test_idx_list.extend(cls_idx[n_train + n_val:])

    train_idx = rng.permutation(train_idx_list)
    val_idx = rng.permutation(val_idx_list)
    test_idx = rng.permutation(test_idx_list)

    X_train = X_all[train_idx]
    X_val   = X_all[val_idx]
    X_test  = X_all[test_idx]

    y_road_train = y_road_all[train_idx]
    y_road_val   = y_road_all[val_idx]
    y_road_test  = y_road_all[test_idx]

    y_style_train = style_binary[train_idx]
    y_style_val   = style_binary[val_idx]
    y_style_test  = style_binary[test_idx]

    # 8. 填充缺失值（用训练集均值）
    df_train_tmp = pd.DataFrame(X_train, columns=feature_cols)
    df_val_tmp   = pd.DataFrame(X_val,   columns=feature_cols)
    df_test_tmp  = pd.DataFrame(X_test,  columns=feature_cols)

    df_train_tmp, df_val_tmp, df_test_tmp = fill_missing(
        df_train_tmp, df_val_tmp, df_test_tmp, feature_cols
    )
    X_train = df_train_tmp.values
    X_val   = df_val_tmp.values
    X_test  = df_test_tmp.values

    # 9. 标准化（只在训练集上 fit）
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # 10. 统计信息
    inv_road_map = {v: k for k, v in road_label_map.items()}
    stats = {
        "total_samples": len(df),
        "n_features": len(feature_cols),
        "train_size": len(X_train),
        "val_size":   len(X_val),
        "test_size":  len(X_test),
        "road_classes": inv_road_map,
        "road_train_dist": {
            inv_road_map[i]: int((y_road_train == i).sum())
            for i in sorted(inv_road_map.keys())
        },
        "style_train_dist": {
            "AggressiveStyle": int((y_style_train == 1).sum()),
            "Other": int((y_style_train == 0).sum()),
        },
    }

    print(f"\n[INFO] 数据集划分完成:")
    print(f"  训练集: {len(X_train)} 样本")
    print(f"  验证集: {len(X_val)} 样本")
    print(f"  测试集: {len(X_test)} 样本")
    print(f"  特征数: {len(feature_cols)}")
    print(f"  路面情况类别分布 (训练集): {stats['road_train_dist']}")
    print(f"  驾驶风格分布 (训练集): {stats['style_train_dist']}")

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_road_train": y_road_train, "y_road_val": y_road_val, "y_road_test": y_road_test,
        "y_style_train": y_style_train, "y_style_val": y_style_val, "y_style_test": y_style_test,
        "feature_cols": feature_cols,
        "road_label_map": road_label_map,
        "style_label_map": style_label_map,
        "scaler": scaler,
        "stats": stats,
    }
