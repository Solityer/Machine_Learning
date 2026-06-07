"""
data_utils.py
=============
Data loading, preprocessing, and splitting utilities for Experiment 3.

Main workflow:
1. Scan CSV files in dataset directory
2. Select the most suitable dataset (HeartDisease target column, largest sample)
3. Deduplicate, handle missing values, one-hot encode categoricals
4. Stratified train/test split
5. Optional stratified subsampling to control training scale

All preprocessing statistics (median, mode, one-hot columns) are computed
ONLY from the training set to prevent data leakage.
"""

import pathlib
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any, List

# Candidate target column names in priority order
TARGET_COLUMN_CANDIDATES = [
    "HeartDisease",
    "heart_disease",
    "HeartDiseaseorAttack",
    "target",
    "disease",
    "HadHeartAttack",
]


# ---------------------------------------------------------------------------
# File scanning and dataset selection
# ---------------------------------------------------------------------------

def scan_csv_files(data_dir: str) -> List[str]:
    """Recursively find all CSV files in data_dir."""
    data_path = pathlib.Path(data_dir)
    csv_files = sorted(data_path.rglob("*.csv"))
    return [str(f) for f in csv_files]


def find_target_column(columns: List[str]) -> str:
    """
    Find the target column from a list of column names.
    Tries exact match first, then case-insensitive match.
    Raises ValueError with helpful message if not found.
    """
    col_lower_map = {c.lower(): c for c in columns}
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
        if candidate.lower() in col_lower_map:
            return col_lower_map[candidate.lower()]
    # Not found – print all columns and raise a clear error
    print(f"[ERROR] Cannot find target column. Available columns:")
    for c in columns:
        print(f"        '{c}'")
    raise ValueError(
        f"Target column not found. Tried: {TARGET_COLUMN_CANDIDATES}. "
        f"Available columns: {columns}"
    )


def select_best_dataset(csv_files: List[str]) -> Tuple[str, pd.DataFrame]:
    """
    Print info about every CSV file found, then select the one that:
    1. Contains a valid target column
    2. Prefers datasets with NO NaN in target (clean first)
    3. Among equally clean datasets, picks the one with the most samples
    """
    candidates = []  # list of (has_nan, -score, fpath, df)

    for fpath in csv_files:
        try:
            df = pd.read_csv(fpath)
            print(f"\n[INFO] File     : {fpath}")
            print(f"       Shape    : {df.shape}")
            print(f"       Columns  : {list(df.columns)}")
            try:
                target_col = find_target_column(list(df.columns))
                n_nan = int(df[target_col].isna().sum())
                n_valid = int(df[target_col].notna().sum())
                print(f"       Target   : '{target_col}'  (n_samples={n_valid}, NaN={n_nan})")
                # (has_any_nan, negative_valid_count) — sort ascending picks clean+largest first
                candidates.append((int(n_nan > 0), -n_valid, fpath, df))
            except ValueError:
                print(f"       [SKIP] No recognisable target column.")
        except Exception as exc:
            print(f"[WARNING] Could not read {fpath}: {exc}")

    if not candidates:
        raise ValueError("No suitable CSV file with a valid target column was found.")

    # Sort: clean datasets first (has_nan=0 < 1), then by most valid rows (largest -score)
    candidates.sort(key=lambda t: (t[0], t[1]))
    best_file, best_df = candidates[0][2], candidates[0][3]

    print(f"\n[INFO] >>> Selected dataset: {best_file}  (shape={best_df.shape})")
    return best_file, best_df


# ---------------------------------------------------------------------------
# Label encoding
# ---------------------------------------------------------------------------

def encode_labels(series: pd.Series) -> np.ndarray:
    """
    Encode binary class labels to integers: Yes/1/True -> 1, No/0/False -> 0.
    Raises ValueError for unknown values.
    """
    mapping = {
        "Yes": 1, "yes": 1, "YES": 1,
        "No": 0,  "no": 0,  "NO": 0,
        True: 1, False: 0,
        1: 1, 0: 0,
        "1": 1, "0": 0,
    }
    mapped = series.map(mapping)
    if mapped.isna().any():
        unknown = series[mapped.isna()].unique().tolist()
        raise ValueError(
            f"Unknown label values {unknown}. "
            f"Expected one of {list(mapping.keys())}."
        )
    return mapped.astype(int).values


# ---------------------------------------------------------------------------
# Core preprocessing
# ---------------------------------------------------------------------------

def fit_preprocessor(
    df: pd.DataFrame,
    target_col: str,
) -> Dict[str, Any]:
    """
    Compute preprocessing statistics from a (training) DataFrame.
    Returns a stats dict that can be reused for transform-only mode.
    """
    X_df = df.drop(columns=[target_col])
    numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()

    # Numeric: fill with median of training set
    numeric_medians = {col: float(X_df[col].median()) for col in numeric_cols}
    # Categorical: fill with mode of training set
    cat_modes = {col: str(X_df[col].mode().iloc[0]) for col in cat_cols}

    # Fit one-hot encoder: determine column order from training data
    X_df_filled = X_df.copy()
    for col in numeric_cols:
        X_df_filled[col] = X_df_filled[col].fillna(numeric_medians[col])
    for col in cat_cols:
        X_df_filled[col] = X_df_filled[col].fillna(cat_modes[col])

    X_ohe = pd.get_dummies(X_df_filled[cat_cols], prefix=cat_cols, drop_first=False)
    ohe_columns = X_ohe.columns.tolist()

    stats: Dict[str, Any] = {
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "numeric_medians": numeric_medians,
        "cat_modes": cat_modes,
        "ohe_columns": ohe_columns,
        "feature_names": numeric_cols + ohe_columns,
    }
    return stats


def transform_features(
    df: pd.DataFrame,
    target_col: str,
    stats: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply stored preprocessing stats to a DataFrame.
    Returns (X, y) as numpy arrays.
    """
    X_df = df.drop(columns=[target_col]).copy()
    numeric_cols = stats["numeric_cols"]
    cat_cols = stats["cat_cols"]

    # Fill missing values using training-set statistics only
    for col in numeric_cols:
        if col in X_df.columns:
            X_df[col] = X_df[col].fillna(stats["numeric_medians"][col])
    for col in cat_cols:
        if col in X_df.columns:
            X_df[col] = X_df[col].fillna(stats["cat_modes"][col])

    # One-hot encode, then align to training columns (handle unseen categories)
    X_ohe = pd.get_dummies(X_df[cat_cols], prefix=cat_cols, drop_first=False)
    for col in stats["ohe_columns"]:
        if col not in X_ohe.columns:
            X_ohe[col] = 0  # unseen category → all zeros
    X_ohe = X_ohe[stats["ohe_columns"]]  # enforce column order

    # Combine numeric + one-hot
    X_num = X_df[numeric_cols].astype(float)
    X_combined = pd.concat([X_num.reset_index(drop=True),
                             X_ohe.reset_index(drop=True)], axis=1)

    # Encode labels
    y = encode_labels(df[target_col].reset_index(drop=True))

    X = X_combined.values.astype(np.float64)
    return X, y


# ---------------------------------------------------------------------------
# Splitting and sampling
# ---------------------------------------------------------------------------

def stratified_split_indices(
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute stratified train/test index arrays for label array y.
    Maintains the same class ratio in both splits.
    """
    rng = np.random.RandomState(random_state)
    classes = np.unique(y)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_test = max(1, int(len(cls_indices) * test_size))
        test_idx.extend(cls_indices[:n_test].tolist())
        train_idx.extend(cls_indices[n_test:].tolist())
    train_arr = np.array(train_idx)
    test_arr = np.array(test_idx)
    rng.shuffle(train_arr)
    rng.shuffle(test_arr)
    return train_arr, test_arr


def stratified_sample(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stratified subsampling to reduce dataset size while preserving class ratio.
    Reproducible via random_state.
    """
    if len(y) <= max_samples:
        return X, y
    rng = np.random.RandomState(random_state)
    classes, counts = np.unique(y, return_counts=True)
    n_total = len(y)
    sampled_idx: List[int] = []
    for cls, cnt in zip(classes, counts):
        cls_idx = np.where(y == cls)[0]
        n_take = max(1, int(max_samples * cnt / n_total))
        sampled = rng.choice(cls_idx, size=n_take, replace=False)
        sampled_idx.extend(sampled.tolist())
    idx_arr = np.array(sampled_idx)
    rng.shuffle(idx_arr)
    return X[idx_arr], y[idx_arr]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def load_and_preprocess(
    data_dir: str,
    test_size: float = 0.2,
    max_train_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           List[str], Dict[str, Any], str, str]:
    """
    Full data loading and preprocessing pipeline.

    Returns
    -------
    X_train, X_test : np.ndarray – feature matrices
    y_train, y_test : np.ndarray – binary label arrays (0/1)
    feature_names   : List[str]
    fit_stats       : Dict  – preprocessing statistics computed from training set
    selected_file   : str   – path of chosen CSV
    target_col      : str   – name of target column
    """
    print(f"\n{'='*70}")
    print("[DATA] Scanning CSV files in:", data_dir)
    csv_files = scan_csv_files(data_dir)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under: {data_dir}")
    print(f"[DATA] Found {len(csv_files)} CSV file(s).")

    selected_file, df_raw = select_best_dataset(csv_files)
    target_col = find_target_column(list(df_raw.columns))

    # ---- Deduplication (on the full dataset before splitting) ----
    n_before = len(df_raw)
    df_raw = df_raw.drop_duplicates().reset_index(drop=True)
    # Drop rows where target column is NaN (relevant for datasets with missing values)
    n_pre_nan = len(df_raw)
    df_raw = df_raw.dropna(subset=[target_col]).reset_index(drop=True)
    n_after = len(df_raw)
    nan_dropped = n_pre_nan - n_after
    print(f"\n[DATA] Deduplication: {n_before} → {n_pre_nan} rows "
          f"(removed {n_before - n_pre_nan})")
    if nan_dropped:
        print(f"[DATA] Dropped {nan_dropped} rows with NaN target → {n_after} rows")

    # ---- Label encode for stratified split ----
    y_all = encode_labels(df_raw[target_col])
    classes, counts = np.unique(y_all, return_counts=True)
    print("[DATA] Full dataset class distribution:")
    for cls, cnt in zip(classes, counts):
        label = "HeartDisease=Yes" if cls == 1 else "HeartDisease=No"
        print(f"       {label}: {cnt:>7d}  ({100*cnt/len(y_all):.2f}%)")

    # ---- Stratified split ----
    train_idx, test_idx = stratified_split_indices(y_all, test_size, random_state)
    df_train_raw = df_raw.iloc[train_idx].reset_index(drop=True)
    df_test_raw  = df_raw.iloc[test_idx].reset_index(drop=True)
    print(f"\n[DATA] Split: train={len(df_train_raw)}, test={len(df_test_raw)}")

    # ---- Fit preprocessing on training set ONLY ----
    fit_stats = fit_preprocessor(df_train_raw, target_col)
    print(f"[DATA] Features after preprocessing: {len(fit_stats['feature_names'])}")
    print(f"       Numeric : {fit_stats['numeric_cols']}")
    print(f"       One-hot : {len(fit_stats['ohe_columns'])} columns "
          f"(from {len(fit_stats['cat_cols'])} categorical features)")

    # ---- Transform train and test ----
    X_train, y_train = transform_features(df_train_raw, target_col, fit_stats)
    X_test,  y_test  = transform_features(df_test_raw,  target_col, fit_stats)

    # ---- Optional stratified subsampling of training set ----
    if max_train_samples is not None and len(y_train) > max_train_samples:
        print(f"\n[DATA] Subsampling training set to {max_train_samples} "
              f"samples (stratified, seed={random_state})")
        X_train, y_train = stratified_sample(
            X_train, y_train, max_train_samples, random_state
        )
        classes2, counts2 = np.unique(y_train, return_counts=True)
        print("[DATA] After subsampling:")
        for cls, cnt in zip(classes2, counts2):
            lbl = "Yes" if cls == 1 else "No"
            print(f"       HeartDisease={lbl}: {cnt}  ({100*cnt/len(y_train):.2f}%)")

    # ---- Optional stratified subsampling of test set ----
    if max_test_samples is not None and len(y_test) > max_test_samples:
        print(f"\n[DATA] Subsampling test set to {max_test_samples} samples "
              f"(stratified, seed={random_state})")
        X_test, y_test = stratified_sample(
            X_test, y_test, max_test_samples, random_state
        )

    print(f"\n[DATA] Final shapes: X_train={X_train.shape}, X_test={X_test.shape}")
    print(f"[DATA] y_train distribution: "
          f"0={int(np.sum(y_train==0))}, 1={int(np.sum(y_train==1))}")
    print(f"[DATA] y_test  distribution: "
          f"0={int(np.sum(y_test==0))}, 1={int(np.sum(y_test==1))}")
    print('='*70)

    return (X_train, X_test, y_train, y_test,
            fit_stats["feature_names"], fit_stats,
            selected_file, target_col)
