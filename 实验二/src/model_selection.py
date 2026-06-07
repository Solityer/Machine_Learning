"""
model_selection.py - SVM 交叉验证模型选择 & RF OOB 结果保存

功能：
1. 实现分层 k-fold 交叉验证（StratifiedKFold）
2. 针对 SVM 参数网格进行网格搜索，评估指标为 AUPRC
3. 输出每个参数组合的每折 AUPRC 和平均 AUPRC
4. 保存 CV 结果到 CSV 文件

禁止调用 sklearn.model_selection 的核心功能。
"""

import json
import csv
from pathlib import Path

import numpy as np

from .svm_smo import SVM_SMO
from .metrics import auprc, compute_all_metrics
from .data_utils import stratified_sample


# ──────────────────────── 分层 K-Fold ────────────────────────

def stratified_kfold_indices(y: np.ndarray, k: int = 5,
                              random_state: int = 42) -> list:
    """
    生成分层 k-fold 的 (train_idx, val_idx) 列表。

    分层：每折中正负样本比例与整体一致。
    返回长度为 k 的列表，每项为 (train_indices, val_indices)。
    """
    rng = np.random.default_rng(random_state)
    classes = np.unique(y)
    n = len(y)

    # 对每个类别的索引分别打乱后分成 k 份
    class_folds = {}
    for cls in classes:
        cls_idx = np.where(y == cls)[0].copy()
        rng.shuffle(cls_idx)
        # 等分为 k 份
        class_folds[cls] = np.array_split(cls_idx, k)

    folds = []
    for fold_i in range(k):
        val_idx   = []
        train_idx = []
        for cls in classes:
            val_idx.extend(class_folds[cls][fold_i].tolist())
            for j in range(k):
                if j != fold_i:
                    train_idx.extend(class_folds[cls][j].tolist())
        folds.append((np.array(train_idx), np.array(val_idx)))

    return folds


# ──────────────────────── SVM 网格搜索 ────────────────────────

def svm_grid_search(X_train: np.ndarray, y_train: np.ndarray,
                    param_grid: list,
                    k: int = 5,
                    max_cv_samples: int = 1500,
                    random_state: int = 42,
                    smo_max_passes: int = 3,
                    output_dir: str = None,
                    verbose: bool = True) -> tuple:
    """
    SVM 参数网格搜索（k-fold 交叉验证，评估指标为 AUPRC）。

    为提升 CV 速度：
    - 若 X_train 样本数 > max_cv_samples，使用分层抽样缩减 CV 数据集
    - CV 使用较小的 max_passes（快速收敛），最终训练使用完整 max_passes

    参数：
        X_train        : 训练特征矩阵
        y_train        : 训练标签
        param_grid     : 参数组合列表
        k              : fold 数
        max_cv_samples : CV 最大样本数（超出则分层抽样）
        random_state   : 随机种子
        smo_max_passes : CV 阶段的 SMO max_passes
        output_dir     : 结果保存目录（可选）

    返回：
        best_params  (dict)  : 平均 AUPRC 最高的参数组合
        cv_results   (list)  : 所有组合的详细结果
    """
    # ── 若需要，对 CV 数据进行分层抽样 ──
    if len(X_train) > max_cv_samples:
        print(f"\n  CV 阶段分层抽样: {len(X_train)} -> {max_cv_samples} 样本")
        X_cv, y_cv = stratified_sample(X_train, y_train,
                                       max_cv_samples, random_state=random_state)
    else:
        X_cv, y_cv = X_train, y_train

    # ── 生成 k-fold 索引 ──
    folds = stratified_kfold_indices(y_cv, k=k, random_state=random_state)
    print(f"\n=== SVM 交叉验证 (k={k}, {len(param_grid)} 参数组合) ===")
    print(f"  CV 数据: {len(X_cv)} 样本 "
          f"(+1:{int(np.sum(y_cv==1))}, -1:{int(np.sum(y_cv==-1))})")

    cv_results = []
    best_mean_auprc = -1.0
    best_params     = None

    for combo_idx, params in enumerate(param_grid):
        fold_auprcs = []

        for fold_i, (tr_idx, val_idx) in enumerate(folds):
            X_tr  = X_cv[tr_idx];  y_tr  = y_cv[tr_idx]
            X_val = X_cv[val_idx]; y_val = y_cv[val_idx]

            # 训练 SVM
            svm = SVM_SMO(
                C=params.get("C", 1.0),
                kernel=params.get("kernel", "rbf"),
                gamma=params.get("gamma", 0.1),
                degree=params.get("degree", 3),
                tol=1e-3,
                max_passes=smo_max_passes,
                max_iter=30,
                class_weight="balanced",
                random_state=random_state,
            )
            svm.fit(X_tr, y_tr)

            # 在验证集上评估
            scores = svm.decision_function(X_val)
            fold_auprc = auprc(y_val, scores)
            fold_auprcs.append(fold_auprc)

        mean_auprc = float(np.mean(fold_auprcs))
        std_auprc  = float(np.std(fold_auprcs))

        entry = {
            "combo_idx": combo_idx,
            "params":    dict(params),
            **{f"fold_{i}_auprc": round(v, 5) for i, v in enumerate(fold_auprcs)},
            "mean_auprc": round(mean_auprc, 5),
            "std_auprc":  round(std_auprc, 5),
        }
        cv_results.append(entry)

        if verbose:
            fold_str = "  ".join([f"f{i}={v:.4f}" for i, v in enumerate(fold_auprcs)])
            print(f"  [{combo_idx+1:2d}/{len(param_grid)}] {params}")
            print(f"    {fold_str}  mean={mean_auprc:.4f}±{std_auprc:.4f}")

        if mean_auprc > best_mean_auprc:
            best_mean_auprc = mean_auprc
            best_params     = dict(params)

    print(f"\n最佳参数: {best_params}  平均 AUPRC={best_mean_auprc:.4f}")

    # ── 保存结果 ──
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 保存为 CSV
        csv_path = out_dir / "svm_cv_results.csv"
        _save_cv_results_csv(cv_results, csv_path, k)

        # 保存为 JSON
        json_path = out_dir / "svm_cv_results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(cv_results, f, ensure_ascii=False, indent=2)

        print(f"  CV 结果已保存: {csv_path}")

    return best_params, cv_results


def _save_cv_results_csv(cv_results: list, csv_path: Path, k: int):
    """将 CV 结果保存为 CSV 文件。"""
    if not cv_results:
        return
    fieldnames = (["combo_idx", "kernel", "C", "gamma", "degree"] +
                  [f"fold_{i}_auprc" for i in range(k)] +
                  ["mean_auprc", "std_auprc"])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in cv_results:
            flat = {
                "combo_idx": row["combo_idx"],
                "kernel":    row["params"].get("kernel", ""),
                "C":         row["params"].get("C", ""),
                "gamma":     row["params"].get("gamma", ""),
                "degree":    row["params"].get("degree", ""),
                "mean_auprc": row["mean_auprc"],
                "std_auprc":  row["std_auprc"],
            }
            for i in range(k):
                flat[f"fold_{i}_auprc"] = row.get(f"fold_{i}_auprc", "")
            writer.writerow(flat)


# ──────────────────────── RF OOB 结果保存 ────────────────────────

def save_rf_oob_results(results_list: list, output_dir: str):
    """保存 RF OOB 模型选择结果到 CSV 和 JSON。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = out_dir / "rf_oob_results.csv"
    fieldnames = ["idx", "n_estimators", "max_depth", "max_features",
                  "min_samples_split", "oob_error"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for i, entry in enumerate(results_list):
            row = {
                "idx": i,
                "n_estimators":      entry["params"].get("n_estimators", ""),
                "max_depth":         entry["params"].get("max_depth", ""),
                "max_features":      entry["params"].get("max_features", ""),
                "min_samples_split": entry["params"].get("min_samples_split", ""),
                "oob_error":         entry.get("oob_error", ""),
            }
            writer.writerow(row)

    # JSON
    json_path = out_dir / "rf_oob_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_list, f, ensure_ascii=False, indent=2)

    print(f"  RF OOB 结果已保存: {csv_path}")
