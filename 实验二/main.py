"""
使用 SVM（SMO 算法）预测银行客户是否办理定期存款业务。

运行方式：
    python main.py
    python main.py --data_dir dataset --out_dir outputs --max_train_samples 3000

完整流程：
    A. 数据加载与预处理
    B. 正负样本比例统计
    C. SVM SMO 交叉验证模型选择
    D. 使用最佳参数训练最终 SVM 模型
    E. 测试集评估 SVM
    F. RF OOB 模型选择
    G. 测试集评估 RF
    H. 保存结果与图表
"""

import argparse
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

# ── 将 work/2 加入 sys.path，使 src 包可导入 ──
_BASE_DIR = Path(__file__).resolve().parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

from src.data_utils      import preprocess_dataset, stratified_sample
from src.svm_smo         import SVM_SMO
from src.random_forest   import RandomForestFromScratch, rf_oob_model_selection
from src.metrics         import (compute_all_metrics, auprc,
                                  precision_recall_curve)
from src.model_selection import (svm_grid_search, save_rf_oob_results)
from src.visualization   import (plot_pr_curve, plot_confusion_matrix,
                                  plot_svm_cv_results, plot_rf_oob_results,
                                  plot_metrics_comparison, plot_training_curve)


# ──────────────────────── 参数解析 ────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="实验二：使用 SVM 预测客户是否办理定期存款业务"
    )
    parser.add_argument("--data_dir",          default="dataset",
                        help="数据集目录（相对于脚本位置）")
    parser.add_argument("--out_dir",           default="outputs",
                        help="输出目录")
    parser.add_argument("--max_train_samples", type=int, default=3000,
                        help="SVM 训练集最大样本数（分层抽样，0 表示不限）")
    parser.add_argument("--max_cv_samples",    type=int, default=1500,
                        help="CV 阶段最大样本数")
    parser.add_argument("--k_folds",           type=int, default=5,
                        help="交叉验证折数")
    parser.add_argument("--smo_max_passes",    type=int, default=5,
                        help="最终 SVM 训练的 SMO max_passes")
    parser.add_argument("--smo_cv_passes",     type=int, default=3,
                        help="CV 阶段的 SMO max_passes（较小以加速）")
    parser.add_argument("--random_state",      type=int, default=42)
    parser.add_argument("--rf_n_estimators",   type=int, default=30,
                        help="RF OOB 选择阶段的树数量上限")
    parser.add_argument("--rf_max_samples",    type=int, default=5000,
                        help="RF 训练阶段最大样本数（分层抽样）")
    parser.add_argument("--quick_test",        action="store_true",
                        help="启用快速验证模式，自动缩小采样规模和参数搜索范围")
    parser.add_argument("--clean_output",      action="store_true",
                        help="运行前删除当前实验目录下的目标输出目录后重建")
    return parser.parse_args()


def clean_output_dir(out_dir: Path):
    """仅允许删除当前实验目录下的输出目录。"""
    resolved_base_dir = _BASE_DIR.resolve()
    resolved_out_dir = out_dir.resolve()
    try:
        resolved_out_dir.relative_to(resolved_base_dir)
    except ValueError as exc:
        raise ValueError(f"拒绝删除实验目录外的路径: {resolved_out_dir}") from exc

    if resolved_out_dir.exists():
        shutil.rmtree(resolved_out_dir)
        print(f"[INFO] 已清理旧输出目录: {resolved_out_dir}")


def build_svm_param_grid(quick_test: bool) -> list[dict]:
    """根据是否 quick test 构建 SVM 参数网格。"""
    if quick_test:
        return [
            {"kernel": "linear", "C": 1.0},
            {"kernel": "rbf", "C": 1.0, "gamma": 0.01},
            {"kernel": "rbf", "C": 10.0, "gamma": 0.1},
            {"kernel": "poly", "C": 1.0, "gamma": 0.01, "degree": 2},
        ]
    return [
        {"kernel": "linear", "C": 0.1},
        {"kernel": "linear", "C": 1.0},
        {"kernel": "linear", "C": 10.0},
        {"kernel": "rbf", "C": 0.1,  "gamma": 0.01},
        {"kernel": "rbf", "C": 0.1,  "gamma": 0.1},
        {"kernel": "rbf", "C": 1.0,  "gamma": 0.01},
        {"kernel": "rbf", "C": 1.0,  "gamma": 0.1},
        {"kernel": "rbf", "C": 10.0, "gamma": 0.01},
        {"kernel": "rbf", "C": 10.0, "gamma": 0.1},
        {"kernel": "poly", "C": 0.1,  "gamma": 0.01, "degree": 2},
        {"kernel": "poly", "C": 1.0,  "gamma": 0.01, "degree": 2},
        {"kernel": "poly", "C": 1.0,  "gamma": 0.01, "degree": 3},
        {"kernel": "poly", "C": 10.0, "gamma": 0.01, "degree": 2},
    ]


def build_rf_param_grid(max_n_estimators: int, quick_test: bool) -> list[dict]:
    """根据是否 quick test 和树数上限构建 RF 参数网格。"""
    base_grid = [
        {"n_estimators": 10,  "max_depth": 5,    "max_features": "sqrt", "min_samples_split": 4},
        {"n_estimators": 30,  "max_depth": 5,    "max_features": "sqrt", "min_samples_split": 4},
        {"n_estimators": 50,  "max_depth": 5,    "max_features": "sqrt", "min_samples_split": 4},
        {"n_estimators": 30,  "max_depth": 8,    "max_features": "sqrt", "min_samples_split": 4},
        {"n_estimators": 30,  "max_depth": None, "max_features": "sqrt", "min_samples_split": 8},
        {"n_estimators": 30,  "max_depth": 5,    "max_features": "log2", "min_samples_split": 4},
        {"n_estimators": 50,  "max_depth": 8,    "max_features": "sqrt", "min_samples_split": 4},
        {"n_estimators": 50,  "max_depth": None, "max_features": "sqrt", "min_samples_split": 8},
    ]
    filtered_grid = [params for params in base_grid if params["n_estimators"] <= max_n_estimators]
    if quick_test:
        return filtered_grid[:3]
    return filtered_grid


# ──────────────────────── 辅助：保存 metrics ────────────────────────

def save_metrics_json(svm_metrics: dict, rf_metrics: dict,
                       best_svm_params: dict, best_rf_params: dict,
                       data_info: dict, runtime_info: dict, out_dir: Path):
    """将所有评估指标保存为 JSON 文件。"""
    result = {
        "runtime": runtime_info,
        "data_info": data_info,
        "svm": {
            "best_params":  best_svm_params,
            "test_metrics": svm_metrics,
        },
        "rf": {
            "best_params":  best_rf_params,
            "test_metrics": rf_metrics,
        },
    }
    out_path = out_dir / "results" / "metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n  评估指标已保存: {out_path}")
    return result


def save_summary_txt(svm_metrics: dict, rf_metrics: dict,
                     best_svm_params: dict, best_rf_params: dict,
                     best_oob: float, runtime_info: dict, data_info: dict,
                     out_dir: Path):
    """保存可读性摘要，便于 README 引用。"""
    lines = [
        "=" * 60,
        "实验二 - 正式运行结果摘要",
        "=" * 60,
        "",
        "【运行环境】",
        f"Python: {runtime_info['python_executable']}",
        f"Prefix: {runtime_info['python_prefix']}",
        f"命令: {' '.join(runtime_info['argv'])}",
        f"时间: {runtime_info['timestamp']}",
        "",
        "【数据集】",
        f"文件: {data_info['data_file']}",
        f"原始样本数: {data_info['original_size']}",
        f"去重后样本数: {data_info['deduplicated_size']}",
        f"训练/测试样本数: {data_info['n_train_total']}/{data_info['n_test']}",
        f"SVM 训练样本数: {data_info['n_train_svm']}",
        f"RF 训练样本数: {data_info['n_train_rf']}",
        "",
        "【SVM】",
        f"最佳参数: {best_svm_params}",
        f"AUPRC: {svm_metrics['auprc']:.4f}",
        f"Accuracy: {svm_metrics['accuracy']:.4f}",
        f"Precision: {svm_metrics['precision']:.4f}",
        f"Recall: {svm_metrics['recall']:.4f}",
        f"F1: {svm_metrics['f1']:.4f}",
        f"阈值: {svm_metrics['decision_threshold']:.4f}",
        "",
        "【Random Forest】",
        f"最佳参数: {best_rf_params}",
        f"最佳 OOB error: {best_oob:.4f}",
        f"AUPRC: {rf_metrics['auprc']:.4f}",
        f"Accuracy: {rf_metrics['accuracy']:.4f}",
        f"Precision: {rf_metrics['precision']:.4f}",
        f"Recall: {rf_metrics['recall']:.4f}",
        f"F1: {rf_metrics['f1']:.4f}",
        "",
        "【输出文件】",
        "results/metrics.json",
        "results/summary.txt",
        "results/svm_cv_results.csv",
        "results/svm_cv_results.json",
        "results/rf_oob_results.csv",
        "results/rf_oob_results.json",
        "figures/pr_curve_svm.png",
        "figures/pr_curve_rf.png",
        "figures/confusion_matrix_svm.png",
        "figures/confusion_matrix_rf.png",
        "figures/svm_cv_comparison.png",
        "figures/rf_oob_comparison.png",
        "figures/metrics_comparison.png",
        "figures/training_curve_svm.png",
        "models/best_svm.pkl",
        "models/best_rf.pkl",
        "models/model_metadata.json",
        "=" * 60,
    ]
    out_path = out_dir / "results" / "summary.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  结果摘要已保存: {out_path}")


def save_model_artifacts(best_svm: SVM_SMO, final_rf: RandomForestFromScratch,
                         best_svm_params: dict, best_rf_params: dict,
                         runtime_info: dict, out_dir: Path):
    """保存最佳 SVM 和 RF 模型。"""
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    svm_path = models_dir / "best_svm.pkl"
    rf_path = models_dir / "best_rf.pkl"
    metadata_path = models_dir / "model_metadata.json"

    with open(svm_path, "wb") as f:
        pickle.dump(best_svm, f)
    with open(rf_path, "wb") as f:
        pickle.dump(final_rf, f)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "python_executable": runtime_info["python_executable"],
                "timestamp": runtime_info["timestamp"],
                "svm_params": best_svm_params,
                "rf_params": best_rf_params,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"  模型已保存: {svm_path}")
    print(f"  模型已保存: {rf_path}")
    print(f"  模型元信息已保存: {metadata_path}")


# ──────────────────────── 主函数 ────────────────────────

def _find_best_threshold(X_ref: np.ndarray, y_ref: np.ndarray,
                          scores_ref: np.ndarray) -> float:
    """
    在参考集（训练集）上遍历候选阈值，选择使 F1 最大的阈值。
    类别不平衡时，SVM 决策分数的零点（b=0）通常不是最优阈值。
    """
    from src.metrics import f1_score as _f1
    sorted_scores = np.sort(np.unique(scores_ref))
    # 采样候选阈值（避免计算量过大）
    if len(sorted_scores) > 200:
        idxs = np.linspace(0, len(sorted_scores)-1, 200, dtype=int)
        candidates = sorted_scores[idxs]
    else:
        candidates = sorted_scores

    best_f1    = -1.0
    best_thresh = 0.0
    for t in candidates:
        preds = np.where(scores_ref >= t, 1, -1).astype(float)
        f = _f1(y_ref, preds)
        if f > best_f1:
            best_f1    = f
            best_thresh = float(t)
    return best_thresh


def main():
    args = parse_args()
    t_start = time.time()

    # ── 路径设置 ──
    base_dir  = _BASE_DIR
    data_dir  = base_dir / args.data_dir
    out_dir   = base_dir / args.out_dir
    fig_dir   = out_dir / "figures"
    res_dir   = out_dir / "results"

    if args.quick_test:
        args.max_train_samples = min(args.max_train_samples, 1200) if args.max_train_samples > 0 else 1200
        args.max_cv_samples = min(args.max_cv_samples, 600)
        args.k_folds = min(args.k_folds, 3)
        args.smo_max_passes = min(args.smo_max_passes, 2)
        args.smo_cv_passes = min(args.smo_cv_passes, 1)
        args.rf_n_estimators = min(args.rf_n_estimators, 10)
        args.rf_max_samples = min(args.rf_max_samples, 1500)

    if args.clean_output:
        clean_output_dir(out_dir)

    for d in [out_dir, fig_dir, res_dir, out_dir / "models"]:
        d.mkdir(parents=True, exist_ok=True)

    rng = args.random_state

    print("=" * 60)
    print("  实验二：SVM 预测定期存款业务（SMO + OOB RF）")
    print("=" * 60)
    print(f"[INFO] Python 解释器: {sys.executable}")
    print(f"[INFO] 输出目录: {out_dir}")

    # ──────────────────────── A. 数据加载与预处理 ────────────────────────
    print("\n>>> A. 数据加载与预处理")
    data = preprocess_dataset(
        data_dir=str(data_dir),
        test_size=0.2,
        random_state=rng,
    )

    X_train_full = data["X_train"]
    X_test       = data["X_test"]
    y_train_full = data["y_train"]
    y_test       = data["y_test"]

    # ──────────────────────── B. 样本不平衡统计 ────────────────────────
    print("\n>>> B. 正负样本统计")
    cc     = data["class_counts"]
    n_pos  = cc["pos"]
    n_neg  = cc["neg"]
    n_tot  = n_pos + n_neg
    pos_ratio   = n_pos / n_tot
    baseline_ap = pos_ratio  # 随机分类器的 AUPRC 基线

    print(f"  正类（办理）: {n_pos}  ({100*pos_ratio:.1f}%)")
    print(f"  负类（未办）: {n_neg}  ({100*(1-pos_ratio):.1f}%)")
    print(f"  不平衡比: {n_neg/n_pos:.1f}:1")
    print(f"  为何使用 AUPRC 而非 Accuracy：")
    print(f"    若直接预测所有样本为负类，accuracy ≈ {100*(1-pos_ratio):.1f}%，")
    print(f"    但 precision/recall for pos class = 0；AUPRC 基线 ≈ {baseline_ap:.3f}，")
    print(f"    能真实反映模型在正类（少数类）上的预测能力。")

    # ──────────────────────── C. SVM 参数网格 & 交叉验证 ────────────────────────
    print("\n>>> C. SVM 交叉验证模型选择（AUPRC）")

    # 参数网格：线性核 + RBF 核 + 多项式核
    svm_param_grid = build_svm_param_grid(args.quick_test)

    best_svm_params, cv_results = svm_grid_search(
        X_train=X_train_full,
        y_train=y_train_full,
        param_grid=svm_param_grid,
        k=args.k_folds,
        max_cv_samples=args.max_cv_samples,
        random_state=rng,
        smo_max_passes=args.smo_cv_passes,
        output_dir=str(res_dir),
        verbose=True,
    )

    # ──────────────────────── D. 最佳 SVM 最终训练 ────────────────────────
    print("\n>>> D. 使用最佳参数训练最终 SVM 模型")

    # 分层抽样训练集
    if args.max_train_samples > 0 and len(X_train_full) > args.max_train_samples:
        print(f"  SVM 训练集分层抽样: {len(X_train_full)} -> {args.max_train_samples}")
        X_svm, y_svm = stratified_sample(
            X_train_full, y_train_full,
            n_samples=args.max_train_samples,
            random_state=rng,
        )
    else:
        X_svm, y_svm = X_train_full, y_train_full

    print(f"  最佳参数: {best_svm_params}")
    print(f"  训练规模: {X_svm.shape}")

    best_svm = SVM_SMO(
        C=best_svm_params.get("C", 1.0),
        kernel=best_svm_params.get("kernel", "rbf"),
        gamma=best_svm_params.get("gamma", 0.1),
        degree=best_svm_params.get("degree", 3),
        tol=1e-3,
        max_passes=args.smo_max_passes,
        max_iter=60,
        class_weight="balanced",
        random_state=rng,
    )

    t_svm_start = time.time()
    best_svm.fit(X_svm, y_svm)
    t_svm = time.time() - t_svm_start
    print(f"  SVM 训练耗时: {t_svm:.1f}s")

    # ──────────────────────── E. SVM 测试集评估 ────────────────────────
    print("\n>>> E. SVM 测试集评估")
    svm_scores = best_svm.decision_function(X_test)

    # ── 阈值校准：在训练集上寻找使 F1 最大的决策阈值 ──
    # 这是处理类别不平衡时的标准操作（阈值 ≠ 0）
    # 用训练集得分确定阈值，避免使用测试集（防止数据泄露）
    svm_train_scores = best_svm.decision_function(X_svm)
    best_thresh = _find_best_threshold(X_svm, y_svm, svm_train_scores)
    print(f"  最优决策阈值（F1 最大化）: {best_thresh:.4f}  "
          f"（原始阈值=0.0，类别不平衡导致需要校准）")

    svm_preds  = np.where(svm_scores >= best_thresh, 1, -1).astype(float)
    svm_metrics = compute_all_metrics(y_test, svm_preds, svm_scores)
    svm_metrics["decision_threshold"] = float(best_thresh)

    print(f"  AUPRC    : {svm_metrics['auprc']:.4f}")
    print(f"  Accuracy : {svm_metrics['accuracy']:.4f}")
    print(f"  Precision: {svm_metrics['precision']:.4f}")
    print(f"  Recall   : {svm_metrics['recall']:.4f}")
    print(f"  F1       : {svm_metrics['f1']:.4f}")
    cm_svm = np.array(svm_metrics["confusion_matrix"])
    print(f"  Confusion Matrix:\n    [[TN={svm_metrics['TN']}, FP={svm_metrics['FP']}],\n"
          f"     [FN={svm_metrics['FN']}, TP={svm_metrics['TP']}]]")

    # SVM PR 曲线
    prec_svm, rec_svm, _ = precision_recall_curve(y_test, svm_scores)
    plot_pr_curve(
        prec_svm, rec_svm, svm_metrics["auprc"],
        title="SVM (SMO) — Precision-Recall Curve",
        save_path=str(fig_dir / "pr_curve_svm.png"),
        baseline=baseline_ap,
    )

    # SVM 混淆矩阵
    plot_confusion_matrix(
        cm_svm,
        title="SVM (SMO) — Confusion Matrix",
        save_path=str(fig_dir / "confusion_matrix_svm.png"),
    )

    # SVM 训练收敛曲线
    if best_svm.iter_changes_:
        plot_training_curve(
            best_svm.iter_changes_,
            save_path=str(fig_dir / "training_curve_svm.png"),
        )

    # ──────────────────────── F. RF OOB 模型选择 ────────────────────────
    print("\n>>> F. 随机森林 OOB 模型选择")

    # 对 RF 也使用适当规模的训练集（RF 比 SVM 快很多，可用更多数据）
    rf_max_samples = min(args.rf_max_samples, len(X_train_full))
    if len(X_train_full) > rf_max_samples:
        print(f"  RF 训练集分层抽样: {len(X_train_full)} -> {rf_max_samples}")
        X_rf, y_rf = stratified_sample(
            X_train_full, y_train_full,
            n_samples=rf_max_samples,
            random_state=rng,
        )
    else:
        X_rf, y_rf = X_train_full, y_train_full

    rf_param_grid = build_rf_param_grid(args.rf_n_estimators, args.quick_test)

    t_rf_start = time.time()
    best_rf_params, best_rf_model, oob_results = rf_oob_model_selection(
        X_rf, y_rf,
        param_grid=rf_param_grid,
        random_state=rng,
        verbose=True,
    )
    t_rf = time.time() - t_rf_start
    print(f"  RF OOB 选择耗时: {t_rf:.1f}s")

    # 保存 OOB 结果
    save_rf_oob_results(oob_results, str(res_dir))

    # ──────────────────────── G. RF 测试集评估 ────────────────────────
    print("\n>>> G. 随机森林测试集评估（最佳 OOB 参数）")

    # 用最佳参数在完整训练集上重新训练
    print(f"  最佳 RF 参数: {best_rf_params}")
    final_rf = RandomForestFromScratch(random_state=rng, **best_rf_params)
    final_rf.fit(X_rf, y_rf)

    rf_proba  = final_rf.predict_proba(X_test)
    rf_preds  = final_rf.predict(X_test)

    rf_metrics = compute_all_metrics(y_test, rf_preds, rf_proba)

    print(f"  AUPRC    : {rf_metrics['auprc']:.4f}")
    print(f"  Accuracy : {rf_metrics['accuracy']:.4f}")
    print(f"  Precision: {rf_metrics['precision']:.4f}")
    print(f"  Recall   : {rf_metrics['recall']:.4f}")
    print(f"  F1       : {rf_metrics['f1']:.4f}")
    cm_rf = np.array(rf_metrics["confusion_matrix"])
    print(f"  Confusion Matrix:\n    [[TN={rf_metrics['TN']}, FP={rf_metrics['FP']}],\n"
          f"     [FN={rf_metrics['FN']}, TP={rf_metrics['TP']}]]")

    # RF PR 曲线
    prec_rf, rec_rf, _ = precision_recall_curve(y_test, rf_proba)
    plot_pr_curve(
        prec_rf, rec_rf, rf_metrics["auprc"],
        title="Random Forest — Precision-Recall Curve",
        save_path=str(fig_dir / "pr_curve_rf.png"),
        baseline=baseline_ap,
    )

    # RF 混淆矩阵
    plot_confusion_matrix(
        cm_rf,
        title="Random Forest — Confusion Matrix",
        save_path=str(fig_dir / "confusion_matrix_rf.png"),
    )

    # ──────────────────────── H. 保存结果与图表 ────────────────────────
    print("\n>>> H. 保存汇总结果与图表")

    # SVM CV 对比图
    plot_svm_cv_results(cv_results, save_path=str(fig_dir / "svm_cv_comparison.png"))

    # RF OOB 对比图
    plot_rf_oob_results(oob_results, save_path=str(fig_dir / "rf_oob_comparison.png"))

    # SVM vs RF 指标对比
    plot_metrics_comparison(
        svm_metrics, rf_metrics,
        save_path=str(fig_dir / "metrics_comparison.png"),
    )

    # 汇总数据信息
    data_info = {
        "data_file":         data["data_file"],
        "original_size":     data["original_size"],
        "deduplicated_size": data["deduplicated_size"],
        "n_features":        data["n_features"],
        "n_numerical":       len(data.get("numerical_cols", [])),
        "n_categorical":     len(data.get("categorical_cols", [])),
        "target_col":        data["target_col"],
        "class_counts":      data["class_counts"],
        "pos_ratio":         round(pos_ratio, 4),
        "imbalance_ratio":   round(n_neg / n_pos, 2),
        "baseline_auprc":    round(baseline_ap, 4),
        "n_train_total":     int(len(X_train_full)),
        "n_train_svm":       int(len(X_svm)),
        "n_train_rf":        int(len(X_rf)),
        "n_test":            int(len(X_test)),
    }

    runtime_info = {
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "script": str(Path(__file__).resolve()),
        "argv": sys.argv,
        "data_dir": str(data_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "quick_test": args.quick_test,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    best_oob = min(r["oob_error"] for r in oob_results)

    full_result = save_metrics_json(
        svm_metrics=svm_metrics,
        rf_metrics=rf_metrics,
        best_svm_params=best_svm_params,
        best_rf_params=best_rf_params,
        data_info=data_info,
        runtime_info=runtime_info,
        out_dir=out_dir,
    )
    save_summary_txt(
        svm_metrics=svm_metrics,
        rf_metrics=rf_metrics,
        best_svm_params=best_svm_params,
        best_rf_params=best_rf_params,
        best_oob=best_oob,
        runtime_info=runtime_info,
        data_info=data_info,
        out_dir=out_dir,
    )
    save_model_artifacts(
        best_svm=best_svm,
        final_rf=final_rf,
        best_svm_params=best_svm_params,
        best_rf_params=best_rf_params,
        runtime_info=runtime_info,
        out_dir=out_dir,
    )

    # ──────────────────────── 总结 ────────────────────────
    t_total = time.time() - t_start
    print("\n" + "=" * 60)
    print("  实验完成！")
    print(f"  总耗时: {t_total:.1f}s")
    print()
    print("  ── SVM 结果 ──")
    print(f"  最佳参数 : {best_svm_params}")
    print(f"  AUPRC    : {svm_metrics['auprc']:.4f}")
    print(f"  Accuracy : {svm_metrics['accuracy']:.4f}")
    print(f"  F1       : {svm_metrics['f1']:.4f}")
    print()
    print("  ── RF 结果 ──")
    print(f"  最佳参数 : {best_rf_params}")
    print(f"  OOB error: {best_oob:.4f}")
    print(f"  AUPRC    : {rf_metrics['auprc']:.4f}")
    print(f"  Accuracy : {rf_metrics['accuracy']:.4f}")
    print(f"  F1       : {rf_metrics['f1']:.4f}")
    print()
    print(f"  输出目录: {out_dir}")
    print(f"  图表: {fig_dir}")
    print(f"  结果: {res_dir}")
    print("=" * 60)

    return full_result


if __name__ == "__main__":
    main()
