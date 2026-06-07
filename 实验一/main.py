"""
实验一：路面情况与驾驶风格识别
完成两个任务：
  A. 使用 Softmax 逻辑回归推测路面情况（多分类）
  B. 使用高斯概率生成模型推测驾驶风格是否为 AggressiveStyle（二分类）
运行方式：
  python main.py
  python main.py --data_dir dataset --out_dir outputs
输出：
  outputs/figures/  — 损失曲线、混淆矩阵、指标柱状图
  outputs/results/  — metrics.json, summary.txt
"""

import sys
import json
import argparse
import time
import shutil
import numpy as np
from pathlib import Path

# 将 src/ 加入搜索路径
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "src"))

from data_utils import load_and_prepare
from models import SoftmaxLogisticRegression, GaussianGenerativeClassifier
from metrics import macro_precision_recall_f1, binary_metrics, print_metrics
from visualization import plot_loss_curve, plot_confusion_matrix, plot_metrics_bar


def parse_args():
    parser = argparse.ArgumentParser(description="机器学习实验一：路面情况与驾驶风格识别")
    parser.add_argument(
        "--data_dir",
        default="dataset",
        help="数据集目录（相对于脚本所在目录），默认: dataset",
    )
    parser.add_argument(
        "--out_dir",
        default="outputs",
        help="输出目录（相对于脚本所在目录），默认: outputs",
    )
    parser.add_argument(
        "--logreg_epochs",
        type=int,
        default=500,
        help="任务 A 的逻辑回归训练轮数，默认: 500",
    )
    parser.add_argument(
        "--clean_output",
        action="store_true",
        help="运行前删除当前实验目录下的目标输出目录后重建",
    )
    return parser.parse_args()


def make_dirs(out_dir: Path):
    """创建输出目录。"""
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)


def clean_output_dir(out_dir: Path):
    """仅允许删除当前实验目录下的输出目录。"""
    resolved_script_dir = SCRIPT_DIR.resolve()
    resolved_out_dir = out_dir.resolve()
    try:
        resolved_out_dir.relative_to(resolved_script_dir)
    except ValueError as exc:
        raise ValueError(f"拒绝删除实验目录外的路径: {resolved_out_dir}") from exc

    if resolved_out_dir.exists():
        shutil.rmtree(resolved_out_dir)
        print(f"[INFO] 已清理旧输出目录: {resolved_out_dir}")


def task_a_logistic_regression(data: dict, out_dir: Path, logreg_epochs: int) -> dict:
    """
    任务 A：Softmax 逻辑回归推测路面情况。

    返回评估结果 dict。
    """
    print("\n" + "=" * 60)
    print("  任务 A：Softmax 逻辑回归 — 路面情况识别")
    print("=" * 60)

    X_train = data["X_train"]
    X_val   = data["X_val"]
    X_test  = data["X_test"]
    y_train = data["y_road_train"]
    y_val   = data["y_road_val"]
    y_test  = data["y_road_test"]
    label_map = data["road_label_map"]

    # 类别名称（按整数标签排序）
    class_names = [k for k, v in sorted(label_map.items(), key=lambda x: x[1])]
    n_classes = len(class_names)

    print(f"\n路面情况类别 ({n_classes} 类): {class_names}")
    print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")

    # 训练模型
    model = SoftmaxLogisticRegression(
        learning_rate=0.05,
        epochs=logreg_epochs,
        batch_size=256,
        lambda_l2=1e-3,
        early_stopping_patience=30,
        random_seed=42,
        verbose=True,
        verbose_interval=50,
    )
    t0 = time.time()
    model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    print(f"[INFO] 训练耗时: {time.time() - t0:.1f}s")

    # 评估（在测试集上）
    y_pred_test = model.predict(X_test)
    result = macro_precision_recall_f1(y_test, y_pred_test, n_classes=n_classes)
    print_metrics("任务 A — 测试集", result, class_names=class_names)

    # 同时报告验证集
    y_pred_val = model.predict(X_val)
    result_val = macro_precision_recall_f1(y_val, y_pred_val, n_classes=n_classes)
    print_metrics("任务 A — 验证集", result_val, class_names=class_names)

    # ── 可视化 ─────────────────────────────────────────────────────────────
    plot_loss_curve(
        model.train_losses, model.val_losses,
        title="Task A: Softmax LR Training Loss (Road Surface)",
        save_path=out_dir / "figures" / "taskA_loss_curve.png",
    )
    plot_confusion_matrix(
        result["confusion_matrix"],
        class_names=class_names,
        title="Task A: Confusion Matrix — Road Surface (Test)",
        save_path=out_dir / "figures" / "taskA_confusion_matrix.png",
        normalize=True,
    )
    plot_metrics_bar(
        {
            "Accuracy":      result["accuracy"],
            "Macro-P":       result["macro_precision"],
            "Macro-R":       result["macro_recall"],
            "Macro-F1":      result["macro_f1"],
        },
        title="Task A: Road Surface Classification Metrics (Test)",
        save_path=out_dir / "figures" / "taskA_metrics_bar.png",
        color="steelblue",
    )

    return {
        "test": {
            "accuracy":       result["accuracy"],
            "macro_precision": result["macro_precision"],
            "macro_recall":    result["macro_recall"],
            "macro_f1":        result["macro_f1"],
            "per_class_precision": result["per_class_precision"].tolist(),
            "per_class_recall":    result["per_class_recall"].tolist(),
            "per_class_f1":        result["per_class_f1"].tolist(),
            "confusion_matrix":    result["confusion_matrix"].tolist(),
            "class_names":         class_names,
        },
        "val": {
            "accuracy":       result_val["accuracy"],
            "macro_precision": result_val["macro_precision"],
            "macro_recall":    result_val["macro_recall"],
            "macro_f1":        result_val["macro_f1"],
        },
        "n_epochs_trained": len(model.train_losses),
        "train_loss_history": model.train_losses,
        "val_loss_history": model.val_losses,
    }


def task_b_gaussian_generative(data: dict, out_dir: Path) -> dict:
    """
    任务 B：高斯概率生成模型推测是否为 AggressiveStyle（二分类）。

    返回评估结果 dict。
    """
    print("\n" + "=" * 60)
    print("  任务 B：高斯概率生成模型 — 驾驶风格识别")
    print("=" * 60)

    X_train = data["X_train"]
    X_val   = data["X_val"]
    X_test  = data["X_test"]
    y_train = data["y_style_train"]
    y_val   = data["y_style_val"]
    y_test  = data["y_style_test"]

    class_names = ["Other", "AggressiveStyle"]

    print(f"\n驾驶风格二分类: {class_names}")
    print(f"训练集分布: AggressiveStyle={int((y_train==1).sum())}, Other={int((y_train==0).sum())}")
    print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")

    # 训练模型
    model = GaussianGenerativeClassifier(
        shared_covariance=True,    # 共享协方差（LDA 风格）
        epsilon=1e-3,
    )
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"[INFO] 训练耗时: {time.time() - t0:.1f}s")

    # 评估（测试集）
    print("[INFO] 开始预测测试集（高斯模型逐样本计算，可能需要一些时间）...")
    t0 = time.time()
    y_pred_test = model.predict(X_test)
    print(f"[INFO] 预测耗时: {time.time() - t0:.1f}s")
    result = binary_metrics(y_test, y_pred_test, pos_label=1)
    print_metrics("任务 B — 测试集 (AggressiveStyle=正类)", result, class_names=class_names)

    # 评估（验证集）
    print("[INFO] 开始预测验证集...")
    y_pred_val = model.predict(X_val)
    result_val = binary_metrics(y_val, y_pred_val, pos_label=1)
    print_metrics("任务 B — 验证集 (AggressiveStyle=正类)", result_val, class_names=class_names)

    # ── 可视化 ─────────────────────────────────────────────────────────────
    plot_confusion_matrix(
        result["confusion_matrix"],
        class_names=class_names,
        title="Task B: Confusion Matrix — Driving Style (Test)",
        save_path=out_dir / "figures" / "taskB_confusion_matrix.png",
        normalize=True,
    )
    plot_metrics_bar(
        {
            "Accuracy":  result["accuracy"],
            "Precision": result["precision"],
            "Recall":    result["recall"],
            "F1":        result["f1"],
        },
        title="Task B: Driving Style (AggressiveStyle) Metrics (Test)",
        save_path=out_dir / "figures" / "taskB_metrics_bar.png",
        color="tomato",
    )

    return {
        "test": {
            "accuracy":         result["accuracy"],
            "precision":        result["precision"],
            "recall":           result["recall"],
            "f1":               result["f1"],
            "TP": result["TP"], "FP": result["FP"],
            "FN": result["FN"], "TN": result["TN"],
            "confusion_matrix": result["confusion_matrix"].tolist(),
            "class_names":      class_names,
        },
        "val": {
            "accuracy":  result_val["accuracy"],
            "precision": result_val["precision"],
            "recall":    result_val["recall"],
            "f1":        result_val["f1"],
        },
    }


def main():
    args = parse_args()

    # 路径解析（相对于脚本所在目录）
    data_dir = SCRIPT_DIR / args.data_dir
    out_dir  = SCRIPT_DIR / args.out_dir

    print(f"[INFO] 数据目录: {data_dir}")
    print(f"[INFO] 输出目录: {out_dir}")
    print(f"[INFO] Python 解释器: {sys.executable}")
    if args.clean_output:
        clean_output_dir(out_dir)
    make_dirs(out_dir)

    # ── 数据加载与预处理 ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  数据加载与预处理")
    print("=" * 60)
    data = load_and_prepare(
        data_dir,
        train_ratio=0.70,
        val_ratio=0.15,
        random_seed=42,
    )

    # 数据完整性检查
    X_tr = data["X_train"]
    nan_counts = np.isnan(X_tr).sum(axis=0)
    if nan_counts.sum() > 0:
        print(f"[WARN] 训练集仍含 NaN，各特征 NaN 数: {nan_counts}")
        # 强制用 0 填充剩余 NaN
        for split in ["X_train", "X_val", "X_test"]:
            data[split] = np.nan_to_num(data[split], nan=0.0)
        print("[INFO] 已用 0 替换剩余 NaN 值")
    else:
        print(f"[INFO] 训练集无 NaN，数据质量良好")

    # ── 任务 A ────────────────────────────────────────────────────────────
    result_a = task_a_logistic_regression(data, out_dir, logreg_epochs=args.logreg_epochs)

    # ── 任务 B ────────────────────────────────────────────────────────────
    result_b = task_b_gaussian_generative(data, out_dir)

    # ── 保存结果 ──────────────────────────────────────────────────────────
    metrics_output = {
        "runtime": {
            "python_executable": sys.executable,
            "python_prefix": sys.prefix,
            "script": str(Path(__file__).resolve()),
            "argv": sys.argv,
            "data_dir": str(data_dir.resolve()),
            "out_dir": str(out_dir.resolve()),
            "logreg_epochs": args.logreg_epochs,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "task_A_road_surface": result_a,
        "task_B_driving_style": result_b,
        "data_stats": data["stats"],
        "road_label_map": data["road_label_map"],
        "style_label_map": data["style_label_map"],
        "feature_cols": data["feature_cols"],
    }

    metrics_json_path = out_dir / "results" / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_output, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] 详细指标已保存: {metrics_json_path}")

    # summary.txt
    summary_path = out_dir / "results" / "summary.txt"
    a_test = result_a["test"]
    b_test = result_b["test"]
    summary_lines = [
        "=" * 55,
        "  实验一 - 实验结果摘要",
        "=" * 55,
        "",
        "【任务 A：逻辑回归 — 路面情况识别（测试集）】",
        f"  Accuracy      : {a_test['accuracy']:.4f}",
        f"  Macro-Precision: {a_test['macro_precision']:.4f}",
        f"  Macro-Recall  : {a_test['macro_recall']:.4f}",
        f"  Macro-F1      : {a_test['macro_f1']:.4f}",
        f"  训练轮数      : {result_a['n_epochs_trained']}",
        "",
        "  Per-class F1:",
    ]
    for name, f1 in zip(a_test["class_names"], a_test["per_class_f1"]):
        summary_lines.append(f"    {name}: {f1:.4f}")

    summary_lines += [
        "",
        "【任务 B：高斯生成模型 — AggressiveStyle 识别（测试集）】",
        f"  Accuracy  : {b_test['accuracy']:.4f}",
        f"  Precision : {b_test['precision']:.4f}",
        f"  Recall    : {b_test['recall']:.4f}",
        f"  F1        : {b_test['f1']:.4f}",
        f"  TP={b_test['TP']}, FP={b_test['FP']}, FN={b_test['FN']}, TN={b_test['TN']}",
        "",
        "【数据集统计】",
        f"  总样本数  : {data['stats']['total_samples']}",
        f"  特征数    : {data['stats']['n_features']}",
        f"  训练/验证/测试: {data['stats']['train_size']}/{data['stats']['val_size']}/{data['stats']['test_size']}",
        f"  Python    : {sys.executable}",
        f"  训练轮数参数: {args.logreg_epochs}",
        "",
        "【输出文件】",
        "  figures/taskA_loss_curve.png",
        "  figures/taskA_confusion_matrix.png",
        "  figures/taskA_metrics_bar.png",
        "  figures/taskB_confusion_matrix.png",
        "  figures/taskB_metrics_bar.png",
        "  results/metrics.json",
        "  results/summary.txt",
        "  models/ (本实验未保存模型文件)",
        "=" * 55,
    ]

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))
    print(f"[INFO] 结果摘要已保存: {summary_path}")

    # 控制台摘要
    print("\n" + "\n".join(summary_lines))


if __name__ == "__main__":
    main()
