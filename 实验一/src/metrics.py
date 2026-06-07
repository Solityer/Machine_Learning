"""
metrics.py
==========
手写评估指标：
  - accuracy
  - precision / recall / F1（支持 macro average）
  - confusion matrix

所有实现均不依赖 sklearn.metrics 的核心接口。
"""

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    准确率 = 预测正确的样本数 / 总样本数。

    公式(11)：Accuracy = Σ_i 1[y_i == ŷ_i] / N
    """
    return float(np.sum(y_true == y_pred) / len(y_true))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int | None = None) -> np.ndarray:
    """
    计算混淆矩阵。

    返回形状 (n_classes, n_classes) 的矩阵，
    其中 cm[i, j] 表示真实类别为 i、预测类别为 j 的样本数量。
    """
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max())) + 1
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def precision_recall_f1_per_class(
    cm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    根据混淆矩阵计算每个类别的 precision、recall、F1。

    公式(12)：Precision_k = TP_k / (TP_k + FP_k)
    公式(13)：Recall_k    = TP_k / (TP_k + FN_k)
    公式(14)：F1_k        = 2 * P_k * R_k / (P_k + R_k)
    """
    n_cls = cm.shape[0]
    precisions = np.zeros(n_cls)
    recalls    = np.zeros(n_cls)
    f1s        = np.zeros(n_cls)

    for k in range(n_cls):
        TP = cm[k, k]
        FP = cm[:, k].sum() - TP   # 该列其他行（预测为 k 但真实不是 k）
        FN = cm[k, :].sum() - TP   # 该行其他列（真实为 k 但预测不是 k）

        p = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        r = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        precisions[k] = p
        recalls[k]    = r
        f1s[k]        = f

    return precisions, recalls, f1s


def macro_precision_recall_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int | None = None,
) -> dict:
    """
    计算 macro-average precision、recall、F1 及每类别指标。

    公式(15)：Macro-P = 1/K Σ_k P_k，Macro-R、Macro-F1 同理
    """
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max())) + 1
    cm = confusion_matrix(y_true, y_pred, n_classes)
    prec, rec, f1 = precision_recall_f1_per_class(cm)

    return {
        "confusion_matrix": cm,
        "per_class_precision": prec,
        "per_class_recall":    rec,
        "per_class_f1":        f1,
        "macro_precision": float(prec.mean()),
        "macro_recall":    float(rec.mean()),
        "macro_f1":        float(f1.mean()),
        "accuracy":        accuracy(y_true, y_pred),
    }


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pos_label: int = 1,
) -> dict:
    """
    二分类评估指标：针对正类（pos_label）计算 precision、recall、F1。

    公式(16)：F1 = 2 * TP / (2*TP + FP + FN)
    """
    TP = int(np.sum((y_pred == pos_label) & (y_true == pos_label)))
    FP = int(np.sum((y_pred == pos_label) & (y_true != pos_label)))
    FN = int(np.sum((y_pred != pos_label) & (y_true == pos_label)))
    TN = int(np.sum((y_pred != pos_label) & (y_true != pos_label)))

    prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    rec  = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc  = (TP + TN) / len(y_true) if len(y_true) > 0 else 0.0

    cm = confusion_matrix(y_true, y_pred, n_classes=2)

    return {
        "confusion_matrix": cm,
        "TP": TP, "FP": FP, "FN": FN, "TN": TN,
        "precision": float(prec),
        "recall":    float(rec),
        "f1":        float(f1),
        "accuracy":  float(acc),
    }


def print_metrics(task_name: str, result: dict, class_names: list[str] | None = None):
    """友好打印评估结果到控制台。"""
    print(f"\n{'='*50}")
    print(f"  {task_name} - 评估结果")
    print(f"{'='*50}")
    print(f"  Accuracy : {result['accuracy']:.4f}")

    if "macro_precision" in result:
        print(f"  Macro-Precision : {result['macro_precision']:.4f}")
        print(f"  Macro-Recall    : {result['macro_recall']:.4f}")
        print(f"  Macro-F1        : {result['macro_f1']:.4f}")
        if class_names:
            print(f"\n  Per-class metrics:")
            for i, name in enumerate(class_names):
                print(
                    f"    [{name}] P={result['per_class_precision'][i]:.4f}"
                    f"  R={result['per_class_recall'][i]:.4f}"
                    f"  F1={result['per_class_f1'][i]:.4f}"
                )
    elif "precision" in result:
        print(f"  Precision (AggressiveStyle) : {result['precision']:.4f}")
        print(f"  Recall    (AggressiveStyle) : {result['recall']:.4f}")
        print(f"  F1        (AggressiveStyle) : {result['f1']:.4f}")
        print(f"  TP={result['TP']}, FP={result['FP']}, FN={result['FN']}, TN={result['TN']}")

    print(f"\n  Confusion Matrix:")
    cm = result["confusion_matrix"]
    if class_names:
        header = "         " + "  ".join(f"{n[:8]:>8}" for n in class_names)
        print(header)
        for i, row in enumerate(cm):
            row_str = "  ".join(f"{v:>8d}" for v in row)
            label = class_names[i][:8] if class_names else str(i)
            print(f"  {label:>8}: {row_str}")
    else:
        for row in cm:
            print("  " + "  ".join(f"{v:>6d}" for v in row))
    print(f"{'='*50}")
