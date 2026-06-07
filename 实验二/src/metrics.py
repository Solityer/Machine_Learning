"""
metrics.py - 自定义评估指标模块

实现了以下指标（不依赖 sklearn.metrics 核心实现）：
- confusion_matrix
- accuracy
- precision
- recall
- f1_score
- precision_recall_curve
- auprc（面积法，梯形积分）

注意：二分类标签为 {-1, +1}，正类为 +1。
"""

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     pos_label: int = 1, neg_label: int = -1) -> np.ndarray:
    """
    计算混淆矩阵。
    返回 2x2 矩阵：
        [[TN, FP],
         [FN, TP]]
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    TP = int(np.sum((y_true == pos_label) & (y_pred == pos_label)))
    TN = int(np.sum((y_true == neg_label) & (y_pred == neg_label)))
    FP = int(np.sum((y_true == neg_label) & (y_pred == pos_label)))
    FN = int(np.sum((y_true == pos_label) & (y_pred == neg_label)))

    return np.array([[TN, FP], [FN, TP]])


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """准确率 = (TP + TN) / Total"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def precision(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    """精确率 = TP / (TP + FP)，对除零情况返回 0.0"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    TP = np.sum((y_true == pos_label) & (y_pred == pos_label))
    FP = np.sum((y_true != pos_label) & (y_pred == pos_label))

    denom = TP + FP
    return float(TP / denom) if denom > 0 else 0.0


def recall(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    """召回率 = TP / (TP + FN)，对除零情况返回 0.0"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    TP = np.sum((y_true == pos_label) & (y_pred == pos_label))
    FN = np.sum((y_true == pos_label) & (y_pred != pos_label))

    denom = TP + FN
    return float(TP / denom) if denom > 0 else 0.0


def f1_score(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    """F1 = 2 * precision * recall / (precision + recall)"""
    p = precision(y_true, y_pred, pos_label)
    r = recall(y_true, y_pred, pos_label)
    denom = p + r
    return float(2 * p * r / denom) if denom > 0 else 0.0


def precision_recall_curve(y_true: np.ndarray, y_scores: np.ndarray,
                            pos_label: int = 1):
    """
    通过对决策分数排序阈值，计算 Precision-Recall 曲线。

    算法：
    1. 按分数从高到低排序
    2. 依次将每个样本设为"预测正类"，计算当前 precision 和 recall
    3. 在曲线末尾添加 (recall=0, precision=1) 作为起始点

    返回：
        precisions (np.ndarray): 每个阈值对应的精确率
        recalls    (np.ndarray): 每个阈值对应的召回率
        thresholds (np.ndarray): 对应阈值（长度比 precisions 少1）
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores, dtype=np.float64)

    # 按分数降序排列
    sorted_idx = np.argsort(y_scores)[::-1]
    y_sorted = y_true[sorted_idx]
    thresholds = y_scores[sorted_idx]

    n_pos_total = np.sum(y_true == pos_label)
    if n_pos_total == 0:
        return np.array([0.0]), np.array([0.0]), np.array([])

    # 逐步累积 TP 和 FP
    tp_cum = np.cumsum(y_sorted == pos_label).astype(float)
    fp_cum = np.cumsum(y_sorted != pos_label).astype(float)

    precisions_arr = tp_cum / (tp_cum + fp_cum)
    recalls_arr = tp_cum / n_pos_total

    # 在开头加入 (recall=0, precision=1.0) 的锚点
    precisions_arr = np.concatenate([[1.0], precisions_arr])
    recalls_arr = np.concatenate([[0.0], recalls_arr])

    return precisions_arr, recalls_arr, thresholds


def auprc(y_true: np.ndarray, y_scores: np.ndarray, pos_label: int = 1) -> float:
    """
    计算 AUPRC（Precision-Recall 曲线下面积），使用梯形积分。

    AUPRC 对类别不平衡问题更具区分性：
    即使预测全为负类，accuracy 仍可很高，但 AUPRC 会接近正类比例的基线值；
    而 accuracy 高不代表模型在正类上表现好。

    返回：float，AUPRC 值
    """
    precs, recs, _ = precision_recall_curve(y_true, y_scores, pos_label)

    # 按 recall 升序排列（一般已是升序，防御性处理）
    sort_idx = np.argsort(recs)
    recs = recs[sort_idx]
    precs = precs[sort_idx]

    # 梯形积分（NumPy 2.x 使用 trapezoid，兼容旧版）
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    auc_val = float(trapz_fn(precs, recs))
    return abs(auc_val)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                        y_scores: np.ndarray = None,
                        pos_label: int = 1) -> dict:
    """
    一次计算所有评估指标。

    参数：
        y_true    : 真实标签 {-1, +1}
        y_pred    : 预测标签 {-1, +1}
        y_scores  : 决策函数原始分数（用于 AUPRC，可选）
        pos_label : 正类标签（默认 +1）

    返回 dict：
        accuracy, precision, recall, f1, auprc（如有分数）, confusion_matrix
    """
    cm = confusion_matrix(y_true, y_pred, pos_label=pos_label)
    result = {
        "accuracy":  accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred, pos_label=pos_label),
        "recall":    recall(y_true, y_pred, pos_label=pos_label),
        "f1":        f1_score(y_true, y_pred, pos_label=pos_label),
        "confusion_matrix": cm.tolist(),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),
    }
    if y_scores is not None:
        result["auprc"] = auprc(y_true, y_scores, pos_label=pos_label)
    return result
