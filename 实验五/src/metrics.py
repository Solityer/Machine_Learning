"""
metrics.py - 自行实现评价指标
----------------------------------
所有指标均手动实现，不依赖 sklearn metrics。
正类 = spam (label=1)。

实现的指标：
  - accuracy
  - precision
  - recall
  - f1_score
  - confusion_matrix
  - precision_recall_curve  (手写 PR 曲线)
  - auprc                   (梯形积分)
  - roc_curve               (手写 ROC 曲线)
  - auroc                   (梯形积分)
  - find_best_threshold     (基于验证集 F1 选择最佳阈值)
"""

from typing import List, Tuple
import numpy as np


# ─────────────────────────────────────────────
# 基础指标
# ─────────────────────────────────────────────

def _to_binary(
    scores: np.ndarray, threshold: float = 0.5
) -> np.ndarray:
    """将概率分数转换为 0/1 预测"""
    return (scores >= threshold).astype(int)


def accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5
) -> float:
    """准确率 = (TP + TN) / N"""
    preds = _to_binary(y_pred, threshold)
    return float((preds == y_true).mean())


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5
) -> np.ndarray:
    """
    计算 2x2 混淆矩阵。
    返回 [[TN, FP], [FN, TP]]（行=实际，列=预测）
    """
    preds = _to_binary(y_pred, threshold)
    tn = int(((y_true == 0) & (preds == 0)).sum())
    fp = int(((y_true == 0) & (preds == 1)).sum())
    fn = int(((y_true == 1) & (preds == 0)).sum())
    tp = int(((y_true == 1) & (preds == 1)).sum())
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def precision(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5
) -> float:
    """
    精确率（Precision）= TP / (TP + FP)
    防止除零：若 TP+FP=0，返回 0。
    """
    cm = confusion_matrix(y_true, y_pred, threshold)
    tp = cm[1, 1]
    fp = cm[0, 1]
    denom = tp + fp
    return float(tp / denom) if denom > 0 else 0.0


def recall(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5
) -> float:
    """
    召回率（Recall）= TP / (TP + FN)
    防止除零：若 TP+FN=0，返回 0。
    """
    cm = confusion_matrix(y_true, y_pred, threshold)
    tp = cm[1, 1]
    fn = cm[1, 0]
    denom = tp + fn
    return float(tp / denom) if denom > 0 else 0.0


def f1_score(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5
) -> float:
    """
    F1 = 2 * precision * recall / (precision + recall)
    防止除零：若 p+r=0，返回 0。
    """
    p = precision(y_true, y_pred, threshold)
    r = recall(y_true, y_pred, threshold)
    denom = p + r
    return float(2 * p * r / denom) if denom > 0 else 0.0


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """计算所有评价指标，返回字典"""
    acc = accuracy(y_true, y_pred_prob, threshold)
    prec = precision(y_true, y_pred_prob, threshold)
    rec  = recall(y_true, y_pred_prob, threshold)
    f1   = f1_score(y_true, y_pred_prob, threshold)
    cm   = confusion_matrix(y_true, y_pred_prob, threshold)
    auprc_val = auprc(y_true, y_pred_prob)
    return {
        "accuracy":  acc,
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
        "auprc":     auprc_val,
        "confusion_matrix": cm.tolist(),
        "threshold": threshold,
    }


# ─────────────────────────────────────────────
# PR 曲线和 AUPRC（手写梯形积分）
# ─────────────────────────────────────────────

def precision_recall_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    手写 Precision-Recall 曲线。
    返回 (precisions, recalls, thresholds)。
    
    算法：
      对所有可能阈值（从高到低），计算 precision 和 recall。
    """
    # 按分数从高到低排序
    sorted_indices = np.argsort(y_scores)[::-1]
    sorted_scores  = y_scores[sorted_indices]
    sorted_labels  = y_true[sorted_indices]

    # 获取唯一阈值
    thresholds = np.unique(sorted_scores)[::-1]  # 从高到低

    precisions = []
    recalls    = []
    total_pos  = y_true.sum()

    for thresh in thresholds:
        preds = (y_scores >= thresh).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)

    # 在开头添加 (precision=1, recall=0) 锚点
    precisions = np.array([1.0] + precisions)
    recalls    = np.array([0.0] + recalls)

    return precisions, recalls, thresholds


def auprc(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> float:
    """
    Area Under Precision-Recall Curve（AUPRC），使用梯形积分。
    AUPRC 对类别不平衡更敏感，是垃圾短信识别的重要指标。
    """
    precs, recs, _ = precision_recall_curve(y_true, y_scores)

    # 梯形积分：按 recall 从小到大排序
    sort_idx = np.argsort(recs)
    recs_sorted  = recs[sort_idx]
    precs_sorted = precs[sort_idx]

    # 兼容当前环境：优先使用 np.trapezoid，缺失时回退到 np.trapz
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if trapz_fn is None:
        raise AttributeError("NumPy 缺少 trapezoid/trapz，无法计算 AUPRC")
    area = float(trapz_fn(precs_sorted, recs_sorted))
    return area


# ─────────────────────────────────────────────
# ROC 曲线和 AUROC（手写）
# ─────────────────────────────────────────────

def roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    手写 ROC 曲线。
    返回 (fprs, tprs, thresholds)。
    """
    thresholds = np.unique(y_scores)[::-1]
    fprs, tprs = [], []
    total_pos = y_true.sum()
    total_neg = len(y_true) - total_pos

    for thresh in thresholds:
        preds = (y_scores >= thresh).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        tpr = tp / total_pos if total_pos > 0 else 0.0
        fpr = fp / total_neg if total_neg > 0 else 0.0
        tprs.append(tpr)
        fprs.append(fpr)

    fprs = np.array([0.0] + fprs + [1.0])
    tprs = np.array([0.0] + tprs + [1.0])

    return fprs, tprs, thresholds


def auroc(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> float:
    """Area Under ROC Curve，使用梯形积分"""
    fprs, tprs, _ = roc_curve(y_true, y_scores)
    sort_idx = np.argsort(fprs)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if trapz_fn is None:
        raise AttributeError("NumPy 缺少 trapezoid/trapz，无法计算 AUROC")
    return float(trapz_fn(tprs[sort_idx], fprs[sort_idx]))


# ─────────────────────────────────────────────
# 选择最佳阈值（基于验证集最大化 F1）
# ─────────────────────────────────────────────

def find_best_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    n_thresholds: int = 100,
) -> Tuple[float, float]:
    """
    在验证集上遍历阈值，找到使 F1 最大的阈值。
    返回 (best_threshold, best_f1)
    """
    thresholds = np.linspace(0.1, 0.9, n_thresholds)
    best_thresh, best_f1 = 0.5, 0.0
    for thresh in thresholds:
        f1 = f1_score(y_true, y_scores, thresh)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return float(best_thresh), float(best_f1)
