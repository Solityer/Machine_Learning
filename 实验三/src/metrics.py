"""
metrics.py
==========
From-scratch implementations of all evaluation metrics for binary classification.

Metrics implemented:
- confusion_matrix      : 2x2 confusion matrix
- accuracy              : (TP + TN) / total
- precision             : TP / (TP + FP)
- recall                : TP / (TP + FN)
- f1_score              : 2 * precision * recall / (precision + recall)
- precision_recall_curve: sorted threshold-based P/R curve
- auprc                 : area under PR curve (trapezoid rule)
- compute_all_metrics   : convenience wrapper

Note: sklearn.metrics is NOT used for the core metric computations.
      All implementations use only numpy.

Convention: positive class = 1 (HeartDisease = Yes).
"""

import numpy as np
from typing import Tuple, Dict


# ---------------------------------------------------------------------------
# Basic classification metrics
# ---------------------------------------------------------------------------

def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """
    Compute 2x2 confusion matrix.

    Returns
    -------
    cm : np.ndarray of shape (2, 2)
         [[TN, FP],
          [FN, TP]]
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correctly classified samples."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    return float(np.mean(y_true == y_pred))


def precision(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    zero_division: float = 0.0,
) -> float:
    """
    Precision = TP / (TP + FP).
    Returns zero_division when TP + FP == 0 (no positive predictions).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    denom = tp + fp
    return float(tp / denom) if denom > 0 else zero_division


def recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    zero_division: float = 0.0,
) -> float:
    """
    Recall (sensitivity) = TP / (TP + FN).
    Returns zero_division when TP + FN == 0 (no actual positives).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = tp + fn
    return float(tp / denom) if denom > 0 else zero_division


def f1_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    zero_division: float = 0.0,
) -> float:
    """
    F1 = 2 * precision * recall / (precision + recall).
    Harmonic mean of precision and recall.
    """
    p = precision(y_true, y_pred, zero_division)
    r = recall(y_true, y_pred, zero_division)
    denom = p + r
    return float(2 * p * r / denom) if denom > 0 else zero_division


# ---------------------------------------------------------------------------
# Precision-Recall curve and AUPRC
# ---------------------------------------------------------------------------

def precision_recall_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Precision-Recall curve by sweeping decision thresholds.

    Algorithm
    ---------
    1. Sort samples by descending predicted score.
    2. For each unique threshold (from highest to lowest):
       - Predict positive for all samples with score >= threshold.
       - Compute precision and recall at this threshold.
    3. Append (precision=1, recall=0) as the final point (standard convention).

    Parameters
    ----------
    y_true  : (n,) binary array (0 or 1)
    y_score : (n,) float array  – predicted probability of class 1

    Returns
    -------
    precisions : np.ndarray  (n_thresholds + 1,)
    recalls    : np.ndarray  (n_thresholds + 1,)
    thresholds : np.ndarray  (n_thresholds,)   – decision thresholds used
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    # Sort by descending score
    desc_idx = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[desc_idx]
    y_score_sorted = y_score[desc_idx]

    # Cumulative true positives and false positives as threshold decreases
    tp_cumsum = np.cumsum(y_true_sorted)
    fp_cumsum = np.cumsum(1 - y_true_sorted)

    n_positive = int(np.sum(y_true))
    if n_positive == 0:
        raise ValueError("No positive samples in y_true; AUPRC is undefined.")

    # Precision and recall at each position
    # Position i means we predicted positive for the top-(i+1) samples
    positions = np.arange(1, len(y_true) + 1, dtype=float)
    prec_all = tp_cumsum / positions
    rec_all = tp_cumsum / float(n_positive)

    # Keep only positions where the threshold changes (unique thresholds)
    # A "threshold change" occurs between adjacent scores
    # We want one point per distinct threshold value
    # Standard sklearn approach: take the last occurrence of each unique threshold
    unique_score_mask = np.concatenate(
        [np.diff(y_score_sorted) != 0, np.array([True])]
    )
    prec_pts = prec_all[unique_score_mask]
    rec_pts = rec_all[unique_score_mask]
    thresh_pts = y_score_sorted[unique_score_mask]

    # Append (1.0, 0.0) endpoint (classifier predicts nothing positive)
    prec_pts = np.concatenate([[1.0], prec_pts])
    rec_pts = np.concatenate([[0.0], rec_pts])

    # Reverse so recall goes from 0 → 1 (increasing order)
    prec_pts = prec_pts[::-1]
    rec_pts = rec_pts[::-1]
    thresh_pts = thresh_pts[::-1]

    return prec_pts, rec_pts, thresh_pts


def auprc(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> float:
    """
    Area Under the Precision-Recall Curve, computed via the trapezoidal rule
    on the threshold-swept PR curve.

    AUPRC = integral_0^1 P(r) d(r)  ≈ sum_i (r_{i+1} - r_i) * (p_i + p_{i+1}) / 2

    Higher AUPRC → better performance on the positive (minority) class.
    For a random classifier, AUPRC ≈ prevalence (fraction of positives).

    Note: sklearn.metrics.average_precision_score is NOT used here.
    """
    prec_pts, rec_pts, _ = precision_recall_curve(y_true, y_score)

    # Trapezoidal integration over recall axis.
    # NumPy 2.x exposes trapezoid; older versions expose trapz.
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if trapz_fn is None:
        raise AttributeError("Current NumPy build has no trapezoidal integration function.")
    area = float(trapz_fn(prec_pts, rec_pts))

    # np.trapz may return negative if recall is decreasing;
    # ensure a non-negative result
    return abs(area)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute the full suite of evaluation metrics.

    Parameters
    ----------
    y_true     : (n,) int array  – ground truth labels
    y_pred     : (n,) int array  – hard predictions (argmax of proba)
    y_score    : (n,) float array – P(class=1) from predict_proba
    threshold  : decision threshold used to produce y_pred (informational)

    Returns
    -------
    Dict with keys: accuracy, precision, recall, f1, auprc,
                    tp, tn, fp, fn, threshold
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]

    metrics = {
        "accuracy":  accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall":    recall(y_true, y_pred),
        "f1":        f1_score(y_true, y_pred),
        "auprc":     auprc(y_true, y_score),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "threshold": threshold,
    }
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Metrics") -> None:
    """Pretty-print evaluation metrics."""
    print(f"\n{'─'*50}")
    print(f"  {title}")
    print(f"{'─'*50}")
    print(f"  AUPRC     : {metrics['auprc']:.6f}  ← main metric")
    print(f"  Accuracy  : {metrics['accuracy']:.6f}")
    print(f"  Precision : {metrics['precision']:.6f}")
    print(f"  Recall    : {metrics['recall']:.6f}")
    print(f"  F1        : {metrics['f1']:.6f}")
    print(f"  Confusion matrix  [[TN={metrics['tn']}, FP={metrics['fp']}],")
    print(f"                     [FN={metrics['fn']}, TP={metrics['tp']}]]")
    print(f"{'─'*50}\n")
