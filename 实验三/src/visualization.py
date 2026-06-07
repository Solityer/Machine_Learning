"""
visualization.py
================
Visualization utilities for Experiment 3.

Figures generated:
1. PR curve (Precision-Recall curve with AUPRC annotated)
2. Confusion matrix heatmap
3. OOB error comparison bar chart (parameter search results)
4. Main metrics bar chart (accuracy, precision, recall, F1, AUPRC)
5. Top-N feature importance bar chart (optional)

All figures are saved to outputs/figures/ as PNG files.
Chinese characters are avoided in figure labels to prevent font issues.
"""

import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend (no display required)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional, List, Dict, Any


# Consistent figure style
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})


def _ensure_dir(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Precision-Recall curve
# ---------------------------------------------------------------------------

def plot_pr_curve(
    precisions: np.ndarray,
    recalls: np.ndarray,
    auprc_val: float,
    save_path: str,
    baseline_auprc: Optional[float] = None,
) -> None:
    """
    Plot and save the Precision-Recall curve.

    Parameters
    ----------
    precisions, recalls : arrays from precision_recall_curve()
    auprc_val           : computed AUPRC value
    save_path           : full path to save the PNG
    baseline_auprc      : prevalence (random-classifier AUPRC) for reference
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(recalls, precisions, color="steelblue", lw=2,
            label=f"Random Forest  (AUPRC = {auprc_val:.4f})")
    ax.fill_between(recalls, precisions, alpha=0.15, color="steelblue")

    if baseline_auprc is not None:
        ax.axhline(baseline_auprc, color="grey", ls="--", lw=1.2,
                   label=f"Random baseline  (AUPRC = {baseline_auprc:.4f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve (Test Set)", fontsize=13)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.legend(loc="upper right", fontsize=10)

    _ensure_dir(pathlib.Path(save_path).parent)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[VIZ] PR curve saved → {save_path}")


# ---------------------------------------------------------------------------
# 2. Confusion matrix heatmap
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: str,
    class_names: Optional[List[str]] = None,
) -> None:
    """
    Plot and save a 2x2 confusion matrix heatmap.

    Parameters
    ----------
    cm         : (2, 2) int array [[TN, FP], [FN, TP]]
    save_path  : full path to save the PNG
    class_names: list of 2 class names, default ["No HeartDisease", "HeartDisease"]
    """
    if class_names is None:
        class_names = ["No HeartDisease (0)", "HeartDisease (1)"]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    tick_marks = [0, 1]
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=15, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}",
                    ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_ylabel("True label", fontsize=11)
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_title("Confusion Matrix (Test Set)", fontsize=13)

    _ensure_dir(pathlib.Path(save_path).parent)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[VIZ] Confusion matrix saved → {save_path}")


# ---------------------------------------------------------------------------
# 3. OOB error parameter comparison
# ---------------------------------------------------------------------------

def plot_oob_comparison(
    all_results: List[Dict[str, Any]],
    save_path: str,
    top_n: int = 20,
) -> None:
    """
    Bar chart of OOB errors for the top-N parameter combinations (sorted).

    Parameters
    ----------
    all_results : list of dicts from oob_search() (each has 'oob_error' key)
    save_path   : full path to save the PNG
    top_n       : show only the top_n lowest OOB error combinations
    """
    valid = [r for r in all_results if not np.isnan(r.get("oob_error", float("nan")))]
    valid_sorted = sorted(valid, key=lambda r: r["oob_error"])
    top = valid_sorted[:top_n]

    labels = [
        f"d={r.get('max_depth','?')} n={r.get('n_estimators','?')} "
        f"mf={r.get('max_features','?')} "
        f"mss={r.get('min_samples_split','?')} msl={r.get('min_samples_leaf','?')}"
        for r in top
    ]
    errors = [r["oob_error"] for r in top]

    fig, ax = plt.subplots(figsize=(12, max(5, len(top) * 0.35)))
    colors = ["#d62728" if i == 0 else "#1f77b4" for i in range(len(top))]
    bars = ax.barh(range(len(top)), errors, color=colors, height=0.6)

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("OOB Error (1 - OOB Accuracy)", fontsize=11)
    ax.set_title(f"OOB Error – Top {top_n} Parameter Combinations (Best in Red)", fontsize=12)

    # Annotate best
    if top:
        ax.text(errors[0] + 0.001, 0, f"{errors[0]:.5f}",
                va="center", fontsize=9, color="#d62728")

    best_patch = mpatches.Patch(color="#d62728", label="Best combination")
    other_patch = mpatches.Patch(color="#1f77b4", label="Other combinations")
    ax.legend(handles=[best_patch, other_patch], fontsize=9, loc="lower right")

    _ensure_dir(pathlib.Path(save_path).parent)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] OOB comparison chart saved → {save_path}")


# ---------------------------------------------------------------------------
# 4. Metrics bar chart
# ---------------------------------------------------------------------------

def plot_metrics_bar(
    metrics: Dict[str, float],
    save_path: str,
) -> None:
    """
    Horizontal bar chart of the main evaluation metrics on the test set.
    """
    metric_keys   = ["auprc", "accuracy", "precision", "recall", "f1"]
    metric_labels = ["AUPRC\n(main)", "Accuracy", "Precision", "Recall", "F1"]
    colors        = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]

    values = [metrics.get(k, 0.0) for k in metric_keys]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(metric_labels[::-1], values[::-1], color=colors[::-1], height=0.5)
    ax.set_xlim([0, 1.12])
    ax.set_xlabel("Score", fontsize=11)
    ax.set_title("Test Set Evaluation Metrics", fontsize=13)

    for bar, val in zip(bars, values[::-1]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=10)

    _ensure_dir(pathlib.Path(save_path).parent)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[VIZ] Metrics bar chart saved → {save_path}")


# ---------------------------------------------------------------------------
# 5. Feature importance
# ---------------------------------------------------------------------------

def plot_feature_importance(
    feature_importances: np.ndarray,
    feature_names: List[str],
    save_path: str,
    top_n: int = 20,
) -> None:
    """
    Bar chart of the top-N most important features (Gini-based importance).
    """
    n = min(top_n, len(feature_importances))
    sorted_idx = np.argsort(feature_importances)[::-1][:n]
    top_imp = feature_importances[sorted_idx]
    top_names = [feature_names[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(9, max(4, n * 0.35)))
    ax.barh(range(n), top_imp[::-1], color="#1f77b4", height=0.6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(top_names[::-1], fontsize=8)
    ax.set_xlabel("Mean Gini Decrease (normalised)", fontsize=11)
    ax.set_title(f"Top-{n} Feature Importances (Random Forest)", fontsize=13)

    _ensure_dir(pathlib.Path(save_path).parent)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[VIZ] Feature importance chart saved → {save_path}")


# ---------------------------------------------------------------------------
# 6. OOB error vs. n_estimators (learning curve style)
# ---------------------------------------------------------------------------

def plot_oob_vs_n_estimators(
    oob_per_tree: List[float],
    save_path: str,
) -> None:
    """
    Line plot of cumulative OOB error as n_estimators increases.
    Useful for visualising forest convergence.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(oob_per_tree) + 1), oob_per_tree,
            color="steelblue", lw=2, marker="o", markersize=3)
    ax.set_xlabel("Number of Trees", fontsize=11)
    ax.set_ylabel("OOB Error", fontsize=11)
    ax.set_title("OOB Error vs. Number of Trees (Final Model)", fontsize=12)

    _ensure_dir(pathlib.Path(save_path).parent)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"[VIZ] OOB vs trees chart saved → {save_path}")
