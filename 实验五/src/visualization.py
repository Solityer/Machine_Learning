"""
visualization.py - 训练曲线和结果可视化
-----------------------------------------
功能：
  - plot_training_curves   : loss/accuracy/F1 曲线
  - plot_comparison_curves : 三组模型对比曲线
  - plot_pr_curve          : PR 曲线
  - plot_confusion_matrix  : 混淆矩阵热力图
  - plot_metrics_comparison: 最终指标对比柱状图
  - 所有图保存到 outputs/figures/
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")   # 非交互式后端，避免在无显示器环境报错
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


FIGURE_DPI = 120


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. 单模型训练曲线
# ─────────────────────────────────────────────

def plot_training_curves(
    history: dict,
    config_name: str,
    out_dir: str,
) -> None:
    """
    绘制单个配置的训练/验证曲线：
      - loss 曲线
      - accuracy 曲线
      - F1 曲线
    保存到 out_dir/figures/<config_name>_curves.png
    """
    fig_dir = Path(out_dir) / "figures"
    _ensure_dir(fig_dir)

    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Training Curves — {config_name}", fontsize=14)

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", ms=3)
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss",   marker="s", ms=3)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train Acc", marker="o", ms=3)
    axes[1].plot(epochs, history["val_acc"],   label="Val Acc",   marker="s", ms=3)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    # F1
    axes[2].plot(epochs, history["train_f1"], label="Train F1", marker="o", ms=3)
    axes[2].plot(epochs, history["val_f1"],   label="Val F1",   marker="s", ms=3)
    if "val_auprc" in history:
        axes[2].plot(epochs, history["val_auprc"], label="Val AUPRC",
                     marker="^", ms=3, linestyle="--")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Score")
    axes[2].set_title("F1 / AUPRC"); axes[2].legend(); axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = fig_dir / f"{config_name}_curves.png"
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    print(f"[Viz] 曲线图已保存: {save_path}")


# ─────────────────────────────────────────────
# 2. 三组模型对比曲线
# ─────────────────────────────────────────────

def plot_comparison_curves(
    histories: Dict[str, dict],
    out_dir: str,
) -> None:
    """
    在同一张图上绘制 RNN / RNN-BN / RNN-LN 三组模型的对比曲线：
      - val_loss 对比
      - val_acc 对比
      - val_f1 对比
      - val_auprc 对比
    """
    fig_dir = Path(out_dir) / "figures"
    _ensure_dir(fig_dir)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Model Comparison — RNN vs RNN-BN vs RNN-LN", fontsize=14)

    colors  = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    markers = ["o", "s", "^"]
    keys    = list(histories.keys())

    metrics_map = [
        ("val_loss",  "Val Loss",   axes[0, 0]),
        ("val_acc",   "Val Accuracy", axes[0, 1]),
        ("val_f1",    "Val F1",     axes[1, 0]),
        ("val_auprc", "Val AUPRC",  axes[1, 1]),
    ]

    for metric_key, ylabel, ax in metrics_map:
        for i, (cfg_name, hist) in enumerate(histories.items()):
            if metric_key not in hist:
                continue
            epochs = list(range(1, len(hist[metric_key]) + 1))
            ax.plot(epochs, hist[metric_key],
                    label=cfg_name, color=colors[i % len(colors)],
                    marker=markers[i % len(markers)], ms=4)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.set_title(ylabel); ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = fig_dir / "comparison_curves.png"
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    print(f"[Viz] 对比曲线图已保存: {save_path}")


# ─────────────────────────────────────────────
# 3. PR 曲线
# ─────────────────────────────────────────────

def plot_pr_curves(
    pr_data: Dict[str, tuple],
    out_dir: str,
) -> None:
    """
    绘制多组模型的 PR 曲线。
    pr_data: {config_name: (precisions, recalls, auprc_value)}
    """
    from src.metrics import precision_recall_curve, auprc as compute_auprc

    fig_dir = Path(out_dir) / "figures"
    _ensure_dir(fig_dir)

    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for i, (cfg_name, (precs, recs, auprc_val)) in enumerate(pr_data.items()):
        ax.plot(recs, precs,
                label=f"{cfg_name} (AUPRC={auprc_val:.4f})",
                color=colors[i % len(colors)], linewidth=2)

    ax.set_xlabel("Recall");  ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Positive = spam)")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.legend(loc="lower left"); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = fig_dir / "pr_curves.png"
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    print(f"[Viz] PR 曲线图已保存: {save_path}")


# ─────────────────────────────────────────────
# 4. 混淆矩阵
# ─────────────────────────────────────────────

def plot_confusion_matrix(
    cm: list,
    config_name: str,
    out_dir: str,
) -> None:
    """
    绘制并保存混淆矩阵热力图。
    cm: [[TN, FP], [FN, TP]]
    """
    fig_dir = Path(out_dir) / "figures"
    _ensure_dir(fig_dir)

    cm_arr = np.array(cm)
    labels = ["ham (0)", "spam (1)"]

    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    im = ax.imshow(cm_arr, cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred ham", "Pred spam"])
    ax.set_yticklabels(["True ham", "True spam"])

    # 在格子中写数值
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_arr[i, j]),
                    ha="center", va="center",
                    color="white" if cm_arr[i, j] > cm_arr.max() / 2 else "black",
                    fontsize=14, fontweight="bold")

    ax.set_title(f"Confusion Matrix — {config_name}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")

    plt.tight_layout()
    save_path = fig_dir / f"confusion_matrix_{config_name}.png"
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    print(f"[Viz] 混淆矩阵图已保存: {save_path}")


# ─────────────────────────────────────────────
# 5. 指标对比柱状图
# ─────────────────────────────────────────────

def plot_metrics_bar(
    results: Dict[str, dict],
    out_dir: str,
) -> None:
    """
    绘制三组模型在测试集上的指标对比柱状图：
      accuracy / precision / recall / f1 / auprc
    """
    fig_dir = Path(out_dir) / "figures"
    _ensure_dir(fig_dir)

    metric_names = ["accuracy", "precision", "recall", "f1", "auprc"]
    cfg_names    = list(results.keys())
    x = np.arange(len(metric_names))
    width = 0.25

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for i, cfg_name in enumerate(cfg_names):
        vals = [results[cfg_name].get(m, 0) for m in metric_names]
        bars = ax.bar(x + i * width, vals, width,
                      label=cfg_name, color=colors[i % len(colors)], alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(metric_names)
    ax.set_ylim([0, 1.1])
    ax.set_ylabel("Score"); ax.set_title("Test Set Metrics Comparison")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = fig_dir / "metrics_comparison.png"
    plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    print(f"[Viz] 指标对比图已保存: {save_path}")
