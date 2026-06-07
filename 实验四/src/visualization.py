"""
visualization.py
训练结果可视化与保存。

函数：
  plot_loss_curve(history, config_name, out_dir)
  plot_top1_curve(history, config_name, out_dir)
  plot_top5_curve(history, config_name, out_dir)
  plot_comparison(all_histories, config_names, out_dir)
  plot_confusion_matrix(cm, class_names, config_name, out_dir)
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # 无 GUI 后端，适合服务器批量保存图片
import matplotlib.pyplot as plt
import numpy as np


# ─────────────────────────────────────────
# 单配置曲线图
# ─────────────────────────────────────────

def plot_loss_curve(history: List[Dict], config_name: str, out_dir: Path) -> None:
    """保存 train/val loss 随 epoch 变化曲线"""
    epochs = [r["epoch"] for r in history]
    train_loss = [r["train_loss"] for r in history]
    val_loss = [r["val_loss"] for r in history]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, train_loss, label="Train Loss", marker="o", markersize=3)
    ax.plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Loss Curve [{config_name}]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    out_path = Path(out_dir) / f"loss_{config_name}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] 保存 Loss 曲线: {out_path}")


def plot_top1_curve(history: List[Dict], config_name: str, out_dir: Path) -> None:
    """保存 train/val Top-1 Accuracy 随 epoch 变化曲线"""
    epochs = [r["epoch"] for r in history]
    train_top1 = [r["train_top1"] for r in history]
    val_top1 = [r["val_top1"] for r in history]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, train_top1, label="Train Top-1", marker="o", markersize=3)
    ax.plot(epochs, val_top1, label="Val Top-1", marker="s", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Top-1 Accuracy")
    ax.set_title(f"Top-1 Accuracy Curve [{config_name}]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    out_path = Path(out_dir) / f"top1_{config_name}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] 保存 Top-1 曲线: {out_path}")


def plot_top5_curve(history: List[Dict], config_name: str, out_dir: Path) -> None:
    """保存 train/val Top-5 Accuracy 随 epoch 变化曲线"""
    epochs = [r["epoch"] for r in history]
    train_top5 = [r["train_top5"] for r in history]
    val_top5 = [r["val_top5"] for r in history]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, train_top5, label="Train Top-5", marker="o", markersize=3)
    ax.plot(epochs, val_top5, label="Val Top-5", marker="s", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Top-5 Accuracy")
    ax.set_title(f"Top-5 Accuracy Curve [{config_name}]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    out_path = Path(out_dir) / f"top5_{config_name}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] 保存 Top-5 曲线: {out_path}")


# ─────────────────────────────────────────
# 多配置对比图
# ─────────────────────────────────────────

def plot_comparison(
    all_histories: Dict[str, List[Dict]],
    out_dir: Path,
) -> None:
    """
    保存四组配置最终验证指标对比柱状图。
    """
    config_names = list(all_histories.keys())
    best_val_top1 = [max(r["val_top1"] for r in h) for h in all_histories.values()]
    best_val_top5 = [max(r["val_top5"] for r in h) for h in all_histories.values()]
    final_val_loss = [all_histories[n][-1]["val_loss"] for n in config_names]

    x = np.arange(len(config_names))
    width = 0.3

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    # ── Val Top-1 ──
    axes[0].bar(x, best_val_top1, width, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(config_names, rotation=15)
    axes[0].set_ylabel("Best Val Top-1 Acc")
    axes[0].set_title("Val Top-1 Accuracy Comparison")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(axis="y", alpha=0.3)
    for i, v in enumerate(best_val_top1):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    # ── Val Top-5 ──
    axes[1].bar(x, best_val_top5, width, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(config_names, rotation=15)
    axes[1].set_ylabel("Best Val Top-5 Acc")
    axes[1].set_title("Val Top-5 Accuracy Comparison")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(best_val_top5):
        axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    # ── Final Val Loss ──
    axes[2].bar(x, final_val_loss, width, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(config_names, rotation=15)
    axes[2].set_ylabel("Final Val Loss")
    axes[2].set_title("Final Val Loss Comparison")
    axes[2].grid(axis="y", alpha=0.3)
    for i, v in enumerate(final_val_loss):
        axes[2].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)

    fig.suptitle("Configuration Comparison", fontsize=13)
    fig.tight_layout()

    out_path = Path(out_dir) / "comparison_bar.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] 保存对比柱状图: {out_path}")


def plot_all_val_top1(
    all_histories: Dict[str, List[Dict]],
    out_dir: Path,
) -> None:
    """将所有配置的 val top-1 曲线画在同一张图上"""
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = ["o", "s", "^", "D"]
    for i, (name, h) in enumerate(all_histories.items()):
        epochs = [r["epoch"] for r in h]
        val_top1 = [r["val_top1"] for r in h]
        ax.plot(epochs, val_top1, label=name, marker=markers[i % 4], markersize=4)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val Top-1 Accuracy")
    ax.set_title("Val Top-1 Accuracy: All Configurations")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    out_path = Path(out_dir) / "val_top1_all.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] 保存多配置 Top-1 对比曲线: {out_path}")


def plot_confusion_matrix(
    cm: "np.ndarray",
    class_names: List[str],
    config_name: str,
    out_dir: Path,
) -> None:
    """保存混淆矩阵热力图（类别较多时字体较小）"""
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im)

    n = len(class_names)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix [{config_name}]")

    out_path = Path(out_dir) / f"confusion_{config_name}.png"
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] 保存混淆矩阵: {out_path}")
