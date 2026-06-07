"""
visualization.py
================
可视化函数：
  - 训练损失曲线
  - 混淆矩阵热力图
  - 指标柱状图

所有图片保存到 outputs/figures/。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # 非交互式后端，适合服务器/脚本环境
import matplotlib.pyplot as plt
from pathlib import Path


def plot_loss_curve(
    train_losses: list[float],
    val_losses: list[float] | None = None,
    title: str = "Training Loss Curve",
    save_path: str | Path | None = None,
):
    """
    绘制训练损失曲线（和验证损失曲线）。

    参数
    ----
    train_losses : 每轮训练损失列表
    val_losses   : 每轮验证损失列表（可选）
    title        : 图标题
    save_path    : 保存路径；None 则不保存
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train Loss", color="steelblue", linewidth=1.5)
    if val_losses and len(val_losses) > 0:
        val_epochs = range(1, len(val_losses) + 1)
        ax.plot(val_epochs, val_losses, label="Val Loss", color="tomato", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] 损失曲线已保存: {save_path}")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str] | None = None,
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
    normalize: bool = True,
):
    """
    绘制混淆矩阵热力图。

    参数
    ----
    cm           : 混淆矩阵数组 (n_cls, n_cls)
    class_names  : 类别名称列表
    title        : 图标题
    save_path    : 保存路径；None 则不保存
    normalize    : 是否归一化（按行归一化为比例）
    """
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_plot = cm.astype(float) / row_sums
        fmt_str = ".2f"
        cbar_label = "Proportion"
    else:
        cm_plot = cm.astype(int)
        fmt_str = "d"
        cbar_label = "Count"

    n_cls = cm.shape[0]
    fig_size = max(6, n_cls * 1.5)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    im = ax.imshow(cm_plot, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=10)

    tick_marks = np.arange(n_cls)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)

    # 缩短过长的类别名
    short_names = [n if len(n) <= 14 else n[:12] + ".." for n in class_names]
    ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(short_names, fontsize=10)

    # 在格子里写数字
    thresh = cm_plot.max() / 2.0
    for i in range(n_cls):
        for j in range(n_cls):
            val = cm_plot[i, j]
            text = f"{val:{fmt_str}}"
            color = "white" if val > thresh else "black"
            ax.text(j, i, text, ha="center", va="center",
                    color=color, fontsize=9)

    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_title(title, fontsize=13)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] 混淆矩阵已保存: {save_path}")
    plt.close(fig)


def plot_metrics_bar(
    metrics_dict: dict[str, float],
    title: str = "Model Performance Metrics",
    save_path: str | Path | None = None,
    color: str = "steelblue",
):
    """
    绘制主要指标的柱状图。

    参数
    ----
    metrics_dict : 指标名 → 值 的字典（值在 [0, 1] 范围）
    title        : 图标题
    save_path    : 保存路径
    color        : 柱颜色
    """
    names  = list(metrics_dict.keys())
    values = list(metrics_dict.values())

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.2), 5))
    bars = ax.bar(names, values, color=color, edgecolor="white", alpha=0.85)

    # 在柱顶部标注数值
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=10,
        )

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[INFO] 指标柱状图已保存: {save_path}")
    plt.close(fig)
