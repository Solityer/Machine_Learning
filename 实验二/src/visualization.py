"""
visualization.py - 实验结果可视化

保存以下图表到 outputs/figures/：
- pr_curve_svm.png   / pr_curve_rf.png   : PR 曲线
- confusion_matrix_svm.png / confusion_matrix_rf.png : 混淆矩阵热图
- svm_cv_comparison.png  : 不同核函数和参数的 CV AUPRC 对比
- rf_oob_comparison.png  : RF 不同参数的 OOB 误差对比
- metrics_comparison.png : SVM vs RF 主要指标柱状图
- training_curve.png     : SMO 每轮更新次数曲线（训练过程）
"""

from pathlib import Path
import numpy as np

# 使用非交互式后端，避免在无 GUI 环境下报错
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


_FIGSIZE_STD = (7, 5)
_DPI         = 120


def _savefig(fig, path: Path, tight: bool = True):
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  图表已保存: {path.name}")


# ──────────────────────── PR 曲线 ────────────────────────

def plot_pr_curve(precisions: np.ndarray, recalls: np.ndarray,
                  auprc_val: float,
                  title: str = "Precision-Recall Curve",
                  save_path: str = None,
                  baseline: float = None):
    """
    绘制 Precision-Recall 曲线。

    参数：
        precisions  : 精确率数组
        recalls     : 召回率数组
        auprc_val   : AUPRC 值（显示在图例中）
        title       : 图标题
        save_path   : 保存路径
        baseline    : 正类比例（随机分类器基线，可选）
    """
    fig, ax = plt.subplots(figsize=_FIGSIZE_STD)

    # 按 recall 排序绘制
    order = np.argsort(recalls)
    ax.plot(recalls[order], precisions[order],
            linewidth=2, color="#2196F3", label=f"Model (AUPRC = {auprc_val:.4f})")
    ax.fill_between(recalls[order], precisions[order], alpha=0.15, color="#2196F3")

    if baseline is not None:
        ax.axhline(y=baseline, color="gray", linestyle="--",
                   linewidth=1.2, label=f"Baseline (random) = {baseline:.3f}")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)

    if save_path:
        _savefig(fig, Path(save_path))
    else:
        plt.show()


# ──────────────────────── 混淆矩阵 ────────────────────────

def plot_confusion_matrix(cm: np.ndarray,
                           labels: list = None,
                           title: str = "Confusion Matrix",
                           save_path: str = None):
    """
    绘制混淆矩阵热图。

    cm 格式（行=真实，列=预测）：
        [[TN, FP],
         [FN, TP]]
    """
    if labels is None:
        labels = ["Neg (-1)", "Pos (+1)"]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label",      fontsize=11)
    ax.set_title(title, fontsize=12)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=14, fontweight="bold")

    if save_path:
        _savefig(fig, Path(save_path))
    else:
        plt.show()


# ──────────────────────── SVM CV 对比 ────────────────────────

def plot_svm_cv_results(cv_results: list, save_path: str = None):
    """
    绘制 SVM 交叉验证 AUPRC 对比条形图。
    按核函数分组，同组内按参数排列。
    """
    if not cv_results:
        return

    kernels  = ["linear", "rbf", "poly"]
    colors   = {"linear": "#4CAF50", "rbf": "#2196F3", "poly": "#FF9800"}
    patches  = [mpatches.Patch(color=colors[k], label=k) for k in kernels]

    fig, ax = plt.subplots(figsize=(max(8, len(cv_results) * 0.6), 5))

    xs       = np.arange(len(cv_results))
    bar_cols = [colors.get(r["params"].get("kernel", "rbf"), "#9E9E9E")
                for r in cv_results]
    means    = [r["mean_auprc"] for r in cv_results]
    stds     = [r["std_auprc"]  for r in cv_results]

    ax.bar(xs, means, color=bar_cols, width=0.7, alpha=0.85,
           yerr=stds, capsize=4, error_kw={"elinewidth": 1.2})

    # 标注最高值
    best_idx = int(np.argmax(means))
    ax.annotate(f"Best\n{means[best_idx]:.4f}",
                xy=(xs[best_idx], means[best_idx]),
                xytext=(xs[best_idx], means[best_idx] + max(stds) + 0.01),
                ha="center", fontsize=8, color="red",
                arrowprops=dict(arrowstyle="->", color="red", lw=1))

    # X 轴标签
    xlabels = []
    for r in cv_results:
        p = r["params"]
        k = p.get("kernel", "")
        c = p.get("C", "")
        g = p.get("gamma", "")
        d = p.get("degree", "")
        lbl = f"{k}\nC={c}"
        if g:
            lbl += f"\ng={g}"
        if d:
            lbl += f"\nd={d}"
        xlabels.append(lbl)

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_ylabel("AUPRC (Mean ± Std)", fontsize=11)
    ax.set_title("SVM Cross-Validation AUPRC by Parameter Combination", fontsize=12)
    ax.set_ylim([max(0, min(means) - 0.05), min(1, max(means) + 0.08)])
    ax.legend(handles=patches, fontsize=10, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    if save_path:
        _savefig(fig, Path(save_path))
    else:
        plt.show()


# ──────────────────────── RF OOB 对比 ────────────────────────

def plot_rf_oob_results(oob_results: list, save_path: str = None):
    """绘制 RF 各参数组合的 OOB 误差对比条形图。"""
    if not oob_results:
        return

    fig, ax = plt.subplots(figsize=(max(7, len(oob_results) * 0.7), 5))
    xs   = np.arange(len(oob_results))
    errs = [r["oob_error"] for r in oob_results]
    bar_colors = ["#E53935" if e == min(errs) else "#90CAF9" for e in errs]

    bars = ax.bar(xs, errs, color=bar_colors, width=0.7, alpha=0.85)

    # 在柱顶显示数值
    for bar, e in zip(bars, errs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{e:.4f}", ha="center", va="bottom", fontsize=8)

    xlabels = []
    for r in oob_results:
        p = r["params"]
        lbl = (f"n={p.get('n_estimators','')}\n"
               f"d={p.get('max_depth','')}\n"
               f"f={p.get('max_features','')}")
        xlabels.append(lbl)

    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_ylabel("OOB Error Rate", fontsize=11)
    ax.set_title("Random Forest OOB Error by Parameter Combination", fontsize=12)
    ax.set_ylim([0, min(1, max(errs) + 0.05)])
    ax.grid(axis="y", alpha=0.3)

    best_patch = mpatches.Patch(color="#E53935", label="Best (lowest OOB error)")
    ax.legend(handles=[best_patch], fontsize=10)

    if save_path:
        _savefig(fig, Path(save_path))
    else:
        plt.show()


# ──────────────────────── 指标对比 ────────────────────────

def plot_metrics_comparison(svm_metrics: dict, rf_metrics: dict,
                             save_path: str = None):
    """绘制 SVM 和 RF 主要指标对比柱状图。"""
    metric_keys  = ["accuracy", "precision", "recall", "f1", "auprc"]
    metric_names = ["Accuracy", "Precision", "Recall", "F1", "AUPRC"]

    svm_vals = [svm_metrics.get(k, 0) for k in metric_keys]
    rf_vals  = [rf_metrics.get(k, 0)  for k in metric_keys]

    x    = np.arange(len(metric_keys))
    w    = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))

    bars1 = ax.bar(x - w/2, svm_vals, w, label="SVM (SMO)", color="#2196F3", alpha=0.85)
    bars2 = ax.bar(x + w/2, rf_vals,  w, label="Random Forest", color="#4CAF50", alpha=0.85)

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("SVM vs Random Forest — Test Set Metrics", fontsize=12)
    ax.set_ylim([0, 1.12])
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    if save_path:
        _savefig(fig, Path(save_path))
    else:
        plt.show()


# ──────────────────────── SMO 训练曲线 ────────────────────────

def plot_training_curve(iter_changes: list, save_path: str = None):
    """绘制 SMO 每轮迭代的 alpha 更新次数曲线。"""
    fig, ax = plt.subplots(figsize=_FIGSIZE_STD)
    ax.plot(iter_changes, linewidth=1.5, color="#7B1FA2", marker="o",
            markersize=2, label="# alpha updates per pass")
    ax.set_xlabel("Pass (outer iteration)", fontsize=11)
    ax.set_ylabel("Number of alpha updates", fontsize=11)
    ax.set_title("SMO Training Convergence", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    if save_path:
        _savefig(fig, Path(save_path))
    else:
        plt.show()
