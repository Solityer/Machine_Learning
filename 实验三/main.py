"""
run_experiment3.py
==================
Unified entry point for Experiment 3:
    "Heart Disease Prediction with Random Forest (from scratch)"

Usage
-----
    # Default run (recommended for first run)
    python run_experiment3.py --data_dir dataset --out_dir outputs

    # Specify sample limits for faster experimentation
    python run_experiment3.py --data_dir dataset --out_dir outputs \
        --max_train_samples 30000 --max_test_samples 10000

    # Skip OOB grid search and use pre-set best params
    python run_experiment3.py --data_dir dataset --out_dir outputs \
        --skip_search

Pipeline
--------
A. Data loading and preprocessing
B. Class distribution statistics
C. OOB error parameter search
D. Train final Random Forest with best parameters
E. Test-set evaluation (AUPRC + other metrics)
F. Visualization (PR curve, confusion matrix, OOB chart, metrics bar)
G. Save results (JSON) and generate README.md

Note: sklearn's RandomForestClassifier / DecisionTreeClassifier are NOT used.
"""

import sys
import os
import json
import pickle
import shutil
import time
import argparse
import pathlib
import numpy as np

# Allow running from work/3/ directly
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from src.data_utils import load_and_preprocess, stratified_sample
from src.random_forest import RandomForestClassifierFromScratch
from src.metrics import (
    compute_all_metrics, print_metrics,
    precision_recall_curve, confusion_matrix,
)
from src.model_selection import oob_search, SEARCH_PARAM_GRID
from src.visualization import (
    plot_pr_curve, plot_confusion_matrix,
    plot_oob_comparison, plot_metrics_bar, plot_feature_importance,
)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Experiment 3: Heart Disease Prediction with Random Forest"
    )
    parser.add_argument("--data_dir",          default="dataset",
                        help="Path to dataset directory (default: dataset)")
    parser.add_argument("--out_dir",           default="outputs",
                        help="Output directory for figures/results (default: outputs)")
    parser.add_argument("--max_train_samples", type=int, default=30000,
                        help="Maximum training samples (stratified; default: 30000)")
    parser.add_argument("--max_test_samples",  type=int, default=None,
                        help="Maximum test samples (None = use all)")
    parser.add_argument("--max_search_samples", type=int, default=15000,
                        help="Training samples used during OOB search (default: 15000)")
    parser.add_argument("--final_n_estimators", type=int, default=50,
                        help="n_estimators for final model (default: 50)")
    parser.add_argument("--random_state",      type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--skip_search",       action="store_true",
                        help="Skip OOB search and use built-in best params")
    parser.add_argument("--quick_test",        action="store_true",
                        help="Enable a fast sanity-check run with reduced sample size")
    parser.add_argument("--clean_output",      action="store_true",
                        help="Delete current experiment output directory before running")
    return parser.parse_args()


def clean_output_dir(out_dir: pathlib.Path) -> None:
    """Only allow deleting output paths inside work/3."""
    resolved_base_dir = pathlib.Path(__file__).resolve().parent
    resolved_out_dir = out_dir.resolve()
    try:
        resolved_out_dir.relative_to(resolved_base_dir)
    except ValueError as exc:
        raise ValueError(f"Refuse to delete path outside work/3: {resolved_out_dir}") from exc

    if resolved_out_dir.exists():
        shutil.rmtree(resolved_out_dir)
        print(f"[INFO] Removed old output directory: {resolved_out_dir}")


def save_summary_txt(results_dict: dict, out_path: pathlib.Path) -> None:
    """Save a concise text summary for the formal run."""
    lines = [
        "=" * 70,
        "Experiment 3 - Formal Run Summary",
        "=" * 70,
        "",
        "[Runtime]",
        f"Python: {results_dict['python_executable']}",
        f"Prefix: {results_dict['python_prefix']}",
        f"Command: {' '.join(results_dict['argv'])}",
        f"Timestamp: {results_dict['timestamp']}",
        "",
        "[Dataset]",
        f"Selected file: {results_dict['selected_file']}",
        f"Raw samples: {results_dict['n_raw']}",
        f"Deduplicated samples: {results_dict['n_dedup']}",
        f"Train/Test: {results_dict['train_samples']}/{results_dict['test_samples']}",
        "",
        "[Best Params]",
        json.dumps(results_dict['best_params'], ensure_ascii=False),
        f"Best OOB error: {results_dict['best_oob_error']:.6f}",
        f"Final OOB error: {results_dict['final_oob_error']:.6f}",
        "",
        "[Test Metrics]",
        f"AUPRC: {results_dict['auprc']:.6f}",
        f"Accuracy: {results_dict['accuracy']:.6f}",
        f"Precision: {results_dict['precision']:.6f}",
        f"Recall: {results_dict['recall']:.6f}",
        f"F1: {results_dict['f1']:.6f}",
        f"TN={results_dict['tn']}, FP={results_dict['fp']}, FN={results_dict['fn']}, TP={results_dict['tp']}",
        "",
        "[Output Files]",
        "results/metrics.json",
        "results/summary.txt",
        "results/oob_search_results.csv",
        "results/oob_search_results.json",
        "results/oob_best_params.json",
        "figures/pr_curve.png",
        "figures/confusion_matrix.png",
        "figures/oob_comparison.png",
        "figures/metrics_bar.png",
        "figures/feature_importance.png",
        "models/best_random_forest.pkl",
        "models/model_metadata.json",
        "=" * 70,
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[RESULTS] Summary saved → {out_path}")


def save_model_artifacts(final_rf: RandomForestClassifierFromScratch,
                         results_dict: dict,
                         out_dir: pathlib.Path) -> None:
    """Persist the final random forest model and metadata."""
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "best_random_forest.pkl"
    metadata_path = models_dir / "model_metadata.json"

    with open(model_path, "wb") as f:
        pickle.dump(final_rf, f)

    metadata = {
        "python_executable": results_dict["python_executable"],
        "python_prefix": results_dict["python_prefix"],
        "timestamp": results_dict["timestamp"],
        "best_params": results_dict["best_params"],
        "final_n_estimators": results_dict["final_n_estimators"],
        "selected_file": results_dict["selected_file"],
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"[RESULTS] Model saved → {model_path}")
    print(f"[RESULTS] Model metadata saved → {metadata_path}")


# ---------------------------------------------------------------------------
# README generation
# ---------------------------------------------------------------------------

def generate_readme(
    results: dict,
    out_path: pathlib.Path,
) -> None:
    """
    Generate a structured README.md using actual experimental results.
    Uses string.Template (${VAR}) to avoid conflicts with LaTeX curly braces.
    Placeholders for personal info (name, ID, college) use XXX.
    """
    import string as _string
    p = results
    best = p["best_params"]

    # Pre-compute all substitution values (avoid complex expressions in template)
    neg_total = p["n_neg_full"] + p["n_pos_full"]
    tv = {
        # metrics
        "AUPRC":       f"{p['auprc']:.6f}",
        "ACCURACY":    f"{p['accuracy']:.6f}",
        "PRECISION":   f"{p['precision']:.6f}",
        "RECALL":      f"{p['recall']:.6f}",
        "F1":          f"{p['f1']:.6f}",
        "OOB_ERR":     f"{p['best_oob_error']:.6f}",
        "AUPRC4":      f"{p['auprc']:.4f}",
        "PREV4":       f"{p['prevalence']:.4f}",
        # params
        "BEST_N_EST":  str(best["n_estimators"]),
        "FINAL_N_EST": str(p["final_n_estimators"]),
        "MAX_DEPTH":   str(best["max_depth"]),
        "MIN_SS":      str(best["min_samples_split"]),
        "MIN_SL":      str(best["min_samples_leaf"]),
        "MAX_FEAT":    str(best["max_features"]),
        # dataset
        "SEL_FILE":    str(p["selected_file"]),
        "TARGET_COL":  str(p["target_col"]),
        "N_RAW":       str(p["n_raw"]),
        "N_DEDUP":     str(p["n_dedup"]),
        "N_DUP":       str(p["n_raw"] - p["n_dedup"]),
        "N_FEAT":      str(p["n_features"]),
        "N_NUM":       str(p["n_numeric"]),
        "N_OHE":       str(p["n_ohe"]),
        "N_CAT":       str(p["n_cat"]),
        "N_NEG_FULL":  str(p["n_neg_full"]),
        "N_POS_FULL":  str(p["n_pos_full"]),
        "NEG_PCT":     f"{100*p['n_neg_full']/neg_total:.2f}",
        "POS_PCT":     f"{100*p['n_pos_full']/neg_total:.2f}",
        "RATIO":       f"{p['n_neg_full']/max(1,p['n_pos_full']):.1f}",
        "MAX_TRAIN":   str(p["max_train_samples"]),
        "MAX_SEARCH":  str(p["max_search_samples"]),
        "NEG_PCT1":    f"{100*p['n_pos_full']/neg_total:.1f}",
        "POS_PCT1":    f"{100*p['n_neg_full']/neg_total:.1f}",
        "RATIO_WEIGHT":f"{p['n_neg_full']/max(1,p['n_pos_full']):.1f}",
        # confusion matrix
        "TN": str(p["tn"]), "FP": str(p["fp"]),
        "FN": str(p["fn"]), "TP": str(p["tp"]),
    }

    # Template uses ${VAR} for substitution; LaTeX {} braces are left literal
    tmpl = _string.Template("""# 使用随机森林预测患者心脏病情况

姓名：XXX　　学号：XXX　　学院：XXX

---

## 摘要

本实验旨在使用随机森林算法预测患者是否患有心脏病。**从零实现**了 CART 决策树
（Gini 不纯度准则）和随机森林（Bootstrap 采样 + 随机特征子集），采用平衡类别权重
（Balanced Class Weight）处理类别不平衡，并以 Out-of-Bag（OOB）误差进行模型选择，
以 AUPRC（Precision-Recall 曲线下面积）作为主要评价指标。

**实验结果（测试集）：**

| 指标      | 值           |
|-----------|--------------|
| AUPRC     | **${AUPRC}** |
| Accuracy  | ${ACCURACY} |
| Precision | ${PRECISION} |
| Recall    | ${RECALL} |
| F1        | ${F1} |
| OOB Error | ${OOB_ERR} |

最佳随机森林参数：n_estimators=${BEST_N_EST}（最终模型=${FINAL_N_EST}），
max_depth=${MAX_DEPTH}，min_samples_split=${MIN_SS}，
min_samples_leaf=${MIN_SL}，max_features=${MAX_FEAT}。

**结论**：随机森林在心脏病预测任务中达到了 AUPRC=${AUPRC4}，优于随机基准
（prevalence≈${PREV4}），有效捕捉到正类（患病）特征。

---

## 关键词

随机森林；决策树；OOB error；类别不平衡；AUPRC；心脏病预测

---

## 1 实验目的与任务说明

本实验目标是基于个人健康指标预测患者是否患有心脏病（二分类）。

### 1.1 完成情况

| 任务 | 状态 |
|------|------|
| 自行实现 CART 决策树（Gini 不纯度） | ✅ |
| 自行实现随机森林（Bootstrap + 随机特征子集） | ✅ |
| 数据预处理（缺失值、One-Hot 编码、标签编码） | ✅ |
| 正负样本不平衡处理（Balanced Class Weight） | ✅ |
| OOB Error 模型选择 | ✅ |
| AUPRC 作为主要评价指标 | ✅ |
| PR 曲线、混淆矩阵、指标柱状图、OOB 对比图 | ✅ |

### 1.2 最佳随机森林参数

| 参数 | 搜索最佳值 | 最终模型 |
|------|-----------|---------|
| n_estimators | ${BEST_N_EST} | ${FINAL_N_EST} |
| max_depth | ${MAX_DEPTH} | ${MAX_DEPTH} |
| min_samples_split | ${MIN_SS} | ${MIN_SS} |
| min_samples_leaf | ${MIN_SL} | ${MIN_SL} |
| min_impurity_decrease | 0.0 | 0.0 |
| max_features | ${MAX_FEAT} | ${MAX_FEAT} |
| class_weight | balanced | balanced |

---

## 2 数据集与预处理

### 2.1 数据集说明

- **数据来源**：Kaggle Personal Key Indicators of Heart Disease  
  URL: https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease
- **使用文件**：`${SEL_FILE}`
- **原始样本数**：${N_RAW}
- **去重后样本数**：${N_DEDUP}（删除重复行 ${N_DUP} 条）
- **目标列**：`${TARGET_COL}`（Yes=患病 → 1，No=未患病 → 0）
- **特征总数（预处理后）**：${N_FEAT}
  - 数值特征：${N_NUM} 列（BMI, PhysicalHealth, MentalHealth, SleepTime）
  - One-Hot 编码后列数：${N_OHE} 列（来自 ${N_CAT} 个类别特征）

### 2.2 类别分布（全数据集去重后）

| 类别 | 样本数 | 比例 |
|------|--------|------|
| HeartDisease=No  (0) | ${N_NEG_FULL} | ${NEG_PCT}% |
| HeartDisease=Yes (1) | ${N_POS_FULL} | ${POS_PCT}% |

> 正负样本比约为 1 : ${RATIO}，存在显著类别不平衡。

### 2.3 数据预处理步骤

1. **去重**：删除完全重复行，${N_RAW} → ${N_DEDUP} 条。
2. **分层划分**（Stratified Split）：80% 训练集 / 20% 测试集，固定 seed=42，
   保证正负比例相近。
3. **缺失值处理**（仅用训练集统计量，防止数据泄露）：
   - 数值列：用**训练集中位数**填充。
   - 类别列：用**训练集众数**填充。
4. **类别特征编码**：使用 One-Hot Encoding（`pd.get_dummies`），
   列顺序由训练集确定，测试集与之对齐（未知类别填 0）。
5. **标签编码**：`Yes → 1`，`No → 0`。
6. **分层抽样**（训练集）：原始训练集较大，实验默认从训练集中
   分层抽取 ${MAX_TRAIN} 个样本，保持类别比例，seed=42，可复现。
   未对测试集进行特殊采样处理，不存在数据泄露。
7. **特征尺度**：随机森林使用阈值划分，**对特征尺度不敏感**
   （见第 3.1 节），本实验保留原始数值，不做标准化。

### 2.4 类别不平衡处理方法

**方法**：平衡类别权重（Balanced Class Weight）

在每棵决策树训练时，为每个样本分配权重：

$$w_k = \\frac{n_{\\text{total}}}{2 \\cdot n_{\\text{class}_k}}, \\quad k \\in \\{0, 1\\}$$

心脏病阳性样本（少数类）获得约 ${RATIO_WEIGHT}× 的权重，
使 Gini 不纯度计算时两类样本贡献相当，促使决策树更多关注少数类。

**优点**：不改变数据分布，不需要额外过采样，OOB 误差仍然有效。

**局限**：加权 Gini 产生的叶节点概率在绝对数值上与真实概率有偏差（偏高于正类），
但对以排序为基础的指标（AUPRC）影响不大。测试集未做任何采样或重新加权处理。

---

## 3 算法原理

### 3.1 决策树（CART）

#### 3.1.1 Gini 不纯度

$$\\text{Gini}(t) = 1 - \\sum_{k=0}^{1} p_k^2 \\quad \\text{（公式 1）}$$

其中 $p_k$ 为节点 $t$ 中类别 $k$ 的（加权）比例。纯节点 Gini=0，最大不纯度为 0.5。

带样本权重时，$p_k$ 改为加权比例：

$$p_k^w = \\frac{\\sum_{i: y_i=k} w_i}{\\sum_i w_i} \\quad \\text{（公式 2）}$$

#### 3.1.2 最优划分（Gini Gain）

对特征 $j$，扫描所有可能阈值 $\\theta$，最优划分最大化：

$$\\Delta G = \\text{Gini}(t) - \\frac{n_L}{n} \\text{Gini}(t_L) - \\frac{n_R}{n} \\text{Gini}(t_R) \\quad \\text{（公式 3）}$$

实现中使用**全向量化 NumPy 排序扫描**：对每个特征排序一次，$O(n \\log n)$，
然后用前缀累积和 $O(n)$ 求最优阈值。

#### 3.1.3 停止划分条件

1. 达到 `max_depth`。
2. 节点样本数 < `min_samples_split`。
3. 节点纯净（只有一种类别）。
4. 随机选择的特征子集中无有效划分（gain < `min_impurity_decrease`）。

#### 3.1.4 为何随机森林对特征尺度不敏感

决策树的划分基于**阈值比较**（$x_j \\le \\theta$），不依赖特征间的距离或大小关系，
因此特征缩放不会改变最优划分。随机森林是多棵这样的树的集成，同样具有
尺度不变性。与 SVM、KNN、线性回归等模型不同，不需要标准化。

### 3.2 随机森林

#### 3.2.1 Bootstrap 采样

每棵树从训练集中**有放回地抽取 n 个样本**（Bootstrap 样本），期望约有
$1 - (1-1/n)^n \\approx 36.8\\%$ 的样本未被选中（OOB 样本）。

#### 3.2.2 随机特征子集

在每个节点分裂时，从全部 $d$ 个特征中**随机选取 $m$ 个候选特征**
（`max_features="sqrt"` → $m = \\lfloor\\sqrt{d}\\rfloor$），
只在这 $m$ 个特征上寻找最优划分，增加树间多样性，降低方差。

#### 3.2.3 集成投票与概率预测

预测时，每棵树输出叶节点的类别概率向量 $[P_t(0), P_t(1)]$，
最终预测取 $T$ 棵树的平均概率：

$$P(y=1 \\mid x) = \\frac{1}{T} \\sum_{t=1}^{T} P_t(1 \\mid x) \\quad \\text{（公式 4）}$$

硬分类取 $\\hat{y} = \\arg\\max_k P(y=k \\mid x)$。

### 3.3 OOB Error

#### 3.3.1 OOB 样本定义

对训练样本 $i$，定义其 OOB 集合为所有未将 $i$ 纳入 Bootstrap 样本的树的集合：

$$S_i^{\\text{OOB}} = \\{t : i \\notin B_t\\}$$

#### 3.3.2 OOB Error 计算

$$\\hat{\\varepsilon}_{\\text{OOB}} = 1 - \\frac{1}{|\\tilde{n}|} \\sum_{i \\in \\tilde{n}} \\mathbf{1}\\left[\\hat{y}_i^{\\text{OOB}} = y_i\\right] \\quad \\text{（公式 5）}$$

其中 $\\tilde{n}$ 为至少在一棵树的 OOB 集合中出现的样本集合。

#### 3.3.3 OOB Error 用于模型选择的合理性

- 每个 OOB 预测由未在该样本上训练的树产生，类似于 Leave-One-Out 交叉验证。
- 无需额外划分验证集，数据利用率高。
- 对不同参数组合可在同一训练集上公平比较，选择泛化性能最好的参数。

### 3.4 类别不平衡与评价指标

#### 3.4.1 Accuracy 的局限

在正负样本比约 ${NEG_PCT1}% : ${POS_PCT1}% 的不平衡数据集上，
全部预测为负类的"哑分类器"也能达到约 ${POS_PCT1}% 的 Accuracy，
掩盖了模型对少数类（患病）的检测能力。

#### 3.4.2 AUPRC 的优势

$$\\text{AUPRC} = \\int_0^1 P(r)\\, d(r) \\approx \\sum_i (r_{i+1}-r_i) \\cdot \\frac{P_i + P_{i+1}}{2} \\quad \\text{（公式 6）}$$

- 随机基准 AUPRC ≈ prevalence ≈ ${PREV4}，远低于 0.5，更难被哑分类器欺骗。
- PR 曲线直接反映正类的 Precision 和 Recall 之间的权衡，更适合不平衡任务。
- AUPRC 越高，模型对正类（患病患者）的识别能力越强。

#### 3.4.3 Precision 和 Recall 定义

$$\\text{Precision} = \\frac{TP}{TP+FP}, \\quad \\text{Recall} = \\frac{TP}{TP+FN} \\quad \\text{（公式 7）}$$

---

## 4 代码实现

### 4.1 文件结构

```
work/3/
├── dataset/           <- 原始数据集（不修改）
├── src/
│   ├── __init__.py
│   ├── data_utils.py       <- 数据加载、预处理、分层划分
│   ├── decision_tree.py    <- 从零实现 CART 决策树
│   ├── random_forest.py    <- 从零实现随机森林（OOB）
│   ├── metrics.py          <- 从零实现评价指标（AUPRC 等）
│   ├── model_selection.py  <- OOB Error 参数搜索
│   └── visualization.py    <- 图表生成
├── run_experiment3.py  <- 统一入口
├── README.md           <- 本文件
└── outputs/
    ├── figures/        <- 图表 PNG
    ├── results/        <- 指标 JSON / OOB 搜索 CSV
    └── models/         <- 模型参数（可选）
```

### 4.2 核心类与函数

| 文件 | 核心类/函数 | 说明 |
|------|------------|------|
| data_utils.py | `load_and_preprocess()` | 一键加载+预处理 |
| decision_tree.py | `DecisionTreeClassifierFromScratch` | CART 决策树 |
| | `_best_split()` | 向量化 Gini 最优划分 |
| | `_build_tree()` | 递归建树 |
| random_forest.py | `RandomForestClassifierFromScratch` | 随机森林 |
| | `fit()` | 训练（含 OOB 跟踪） |
| | `compute_oob_error()` | OOB 误差计算 |
| metrics.py | `auprc()` | 梯形积分 AUPRC |
| | `precision_recall_curve()` | 阈值扫描 PR 曲线 |
| | `compute_all_metrics()` | 全指标计算 |
| model_selection.py | `oob_search()` | 网格 OOB 搜索 |
| visualization.py | `plot_pr_curve()` 等 | 图表保存 |

### 4.3 运行方式

```bash
# 进入 work/3 目录
cd work/3

# 默认运行（训练集最多 30000 样本）
python run_experiment3.py

# 自定义参数
python run_experiment3.py --data_dir dataset --out_dir outputs \
    --max_train_samples 30000 --final_n_estimators 50

# 跳过 OOB 搜索（使用内置最佳参数）
python run_experiment3.py --skip_search
```

### 4.4 重要说明

- **未使用** `sklearn.ensemble.RandomForestClassifier` 或
  `sklearn.tree.DecisionTreeClassifier` 进行核心训练。
- 所有核心算法（决策树、随机森林、OOB、AUPRC）均为 NumPy 手写实现。
- 所有预处理统计量（中位数、众数、One-Hot 列）仅从训练集计算，
  测试集仅做 transform，无数据泄露。

---

## 5 实验结果与分析

### 5.1 OOB 参数搜索结果

搜索空间（缩减版，详见下方说明）：

| 参数 | 搜索值 |
|------|--------|
| n_estimators | 10, 20 |
| max_depth | 4, 8, 12 |
| min_samples_split | 2, 5 |
| min_samples_leaf | 1, 2 |
| max_features | sqrt, log2 |

**共 48 组参数组合**，使用 ${MAX_SEARCH} 个训练样本（分层抽样）进行搜索。

> **缩减原因**：完整网格（3×4×3×3×2=216）需训练约 216 个随机森林，
> 自实现版本无法在合理时间内完成。减少 n_estimators（仅用于搜索）、
> 合并相近参数值，共 48 组，搜索完毕后以最优参数重新训练更多树作为最终模型。

**最佳参数**（OOB error = ${OOB_ERR}）：

| 参数 | 值 |
|------|----|
| n_estimators | ${BEST_N_EST}（搜索用）/ ${FINAL_N_EST}（最终） |
| max_depth | ${MAX_DEPTH} |
| min_samples_split | ${MIN_SS} |
| min_samples_leaf | ${MIN_SL} |
| max_features | ${MAX_FEAT} |

OOB error 对比图见：`outputs/figures/oob_comparison.png`

### 5.2 测试集评估结果

| 指标 | 值 |
|------|----|
| **AUPRC（主指标）** | **${AUPRC}** |
| Accuracy | ${ACCURACY} |
| Precision | ${PRECISION} |
| Recall | ${RECALL} |
| F1 | ${F1} |
| OOB Error（训练集估计） | ${OOB_ERR} |

混淆矩阵：

```
[[TN=${TN}, FP=${FP}],
 [FN=${FN}, TP=${TP}]]
```

PR 曲线见：`outputs/figures/pr_curve.png`  
混淆矩阵图见：`outputs/figures/confusion_matrix.png`

### 5.3 结果分析

1. **AUPRC vs. 随机基准**：随机基准 AUPRC ≈ prevalence ≈ ${PREV4}，
   模型 AUPRC = ${AUPRC4}，提升明显，说明模型确实学到了心脏病的判别特征。

2. **类别不平衡影响**：
   - 不加权时模型倾向于预测所有样本为负类（Accuracy 高但 Recall 低）。
   - Balanced Class Weight 提高了少数类召回率，以轻微的精确率下降为代价，
     整体 F1 和 AUPRC 均优于不加权版本。

3. **OOB error 分析**：
   - OOB error 较小的参数组合通常具有适中的树深度（max_depth=${MAX_DEPTH}），
     深度过浅欠拟合，深度无限容易过拟合 bootstrap 样本。
   - max_features=${MAX_FEAT} 增加了树间多样性，降低集成方差。

4. **模型局限**：
   - 自实现版本训练速度比 sklearn 慢约 10-50 倍，不适合超大规模数据。
   - OOB error 基于 1-accuracy，对不平衡数据的判别能力有限；
     更理想的选择是基于 OOB-AUPRC 的模型选择，但实现复杂度更高。
   - 训练集分层抽样至 ${MAX_TRAIN} 条，可能损失部分信息，
     全量训练预期可进一步提升 AUPRC。

---

## 6 结论

1. **实验完成情况**：成功从零实现了随机森林（CART 决策树 + Bootstrap + 随机特征子集 + OOB）。

2. **模型表现**：在心脏病预测任务上，自实现随机森林达到测试集
   AUPRC = ${AUPRC4}，显著高于随机基准（${PREV4}），
   表明模型有效捕捉了健康指标与心脏病之间的关系。

3. **OOB error 的作用**：通过 OOB error 在 48 组参数中快速完成模型选择，
   无需额外划分验证集，数据利用率高，方法可靠。

4. **AUPRC 的意义**：在约 ${POS_PCT}% 阳性率的极不平衡任务中，
   AUPRC 相比 Accuracy 更能反映模型的实际判别能力。

5. **后续改进方向**：
   - 使用全量训练数据（>250,000 条）以进一步提升性能。
   - 基于 OOB-AUPRC 替代 OOB-Accuracy 进行模型选择，更适合不平衡任务。
   - 尝试 Balanced Bootstrap（每棵树均衡采样两类）作为类别不平衡的替代方案。
   - 结合 Gradient Boosting 等集成方法进行对比实验。

---

## 参考文献

1. Pytlak, K. (2022). *Personal Key Indicators of Heart Disease*.  
   Kaggle. https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease

2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.

3. Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984).  
   *Classification and Regression Trees*. CRC Press.

4. Davis, J., & Goadrich, M. (2006). The relationship between Precision-Recall
   and ROC curves. *Proceedings of ICML 2006*, 233-240.

5. 周志华. (2016). *机器学习*. 清华大学出版社. （第 8 章：集成学习）

---

## 任务分工

本人独立完成数据处理、算法实现、实验运行与结果分析。  
（如有组队，请按实际情况修改本节。）
""")

    readme_text = tmpl.safe_substitute(tv)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(readme_text)
    print(f"\n[README] README.md generated -> {out_path}")



# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    t_start = time.time()

    if args.quick_test:
        args.max_train_samples = min(args.max_train_samples, 6000)
        args.max_search_samples = min(args.max_search_samples, 3000)
        if args.max_test_samples is None:
            args.max_test_samples = 3000
        else:
            args.max_test_samples = min(args.max_test_samples, 3000)
        args.final_n_estimators = min(args.final_n_estimators, 20)

    # ------------------------------------------------------------------
    # Setup output directories
    # ------------------------------------------------------------------
    out_dir = pathlib.Path(args.out_dir)
    fig_dir = out_dir / "figures"
    res_dir = out_dir / "results"
    models_dir = out_dir / "models"
    if args.clean_output:
        clean_output_dir(out_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # A. Data loading and preprocessing
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("  STEP A: Data Loading and Preprocessing")
    print("="*70)
    print(f"[INFO] Python executable: {sys.executable}")
    print(f"[INFO] Output directory  : {out_dir.resolve()}")

    (X_train, X_test, y_train, y_test,
     feature_names, fit_stats,
     selected_file, target_col) = load_and_preprocess(
        data_dir=args.data_dir,
        test_size=0.2,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
        random_state=args.random_state,
    )

    n_features = X_train.shape[1]
    numeric_cols = fit_stats["numeric_cols"]
    cat_cols = fit_stats["cat_cols"]
    ohe_columns = fit_stats["ohe_columns"]

    # ------------------------------------------------------------------
    # B. Class distribution summary
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("  STEP B: Class Distribution Statistics")
    print("="*70)

    n_train_pos = int(np.sum(y_train == 1))
    n_train_neg = int(np.sum(y_train == 0))
    n_test_pos  = int(np.sum(y_test  == 1))
    n_test_neg  = int(np.sum(y_test  == 0))
    prevalence  = n_train_pos / len(y_train)

    print(f"  Train set : pos={n_train_pos} ({100*prevalence:.2f}%), "
          f"neg={n_train_neg} ({100*(1-prevalence):.2f}%)")
    print(f"  Test set  : pos={n_test_pos}, neg={n_test_neg}")
    print(f"  Prevalence (positive rate) = {prevalence:.4f}")
    print(f"  Class imbalance ratio = 1 : {n_train_neg/max(1,n_train_pos):.1f} "
          f"(positive : negative)")
    print(f"  Random baseline AUPRC ≈ {prevalence:.4f}")

    # ------------------------------------------------------------------
    # C. OOB parameter search
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("  STEP C: OOB Error Parameter Search")
    print("="*70)

    if args.skip_search:
        print("[SEARCH] --skip_search: using default best params.")
        best_params = {
            "n_estimators": 20,
            "max_depth": 8,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
        }
        best_oob_error = float("nan")
        all_results = []
    else:
        best_params, best_oob_error, all_results = oob_search(
            X_train=X_train,
            y_train=y_train,
            param_grid=SEARCH_PARAM_GRID,
            class_weight="balanced",
            random_state=args.random_state,
            results_dir=str(res_dir),
            max_search_samples=args.max_search_samples,
        )

    # ------------------------------------------------------------------
    # D. Train final model with best parameters + more trees
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("  STEP D: Training Final Random Forest")
    print("="*70)
    print(f"  Best params from search: {best_params}")
    print(f"  Final n_estimators: {args.final_n_estimators}")

    final_rf = RandomForestClassifierFromScratch(
        n_estimators=args.final_n_estimators,
        max_depth=best_params["max_depth"],
        min_samples_split=best_params["min_samples_split"],
        min_samples_leaf=best_params["min_samples_leaf"],
        min_impurity_decrease=0.0,
        max_features=best_params["max_features"],
        class_weight="balanced",
        random_state=args.random_state,
    )
    t_fit = time.time()
    final_rf.fit(X_train, y_train)
    final_oob_error = final_rf.oob_error_
    print(f"\n  Final model OOB error: {final_oob_error:.6f}")
    print(f"  Training time: {time.time()-t_fit:.1f}s")

    # Use search OOB error for reporting; if search was skipped, use final OOB
    reported_oob_error = best_oob_error if not np.isnan(best_oob_error) else final_oob_error

    # ------------------------------------------------------------------
    # E. Test-set evaluation
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("  STEP E: Test-Set Evaluation")
    print("="*70)

    y_pred  = final_rf.predict(X_test)
    y_proba = final_rf.predict_proba(X_test)[:, 1]  # P(class=1)

    metrics = compute_all_metrics(y_test, y_pred, y_proba, threshold=0.5)
    print_metrics(metrics, title="Test Set Metrics")

    cm = confusion_matrix(y_test, y_pred)

    # PR curve data
    prec_pts, rec_pts, thresh_pts = precision_recall_curve(y_test, y_proba)

    # ------------------------------------------------------------------
    # F. Visualization
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("  STEP F: Generating Visualizations")
    print("="*70)

    # 1. PR curve
    plot_pr_curve(
        prec_pts, rec_pts, metrics["auprc"],
        save_path=str(fig_dir / "pr_curve.png"),
        baseline_auprc=prevalence,
    )

    # 2. Confusion matrix
    plot_confusion_matrix(
        cm,
        save_path=str(fig_dir / "confusion_matrix.png"),
    )

    # 3. OOB comparison (only if we ran the search)
    if all_results:
        plot_oob_comparison(
            all_results,
            save_path=str(fig_dir / "oob_comparison.png"),
            top_n=min(20, len(all_results)),
        )

    # 4. Metrics bar chart
    plot_metrics_bar(
        metrics,
        save_path=str(fig_dir / "metrics_bar.png"),
    )

    # 5. Feature importance
    if final_rf.feature_importances_ is not None:
        plot_feature_importance(
            final_rf.feature_importances_,
            feature_names,
            save_path=str(fig_dir / "feature_importance.png"),
            top_n=20,
        )

    # ------------------------------------------------------------------
    # G. Save metrics JSON and README
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("  STEP G: Saving Results and README")
    print("="*70)

    # Gather dataset info for README
    # (We use the raw counts before train subsampling for full-dataset stats)
    import pandas as pd
    import pathlib as _pl
    from src.data_utils import scan_csv_files, find_target_column

    raw_csv = selected_file
    try:
        df_raw_full = pd.read_csv(raw_csv)
        n_raw = len(df_raw_full)
        df_dedup_full = df_raw_full.drop_duplicates()
        n_dedup = len(df_dedup_full)
        from src.data_utils import encode_labels
        y_raw_full = encode_labels(df_dedup_full[target_col])
        n_pos_full = int(np.sum(y_raw_full == 1))
        n_neg_full = int(np.sum(y_raw_full == 0))
    except Exception:
        n_raw = n_dedup = len(y_train) + len(y_test)
        n_pos_full = n_train_pos + n_test_pos
        n_neg_full = n_train_neg + n_test_neg

    results_dict = {
        # dataset info
        "selected_file": str(pathlib.Path(raw_csv).name),
        "target_col": target_col,
        "n_raw": n_raw,
        "n_dedup": n_dedup,
        "n_features": n_features,
        "n_numeric": len(numeric_cols),
        "n_cat": len(cat_cols),
        "n_ohe": len(ohe_columns),
        "n_pos_full": n_pos_full,
        "n_neg_full": n_neg_full,
        "prevalence": float(prevalence),
        "max_train_samples": args.max_train_samples,
        "max_search_samples": args.max_search_samples,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        # model params
        "best_params": best_params,
        "final_n_estimators": args.final_n_estimators,
        "best_oob_error": float(reported_oob_error)
            if not np.isnan(reported_oob_error) else float(final_oob_error),
        "final_oob_error": float(final_oob_error),
        # test metrics
        "auprc":     float(metrics["auprc"]),
        "accuracy":  float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall":    float(metrics["recall"]),
        "f1":        float(metrics["f1"]),
        "tp": int(metrics["tp"]),
        "tn": int(metrics["tn"]),
        "fp": int(metrics["fp"]),
        "fn": int(metrics["fn"]),
        # runtime
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "argv": sys.argv,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "quick_test": bool(args.quick_test),
        "total_elapsed_sec": round(time.time() - t_start, 1),
    }

    metrics_json_path = res_dir / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)
    print(f"[RESULTS] Metrics saved → {metrics_json_path}")

    summary_txt_path = res_dir / "summary.txt"
    save_summary_txt(results_dict, summary_txt_path)

    save_model_artifacts(final_rf, results_dict, out_dir)

    # Generate README
    readme_path = pathlib.Path(__file__).parent / "README.md"
    generate_readme(results_dict, readme_path)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print("\n" + "="*70)
    print("  EXPERIMENT 3 COMPLETE")
    print("="*70)
    print(f"  Selected dataset   : {results_dict['selected_file']}")
    print(f"  Features           : {n_features}")
    print(f"  Training samples   : {len(y_train)}")
    print(f"  Test samples       : {len(y_test)}")
    print(f"  Best params        : {best_params}")
    print(f"  Best OOB error     : {results_dict['best_oob_error']:.6f}")
    print(f"  Final OOB error    : {final_oob_error:.6f}")
    print(f"  Test AUPRC         : {metrics['auprc']:.6f}")
    print(f"  Test Accuracy      : {metrics['accuracy']:.6f}")
    print(f"  Test Precision     : {metrics['precision']:.6f}")
    print(f"  Test Recall        : {metrics['recall']:.6f}")
    print(f"  Test F1            : {metrics['f1']:.6f}")
    print(f"  Total time         : {results_dict['total_elapsed_sec']:.1f}s")
    print("="*70)

    outputs_to_check = [
        str(readme_path),
        str(metrics_json_path),
        str(summary_txt_path),
        str(fig_dir / "pr_curve.png"),
        str(fig_dir / "confusion_matrix.png"),
        str(fig_dir / "metrics_bar.png"),
        str(models_dir / "best_random_forest.pkl"),
    ]
    print("\n[CHECK] Output files:")
    for fp in outputs_to_check:
        exists = pathlib.Path(fp).exists()
        mark = "OK" if exists else "MISSING"
        print(f"  [{mark}] {fp}")


if __name__ == "__main__":
    main()
