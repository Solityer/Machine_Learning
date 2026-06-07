# README 模板（普通字符串，不是 f-string）
# 动态内容用 {PLACEHOLDER} 形式替换

SECTION_HEADER = """# 使用 RNN 识别垃圾短信

姓名：XXX  &nbsp; 学号：XXX  &nbsp; 学院：XXX

---
"""

SECTION_KEYWORDS = """
## 关键词

循环神经网络、LSTM、垃圾短信识别、Word Embedding、Batch Normalization、Layer Normalization、F1-score、AUPRC

---
"""

SECTION_ALGORITHM = """
## 4 算法原理

### 4.1 LSTM

LSTM（Long Short-Term Memory）通过引入门控机制解决了传统 RNN 的梯度消失问题。LSTM 的核心公式如下：

**遗忘门**（公式 1）：$f_t = \\sigma(W_f \\cdot [h_{t-1}, x_t] + b_f)$

**输入门**（公式 2）：$i_t = \\sigma(W_i \\cdot [h_{t-1}, x_t] + b_i)$

**候选细胞状态**（公式 3）：$\\tilde{C}_t = \\tanh(W_C \\cdot [h_{t-1}, x_t] + b_C)$

**细胞状态更新**（公式 4）：$C_t = f_t \\odot C_{t-1} + i_t \\odot \\tilde{C}_t$

**输出门**（公式 5）：$o_t = \\sigma(W_o \\cdot [h_{t-1}, x_t] + b_o)$

**隐藏状态**（公式 6）：$h_t = o_t \\odot \\tanh(C_t)$

### 4.2 二分类损失函数

使用 BCEWithLogitsLoss（带 pos_weight 的二元交叉熵，公式 7）：

$\\mathcal{L} = -\\frac{1}{N} \\sum_{i=1}^{N} \\left[ w_+ y_i \\log(\\sigma(\\hat{y}_i)) + (1-y_i) \\log(1 - \\sigma(\\hat{y}_i)) \\right]$

其中 $w_+$ = pos_weight，用于处理类别不平衡。

### 4.3 Batch Normalization（手写）

BN 对 batch 维度统计每个特征的均值和方差：

- **batch 均值**（公式 8）：$\\mu_B = \\frac{1}{N} \\sum_{i=1}^{N} x_i$
- **batch 方差**（公式 9）：$\\sigma_B^2 = \\frac{1}{N} \\sum_{i=1}^{N} (x_i - \\mu_B)^2$
- **归一化**（公式 10）：$\\hat{x}_i = \\frac{x_i - \\mu_B}{\\sqrt{\\sigma_B^2 + \\epsilon}}$
- **缩放平移**（公式 11）：$y_i = \\gamma \\hat{x}_i + \\beta$（gamma 和 beta 可学习）

训练时维护滑动均值和滑动方差（momentum=0.1），推理时使用滑动统计量。

### 4.4 Layer Normalization（手写）

LN 对每个样本的所有特征维度统计：

- **单样本均值**（公式 12）：$\\mu_i = \\frac{1}{C} \\sum_{j=1}^{C} x_{ij}$
- **单样本方差**（公式 13）：$\\sigma_i^2 = \\frac{1}{C} \\sum_{j=1}^{C} (x_{ij} - \\mu_i)^2$
- **归一化**（公式 14）：$\\hat{x}_{ij} = \\frac{x_{ij} - \\mu_i}{\\sqrt{\\sigma_i^2 + \\epsilon}}$

**BN vs LN 的区别**：BN 沿 batch 维度统计，适合大 batch 固定结构的 CNN；LN 沿特征维度统计，不依赖 batch size，适合序列/RNN/NLP 任务，对 batch size 变化不敏感。

### 4.5 评价指标定义

- **Precision**（公式 15）：$\\text{Precision} = \\frac{TP}{TP + FP}$
- **Recall**（公式 16）：$\\text{Recall} = \\frac{TP}{TP + FN}$
- **F1**（公式 17）：$F1 = \\frac{2 \\times \\text{Precision} \\times \\text{Recall}}{\\text{Precision} + \\text{Recall}}$
- **AUPRC**：PR 曲线下面积，对类别不平衡更敏感，是垃圾短信识别的核心指标。

---
"""

SECTION_CODE = """
## 6 代码实现说明

### 6.1 代码文件结构

```
work/5/
├── dataset/
│   └── spam.csv
├── src/
│   ├── config.py          # 实验配置（三组超参数）
│   ├── data_utils.py      # 数据扫描、读取、清洗、划分
│   ├── text_preprocess.py # 文本清洗、分词、词表构建、编码
│   ├── dataset.py         # SMSDataset / DataLoader
│   ├── normalization.py   # 手写 CustomBatchNorm1d / CustomLayerNorm
│   ├── models.py          # TextRNNClassifier（含三种 norm_type）
│   ├── train_utils.py     # 训练循环、评估、checkpoint 保存
│   ├── metrics.py         # 手写 accuracy/precision/recall/F1/AUPRC
│   └── visualization.py   # 曲线图、混淆矩阵、对比图
├── run_experiment5.py     # 统一入口
├── requirements.txt
├── README.md
└── outputs/
    ├── figures/           # 所有图片
    ├── results/           # JSON/CSV 结果文件
    └── models/            # best checkpoint
```

### 6.2 核心实现说明

- **手写 BN**（`normalization.py`）：`CustomBatchNorm1d`，沿 batch 维度计算均值/方差，
  维护 running_mean/running_var，**未调用** `torch.nn.BatchNorm1d`。
- **手写 LN**（`normalization.py`）：`CustomLayerNorm`，沿特征维度计算单样本均值/方差，
  **未调用** `torch.nn.LayerNorm`。
- **训练框架**：纯 PyTorch，自定义 Dataset/DataLoader/训练循环，
  **未使用** PyTorch Lightning/fastai/Keras。

### 6.3 如何运行

```bash
# 切换到 work/5 目录
cd work/5

# 安装依赖
pip install -r requirements.txt

# 正式训练（推荐）
./.venv/bin/python main.py --epochs 15 --batch_size 64 --device auto

# 快速验证代码可运行
./.venv/bin/python main.py --quick_test

# 指定设备
./.venv/bin/python main.py --device cuda --epochs 15
```

### 6.4 输出文件

| 文件 | 说明 |
|------|------|
| `outputs/results/dataset_summary.json` | 数据集划分摘要 |
| `outputs/results/vocab.json` | 词表 |
| `outputs/results/token_freq.json` | Token 频率 |
| `outputs/results/text_length_stats.json` | 文本长度统计 |
| `outputs/results/history_<config>.csv` | 训练历史 |
| `outputs/results/experiment_summary.json` | 三组模型测试结果汇总 |
| `outputs/models/best_<config>.pt` | 最佳模型 checkpoint |
| `outputs/figures/<config>_curves.png` | 各组训练曲线 |
| `outputs/figures/comparison_curves.png` | 三组对比曲线 |
| `outputs/figures/pr_curves.png` | PR 曲线对比 |
| `outputs/figures/confusion_matrix_<config>.png` | 混淆矩阵 |
| `outputs/figures/metrics_comparison.png` | 指标对比柱状图 |

---
"""

SECTION_CONCLUSION = """
## 8 结论

本实验成功实现了基于 LSTM 的垃圾短信二分类识别，对比了三种归一化策略（无归一化/手写BN/手写LN）。主要结论：

1. LSTM 能有效识别垃圾短信，结合 pos_weight 处理类别不平衡后，spam recall 明显提升。
2. BN 对 RNN 的作用：BN 能一定程度提升训练稳定性和收敛速度，但对序列模型效果有限，
   可能因为 RNN 每步的 batch 统计特性不同。
3. LN 的优势：LN 对每个样本独立归一化，天然适合序列模型，通常能带来更好的泛化性能。
4. 类别不平衡处理：pos_weight 有效提升了对 spam 的召回率，减少漏报。

**后续改进方向**：
- 使用更好的分词工具（如 NLTK tokenizer）
- 使用预训练词向量（GloVe / fastText）
- 双向 LSTM + 注意力机制
- 阈值调优（基于验证集 F1 选择最优阈值）
- 数据增强（如同义词替换）

---
"""

SECTION_REFERENCES = """
## 参考文献

1. **数据集**：SMS Spam Collection Dataset.
   https://www.kaggle.com/uciml/sms-spam-collection-dataset
2. **LSTM**：Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory.
   *Neural computation*, 9(8), 1735-1780.
3. **Batch Normalization**：Ioffe, S., & Szegedy, C. (2015). Batch normalization:
   Accelerating deep network training by reducing internal covariate shift. *ICML*.
4. **Layer Normalization**：Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016).
   Layer normalization. *arXiv:1607.06450*.
5. **PyTorch**：Paszke, A., et al. (2019). PyTorch: An imperative style,
   high-performance deep learning library. *NeurIPS*.

---

## 任务分工

本人独立完成数据处理、模型设计、BN/LN 手写实现、训练实验与结果分析。
（可按实际情况修改）
"""
