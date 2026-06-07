# 实验一：路面情况与驾驶风格识别

姓名：XXX  学号：XXX  学院：XXX

## Linux 运行记录

- 虚拟环境路径：`/home/match/work/1/.venv`
- 实际 Python 解释器：`/home/match/work/1/.venv/bin/python`
- Python prefix：`/home/match/work/1/.venv`
- 主要依赖版本：`numpy==2.4.4; pandas==3.0.2; matplotlib==3.10.9; pillow==12.2.0`
- 正式运行命令：`cd /home/match/work/1 && ./.venv/bin/python main.py --out_dir outputs --clean_output --logreg_epochs 500`
- GPU 使用情况：未使用 GPU；本实验为 NumPy 手写传统机器学习模型，正式运行在 CPU 上完成。
- 结果来源：本 README 仅引用 `outputs/` 中本轮 Linux 正式运行结果。

## 数据与预处理

- 数据文件：`opel_corsa_01.csv`、`opel_corsa_02.csv`、`peugeot_207_01.csv`、`peugeot_207_02.csv`
- 有效合并样本数：22469
- 特征数：14
- 数据划分：train=15727，val=3369，test=3373
- 路面标签：FullOfHolesCondition, SmoothCondition, UnevenCondition
- 驾驶风格正类：`AggressiveStyle`；其他风格为负类。

预处理流程包括自动扫描 CSV、识别 `roadSurface` 与 `drivingStyle`、去重、缺失值填补、数值标准化和标签编码。所有填补与标准化统计量只从训练集计算，验证集和测试集只做 transform，避免数据泄露。

## 模型

任务 A 使用 NumPy 手写 Softmax 逻辑回归，包含 mini-batch 梯度下降、交叉熵损失、L2 正则、梯度裁剪和 early stopping；未调用 `sklearn.linear_model.LogisticRegression.fit()`。

任务 B 使用 NumPy 手写高斯概率生成模型，估计类别先验、类别均值和带正则项的共享协方差矩阵，通过 log probability 完成 AggressiveStyle 二分类。

## 正式结果

### 任务 A：路面情况识别

| 数据集 | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0.7738 | 0.7182 | 0.6893 | 0.7018 |
| Test | 0.7877 | 0.7251 | 0.7027 | 0.7122 |

训练实际停止在 237 轮。测试集按类 F1：FullOfHolesCondition=0.6132, SmoothCondition=0.8754, UnevenCondition=0.6480。

### 任务 B：AggressiveStyle 识别

| 数据集 | Accuracy | Precision | Recall | F1 | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | --- |
| Validation | 0.8789 | 0.3973 | 0.0738 | 0.1245 | - |
| Test | 0.8817 | 0.3736 | 0.0904 | 0.1456 | TN=2940, FP=57, FN=342, TP=34 |

## 结果分析

Softmax 逻辑回归在路面三分类上取得稳定效果，SmoothCondition 的 F1 最高，说明平稳路况的传感器模式更容易被线性边界区分。高斯生成模型整体 Accuracy 较高，但 AggressiveStyle 的 Recall 较低，主要原因是正类样本占比较小且共享协方差假设较强，模型更保守。后续可在不泄露测试集的前提下调阈值、使用类别重采样或尝试更灵活的协方差建模。

## 输出文件

results：outputs/results/metrics.json, outputs/results/summary.txt

figures：outputs/figures/taskA_confusion_matrix.png, outputs/figures/taskA_loss_curve.png, outputs/figures/taskA_metrics_bar.png, outputs/figures/taskB_confusion_matrix.png, outputs/figures/taskB_metrics_bar.png

models：本实验未保存模型文件。
