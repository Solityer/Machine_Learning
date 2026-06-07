# 实验三：使用随机森林预测患者心脏病情况

姓名：XXX  学号：XXX  学院：XXX

## Linux 运行记录

- 虚拟环境路径：`/home/match/work/3/.venv`
- 实际 Python 解释器：`/home/match/work/3/.venv/bin/python`
- Python prefix：`/home/match/work/3/.venv`
- 主要依赖版本：`numpy==2.4.4; pandas==3.0.2; matplotlib==3.10.9; pillow==12.2.0`
- 正式运行命令：`cd /home/match/work/3 && ./.venv/bin/python main.py --out_dir outputs --clean_output --max_train_samples 15000 --max_search_samples 8000 --final_n_estimators 30`
- GPU 使用情况：未使用 GPU；本实验为 NumPy 手写决策树/随机森林，正式运行在 CPU 上完成。

## 数据与预处理

- 使用文件：`heart_2020_cleaned.csv`
- 原始样本数：9851；去重后：9824
- 目标列：HeartDisease，Yes=1，No=0
- 训练/测试：7860 / 1964
- 特征数：50（数值 4，类别 13，One-Hot 46）
- 正类比例：0.0987

预处理包括缺失值处理、非数值特征 One-Hot 编码、标签编码和分层划分。所有统计量只在训练集上拟合，测试集只转换。测试集未采样。

## 模型

本实验从零实现 CART 决策树和随机森林：

- Gini 不纯度寻找划分点；
- bootstrap 有放回采样；
- 每个节点随机选择部分特征；
- 使用 balanced class weight 处理类别不平衡；
- 使用 OOB error 做模型选择；
- 使用 AUPRC 作为主指标。

未调用 `sklearn.tree.DecisionTreeClassifier` 或 `sklearn.ensemble.RandomForestClassifier`。

## 参数与结果

- OOB 搜索最佳参数：`{'n_estimators': 20, 'max_depth': 12, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 'sqrt'}`
- 最终模型树数：30
- 最佳 OOB error：0.164906
- 最终 OOB error：0.158524

| 指标 | 测试集结果 |
| --- | ---: |
| AUPRC | 0.282291 |
| Accuracy | 0.854379 |
| Precision | 0.308642 |
| Recall | 0.388601 |
| F1 | 0.344037 |
| Confusion Matrix | TN=1603, FP=168, FN=118, TP=75 |

## 结果分析

测试集 AUPRC=0.2823，高于随机基准正类比例 0.0987，说明自实现随机森林学到了有效排序信号。由于阳性样本约 10%，Precision 与 Recall 需要结合 AUPRC 观察；balanced class weight 提升了少数类关注度，但也带来一定 FP。OOB error 较低的参数集中在较深树（max_depth=12）和 `max_features=sqrt`，说明适度深度和随机特征子集对该任务有效。

## 输出文件

results：outputs/results/metrics.json, outputs/results/oob_best_params.json, outputs/results/oob_search_results.csv, outputs/results/oob_search_results.json, outputs/results/summary.txt

figures：outputs/figures/confusion_matrix.png, outputs/figures/feature_importance.png, outputs/figures/metrics_bar.png, outputs/figures/oob_comparison.png, outputs/figures/pr_curve.png

models：outputs/models/best_random_forest.pkl, outputs/models/model_metadata.json
