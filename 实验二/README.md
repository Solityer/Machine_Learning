# 实验二：SVM 预测客服办理定期存款业务情况

姓名：XXX  学号：XXX  学院：XXX

## Linux 运行记录

- 虚拟环境路径：`/home/match/work/2/.venv`
- 实际 Python 解释器：`/home/match/work/2/.venv/bin/python`
- Python prefix：`/home/match/work/2/.venv`
- 主要依赖版本：`numpy==2.4.4; pandas==3.0.2; matplotlib==3.10.9; pillow==12.2.0`
- 正式运行命令：`cd /home/match/work/2 && ./.venv/bin/python main.py --out_dir outputs --clean_output --max_train_samples 3000 --max_cv_samples 1500 --k_folds 5 --rf_n_estimators 30 --rf_max_samples 5000 --smo_max_passes 5 --smo_cv_passes 3`
- GPU 使用情况：未使用 GPU；本实验为 NumPy 手写 SVM/RF，正式运行在 CPU 上完成。

## 数据与预处理

- 数据文件：`dataset/bank-additional-full.csv`
- 迁移后可解析样本数：7425；去重后：7424
- 说明：当前 CSV 是迁移后的截断副本，文件末尾存在未闭合引号；代码使用 Python parser 和 `on_bad_lines="skip"` 保留可解析记录，没有伪造缺失数据。
- 特征数：50（数值 10，类别 10）
- 类别分布：yes=220，no=7204，正类比例=0.0296，不平衡比=32.75:1
- 划分与采样：训练集 5940，测试集 1484；SVM 最终训练 3000；RF OOB 训练 5000。

预处理在训练集上拟合中位数、均值、标准差、众数和 One-Hot 类别，再应用到测试集，避免数据泄露。

## 模型与参数选择

SVM 使用手写 SMO，支持 linear、RBF 和 polynomial 核，使用 `class_weight="balanced"` 处理类别不平衡，并在训练分数上校准决策阈值。未调用 `sklearn.svm.SVC.fit()`。

随机森林为自实现 bootstrap + OOB error 选择，不调用 `sklearn.ensemble.RandomForestClassifier.fit()`。RF 使用 OOB error 选择参数，测试评价以 AUPRC 为主。

- SVM 最佳参数：`{'kernel': 'rbf', 'C': 0.1, 'gamma': 0.01}`；CV 平均 AUPRC=0.45696
- RF 最佳参数：`{'n_estimators': 30, 'max_depth': 5, 'max_features': 'log2', 'min_samples_split': 4}`；最佳 OOB error=0.0296

## 正式结果

| 模型 | AUPRC | Accuracy | Precision | Recall | F1 | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SVM-SMO | 0.3160 | 0.9542 | 0.3333 | 0.5455 | 0.4138 | TN=1392, FP=48, FN=20, TP=24 |
| Random Forest | 0.3685 | 0.9704 | 0.0000 | 0.0000 | 0.0000 | TN=1440, FP=0, FN=44, TP=0 |

SVM 的测试阈值为 -1.0505，由训练集 F1 最大化得到。

## 结果分析

在该截断数据副本中正类比例仅约 3.0%，Accuracy 很容易被全负类预测抬高，因此主指标采用 AUPRC。SVM 通过类别权重和阈值校准取得更高 Recall 和 F1；RF 的 AUPRC 更高，但默认 0.5 分类阈值下没有预测出正类，说明排序能力和固定阈值分类表现不一致。业务上若关注召回，应优先使用 SVM 或继续对 RF 做阈值调优。

## 输出文件

results：outputs/results/metrics.json, outputs/results/rf_oob_results.csv, outputs/results/rf_oob_results.json, outputs/results/summary.txt, outputs/results/svm_cv_results.csv, outputs/results/svm_cv_results.json

figures：outputs/figures/confusion_matrix_rf.png, outputs/figures/confusion_matrix_svm.png, outputs/figures/metrics_comparison.png, outputs/figures/pr_curve_rf.png, outputs/figures/pr_curve_svm.png, outputs/figures/rf_oob_comparison.png, outputs/figures/svm_cv_comparison.png, outputs/figures/training_curve_svm.png

models：outputs/models/best_rf.pkl, outputs/models/best_svm.pkl, outputs/models/model_metadata.json
