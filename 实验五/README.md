# 实验五：使用 RNN 识别垃圾短信

姓名：XXX  学号：XXX  学院：XXX

## Linux 运行记录

- 虚拟环境路径：`/home/match/work/5/.venv`
- 实际 Python 解释器：`/home/match/work/5/.venv/bin/python`
- Python prefix：`/home/match/work/5/.venv`
- 主要依赖版本：`numpy==2.4.4; pandas==3.0.2; matplotlib==3.10.9; pillow==12.2.0; torch==2.11.0+cu130; torchaudio==2.11.0+cu130; tqdm==4.67.3`
- 正式运行命令：`cd /home/match/work/5 && ./.venv/bin/python main.py --out_dir outputs --epochs 8 --batch_size 64 --embedding_dim 128 --hidden_dim 128 --device auto`
- 请求 device：`auto`
- 实际使用 device：`cuda`
- PyTorch：`2.11.0+cu130`，CUDA：`13.0`，GPU：`NVIDIA GB10`

## 数据与预处理

- 数据文件：`dataset/spam.csv`
- 去重后样本数：5169
- 标签映射：ham=0，spam=1（正类）
- 划分：train=3618(70%)，val=774(15%)，test=777(15%)，训练集不超过总数据 70%。
- 词表大小：6334，仅基于训练集构建。
- `max_len=35`，来自训练集文本长度 95 分位数。
- 类别不平衡：使用 `BCEWithLogitsLoss(pos_weight=6.9168)`。

## 模型

三组模型均使用 `nn.Embedding` + 双向 LSTM + Dropout + Linear 输出单 logit。Embedding 随机初始化并端到端训练，`embedding_dim=128`，`hidden_dim=128`，`padding_idx=0`。

归一化对比：

- `rnn_base`：不使用归一化；
- `rnn_bn`：使用手写 `CustomBatchNorm1d`；
- `rnn_ln`：使用手写 `CustomLayerNorm`。

代码未调用 `torch.nn.BatchNorm1d`、`torch.nn.LayerNorm`、`torch.nn.functional.batch_norm` 或 `torch.nn.functional.layer_norm`。

## 正式结果

| 配置 | Accuracy | Precision | Recall | F1 | AUPRC | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| rnn_bn | 0.9794 | 0.8807 | 0.9697 | 0.9231 | 0.9534 | TN=665, FP=13, FN=3, TP=96 |
| rnn_ln | 0.9755 | 0.8774 | 0.9394 | 0.9073 | 0.9580 | TN=665, FP=13, FN=6, TP=93 |
| rnn_base | 0.9665 | 0.8174 | 0.9495 | 0.8785 | 0.9249 | TN=657, FP=21, FN=5, TP=94 |

按测试集 F1，最佳模型是 `rnn_bn`，F1=0.9231；按 AUPRC，最佳模型是 `rnn_ln`，AUPRC=0.9580。

## 结果分析

三组模型均完成正式训练和测试集评估。`rnn_bn` 在 F1 上最高，主要来自更高的 spam recall；`rnn_ln` 的 AUPRC 最高，说明其排序质量略好。基础 LSTM 已能达到较高召回，但 precision 略低于归一化版本。结论仅针对本次数据划分、8 epoch 训练预算和当前超参数成立，不能硬编码为 BN 或 LN 必然提升。

## 输出文件

results：outputs/results/dataset_summary.json, outputs/results/env_info.json, outputs/results/experiment_summary.json, outputs/results/history_rnn_base.csv, outputs/results/history_rnn_bn.csv, outputs/results/history_rnn_ln.csv, outputs/results/text_length_stats.json, outputs/results/token_freq.json, outputs/results/vocab.json

figures：outputs/figures/comparison_curves.png, outputs/figures/confusion_matrix_rnn_base.png, outputs/figures/confusion_matrix_rnn_bn.png, outputs/figures/confusion_matrix_rnn_ln.png, outputs/figures/metrics_comparison.png, outputs/figures/pr_curves.png, outputs/figures/rnn_base_curves.png, outputs/figures/rnn_bn_curves.png, outputs/figures/rnn_ln_curves.png

models：outputs/models/best_rnn_base.pt, outputs/models/best_rnn_bn.pt, outputs/models/best_rnn_ln.pt
