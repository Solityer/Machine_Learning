# 使用 CNN 识别手写的吉尔吉斯语字母

姓名：XXX  
学号：XXX  
学院：XXX

## 摘要

本实验使用卷积神经网络识别 36 类手写吉尔吉斯语字母。本轮已使用 `dataset/archive.zip` 重新解压到 `dataset/extracted/`，并在训练前完成完整图片有效性检查。正式训练在 Linux NVIDIA DGX Spark 上使用 CUDA 运行，比较 baseline、bn、dropout、bn_dropout 四组 CNN 配置。四组均完成 10 epoch 训练，并在原始 test 集上完成最终测试。最佳配置为 `bn`，validation top-1 为 0.9855，test top-1 为 0.9850。

关键词：CNN；吉尔吉斯语字母；手写识别；Batch Normalization；Dropout；Top-1 Accuracy；Top-5 Accuracy

## 实验目的与任务

本实验目标是从零构建 CNN 分类器，完成 36 类吉尔吉斯语手写字母识别。模型包含卷积、池化、ReLU 激活和全连接层，使用 CrossEntropyLoss 训练，不使用预训练模型。实验比较四组配置：无 BN/无 dropout 的 baseline、有 BN/无 dropout 的 bn、无 BN/有 dropout 的 dropout、有 BN/有 dropout 的 bn_dropout，并统计参数量、loss 曲线、top-1 accuracy、top-5 accuracy 和最终 test 指标。

## 数据来源与解压

- 原始压缩包：`dataset/archive.zip`
- 压缩包大小：324,516,461 bytes
- 解压目录：`dataset/extracted/`
- 实际识别到的数据根目录：`dataset/extracted/Database of 36 handwritten Kyrgyz letters - Train and Test/`
- 数据划分：压缩包提供 `train/` 和 `test/`；本实验从 train 中按类别分层划分 10% 作为 validation，原始 test 保留为最终测试集。
- 类别目录名按压缩包内实际文件名解出，存在字符编码显示差异，但 train/test 类别映射一致，不影响训练和评估。

## 数据完整性检查

完整检查结果保存在 `outputs/results/dataset_integrity.json` 和 `outputs/results/dataset_summary.json`。

| 项目 | 数值 |
|---|---:|
| 类别数 | 36 |
| 图片总数 | 80,139 |
| 有效图片数 | 80,139 |
| 0 字节图片数 | 0 |
| PIL 无法打开的坏图片数 | 0 |
| 图像格式 | PNG |
| 图像尺寸 | 134 x 134 |
| 原始 train 数量 | 62,301 |
| 从 train 划分出的 validation 数量 | 6,228 |
| 实际训练集数量 | 56,073 |
| 原始 test 数量 | 17,838 |

每类有效图片数量如下：

| 类别目录 | train | test | 总计 |
|---|---:|---:|---:|
| `╙и` | 1995 | 571 | 2566 |
| `╥в` | 1985 | 568 | 2553 |
| `╥о` | 1991 | 570 | 2561 |
| `╨Б` | 1691 | 484 | 2175 |
| `╨Р` | 1712 | 490 | 2202 |
| `╨С` | 1710 | 490 | 2200 |
| `╨Т` | 1708 | 488 | 2196 |
| `╨У` | 1711 | 490 | 2201 |
| `╨Ф` | 1705 | 488 | 2193 |
| `╨Х` | 1725 | 494 | 2219 |
| `╨Ц` | 1684 | 482 | 2166 |
| `╨Ч` | 1713 | 491 | 2204 |
| `╨Ш` | 1717 | 492 | 2209 |
| `╨Щ` | 1760 | 504 | 2264 |
| `╨Ъ` | 1712 | 491 | 2203 |
| `╨Ы` | 1783 | 511 | 2294 |
| `╨Ь` | 1716 | 491 | 2207 |
| `╨Э` | 1721 | 493 | 2214 |
| `╨Ю` | 1710 | 489 | 2199 |
| `╨Я` | 1698 | 486 | 2184 |
| `╨а` | 1708 | 489 | 2197 |
| `╨б` | 1702 | 487 | 2189 |
| `╨в` | 1711 | 490 | 2201 |
| `╨г` | 1425 | 409 | 1834 |
| `╨д` | 1711 | 490 | 2201 |
| `╨е` | 1710 | 489 | 2199 |
| `╨ж` | 1696 | 485 | 2181 |
| `╨з` | 1777 | 509 | 2286 |
| `╨и` | 1707 | 489 | 2196 |
| `╨й` | 1701 | 487 | 2188 |
| `╨к` | 1712 | 490 | 2202 |
| `╨л` | 1711 | 490 | 2201 |
| `╨м` | 1712 | 490 | 2202 |
| `╨н` | 1711 | 490 | 2201 |
| `╨о` | 1706 | 489 | 2195 |
| `╨п` | 1754 | 502 | 2256 |

## 图像预处理

训练集预处理包括 RGB 转换、Resize 到 64 x 64、RandomRotation(10)、ColorJitter、ToTensor 和 Normalize(mean=0.5, std=0.5)。验证集和测试集只执行 RGB 转换、Resize、ToTensor 和 Normalize，不使用随机增强。没有使用水平翻转，因为字母镜像可能改变语义。

## CNN 模型结构

模型输入为 `[N, 3, 64, 64]`。特征提取部分包含 4 个卷积块，每个块为 Conv2d -> 可选 BatchNorm2d -> ReLU -> MaxPool2d。通道数依次为 3 -> 32 -> 64 -> 128 -> 256。分类部分为 Flatten -> Linear(4096, 512) -> ReLU -> 可选 Dropout -> Linear(512, 36)。四组配置均未使用预训练模型。

| 配置 | BN | Dropout | 参数量 |
|---|---|---:|---:|
| baseline | 否 | 0.0 | 2,504,548 |
| bn | 是 | 0.0 | 2,505,028 |
| dropout | 否 | 0.4 | 2,504,548 |
| bn_dropout | 是 | 0.4 | 2,505,028 |

## 超参数与运行环境

| 项目 | 设置 |
|---|---|
| epochs | 10 |
| batch size | 64 |
| image size | 64 |
| optimizer | Adam |
| learning rate | 1e-3 |
| weight decay | 1e-4 |
| scheduler | CosineAnnealingLR |
| loss | CrossEntropyLoss |
| metrics | top-1 accuracy, top-5 accuracy |
| requested device | auto |
| actual device | cuda |
| GPU | NVIDIA GB10 |

运行环境：

- 操作系统：Linux
- 虚拟环境：`/home/match/work/4/.venv`
- Python 解释器：`/home/match/work/4/.venv/bin/python`
- numpy：2.4.3
- pandas：3.0.2
- matplotlib：3.10.9
- Pillow：12.1.1
- torch：2.11.0+cu130
- torchvision：0.26.0+cu130
- torch CUDA：13.0
- `torch.cuda.is_available()`：True

实际运行命令：

```bash
cd /home/match/work/4
./.venv/bin/python main.py --device auto --epochs 10 --batch_size 64 --image_size 64 --data_dir dataset/extracted --out_dir outputs
```

## 正式结果

正式结果来自 `outputs/results/experiment_summary.json`。

| 配置 | 参数量 | best epoch | train loss | val loss | val top-1 | val top-5 | test top-1 | test top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 2,504,548 | 10 | 0.0829 | 0.1331 | 0.9631 | 0.9984 | 0.9602 | 0.9984 |
| bn | 2,505,028 | 10 | 0.0147 | 0.0499 | 0.9855 | 0.9995 | 0.9850 | 0.9992 |
| dropout | 2,504,548 | 9 | 0.2326 | 0.1553 | 0.9522 | 0.9976 | 0.9534 | 0.9976 |
| bn_dropout | 2,505,028 | 10 | 0.1370 | 0.0675 | 0.9807 | 0.9994 | 0.9800 | 0.9989 |

## 曲线分析

baseline 在 10 epoch 内稳定收敛，validation top-1 达到 0.9631，test top-1 为 0.9602，train/val 差距约 0.0115，没有严重过拟合。bn 在第 1 epoch 的 validation top-1 已达到 0.8103，高于 baseline 第 1 epoch 的 0.7794，最终 validation top-1 达到 0.9855，是四组中最高，说明本次数据和训练预算下 BN 对收敛速度和最终泛化均有明显正面作用。

dropout 单独使用时，validation top-1 为 0.9522，低于 baseline 的 0.9631。训练阶段 dropout 会随机失活特征，导致 train top-1 只有 0.9272；在 10 epoch 预算内，dropout 单独配置更像是增加了训练难度，没有超过 baseline。bn_dropout 的 validation top-1 为 0.9807，高于 baseline 和 dropout，但低于单独 bn，说明本次实验中 BN 是主要收益来源，而 dropout 与 BN 结合后提升了相对 baseline 的泛化表现，但没有超过 bn。

四组 top-5 均接近 1.0，说明模型通常能把正确类别排进前 5；top-1 的差异更能反映相似字母之间的最终区分能力。

## 输出文件

results：

- `outputs/results/env_info.json`
- `outputs/results/dataset_integrity.json`
- `outputs/results/dataset_summary.json`
- `outputs/results/class_to_idx.json`
- `outputs/results/history_baseline.csv`
- `outputs/results/history_bn.csv`
- `outputs/results/history_dropout.csv`
- `outputs/results/history_bn_dropout.csv`
- `outputs/results/experiment_summary.json`
- `outputs/results/run_metadata.json`

figures：

- `outputs/figures/loss_baseline.png`
- `outputs/figures/loss_bn.png`
- `outputs/figures/loss_dropout.png`
- `outputs/figures/loss_bn_dropout.png`
- `outputs/figures/top1_baseline.png`
- `outputs/figures/top1_bn.png`
- `outputs/figures/top1_dropout.png`
- `outputs/figures/top1_bn_dropout.png`
- `outputs/figures/top5_baseline.png`
- `outputs/figures/top5_bn.png`
- `outputs/figures/top5_dropout.png`
- `outputs/figures/top5_bn_dropout.png`
- `outputs/figures/comparison_bar.png`
- `outputs/figures/val_top1_all.png`

models：

- `outputs/models/best_baseline.pt`
- `outputs/models/best_bn.pt`
- `outputs/models/best_dropout.pt`
- `outputs/models/best_bn_dropout.pt`

## 结论

本轮使用 `dataset/archive.zip` 重新解压后，数据集完整可读，实验四已经可以在 Linux DGX Spark 上使用 GPU 正式训练。四组 CNN 均完成 10 epoch，最佳模型为 `bn`，test top-1 为 0.9850，test top-5 为 0.9992。根据真实结果，BN 在本实验中显著提升了收敛和准确率；dropout 单独使用没有提升最终 top-1；BN 与 dropout 结合优于 baseline，但略低于单独 BN。

## 问题修复记录

- 上一轮失败原因：迁移后的旧图片目录中有效图片数为 0。
- 本轮修复：保留 `dataset/archive.zip`，重新解压到 `dataset/extracted/`。
- 数据检查：80,139 张图片全部可由 PIL 打开，0 字节图片数为 0，坏图数为 0。
- 代码修复：支持递归识别嵌套 train/test 目录，训练前写出 `dataset_integrity.json`，`--device auto` 自动选择 CUDA，环境信息写入 `env_info.json`。

## 参考文献

[1] LeCun Y, Bottou L, Bengio Y, Haffner P. Gradient-based learning applied to document recognition. Proceedings of the IEEE, 1998.  
[2] Ioffe S, Szegedy C. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. ICML, 2015.  
[3] Srivastava N, et al. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR, 2014.  
[4] PyTorch Documentation: https://pytorch.org/docs/stable/

## 任务分工

XXX。若为个人实验，可填写本人独立完成；若为小组实验，请按实际分工修改。
