"""
metrics.py
评价指标实现。

函数：
  top_k_accuracy(output, target, k) : 计算 Top-K Accuracy
  confusion_matrix(preds, targets, num_classes) : 混淆矩阵（可选）
"""

import torch
import torch.nn.functional as F


def top_k_accuracy(
    output: torch.Tensor,
    target: torch.Tensor,
    k: int = 1,
) -> float:
    """
    计算 Top-K Accuracy。

    Top-1 Accuracy: 预测概率最高的类别与真实标签一致。
    Top-5 Accuracy: 真实标签出现在概率最高的 K 个类别中。

    Args:
        output : 模型原始输出 logits，形状 (N, num_classes)
        target : 真实标签索引，形状 (N,)
        k      : Top-K 中的 K

    Returns:
        float: Top-K Accuracy（0.0 ~ 1.0）
    """
    with torch.no_grad():
        batch_size = target.size(0)
        if batch_size == 0:
            return 0.0

        # 取 logits 中最大的 k 个类别索引，形状 (N, k)
        _, pred_top_k = output.topk(k=min(k, output.size(1)), dim=1, largest=True, sorted=True)

        # 将 target 扩展为 (N, 1) 方便比较
        target_expanded = target.view(-1, 1).expand_as(pred_top_k)

        # 判断 target 是否出现在 Top-K 预测中
        correct = pred_top_k.eq(target_expanded).any(dim=1).sum().item()

        return correct / batch_size


def confusion_matrix(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """
    计算混淆矩阵（行=真实类别，列=预测类别）。

    Args:
        preds      : 预测类别索引，形状 (N,)
        targets    : 真实类别索引，形状 (N,)
        num_classes: 总类别数

    Returns:
        cm: LongTensor，形状 (num_classes, num_classes)
    """
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(targets.view(-1), preds.view(-1)):
        cm[t.long(), p.long()] += 1
    return cm
