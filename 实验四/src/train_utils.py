"""
train_utils.py
训练工具函数。

函数：
  set_seed(seed)          : 固定随机种子保证可复现
  get_optimizer(model, cfg) : 构建优化器
  get_scheduler(opt, cfg, n_steps) : 构建学习率调度器
  train_one_epoch(...)    : 训练一个 epoch
  evaluate(...)           : 在数据集上评估模型
  save_checkpoint(...)    : 保存模型检查点
  load_checkpoint(...)    : 加载模型检查点
  run_training(...)       : 完整训练循环
"""

import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader

from src.metrics import top_k_accuracy


# ─────────────────────────────────────────
# 随机种子
# ─────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────
# 优化器 & 调度器
# ─────────────────────────────────────────

def get_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    """根据配置构建优化器"""
    if cfg.optimizer.lower() == "adam":
        return Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    elif cfg.optimizer.lower() == "sgd":
        return SGD(model.parameters(), lr=cfg.learning_rate,
                   momentum=0.9, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(f"不支持的优化器: {cfg.optimizer}")


def get_scheduler(optimizer: torch.optim.Optimizer, cfg, total_epochs: int):
    """根据配置构建学习率调度器"""
    sched = cfg.scheduler.lower()
    if sched == "cosine":
        return CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-6)
    elif sched == "step":
        # 每 10 个 epoch 降低为原来的 0.1
        return StepLR(optimizer, step_size=max(total_epochs // 3, 5), gamma=0.1)
    elif sched == "none":
        return None
    else:
        raise ValueError(f"不支持的调度器: {cfg.scheduler}")


# ─────────────────────────────────────────
# 训练 & 评估
# ─────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    quick_test: bool = False,
) -> Tuple[float, float, float]:
    """
    训练一个 epoch。

    Returns:
        (avg_loss, top1_acc, top5_acc)
    """
    model.train()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    n_batches = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if quick_test and batch_idx >= 5:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)                         # 前向传播
        loss = criterion(outputs, labels)               # 交叉熵损失
        loss.backward()                                 # 反向传播
        optimizer.step()                                # 参数更新

        total_loss += loss.item()
        total_top1 += top_k_accuracy(outputs, labels, k=1)
        total_top5 += top_k_accuracy(outputs, labels, k=5)
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    avg_top1 = total_top1 / max(n_batches, 1)
    avg_top5 = total_top5 / max(n_batches, 1)
    return avg_loss, avg_top1, avg_top5


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    quick_test: bool = False,
) -> Tuple[float, float, float]:
    """
    在给定数据集上评估模型。

    Returns:
        (avg_loss, top1_acc, top5_acc)
    """
    model.eval()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    n_batches = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if quick_test and batch_idx >= 5:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item()
        total_top1 += top_k_accuracy(outputs, labels, k=1)
        total_top5 += top_k_accuracy(outputs, labels, k=5)
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    avg_top1 = total_top1 / max(n_batches, 1)
    avg_top5 = total_top5 / max(n_batches, 1)
    return avg_loss, avg_top1, avg_top5


# ─────────────────────────────────────────
# 检查点保存 / 加载
# ─────────────────────────────────────────

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_top1: float,
    config_name: str,
    out_dir: Path,
) -> None:
    """保存模型检查点"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"best_{config_name}.pt"
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_top1": val_top1,
    }, ckpt_path)
    print(f"  [保存] best model -> {ckpt_path}  (epoch={epoch+1}, val_top1={val_top1:.4f})")


def load_checkpoint(model: nn.Module, ckpt_path: str, device: torch.device) -> dict:
    """加载模型检查点"""
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt


# ─────────────────────────────────────────
# 完整训练循环
# ─────────────────────────────────────────

def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg,                          # ExperimentConfig
    device: torch.device,
    out_dir: Path,
    quick_test: bool = False,
) -> List[Dict]:
    """
    完整训练循环，返回每 epoch 的历史记录列表。

    每条记录包含：
      epoch, train_loss, val_loss, train_top1, val_top1,
      train_top5, val_top5, lr
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, cfg)

    epochs = cfg.epochs if not quick_test else 2
    scheduler = get_scheduler(optimizer, cfg, epochs)

    history: List[Dict] = []
    best_val_top1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    models_dir = Path(out_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"开始训练配置: {cfg.name}")
    print(f"  use_batchnorm={cfg.use_batchnorm}, dropout_rate={cfg.dropout_rate}")
    print(f"  optimizer={cfg.optimizer}, lr={cfg.learning_rate}, scheduler={cfg.scheduler}")
    print(f"  batch_size={cfg.batch_size}, epochs={epochs}")
    print(f"  device={device}")
    print(f"{'='*60}")

    t_start = time.time()

    for epoch in range(epochs):
        t_ep = time.time()

        # ── 训练 ──────────────────────────
        train_loss, train_top1, train_top5 = train_one_epoch(
            model, train_loader, criterion, optimizer, device, quick_test
        )

        # ── 评估 ──────────────────────────
        val_loss, val_top1, val_top5 = evaluate(
            model, val_loader, criterion, device, quick_test
        )

        # ── 学习率调度 ─────────────────────
        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        # ── 保存最佳模型 ──────────────────
        if (val_top1 > best_val_top1) or (
            abs(val_top1 - best_val_top1) < 1e-12 and val_loss < best_val_loss
        ):
            best_val_top1 = val_top1
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(model, optimizer, epoch, val_top1, cfg.name, models_dir)

        # ── 打印日志 ──────────────────────
        elapsed = time.time() - t_ep
        print(
            f"Epoch [{epoch+1:>3}/{epochs}] "
            f"loss={train_loss:.4f}/{val_loss:.4f}  "
            f"top1={train_top1:.4f}/{val_top1:.4f}  "
            f"top5={train_top5:.4f}/{val_top5:.4f}  "
            f"lr={current_lr:.2e}  "
            f"({elapsed:.1f}s)"
        )

        record = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "train_top1": round(train_top1, 6),
            "val_top1": round(val_top1, 6),
            "train_top5": round(train_top5, 6),
            "val_top5": round(val_top5, 6),
            "lr": round(current_lr, 8),
        }
        history.append(record)

    total_time = time.time() - t_start
    print(f"\n训练完成: {cfg.name}，总用时 {total_time:.1f}s")
    print(f"  最佳 val_top1={best_val_top1:.4f}，出现在 epoch {best_epoch+1}")

    # ── 保存训练历史 ──────────────────────
    results_dir = Path(out_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    _save_history(history, results_dir, cfg.name)

    return history


def _save_history(history: List[Dict], results_dir: Path, config_name: str) -> None:
    """将训练历史保存为 CSV 和 JSON"""
    if not history:
        return

    # CSV
    csv_path = results_dir / f"history_{config_name}.csv"
    fieldnames = list(history[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    # JSON（冗余保存，方便程序读取）
    json_path = results_dir / f"history_{config_name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"  [保存] 训练历史 -> {csv_path}")
