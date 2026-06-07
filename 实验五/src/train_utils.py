"""
train_utils.py - 训练和评估工具函数
-------------------------------------
包含：
  - set_seed        : 固定随机种子
  - train_one_epoch : 单轮训练
  - evaluate        : 在给定 DataLoader 上评估
  - save_checkpoint : 保存模型 checkpoint
  - run_training    : 完整训练循环（含早停）
  - predict_on_loader: 在 DataLoader 上获取预测概率
"""

import os
import csv
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.metrics import (
    accuracy, precision, recall, f1_score,
    compute_all_metrics, auprc
)


# ─────────────────────────────────────────────
# 1. 固定随机种子
# ─────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """固定所有随机种子，保证实验可复现"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    print(f"[TrainUtils] random seed = {seed}")


# ─────────────────────────────────────────────
# 2. 单轮训练
# ─────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """
    训练一个 epoch，返回 {loss, accuracy, precision, recall, f1}。
    """
    model.train()
    total_loss = 0.0
    all_probs  = []
    all_labels = []

    for batch in loader:
        input_ids, lengths, labels = batch
        input_ids = input_ids.to(device)
        labels    = labels.to(device)

        optimizer.zero_grad()

        # 前向传播
        logits = model(input_ids, lengths)  # (N, 1)
        logits = logits.squeeze(1)           # (N,)

        loss = criterion(logits, labels)
        loss.backward()

        # 梯度裁剪，防止梯度爆炸
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item() * len(labels)

        # 收集预测概率和真实标签（CPU）
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.detach().cpu().numpy())

    all_probs  = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    avg_loss   = total_loss / len(all_labels)

    metrics = {
        "loss":      avg_loss,
        "accuracy":  accuracy(all_labels, all_probs),
        "precision": precision(all_labels, all_probs),
        "recall":    recall(all_labels, all_probs),
        "f1":        f1_score(all_labels, all_probs),
    }
    return metrics


# ─────────────────────────────────────────────
# 3. 评估（val/test）
# ─────────────────────────────────────────────

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """
    在给定 DataLoader 上评估模型，返回指标字典。
    """
    model.eval()
    total_loss = 0.0
    all_probs  = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids, lengths, labels = batch
            input_ids = input_ids.to(device)
            labels    = labels.to(device)

            logits = model(input_ids, lengths).squeeze(1)
            loss   = criterion(logits, labels)

            total_loss += loss.item() * len(labels)

            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())

    all_probs  = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    avg_loss   = total_loss / len(all_labels)

    metrics = {
        "loss":      avg_loss,
        "accuracy":  accuracy(all_labels, all_probs),
        "precision": precision(all_labels, all_probs),
        "recall":    recall(all_labels, all_probs),
        "f1":        f1_score(all_labels, all_probs),
        "auprc":     auprc(all_labels, all_probs),
    }
    return metrics


# ─────────────────────────────────────────────
# 4. 保存/加载 checkpoint
# ─────────────────────────────────────────────

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    config_name: str,
    out_dir: str,
) -> None:
    """保存模型到 out_dir/models/best_<config_name>.pt"""
    out_path = Path(out_dir) / "models" / f"best_{config_name}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":      epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics":    metrics,
        "config_name": config_name,
    }, out_path)
    print(f"  [TrainUtils] checkpoint 已保存: {out_path}")


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
) -> dict:
    """加载 checkpoint，返回 checkpoint 字典"""
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"[TrainUtils] 加载 checkpoint: {checkpoint_path} "
          f"(epoch={ckpt['epoch']}, metrics={ckpt['metrics']})")
    return ckpt


# ─────────────────────────────────────────────
# 5. 获取预测概率（用于 PR 曲线等）
# ─────────────────────────────────────────────

def predict_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple:
    """
    在 DataLoader 上推理，返回 (y_true, y_prob)。
    """
    model.eval()
    all_probs  = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids, lengths, labels = batch
            input_ids = input_ids.to(device)
            logits    = model(input_ids, lengths).squeeze(1)
            probs     = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    return np.concatenate(all_labels), np.concatenate(all_probs)


# ─────────────────────────────────────────────
# 6. 完整训练循环
# ─────────────────────────────────────────────

def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config,                       # ExperimentConfig
    device: torch.device,
    out_dir: str,
    pos_weight: Optional[float] = None,
) -> dict:
    """
    完整训练循环，含：
      - BCEWithLogitsLoss（支持 pos_weight）
      - 学习率调度器（StepLR 或 ReduceLROnPlateau）
      - 早停（patience）
      - 保存 best model（以 val F1 或 val AUPRC 为准）
      - 保存训练历史 CSV
    返回训练历史字典。
    """
    # ── 损失函数 ────────────────────────────────
    if pos_weight is not None and config.use_pos_weight:
        pw = torch.tensor([pos_weight], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
        print(f"[TrainUtils] 使用 pos_weight={pos_weight:.4f}")
    else:
        criterion = nn.BCEWithLogitsLoss()

    # ── 优化器 ──────────────────────────────────
    if config.optimizer.lower() == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    elif config.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=config.learning_rate,
            momentum=0.9, weight_decay=1e-4)
    else:
        raise ValueError(f"不支持的优化器: {config.optimizer}")

    # ── 学习率调度器 ──────────────────────────────
    if config.scheduler == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.scheduler_step_size,
            gamma=config.scheduler_gamma,
        )
    elif config.scheduler == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2, verbose=False)
    else:
        scheduler = None

    # ── 训练历史 ──────────────────────────────────
    history = {
        "train_loss": [], "val_loss":   [],
        "train_acc":  [], "val_acc":    [],
        "train_prec": [], "val_prec":   [],
        "train_rec":  [], "val_rec":    [],
        "train_f1":   [], "val_f1":     [],
        "val_auprc":  [], "lr":         [],
    }

    best_val_score = -1.0  # 以 val_f1 为准
    best_epoch     = 0
    patience_count = 0

    print(f"\n{'='*60}")
    print(f"[TrainUtils] 开始训练 [{config.name}] | "
          f"epochs={config.epochs} | device={device}")
    print(f"{'='*60}")

    for epoch in range(1, config.epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device)
        val_metrics   = evaluate(
            model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]

        # 更新调度器
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics["f1"])
            else:
                scheduler.step()

        # 记录历史
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["train_prec"].append(train_metrics["precision"])
        history["val_prec"].append(val_metrics["precision"])
        history["train_rec"].append(train_metrics["recall"])
        history["val_rec"].append(val_metrics["recall"])
        history["train_f1"].append(train_metrics["f1"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auprc"].append(val_metrics["auprc"])
        history["lr"].append(current_lr)

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:>3}/{config.epochs} "
            f"| train_loss={train_metrics['loss']:.4f} "
            f"| val_loss={val_metrics['loss']:.4f} "
            f"| train_acc={train_metrics['accuracy']:.4f} "
            f"| val_acc={val_metrics['accuracy']:.4f} "
            f"| train_f1={train_metrics['f1']:.4f} "
            f"| val_f1={val_metrics['f1']:.4f} "
            f"| val_auprc={val_metrics['auprc']:.4f} "
            f"| lr={current_lr:.6f} "
            f"| {elapsed:.1f}s"
        )

        # 保存最佳模型（以 val F1 为主）
        val_score = val_metrics["f1"]
        if val_score > best_val_score:
            best_val_score = val_score
            best_epoch = epoch
            patience_count = 0
            save_checkpoint(
                model, optimizer, epoch, val_metrics,
                config.name, out_dir
            )
        else:
            patience_count += 1
            if patience_count >= config.early_stopping_patience:
                print(f"  [TrainUtils] 早停：val_f1 在 "
                      f"{config.early_stopping_patience} 轮内未改善，停止训练。")
                break

    print(f"\n[TrainUtils] 训练结束 [{config.name}] | "
          f"best val_f1={best_val_score:.4f} @ epoch {best_epoch}")

    # 保存训练历史 CSV
    _save_history(history, config.name, out_dir)

    return history


# ─────────────────────────────────────────────
# 辅助：保存训练历史 CSV
# ─────────────────────────────────────────────

def _save_history(history: dict, config_name: str, out_dir: str) -> None:
    """将训练历史保存为 CSV 文件"""
    out_path = Path(out_dir) / "results" / f"history_{config_name}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_epochs = len(history["train_loss"])
    keys = list(history.keys())

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch"] + keys)
        for i in range(n_epochs):
            row = [i + 1] + [history[k][i] for k in keys]
            writer.writerow(row)

    print(f"[TrainUtils] history_{config_name}.csv 已保存到 {out_path}")
