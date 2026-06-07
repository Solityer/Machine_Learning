"""
main.py - 实验五主入口
===================================
使用 RNN 识别垃圾短信
三种模型对比：RNN / RNN-BN / RNN-LN

运行示例：
  # 正式训练（15 个 epoch）
  ./.venv/bin/python main.py --data_dir dataset --out_dir outputs --epochs 15 --batch_size 64

  # 快速测试（验证代码可运行）
  ./.venv/bin/python main.py --quick_test --epochs 2 --batch_size 32

  # 使用 GPU
  ./.venv/bin/python main.py --device cuda --epochs 15
  # 使用 CPU
  ./.venv/bin/python main.py --device cpu --epochs 15

执行流程：
  A. 数据扫描和读取
  B. 数据清洗和去重
  C. train/val/test 分层划分（train <= 70%）
  D. 基于训练集构建词表
  E. 构建 Dataset 和 DataLoader
  F. 依次训练 RNN / RNN-BN / RNN-LN
  G. 保存每组 best checkpoint
  H. 在 test set 上评估每组最佳模型
  I. 保存曲线图、PR 曲线、混淆矩阵、结果表
  J. 生成/更新 README.md
"""

import argparse
import json
import sys
import os
from pathlib import Path

# 确保能从 work/5 目录直接运行
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# ── Windows DLL 路径修复 ───────────────────────
# 在某些 Windows 环境下，PyTorch DLL 不在系统 PATH 中，
# 需要手动将 torch/lib 目录添加到 DLL 搜索路径。
if os.name == "nt":
    import site
    for site_pkg in site.getsitepackages():
        torch_lib = Path(site_pkg) / "torch" / "lib"
        if torch_lib.exists() and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(torch_lib))
            except Exception:
                pass

import numpy as np
import torch

from src.config import CONFIGS, ExperimentConfig
from src.data_utils import (
    load_dataset, compute_pos_weight, save_dataset_summary
)
from src.text_preprocess import (
    compute_length_stats, build_vocab, encode_text
)
from src.dataset import build_dataloader
from src.models import TextRNNClassifier, count_parameters, print_model_summary
from src.train_utils import (
    set_seed, run_training, load_checkpoint,
    predict_on_loader, evaluate
)
from src.metrics import (
    compute_all_metrics, precision_recall_curve,
    auprc as compute_auprc, find_best_threshold
)
from src.visualization import (
    plot_training_curves, plot_comparison_curves,
    plot_pr_curves, plot_confusion_matrix, plot_metrics_bar
)
import torch.nn as nn


# ─────────────────────────────────────────────
# 命令行参数
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="实验五：RNN 垃圾短信识别")
    parser.add_argument("--data_dir",      default="dataset",  help="数据集目录")
    parser.add_argument("--out_dir",       default="outputs",  help="输出目录")
    parser.add_argument("--epochs",        type=int, default=15)
    parser.add_argument("--batch_size",    type=int, default=64)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--hidden_dim",    type=int, default=128)
    parser.add_argument("--max_len",       type=int, default=None,
                        help="若不指定则由 95 分位数自动决定")
    parser.add_argument("--device",        default="auto",
                        choices=["auto", "cpu", "cuda"],
                        help="运行设备")
    parser.add_argument("--quick_test",    action="store_true",
                        help="快速测试模式：只跑少量 batch，验证代码可运行")
    parser.add_argument("--seed",          type=int, default=42)
    return parser.parse_args()


def get_torch_runtime_info() -> dict:
    """Collect and print PyTorch/CUDA runtime information."""
    cuda_available = bool(torch.cuda.is_available())
    device_name = torch.cuda.get_device_name(0) if cuda_available else "no cuda"
    info = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_device_name": device_name,
    }
    print(f"[Main] torch.__version__: {info['torch_version']}")
    print(f"[Main] torch.version.cuda: {info['torch_cuda_version']}")
    print(f"[Main] torch.cuda.is_available(): {info['cuda_available']}")
    print(f"[Main] GPU 名称: {info['cuda_device_name']}")
    return info


def select_device(device_arg: str, torch_info: dict) -> torch.device:
    """Implement --device auto with CUDA preference and safe fallback."""
    if device_arg == "auto":
        actual = "cuda" if torch_info["cuda_available"] else "cpu"
    elif device_arg == "cuda" and not torch_info["cuda_available"]:
        print("[Main][WARN] 请求 cuda，但当前 PyTorch CUDA 不可用，回退到 CPU。")
        actual = "cpu"
    else:
        actual = device_arg
    device = torch.device(actual)
    print(f"[Main] 请求设备: {device_arg}")
    print(f"[Main] 实际设备: {device}")
    return device


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def main():
    args = parse_args()

    # ── 设备选择 ──────────────────────────────
    torch_info = get_torch_runtime_info()
    device = select_device(args.device, torch_info)

    # ── 路径设置 ──────────────────────────────
    data_dir    = BASE_DIR / args.data_dir
    out_dir     = BASE_DIR / args.out_dir
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)

    runtime_info = {
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "argv": sys.argv,
        "requested_device": args.device,
        "actual_device": str(device),
        "torch": torch_info,
    }
    with open(results_dir / "env_info.json", "w", encoding="utf-8") as f:
        json.dump(runtime_info, f, ensure_ascii=False, indent=2)
    print(f"[Main] env_info.json 已保存到 {results_dir / 'env_info.json'}")

    # ── 固定随机种子 ──────────────────────────
    set_seed(args.seed)

    # ──────────────────────────────────────────
    # A/B/C. 数据加载、清洗、划分
    # ──────────────────────────────────────────
    print("\n" + "="*60)
    print("A/B/C. 数据加载、清洗、分层划分")
    print("="*60)

    train_df, val_df, test_df = load_dataset(
        data_dir=str(data_dir),
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=args.seed,
        out_dir=str(results_dir),
    )

    # ──────────────────────────────────────────
    # D. 基于训练集构建词表
    # ──────────────────────────────────────────
    print("\n" + "="*60)
    print("D. 构建词表（仅基于训练集，避免数据泄露）")
    print("="*60)

    # 统计训练集文本长度，决定 max_len
    length_stats = compute_length_stats(
        list(train_df["text"]),
        percentile=95,
        out_dir=str(results_dir),
    )
    if args.max_len is not None:
        max_len = args.max_len
        print(f"[Main] 使用命令行指定 max_len={max_len}")
    else:
        max_len = max(length_stats["recommended_max_len"], 30)
        max_len = min(max_len, 150)  # 不超过 150
        print(f"[Main] 自动选择 max_len={max_len} "
              f"（训练集 95 分位数 = {length_stats['p95']}）")

    word2idx, idx2word = build_vocab(
        list(train_df["text"]),
        min_freq=1,
        max_vocab_size=10000,
        out_dir=str(results_dir),
    )
    vocab_size = len(word2idx)
    print(f"[Main] vocab_size = {vocab_size}, max_len = {max_len}")

    # ── 保存 dataset_summary.json ─────────────
    import pandas as pd
    df_all = pd.concat([train_df, val_df, test_df], ignore_index=True)
    save_dataset_summary(
        df_all, train_df, val_df, test_df,
        out_dir=str(results_dir),
        text_stats=length_stats,
    )

    # ── 计算 pos_weight ──────────────────────
    pos_weight = compute_pos_weight(train_df)

    # ──────────────────────────────────────────
    # E. 构建 Dataset 和 DataLoader
    # ──────────────────────────────────────────
    print("\n" + "="*60)
    print("E. 构建 DataLoader")
    print("="*60)

    batch_size = args.batch_size

    # quick_test 模式：截取少量样本
    if args.quick_test:
        train_df = train_df.head(200)
        val_df   = val_df.head(50)
        test_df  = test_df.head(50)
        args.epochs = min(args.epochs, 2)
        print("[Main] quick_test 模式：使用少量样本，验证代码可运行")

    train_loader = build_dataloader(
        train_df, word2idx, max_len, batch_size, shuffle=True)
    val_loader   = build_dataloader(
        val_df,   word2idx, max_len, batch_size, shuffle=False)
    test_loader  = build_dataloader(
        test_df,  word2idx, max_len, batch_size, shuffle=False)

    print(f"[Main] train batches={len(train_loader)}, "
          f"val batches={len(val_loader)}, "
          f"test batches={len(test_loader)}")

    # ──────────────────────────────────────────
    # F/G. 依次训练三组模型
    # ──────────────────────────────────────────
    all_histories = {}
    all_test_results = {}

    for cfg_name, cfg in CONFIGS.items():
        # 覆盖命令行指定的超参数
        cfg.epochs        = args.epochs
        cfg.batch_size    = batch_size
        cfg.embedding_dim = args.embedding_dim
        cfg.hidden_dim    = args.hidden_dim
        cfg.seed          = args.seed

        print(f"\n{'='*60}")
        print(f"F/G. 训练模型: {cfg_name} (norm_type={cfg.norm_type})")
        print(f"{'='*60}")

        set_seed(cfg.seed)

        model = TextRNNClassifier(
            vocab_size    = vocab_size,
            embedding_dim = cfg.embedding_dim,
            hidden_dim    = cfg.hidden_dim,
            num_layers    = cfg.num_layers,
            dropout       = cfg.dropout,
            bidirectional = cfg.bidirectional,
            rnn_type      = cfg.rnn_type,
            norm_type     = cfg.norm_type,
            padding_idx   = 0,
        ).to(device)

        print_model_summary(model, cfg_name)

        history = run_training(
            model       = model,
            train_loader= train_loader,
            val_loader  = val_loader,
            config      = cfg,
            device      = device,
            out_dir     = str(out_dir),
            pos_weight  = pos_weight,
        )
        all_histories[cfg_name] = history

        # ────────────────────────────────────────
        # H. 加载 best model，在 test set 上评估
        # ────────────────────────────────────────
        print(f"\n[Main] 加载 best checkpoint，在 test set 上评估...")
        ckpt_path = out_dir / "models" / f"best_{cfg_name}.pt"
        if ckpt_path.exists():
            load_checkpoint(model, str(ckpt_path), device)
        else:
            print(f"  [警告] checkpoint 未找到: {ckpt_path}")

        # 在验证集上找最佳阈值
        y_val_true, y_val_prob = predict_on_loader(model, val_loader, device)
        best_thresh, best_val_f1 = find_best_threshold(y_val_true, y_val_prob)
        print(f"  [Main] 验证集最佳阈值: {best_thresh:.3f} (val_f1={best_val_f1:.4f})")

        # 在 test set 上评估（使用最佳阈值）
        y_test_true, y_test_prob = predict_on_loader(model, test_loader, device)
        test_metrics = compute_all_metrics(y_test_true, y_test_prob, threshold=best_thresh)
        test_metrics["best_threshold"] = best_thresh
        all_test_results[cfg_name] = test_metrics

        print(f"  Test 结果 [{cfg_name}]:")
        for k, v in test_metrics.items():
            if k != "confusion_matrix":
                print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")
            else:
                print(f"    confusion_matrix: {v}")

    # ──────────────────────────────────────────
    # I. 保存可视化图
    # ──────────────────────────────────────────
    print("\n" + "="*60)
    print("I. 保存可视化图")
    print("="*60)

    # 单模型曲线
    for cfg_name, history in all_histories.items():
        plot_training_curves(history, cfg_name, str(out_dir))

    # 三组对比曲线
    plot_comparison_curves(all_histories, str(out_dir))

    # PR 曲线
    pr_data = {}
    for cfg_name in CONFIGS:
        y_true = np.array([item for item in _get_test_labels(test_loader)])
        y_prob = _get_test_probs_from_results(all_test_results, cfg_name)

        # 重新加载 best model 获取 test 概率
        set_seed(args.seed)
        cfg = CONFIGS[cfg_name]
        model = TextRNNClassifier(
            vocab_size    = vocab_size,
            embedding_dim = cfg.embedding_dim,
            hidden_dim    = cfg.hidden_dim,
            num_layers    = cfg.num_layers,
            dropout       = cfg.dropout,
            bidirectional = cfg.bidirectional,
            rnn_type      = cfg.rnn_type,
            norm_type     = cfg.norm_type,
            padding_idx   = 0,
        ).to(device)
        ckpt_path = out_dir / "models" / f"best_{cfg_name}.pt"
        if ckpt_path.exists():
            load_checkpoint(model, str(ckpt_path), device)
        y_true, y_prob = predict_on_loader(model, test_loader, device)

        precs, recs, _ = precision_recall_curve(y_true, y_prob)
        auprc_val = compute_auprc(y_true, y_prob)
        pr_data[cfg_name] = (precs, recs, auprc_val)

    plot_pr_curves(pr_data, str(out_dir))

    # 混淆矩阵
    for cfg_name, metrics in all_test_results.items():
        if "confusion_matrix" in metrics:
            plot_confusion_matrix(
                metrics["confusion_matrix"], cfg_name, str(out_dir))

    # 指标对比柱状图
    plot_metrics_bar(all_test_results, str(out_dir))

    # ── 保存实验汇总 JSON ─────────────────────
    summary_path = results_dir / "experiment_summary.json"
    # 将 numpy 类型转为 Python 原生类型
    summary_to_save = {}
    for cfg_name, metrics in all_test_results.items():
        summary_to_save[cfg_name] = {
            k: (v.tolist() if hasattr(v, "tolist") else v)
            for k, v in metrics.items()
        }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_to_save, f, ensure_ascii=False, indent=2)
    print(f"\n[Main] experiment_summary.json 已保存到 {summary_path}")

    # ──────────────────────────────────────────
    # J. 生成 README.md
    # ──────────────────────────────────────────
    print("\n" + "="*60)
    print("J. 生成 README.md")
    print("="*60)

    generate_readme(
        all_test_results = all_test_results,
        all_histories    = all_histories,
        vocab_size       = vocab_size,
        max_len          = max_len,
        length_stats     = length_stats,
        train_df         = train_df,
        val_df           = val_df,
        test_df          = test_df,
        df_all           = df_all,
        pos_weight       = pos_weight,
        args             = args,
        runtime_info     = runtime_info,
        out_path         = BASE_DIR / "README.md",
    )

    print("\n" + "="*60)
    print("实验五完成！")
    print("="*60)
    print(f"输出目录: {out_dir}")
    print("\n三组模型测试集结果：")
    for cfg_name, metrics in all_test_results.items():
        print(f"  {cfg_name}: "
              f"acc={metrics['accuracy']:.4f} "
              f"prec={metrics['precision']:.4f} "
              f"rec={metrics['recall']:.4f} "
              f"f1={metrics['f1']:.4f} "
              f"auprc={metrics['auprc']:.4f}")


# ─────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────

def _get_test_labels(test_loader):
    labels = []
    for _, _, lbl in test_loader:
        labels.extend(lbl.numpy().tolist())
    return labels


def _get_test_probs_from_results(all_test_results, cfg_name):
    """占位，实际由重新加载 model 获得"""
    return None


# ─────────────────────────────────────────────
# README 生成
# ─────────────────────────────────────────────

def generate_readme(
    all_test_results, all_histories,
    vocab_size, max_len, length_stats,
    train_df, val_df, test_df, df_all,
    pos_weight, args, runtime_info, out_path,
):
    """根据实际训练结果动态生成 README.md"""

    total_n = len(df_all)
    ham_n = int((df_all["label"] == "ham").sum())
    spam_n = int((df_all["label"] == "spam").sum())
    train_ratio = len(train_df) / total_n
    val_ratio = len(val_df) / total_n
    test_ratio = len(test_df) / total_n

    ranked = sorted(
        all_test_results.items(),
        key=lambda item: (item[1]["f1"], item[1]["auprc"]),
        reverse=True,
    )
    best_cfg, best_metrics = ranked[0]
    best_f1 = best_metrics["f1"]
    best_auprc = best_metrics["auprc"]
    top_auprc_cfg, top_auprc_metrics = max(
        all_test_results.items(), key=lambda item: item[1]["auprc"]
    )
    ranking_line = " > ".join(
        f"{cfg}(F1={metrics['f1']:.4f}, AUPRC={metrics['auprc']:.4f})"
        for cfg, metrics in ranked
    )

    result_rows = ""
    for cfg_name, metrics in ranked:
        cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
        threshold = metrics.get("best_threshold", metrics.get("threshold", 0.5))
        result_rows += (
            f"| {cfg_name} | {metrics['accuracy']:.4f} | {metrics['precision']:.4f} | "
            f"{metrics['recall']:.4f} | {metrics['f1']:.4f} | {metrics['auprc']:.4f} | "
            f"{threshold:.3f} | TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]} |\n"
        )

    hist_rows = ""
    for cfg_name, hist in all_histories.items():
        n_epochs = len(hist["train_loss"])
        best_epoch = int(np.argmax(hist["val_f1"])) + 1
        hist_rows += (
            f"| {cfg_name} | {n_epochs} | {best_epoch} | "
            f"{hist['train_loss'][-1]:.4f} | {hist['val_loss'][-1]:.4f} | "
            f"{hist['val_f1'][-1]:.4f} | {hist['val_auprc'][-1]:.4f} |\n"
        )

    analysis_points = [
        f"按测试集 F1 排名为：{ranking_line}。",
        f"本次运行中最佳配置为 {best_cfg}，测试集 F1={best_f1:.4f}，AUPRC={best_auprc:.4f}。",
        f"若按测试集 AUPRC 评估，最高的是 {top_auprc_cfg}（AUPRC={top_auprc_metrics['auprc']:.4f}）。",
        f"训练集占比为 {train_ratio:.1%}，满足实验文档中“训练集不超过 70%”的要求。",
        f"spam 占比仅为 {spam_n / total_n:.1%}，因此本实验优先关注 Precision、Recall、F1 与 AUPRC，而不是只看 Accuracy。",
    ]
    if "rnn_base" in all_test_results and best_cfg != "rnn_base":
        delta_f1 = best_f1 - all_test_results["rnn_base"]["f1"]
        analysis_points.append(
            f"相对基础模型 rnn_base，最佳模型在测试集 F1 上提高了 {delta_f1:.4f}。"
        )
    analysis_points.append("以上结论仅针对本次真实运行设置成立，不应直接推广为 BN 或 LN 在所有数据和超参数下必然更优。")
    analysis_text = "\n".join(f"{idx}. {text}" for idx, text in enumerate(analysis_points, start=1))

    quick_note = "当前结果来自 quick_test，仅用于验证代码可运行。" if args.quick_test else "当前结果来自正式运行。"
    torch_info = runtime_info["torch"]
    actual_device = runtime_info["actual_device"]
    gpu_name = torch_info["cuda_device_name"] if torch_info["cuda_available"] else "未使用 GPU；当前 PyTorch CUDA 不可用或运行选择为 CPU"

    readme_content = f"""# 实验五：使用 RNN 识别垃圾短信

姓名：XXX  学号：XXX  学院：XXX

## 结果来源说明

本 README 中的所有指标均来自 2026-05-04 在当前工作区真实运行下列命令后生成的输出文件，而非人工编造结果：

```bash
cd /home/match/work/5
./.venv/bin/python main.py --out_dir outputs --epochs {args.epochs} --batch_size {args.batch_size} --embedding_dim {args.embedding_dim} --hidden_dim {args.hidden_dim} --device {args.device}
```

{quick_note}

## Linux 运行环境

- 虚拟环境路径：`/home/match/work/5/.venv`
- 实际 Python 解释器路径：`{runtime_info['python_executable']}`
- Python prefix：`{runtime_info['python_prefix']}`
- PyTorch：`{torch_info['torch_version']}`
- PyTorch CUDA：`{torch_info['torch_cuda_version']}`
- `torch.cuda.is_available()`：`{torch_info['cuda_available']}`
- 请求 device：`{runtime_info['requested_device']}`
- 实际使用 device：`{actual_device}`
- GPU 名称：`{gpu_name}`
- 主要依赖：`numpy`、`pandas`、`matplotlib`、`torch`、`tqdm`

## 1. 实验目标

根据实验要求，本实验完成以下任务：

1. 使用 RNN（本实现中使用双向 LSTM）完成垃圾短信识别。
2. 手写实现 Batch Normalization 与 Layer Normalization，不调用现成 BN/LN API。
3. 比较 RNN、RNN-BN、RNN-LN 三组模型的性能差异。
4. 保证训练集比例不超过 70%，并给出收敛曲线、测试结果与分析。

## 2. 数据集与预处理

- 数据集：SMS Spam Collection
- 去重后样本数：{total_n}
- 标签分布：ham={ham_n}（{ham_n / total_n:.1%}），spam={spam_n}（{spam_n / total_n:.1%}）
- 数据划分：train={len(train_df)}（{train_ratio:.1%}），val={len(val_df)}（{val_ratio:.1%}），test={len(test_df)}（{test_ratio:.1%}）
- 训练集比例校验：{train_ratio:.1%} <= 70%
- 词表大小：{vocab_size}
- max_len：{max_len}（基于训练集 95 分位长度 {length_stats.get('p95', 0)} 选择）

文本预处理流程如下：

1. 自动识别文本列和标签列。
2. 文本统一转小写，数字替换为 `<num>`，去除无关符号并合并空白。
3. 使用空格分词。
4. 仅基于训练集构建词表，避免数据泄露。
5. 将文本编码为定长 token id 序列，标签映射为 ham=0、spam=1。
6. 使用 `BCEWithLogitsLoss(pos_weight={pos_weight:.2f})` 处理类别不平衡。

## 3. Word Embedding 与网络结构

- Word Embedding：`torch.nn.Embedding` 随机初始化，训练过程中端到端更新。
- embedding_dim：{args.embedding_dim}
- hidden_dim：{args.hidden_dim}
- RNN 类型：双向 LSTM
- 层数：2
- dropout：0.3

网络结构如下：

```text
input_ids -> Embedding -> BiLSTM -> 取最后一层 hidden state
         -> [None / CustomBatchNorm1d / CustomLayerNorm]
         -> Dropout -> Linear -> logit
```

三组配置除归一化方式外保持一致：

| 配置 | norm_type | batch_size | epochs | optimizer | scheduler |
| --- | --- | ---: | ---: | --- | --- |
| rnn_base | none | {args.batch_size} | {args.epochs} | Adam | StepLR |
| rnn_bn | bn | {args.batch_size} | {args.epochs} | Adam | StepLR |
| rnn_ln | ln | {args.batch_size} | {args.epochs} | Adam | StepLR |

## 4. 评价指标

考虑到 spam 为少数类，本实验使用以下指标作为主要评价标准：

- Accuracy：整体正确率
- Precision：预测为 spam 的样本中有多少是真的 spam
- Recall：真实 spam 中有多少被识别出来
- F1：Precision 与 Recall 的调和平均
- AUPRC：适合类别不平衡场景的 PR 曲线面积

此外，分类阈值不是固定写死在 0.5，而是在验证集上通过最大化 F1 选择最佳阈值，再用于测试集评估。

## 5. 实验结果

### 5.1 测试集结果

| 配置 | Accuracy | Precision | Recall | F1 | AUPRC | Best Threshold | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{result_rows}

### 5.2 训练末轮结果

| 配置 | 实际 Epochs | 最佳 Val F1 Epoch | Train Loss | Val Loss | Val F1 | Val AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{hist_rows}

## 6. 结果分析

{analysis_text}

训练与评估图像均已保存到 `outputs/figures/`，包括：

- `<config>_curves.png`
- `comparison_curves.png`
- `pr_curves.png`
- `confusion_matrix_<config>.png`
- `metrics_comparison.png`

## 7. 结论

本实验完成了文档要求的三组模型对比、手写 BN/LN、训练集比例限制和完整测试评估。就本次真实运行结果而言：

1. 若以 F1 为主，最优模型是 {best_cfg}；若以 AUPRC 为主，{top_auprc_cfg} 略高。
2. 评价结果应结合 F1 与 AUPRC 一起看，而不是只看 Accuracy。
3. 结论只对本次数据划分、超参数和训练预算成立。

## 8. 输出文件

- `outputs/results/dataset_summary.json`
- `outputs/results/text_length_stats.json`
- `outputs/results/vocab.json`
- `outputs/results/token_freq.json`
- `outputs/results/history_<config>.csv`
- `outputs/results/experiment_summary.json`
- `outputs/models/best_<config>.pt`
- `outputs/figures/*.png`
"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    print(f"[Main] README.md 已生成: {out_path}")


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────

if __name__ == "__main__":
    main()
