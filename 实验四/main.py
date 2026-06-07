"""
使用方式：
  ./.venv/bin/python main.py
  ./.venv/bin/python main.py --epochs 10 --batch_size 64 --image_size 64 --data_dir dataset/extracted
  ./.venv/bin/python main.py --quick_test --data_dir dataset/extracted

更多参数：
  --data_dir    数据集根目录（默认 dataset）
  --out_dir     输出目录（默认 outputs）
  --epochs      训练轮数（默认 20）
  --batch_size  批大小（默认 64）
  --image_size  图像缩放尺寸（默认 64）
  --device      auto/cpu/cuda（默认 auto）
  --num_workers DataLoader 线程数（默认 0）
  --quick_test  只跑少量 batch，用于验证代码可运行
"""

import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path

# ── 确保 src 包可被找到（无论从哪个目录运行）────────────────────
THIS_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(THIS_DIR))

import torch

from src.config import EXPERIMENT_CONFIGS, ExperimentConfig
from src.data_utils import (
    inspect_dataset_integrity,
    save_class_to_idx,
    save_dataset_integrity,
    save_dataset_summary,
    scan_dataset_dir,
)
from src.dataset import build_dataloaders, build_datasets
from src.models import CNNClassifier, count_parameters, print_model_summary
from src.train_utils import evaluate, load_checkpoint, run_training, set_seed
from src.visualization import (
    plot_all_val_top1,
    plot_comparison,
    plot_loss_curve,
    plot_top1_curve,
    plot_top5_curve,
)


# ─────────────────────────────────────────
# 命令行参数
# ─────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="实验四：CNN 手写吉尔吉斯语字母识别")
    parser.add_argument("--data_dir", type=str, default="dataset",
                        help="数据集根目录（相对于脚本目录）")
    parser.add_argument("--out_dir", type=str, default="outputs",
                        help="输出目录")
    parser.add_argument("--epochs", type=int, default=None,
                        help="训练轮数（覆盖配置中的 epochs）")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="批大小（覆盖所有配置）")
    parser.add_argument("--image_size", type=int, default=None,
                        help="图像缩放尺寸（覆盖所有配置）")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"],
                        help="运行设备")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader 线程数")
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="当目录中只有 train/test 时，从 train 划分验证集的比例")
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="训练集最多样本数（分层抽样）")
    parser.add_argument("--max_val_samples", type=int, default=None,
                        help="验证集最多样本数（分层抽样）")
    parser.add_argument("--max_test_samples", type=int, default=None,
                        help="测试集最多样本数（分层抽样）")
    parser.add_argument("--quick_test", action="store_true",
                        help="快速测试模式：只跑少量 batch，验证代码可运行")
    parser.add_argument("--clean_output", action="store_true",
                        help="运行前删除当前实验目录下的目标输出目录后重建")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    return parser.parse_args()


def clean_output_dir(out_dir: Path) -> None:
    """仅允许删除当前实验目录下的输出目录。"""
    resolved_base_dir = THIS_DIR.resolve()
    resolved_out_dir = out_dir.resolve()
    try:
        resolved_out_dir.relative_to(resolved_base_dir)
    except ValueError as exc:
        raise ValueError(f"拒绝删除实验目录外的路径: {resolved_out_dir}") from exc

    if resolved_out_dir.exists():
        shutil.rmtree(resolved_out_dir)
        print(f"[main] 已清理旧输出目录: {resolved_out_dir}")


# ─────────────────────────────────────────
# 设备选择
# ─────────────────────────────────────────

def get_torch_runtime_info() -> dict:
    """收集并打印当前 PyTorch / CUDA 运行信息。"""
    cuda_available = bool(torch.cuda.is_available())
    device_name = torch.cuda.get_device_name(0) if cuda_available else "no cuda"
    info = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_device_name": device_name,
    }
    print(f"[main] torch.__version__      : {info['torch_version']}")
    print(f"[main] torch.version.cuda    : {info['torch_cuda_version']}")
    print(f"[main] torch.cuda.is_available(): {info['cuda_available']}")
    print(f"[main] torch.cuda.get_device_name(0): {info['cuda_device_name']}")
    return info


def select_device(device_str: str, torch_info: dict) -> torch.device:
    requested = device_str
    if requested == "auto":
        actual = "cuda" if torch_info["cuda_available"] else "cpu"
    elif requested == "cuda" and not torch_info["cuda_available"]:
        print("[main][WARN] 显式请求 --device cuda，但当前 PyTorch 不支持 CUDA，自动回退到 CPU。")
        actual = "cpu"
    else:
        actual = requested

    device = torch.device(actual)
    print(f"[main] 请求设备: {requested}")
    print(f"[main] 实际设备: {device}")
    return device


def build_runtime_info(args, device: torch.device, torch_info: dict) -> dict:
    """Build a flat runtime/environment record for README and diagnostics."""
    return {
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "argv": sys.argv,
        "requested_device": args.device,
        "actual_device": str(device),
        "torch_version": torch_info["torch_version"],
        "torch_cuda_version": torch_info["torch_cuda_version"],
        "cuda_available": torch_info["cuda_available"],
        "cuda_device_name": torch_info["cuda_device_name"],
        "torch": torch_info,
        "timestamp": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
    }


def save_env_info(runtime_info: dict, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    env_info_path = results_dir / "env_info.json"
    with open(env_info_path, "w", encoding="utf-8") as f:
        json.dump(runtime_info, f, ensure_ascii=False, indent=2)
    print(f"[main] 环境信息已保存: {env_info_path}")


# ─────────────────────────────────────────
# 结果汇总保存
# ─────────────────────────────────────────

def save_experiment_summary(
    results: list,
    out_dir: Path,
    quick_test: bool,
    runtime_info: dict | None = None,
) -> None:
    """保存所有配置的汇总结果"""
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    summary_path = results_dir / "experiment_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "quick_test": quick_test,
                "runtime": runtime_info or {},
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n[main] 实验汇总已保存: {summary_path}")

    if runtime_info is not None:
        runtime_path = results_dir / "run_metadata.json"
        with open(runtime_path, "w", encoding="utf-8") as f:
            json.dump(runtime_info, f, ensure_ascii=False, indent=2)
        print(f"[main] 运行元信息已保存: {runtime_path}")
        save_env_info(runtime_info, results_dir)

    # 打印汇总表
    print("\n" + "="*90)
    mode_tag = " [QUICK TEST]" if quick_test else ""
    print(f"实验汇总{mode_tag}")
    print("="*90)
    header = f"{'Config':<12} {'BN':<5} {'Drop':<5} {'Params':>10} "
    header += f"{'BestEp':>6} {'TrainL':>7} {'ValL':>7} "
    header += f"{'TrTop1':>7} {'ValTop1':>7} {'TrTop5':>7} {'ValTop5':>7}"
    print(header)
    print("-"*90)
    for r in results:
        row = (
            f"{r['config']:<12} "
            f"{'Y' if r['use_batchnorm'] else 'N':<5} "
            f"{r['dropout_rate']:<5.1f} "
            f"{r['total_params']:>10,} "
            f"{r['best_epoch']:>6} "
            f"{r['best_train_loss']:>7.4f} "
            f"{r['best_val_loss']:>7.4f} "
            f"{r['best_train_top1']:>7.4f} "
            f"{r['best_val_top1']:>7.4f} "
            f"{r['best_train_top5']:>7.4f} "
            f"{r['best_val_top5']:>7.4f}"
        )
        print(row)
    print("="*90)


# ─────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────

def main():
    args = parse_args()

    # ── A. 路径设置 ──────────────────────────────────────────────
    script_dir = THIS_DIR
    data_dir = (script_dir / args.data_dir).resolve()
    out_dir = (script_dir / args.out_dir).resolve()
    figures_dir = out_dir / "figures"
    results_dir = out_dir / "results"
    models_dir = out_dir / "models"
    if args.clean_output:
        clean_output_dir(out_dir)
    for d in [figures_dir, results_dir, models_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("实验四：CNN 手写吉尔吉斯语字母识别")
    print(f"{'='*60}")
    print(f"  数据集目录: {data_dir}")
    print(f"  输出目录  : {out_dir}")
    print(f"  quick_test: {args.quick_test}")
    print(f"  Python    : {sys.executable}")

    # ── B. 固定随机种子 ─────────────────────────────────────────
    set_seed(args.seed)

    # ── C. 设备选择 ──────────────────────────────────────────────
    torch_info = get_torch_runtime_info()
    device = select_device(args.device, torch_info)
    runtime_info = build_runtime_info(args, device, torch_info)
    save_env_info(runtime_info, results_dir)

    # ── D. 数据扫描 ──────────────────────────────────────────────
    summary = scan_dataset_dir(data_dir)
    summary.update({
        "val_split": args.val_split,
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "max_test_samples": args.max_test_samples,
    })
    integrity = inspect_dataset_integrity(data_dir, summary)
    summary.update({
        "archive_exists": integrity["archive_exists"],
        "archive_size_bytes": integrity["archive_size_bytes"],
        "valid_image_files": integrity["valid_image_files"],
        "zero_byte_files": integrity["zero_byte_files"],
        "bad_image_files": integrity["bad_image_files"],
        "image_format_distribution": integrity["image_format_distribution"],
        "image_size_distribution": integrity["image_size_distribution"],
    })
    save_dataset_summary(summary, results_dir)
    save_dataset_integrity(integrity, results_dir)
    save_class_to_idx(summary["class_to_idx"], results_dir)

    if integrity["valid_image_files"] == 0 or summary["num_classes"] != 36:
        print(
            "[main][ERROR] 数据完整性检查未通过："
            f"valid_image_files={integrity['valid_image_files']}, "
            f"num_classes={summary['num_classes']}。停止训练。"
        )
        return

    train_dir = summary["train_dir"]
    val_dir = summary.get("val_dir")
    test_dir = summary.get("test_dir")
    num_classes = summary["num_classes"]

    print(f"\n[main] 类别数: {num_classes}")
    print(f"[main] 原始训练目录样本数: {summary['total_train']}")
    print(f"[main] 原始验证目录样本数: {summary['total_val']}")
    print(f"[main] 原始测试目录样本数: {summary.get('total_test', 0)}")
    print(f"[main] split_mode: {summary.get('split_mode')}")

    # ── E. 覆盖配置参数（命令行优先）──────────────────────────────
    configs = []
    for base_cfg in EXPERIMENT_CONFIGS:
        cfg = copy.copy(base_cfg)
        if args.epochs is not None:
            cfg.epochs = args.epochs
        if args.batch_size is not None:
            cfg.batch_size = args.batch_size
        if args.image_size is not None:
            cfg.image_size = args.image_size
        cfg.num_classes = num_classes
        configs.append(cfg)

    # ── F. 依次训练四组配置 ──────────────────────────────────────
    all_histories = {}
    all_results = []
    final_split_recorded = False

    for cfg in configs:
        print(f"\n{'─'*60}")
        print(f"配置: {cfg.name}")

        # 构建数据集和 DataLoader
        train_dataset, val_dataset, test_dataset = build_datasets(
            train_dir=train_dir,
            val_dir=val_dir,
            test_dir=test_dir,
            image_size=cfg.image_size,
            val_split=args.val_split,
            seed=args.seed,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            max_test_samples=args.max_test_samples,
        )
        train_loader, val_loader, test_loader = build_dataloaders(
            train_dataset, val_dataset, test_dataset,
            batch_size=cfg.batch_size,
            num_workers=args.num_workers,
        )
        if not final_split_recorded:
            summary["effective_train_samples"] = len(train_dataset)
            summary["effective_val_samples"] = len(val_dataset)
            summary["effective_test_samples"] = len(test_dataset) if test_dataset is not None else 0
            integrity["final_split_counts"] = {
                "train": len(train_dataset),
                "val": len(val_dataset),
                "test": len(test_dataset) if test_dataset is not None else 0,
            }
            save_dataset_summary(summary, results_dir)
            save_dataset_integrity(integrity, results_dir)
            final_split_recorded = True

        # 构建模型
        model = CNNClassifier(
            input_channels=cfg.input_channels,
            num_classes=cfg.num_classes,
            use_batchnorm=cfg.use_batchnorm,
            dropout_rate=cfg.dropout_rate,
            image_size=cfg.image_size,
        )
        print_model_summary(model, cfg.name)
        params = count_parameters(model)

        # 训练
        history = run_training(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            out_dir=out_dir,
            quick_test=args.quick_test,
        )
        all_histories[cfg.name] = history

        test_loss = None
        test_top1 = None
        test_top5 = None
        ckpt_path = models_dir / f"best_{cfg.name}.pt"
        if test_loader is not None and ckpt_path.exists():
            load_checkpoint(model, str(ckpt_path), device)
            criterion = torch.nn.CrossEntropyLoss()
            test_loss, test_top1, test_top5 = evaluate(
                model, test_loader, criterion, device, quick_test=False
            )
            print(
                f"[main] {cfg.name} test: "
                f"loss={test_loss:.4f}, top1={test_top1:.4f}, top5={test_top5:.4f}"
            )

        # 找最佳 epoch 记录
        best_rec = max(history, key=lambda r: (r["val_top1"], -r["val_loss"]))
        best_epoch_idx = history.index(best_rec)

        all_results.append({
            "config": cfg.name,
            "use_batchnorm": cfg.use_batchnorm,
            "dropout_rate": cfg.dropout_rate,
            "optimizer": cfg.optimizer,
            "learning_rate": cfg.learning_rate,
            "scheduler": cfg.scheduler,
            "batch_size": cfg.batch_size,
            "epochs": len(history),
            "image_size": cfg.image_size,
            "total_params": params["total"],
            "trainable_params": params["trainable"],
            "best_epoch": best_rec["epoch"],
            "best_train_loss": best_rec["train_loss"],
            "best_val_loss": best_rec["val_loss"],
            "best_train_top1": best_rec["train_top1"],
            "best_val_top1": best_rec["val_top1"],
            "best_train_top5": best_rec["train_top5"],
            "best_val_top5": best_rec["val_top5"],
            "final_val_loss": history[-1]["val_loss"],
            "final_val_top1": history[-1]["val_top1"],
            "final_val_top5": history[-1]["val_top5"],
            "test_loss": test_loss,
            "test_top1": test_top1,
            "test_top5": test_top5,
            "effective_train_samples": len(train_dataset),
            "effective_val_samples": len(val_dataset),
            "effective_test_samples": len(test_dataset) if test_dataset is not None else 0,
        })

        # ── G. 单配置曲线图 ──────────────────────────────────────
        plot_loss_curve(history, cfg.name, figures_dir)
        plot_top1_curve(history, cfg.name, figures_dir)
        plot_top5_curve(history, cfg.name, figures_dir)

    # ── H. 多配置对比图 ──────────────────────────────────────────
    plot_comparison(all_histories, figures_dir)
    plot_all_val_top1(all_histories, figures_dir)

    # ── I. 保存汇总结果 ──────────────────────────────────────────
    save_experiment_summary(all_results, out_dir, args.quick_test, runtime_info)

    # ── J. 生成 README ───────────────────────────────────────────
    if args.quick_test:
        print("\n[main] quick_test 模式下不生成正式 README，请完整训练后重新生成。")
    else:
        print("\n[main] README 将在正式结果核验后单独生成，避免写入硬编码结论。")

    print("\n[main] 所有实验完成！")
    print(f"  曲线图: {figures_dir}")
    print(f"  结果  : {results_dir}")
    print(f"  模型  : {models_dir}")


if __name__ == "__main__":
    main()
