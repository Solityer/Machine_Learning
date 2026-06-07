"""
data_utils.py
数据目录扫描与统计工具。

主要功能：
  - scan_dataset_dir()  : 自动识别 train/val/test 目录，统计样本数
  - save_dataset_summary(): 保存 JSON 摘要
  - save_class_to_idx()  : 保存类别 -> 索引 映射
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Optional

from PIL import Image

TRAIN_NAMES = {"train", "training"}
VAL_NAMES = {"val", "valid", "validation"}
TEST_NAMES = {"test", "testing"}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def _count_images_in_dir(class_dir: Path) -> int:
    """统计某类别目录下的图像数量。"""
    return sum(1 for f in class_dir.iterdir() if f.is_file() and _is_image(f))


def inspect_dataset_integrity(data_dir: Path, summary: Dict) -> Dict:
    """完整检查解压图片的可读性、格式、尺寸和每类有效样本数。"""
    data_dir = Path(data_dir)
    archive_path = data_dir.parent / "archive.zip"
    files = [p for p in data_dir.rglob("*") if p.is_file() and _is_image(p)]

    format_counts = Counter()
    size_counts = Counter()
    valid_counts_by_split = defaultdict(Counter)
    all_counts_by_split = defaultdict(Counter)
    zero_files = []
    bad_files = []
    valid_total = 0

    split_names = TRAIN_NAMES | VAL_NAMES | TEST_NAMES

    for path in files:
        format_counts[path.suffix.lower()] += 1
        parts = path.parts
        split = next((part for part in parts if part.lower() in split_names), "unknown")
        class_name = "unknown"
        if split in parts:
            split_index = parts.index(split)
            if split_index + 1 < len(parts):
                class_name = parts[split_index + 1]
        all_counts_by_split[split][class_name] += 1

        if path.stat().st_size == 0:
            zero_files.append(str(path))
            continue

        try:
            with Image.open(path) as img:
                size_counts[f"{img.width}x{img.height}"] += 1
                img.verify()
            valid_total += 1
            valid_counts_by_split[split][class_name] += 1
        except Exception as exc:
            bad_files.append({"path": str(path), "error": str(exc)})

    recognized_splits = {
        "train": summary.get("train_dir"),
        "val": summary.get("val_dir"),
        "test": summary.get("test_dir"),
    }

    return {
        "archive_exists": archive_path.exists(),
        "archive_path": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size if archive_path.exists() else None,
        "extracted_dir": str(data_dir),
        "recognized_splits": recognized_splits,
        "split_mode": summary.get("split_mode"),
        "num_classes": summary.get("num_classes"),
        "class_names": summary.get("class_names", []),
        "total_image_files": len(files),
        "valid_image_files": valid_total,
        "zero_byte_files": len(zero_files),
        "bad_image_files": len(bad_files),
        "image_format_distribution": dict(sorted(format_counts.items())),
        "image_size_distribution": dict(size_counts.most_common()),
        "all_image_counts_by_split_class": {
            split: dict(sorted(counter.items()))
            for split, counter in sorted(all_counts_by_split.items())
        },
        "valid_image_counts_by_split_class": {
            split: dict(sorted(counter.items()))
            for split, counter in sorted(valid_counts_by_split.items())
        },
        "zero_byte_file_examples": zero_files[:100],
        "bad_file_examples": bad_files[:100],
    }


def scan_dataset_dir(data_dir: Path) -> Dict:
    """
    扫描数据集根目录，自动识别 train/val/test 子目录和类别。

    若只有 train/test，则保留原始 test 作为最终测试集，validation 在后续
    数据集构建阶段从 train 中按比例划分。
    """
    data_dir = Path(data_dir)
    print(f"\n[data_utils] 扫描数据集目录: {data_dir}")

    subdirs = [d for d in data_dir.iterdir() if d.is_dir()]
    print(f"  发现子目录: {[d.name for d in subdirs]}")

    while len(subdirs) == 1:
        data_dir = subdirs[0]
        subdirs = [d for d in data_dir.iterdir() if d.is_dir()]
        print(f"  进入子目录: {data_dir.name}")
        print(f"  发现子目录: {[d.name for d in subdirs]}")

    train_dir: Optional[Path] = None
    val_dir: Optional[Path] = None
    test_dir: Optional[Path] = None

    for d in subdirs:
        name_lower = d.name.lower()
        if name_lower in TRAIN_NAMES:
            train_dir = d
        elif name_lower in VAL_NAMES:
            val_dir = d
        elif name_lower in TEST_NAMES:
            test_dir = d

    if train_dir is None or (val_dir is None and test_dir is None):
        raise FileNotFoundError(
            f"无法在 {data_dir} 中识别训练集/验证集/测试集目录。"
            f"请确认存在名为 train/val/test 等的子目录。"
        )

    print(f"  训练集目录: {train_dir}")
    print(f"  验证集目录: {val_dir}")
    print(f"  测试集目录: {test_dir}")

    split_mode = "provided_val"
    if val_dir is None and test_dir is not None:
        split_mode = "train_split_with_test"
        print("  [说明] 仅检测到 train/test，将从 train 中划分 validation，原始 test 保留为最终测试集。")
    elif val_dir is not None and test_dir is not None:
        split_mode = "provided_val_and_test"

    train_classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    val_classes = sorted([d.name for d in val_dir.iterdir() if d.is_dir()]) if val_dir else []
    test_classes = sorted([d.name for d in test_dir.iterdir() if d.is_dir()]) if test_dir else []

    print(f"  训练集类别数: {len(train_classes)}")
    print(f"  验证集类别数: {len(val_classes)}")
    print(f"  测试集类别数: {len(test_classes)}")

    class_names = train_classes
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    print("  正在统计每类样本数...")
    train_counts = {
        cls: _count_images_in_dir(train_dir / cls) if (train_dir / cls).exists() else 0
        for cls in class_names
    }
    val_counts = {
        cls: _count_images_in_dir(val_dir / cls) if (val_dir / cls).exists() else 0
        for cls in val_classes
    }
    test_counts = {
        cls: _count_images_in_dir(test_dir / cls) if (test_dir / cls).exists() else 0
        for cls in test_classes
    }

    total_train = sum(train_counts.values())
    total_val = sum(val_counts.values())
    total_test = sum(test_counts.values())

    print(f"  训练集总样本数: {total_train}")
    print(f"  验证集总样本数: {total_val}")
    print(f"  测试集总样本数: {total_test}")

    return {
        "train_dir": str(train_dir),
        "val_dir": str(val_dir) if val_dir else None,
        "test_dir": str(test_dir) if test_dir else None,
        "split_mode": split_mode,
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "train_counts": train_counts,
        "val_counts": val_counts,
        "test_counts": test_counts,
        "total_train": total_train,
        "total_val": total_val,
        "total_test": total_test,
        "num_classes": len(class_names),
    }


def save_dataset_summary(summary: Dict, out_dir: Path) -> None:
    """将数据集摘要保存为 JSON。"""
    out_path = Path(out_dir) / "dataset_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[data_utils] 数据集摘要已保存: {out_path}")


def save_dataset_integrity(integrity: Dict, out_dir: Path) -> None:
    """将数据完整性检查结果保存为 JSON。"""
    out_path = Path(out_dir) / "dataset_integrity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(integrity, f, ensure_ascii=False, indent=2)
    print(f"[data_utils] 数据完整性检查已保存: {out_path}")


def save_class_to_idx(class_to_idx: Dict[str, int], out_dir: Path) -> None:
    """保存类别到索引的映射。"""
    out_path = Path(out_dir) / "class_to_idx.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, ensure_ascii=False, indent=2)
    print(f"[data_utils] class_to_idx 已保存: {out_path}")
