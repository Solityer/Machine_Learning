"""
dataset.py
图像数据集加载：基于 torchvision.datasets.ImageFolder 封装，
支持从 train 中分层划分 validation，并保留原始 test 作为最终测试集。
"""

from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


@lru_cache(maxsize=None)
def _is_valid_image_file(path: str) -> bool:
    """Return True only when PIL can identify the image bytes."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def _image_folder(root: str, transform) -> datasets.ImageFolder:
    """Create ImageFolder while tolerating empty class directories."""
    try:
        return datasets.ImageFolder(
            root=root,
            transform=transform,
            is_valid_file=_is_valid_image_file,
            allow_empty=True,
        )
    except TypeError:
        return datasets.ImageFolder(
            root=root,
            transform=transform,
            is_valid_file=_is_valid_image_file,
        )


def build_train_transform(image_size: int) -> transforms.Compose:
    """训练集数据变换。"""
    return transforms.Compose([
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def build_eval_transform(image_size: int) -> transforms.Compose:
    """验证集/测试集数据变换。"""
    return transforms.Compose([
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def _stratified_split_indices(
    targets: List[int],
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """按类别比例从训练集划分 train/val 索引。"""
    rng = np.random.default_rng(seed)
    targets_arr = np.asarray(targets)
    train_idx = []
    val_idx = []

    for cls in np.unique(targets_arr):
        cls_idx = np.where(targets_arr == cls)[0]
        cls_idx = rng.permutation(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_ratio)))
        val_idx.extend(cls_idx[:n_val].tolist())
        train_idx.extend(cls_idx[n_val:].tolist())

    return (
        rng.permutation(np.asarray(train_idx, dtype=np.int64)),
        rng.permutation(np.asarray(val_idx, dtype=np.int64)),
    )


def _stratified_subsample_indices(
    targets: List[int],
    indices: np.ndarray,
    max_samples: Optional[int],
    seed: int,
) -> np.ndarray:
    """在指定索引集合内按类别比例抽样。"""
    if max_samples is None or len(indices) <= max_samples:
        return indices

    rng = np.random.default_rng(seed)
    targets_arr = np.asarray(targets)
    subset_targets = targets_arr[indices]
    sampled = []

    for cls in np.unique(subset_targets):
        cls_indices = indices[subset_targets == cls]
        cls_indices = rng.permutation(cls_indices)
        n_take = max(1, int(round(max_samples * len(cls_indices) / len(indices))))
        sampled.extend(cls_indices[: min(n_take, len(cls_indices))].tolist())

    sampled = np.asarray(sampled, dtype=np.int64)
    if len(sampled) > max_samples:
        sampled = rng.permutation(sampled)[:max_samples]
    return rng.permutation(sampled)


def _maybe_subset_dataset(
    dataset: datasets.ImageFolder,
    max_samples: Optional[int],
    seed: int,
) -> Dataset:
    """对 ImageFolder 数据集做分层抽样。"""
    if max_samples is None or len(dataset) <= max_samples:
        return dataset
    full_indices = np.arange(len(dataset), dtype=np.int64)
    sampled = _stratified_subsample_indices(dataset.targets, full_indices, max_samples, seed)
    return Subset(dataset, sampled.tolist())


def build_datasets(
    train_dir: str,
    val_dir: Optional[str] = None,
    test_dir: Optional[str] = None,
    image_size: int = 64,
    val_split: float = 0.1,
    seed: int = 42,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
) -> Tuple[Dataset, Dataset, Optional[Dataset]]:
    """
    构建训练、验证、测试集。

    若提供 val_dir，则直接使用给定 train/val。
    若只有 train/test，则从 train 中按类别比例划分 validation，保留原始 test。
    """
    train_tf = build_train_transform(image_size)
    eval_tf = build_eval_transform(image_size)

    if val_dir is not None:
        train_dataset = _image_folder(train_dir, train_tf)
        val_dataset = _image_folder(val_dir, eval_tf)
        test_dataset = _image_folder(test_dir, eval_tf) if test_dir else None

        if train_dataset.class_to_idx != val_dataset.class_to_idx:
            print("[dataset][警告] 训练集与验证集类别映射不完全一致，请检查数据目录")
        if test_dataset is not None and train_dataset.class_to_idx != test_dataset.class_to_idx:
            print("[dataset][警告] 训练集与测试集类别映射不完全一致，请检查数据目录")

        train_dataset = _maybe_subset_dataset(train_dataset, max_train_samples, seed)
        val_dataset = _maybe_subset_dataset(val_dataset, max_val_samples, seed)
        if test_dataset is not None:
            test_dataset = _maybe_subset_dataset(test_dataset, max_test_samples, seed)
    else:
        train_base = _image_folder(train_dir, train_tf)
        eval_base = _image_folder(train_dir, eval_tf)
        train_idx, val_idx = _stratified_split_indices(train_base.targets, val_split, seed)
        train_idx = _stratified_subsample_indices(train_base.targets, train_idx, max_train_samples, seed)
        val_idx = _stratified_subsample_indices(train_base.targets, val_idx, max_val_samples, seed)

        train_dataset = Subset(train_base, train_idx.tolist())
        val_dataset = Subset(eval_base, val_idx.tolist())
        test_dataset = _image_folder(test_dir, eval_tf) if test_dir else None

        if test_dataset is not None and train_base.class_to_idx != test_dataset.class_to_idx:
            print("[dataset][警告] 训练集与测试集类别映射不完全一致，请检查数据目录")
        if test_dataset is not None:
            test_dataset = _maybe_subset_dataset(test_dataset, max_test_samples, seed)

    print(f"[dataset] 训练集样本数: {len(train_dataset)}")
    print(f"[dataset] 验证集样本数: {len(val_dataset)}")
    if test_dataset is not None:
        print(f"[dataset] 测试集样本数: {len(test_dataset)}")
        if len(test_dataset) == 0:
            print("[dataset][警告] 测试集目录存在但没有有效图像，跳过最终测试集评估。")
            test_dataset = None

    return train_dataset, val_dataset, test_dataset


def build_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Optional[Dataset] = None,
    batch_size: int = 64,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """构建训练、验证、测试 DataLoader。"""
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
    return train_loader, val_loader, test_loader
