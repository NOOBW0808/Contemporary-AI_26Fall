"""直接解析官方 CIFAR-10 Python 版 pickle 文件，并划分训练/验证集。"""

import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from augmentation import AUGMENTATIONS, augment_image


class CIFAR10Dataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, class_names: list[str],
                 augmentation: str = "none"):
        if augmentation not in AUGMENTATIONS:
            raise ValueError(f"未知增强策略：{augmentation}")
        self.images = images
        self.labels = labels
        self.class_names = class_names
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        # 原始数据保持 uint8 以节省内存；取样时转换，不改变原数组。
        image = torch.from_numpy(self.images[index]).float()
        image.div_(255.0)
        image = augment_image(image, self.augmentation)
        image = (image - 0.5) / 0.5
        return image, int(self.labels[index])


class BrightnessView(Dataset):
    """固定亮度扰动，用于验证集鲁棒性诊断；与随机训练增强分离。"""

    def __init__(self, dataset: Dataset, factor: float):
        self.dataset = dataset
        self.factor = factor

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, label = self.dataset[index]
        image = (((image + 1.0) * 0.5) * self.factor).clamp(0.0, 1.0)
        return image * 2.0 - 1.0, label


def _read_pickle(path: Path) -> dict:
    # encoding='bytes' 对应官网给出的 Python 3 读取方式。
    with path.open("rb") as file:
        return pickle.load(file, encoding="bytes")


def load_cifar10(data_dir: Path, split: str) -> CIFAR10Dataset:
    """只读取指定分区：训练阶段不会加载 test_batch。"""
    if split not in {"train", "test"}:
        raise ValueError("split 必须为 train 或 test")
    names = _read_pickle(data_dir / "batches.meta")[b"label_names"]
    class_names = [name.decode("utf-8") if isinstance(name, bytes) else name for name in names]
    if len(class_names) != 10 or len(set(class_names)) != 10:
        raise ValueError("batches.meta 应包含 10 个不同类别")

    filenames = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
    image_batches, label_batches = [], []
    for filename in filenames:
        batch = _read_pickle(data_dir / filename)
        pixels = np.asarray(batch[b"data"])
        labels = np.asarray(batch[b"labels"], dtype=np.int64)
        if pixels.shape != (10000, 3072) or pixels.dtype != np.uint8:
            raise ValueError(f"{filename}: data 应为 (10000, 3072) 的 uint8 数组")
        if labels.shape != (10000,) or np.any((labels < 0) | (labels > 9)):
            raise ValueError(f"{filename}: labels 应包含 10000 个 0~9 的标签")
        # 每行依次为 R 的 1024 个值、G 的 1024 个值、B 的 1024 个值。
        image_batches.append(pixels.reshape(-1, 3, 32, 32))
        label_batches.append(labels)

    images = np.concatenate(image_batches)
    labels = np.concatenate(label_batches)
    expected_per_class = 5000 if split == "train" else 1000
    if not np.all(np.bincount(labels, minlength=10) == expected_per_class):
        raise ValueError(f"{split}: 每类样本数应为 {expected_per_class}")
    return CIFAR10Dataset(images, labels, class_names)


def stratified_split(labels: np.ndarray, val_per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """对每类独立打乱再划分；索引对应五个训练批次依次拼接后的顺序。"""
    if not 1 <= val_per_class < 5000:
        raise ValueError("val_per_class 必须在 1~4999 之间")
    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for class_id in range(10):
        indices = np.flatnonzero(labels == class_id)
        if len(indices) <= val_per_class:
            raise ValueError(f"类别 {class_id} 没有足够的训练样本")
        rng.shuffle(indices)
        val_parts.append(indices[:val_per_class])
        train_parts.append(indices[val_per_class:])
    train_indices = np.concatenate(train_parts)
    val_indices = np.concatenate(val_parts)
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, seed: int,
                num_workers: int, device: torch.device) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
        generator=generator, worker_init_fn=_seed_worker,
    )
