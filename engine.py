"""训练、验证与测试共用的单轮循环。"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    sample_count: int
    confusion_matrix: np.ndarray | None = None


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              device: torch.device, optimizer: torch.optim.Optimizer | None = None,
              collect_confusion: bool = False) -> EpochResult:
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.int64, device=device)
    confusion = torch.zeros((10, 10), dtype=torch.int64, device=device) if collect_confusion else None
    sample_count = 0

    # 验证/测试既关闭梯度，也切换到 eval 模式。
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            predictions = logits.argmax(dim=1)
            count = labels.size(0)
            # 按样本数加权，避免最后一个不足 batch_size 的批次影响均值。
            total_loss += loss.detach() * count
            total_correct += (predictions == labels).sum()
            sample_count += count
            if confusion is not None:
                # 行=真实类别，列=预测类别；第 (i,j) 格为真实 i、预测 j 的数量。
                confusion += torch.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10)

    if sample_count == 0:
        raise ValueError("数据加载器不能为空")
    return EpochResult(
        loss=total_loss.item() / sample_count,
        accuracy=total_correct.item() / sample_count,
        sample_count=sample_count,
        confusion_matrix=None if confusion is None else confusion.cpu().numpy(),
    )
