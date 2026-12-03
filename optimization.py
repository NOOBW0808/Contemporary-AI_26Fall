"""构建优化器与固定周期的学习率调度器。"""

import torch
from torch import nn

from config import TrainConfig


def schedule_settings(config: TrainConfig) -> dict:
    return {
        "name": config.scheduler,
        "initial_lr": config.learning_rate,
        "minimum_lr": config.min_lr if config.scheduler == "cosine" else None,
        "T_max": config.epochs if config.scheduler == "cosine" else None,
        "step_timing": "after each training epoch; history records the lr actually used in that epoch",
        "refit_policy": "recreate the same schedule and replay its prefix up to selected_epoch",
    }


def build_optimizer_and_scheduler(model: nn.Module, config: TrainConfig):
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if config.scheduler == "cosine":
        # 重训也必须使用原验证周期 config.epochs，不能改成所选轮数。
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs, eta_min=config.min_lr,
        )
    elif config.scheduler == "none":
        scheduler = None
    else:
        raise ValueError("scheduler 必须为 none 或 cosine")
    return optimizer, scheduler
