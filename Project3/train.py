"""验证集选择训练轮数 -> 全量 50000 张重新训练 -> 最后评估测试集。"""

import argparse
import csv
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Subset

from augmentation import AUGMENTATIONS, augmentation_settings
from config import TrainConfig
from data import BrightnessView, CIFAR10Dataset, load_cifar10, make_loader, stratified_split
from engine import run_epoch
from metrics import write_test_results
from model import BasicCNN
from optimization import build_optimizer_and_scheduler, schedule_settings
from utils import choose_device, create_run_directory, environment_info, save_json, set_reproducibility


def parse_args() -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir,
                        help="输出根目录，每次自动在其中创建 results_时间戳 子目录")
    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="验证选择阶段的固定总轮数")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--val-per-class", type=int, default=defaults.val_per_class)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=defaults.device)
    parser.add_argument("--dropout", type=float, default=defaults.dropout, help="全连接隐藏层的丢弃概率，0 表示关闭")
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay, help="Adam 的 L2 惩罚系数，0 表示关闭")
    parser.add_argument("--augmentation", choices=AUGMENTATIONS, default=defaults.augmentation,
                        help="none=关闭；crop_flip=随机裁剪/翻转；color_jitter=颜色扰动；both=组合")
    parser.add_argument("--validation-only", action="store_true", help="仅完成验证选择与诊断，用于比较策略，不读取测试集")
    parser.add_argument("--scheduler", choices=["none", "cosine"], default=defaults.scheduler, help="固定学习率或余弦退火")
    parser.add_argument("--min-lr", type=float, default=defaults.min_lr, help="余弦退火最低学习率")
    parser.add_argument("--conv-layers", type=int, choices=[2, 8], default=defaults.conv_layers,
                        help="卷积层数，默认 8；2 用于复现早期结构")
    parser.add_argument("--initialization", choices=["auto", "default", "kaiming"], default=defaults.initialization,
                        help="与 1.1 同步：auto 在8层采用Kaiming/Xavier，2层沿用PyTorch默认")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs、batch-size 必须为正整数，num-workers 必须非负")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate 必须为有限正数")
    if not 1 <= args.val_per_class < 5000 or not 0 <= args.seed < 2**32:
        parser.error("val-per-class 范围为 1~4999；seed 范围为 0~2**32-1")
    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        parser.error("dropout 必须在 [0, 1) 范围内")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay 必须为有限非负数")
    if not math.isfinite(args.min_lr) or args.min_lr < 0:
        parser.error("min-lr 必须为有限非负数")
    if args.scheduler == "cosine" and args.min_lr > args.learning_rate:
        parser.error("余弦退火的 min-lr 不能大于 learning-rate")
    args.data_dir = args.data_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    return TrainConfig(**vars(args))


def main() -> None:
    config = parse_args()
    set_reproducibility(config.seed)
    device = choose_device(config.device)
    train_data = load_cifar10(config.data_dir, "train")
    train_indices, val_indices = stratified_split(train_data.labels, config.val_per_class, config.seed)
    # 后续配置、权重和指标统一写入本次独立目录。
    config.output_dir = create_run_directory(config.output_dir)
    print(f"Run directory: {config.output_dir}", flush=True)
    save_json(config.output_dir / "config.json", asdict(config))
    save_json(config.output_dir / "environment.json", environment_info(device))
    save_json(config.output_dir / "augmentation.json", augmentation_settings(config.augmentation))
    save_json(config.output_dir / "schedule.json", schedule_settings(config))
    np.savez(config.output_dir / "split_indices.npz", train_indices=train_indices, val_indices=val_indices)

    def loader(dataset, shuffle):
        return make_loader(dataset, config.batch_size, shuffle, config.seed, config.num_workers, device)

    criterion = nn.CrossEntropyLoss()
    model_kwargs = {"dropout": config.dropout, "conv_layers": config.conv_layers,
                    "initialization": config.initialization}
    model = BasicCNN(**model_kwargs).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Device: {device}; parameters: {parameter_count:,}", flush=True)
    print(f"Selection split: train={len(train_indices)}, validation={len(val_indices)}; final train={len(train_data)}", flush=True)
    print(f"Augmentation: {config.augmentation}; dropout={config.dropout}; weight_decay={config.weight_decay}", flush=True)
    print(f"Initialization: {model.initialization} (requested={config.initialization})", flush=True)
    save_json(config.output_dir / "initialization.json", {
        "requested": config.initialization, "resolved": model.initialization,
        "convolution_and_hidden_linear": "Kaiming normal, fan_in, ReLU; zero bias" if model.initialization == "kaiming" else "PyTorch default",
        "output_linear": "Xavier uniform; zero bias" if model.initialization == "kaiming" else "PyTorch default",
    })
    print(f"Scheduler: {config.scheduler}; initial lr={config.learning_rate}; min lr={config.min_lr}", flush=True)
    print(model, flush=True)
    (config.output_dir / "model_structure.txt").write_text(f"{model}\nParameters: {parameter_count}\n", encoding="utf-8")

    # 训练视图和验证视图共享只读原始数组，但增强设置完全独立。
    augmented_data = CIFAR10Dataset(train_data.images, train_data.labels, train_data.class_names, config.augmentation)
    train_subset = Subset(train_data, train_indices.tolist())
    val_subset = Subset(train_data, val_indices.tolist())
    train_loader = loader(Subset(augmented_data, train_indices.tolist()), True)
    val_loader = loader(val_subset, False)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    best_epoch, best_accuracy, best_loss = 0, -1.0, float("inf")
    columns = ["stage", "epoch", "learning_rate", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"]
    checkpoint_config = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()}

    def save_checkpoint(filename: str, stage: str, selection: dict) -> None:
        torch.save({
            "model_state_dict": model.state_dict(), "model_name": "BasicCNN", "model_version": "1.2",
            "model_kwargs": model_kwargs,
            "stage": stage, "class_names": train_data.class_names,
            "normalization": {"mean": 0.5, "std": 0.5}, "config": checkpoint_config,
            "augmentation": augmentation_settings(config.augmentation), "selection": selection,
            "train_samples": len(train_indices) if stage == "selection" else len(train_data),
            "schedule": schedule_settings(config),
            "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
        }, config.output_dir / filename)

    with (config.output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        # 完整执行预先指定的轮数，然后按验证准确率选择；不使用早停。
        for epoch in range(1, config.epochs + 1):
            start = time.perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            train = run_epoch(model, train_loader, criterion, device, optimizer)
            val = run_epoch(model, val_loader, criterion, device)
            if scheduler is not None:
                scheduler.step()
            elapsed = time.perf_counter() - start
            writer.writerow(dict(zip(columns, ["selection", epoch, learning_rate, train.loss, train.accuracy, val.loss, val.accuracy, elapsed])))
            file.flush()
            print(f"[selection {epoch:02d}/{config.epochs}] lr={learning_rate:.8f}; train loss={train.loss:.4f} acc={train.accuracy:.2%}; val loss={val.loss:.4f} acc={val.accuracy:.2%}; {elapsed:.1f}s", flush=True)
            # 准确率相同时选验证损失更低者；两者均相同时保留较早轮次。
            if val.accuracy > best_accuracy or (val.accuracy == best_accuracy and val.loss < best_loss):
                best_epoch, best_accuracy, best_loss = epoch, val.accuracy, val.loss
                save_checkpoint("selected_model.pt", "selection", {"selected_epoch": best_epoch})

        selection = {"selected_epoch": best_epoch, "validation_accuracy": best_accuracy, "validation_loss": best_loss,
                     "train_samples": len(train_indices), "validation_samples": len(val_indices),
                     "rule": "highest validation accuracy, then lowest validation loss, then earliest epoch"}
        save_json(config.output_dir / "selection.json", selection)
        print(f"Selected epochs: {best_epoch}; validation accuracy: {best_accuracy:.2%}", flush=True)

        # 对选定权重，在同一 eval 模式、无增强条件下比较训练与验证表现。
        selected = torch.load(config.output_dir / "selected_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(selected["model_state_dict"])
        del selected
        clean_train = run_epoch(model, loader(train_subset, False), criterion, device)
        diagnostics = {
            "selected_epoch": best_epoch,
            "clean_train_loss": clean_train.loss, "clean_train_accuracy": clean_train.accuracy,
            "clean_validation_loss": best_loss, "clean_validation_accuracy": best_accuracy,
            "accuracy_gap": clean_train.accuracy - best_accuracy,
            "brightness_validation": {},
            "note": "validation diagnostics only; never used to select settings automatically",
        }
        # 预先固定诊断条件，仅测试亮度鲁棒性；原验证指标仍是唯一选轮依据。
        for factor in (0.7, 1.3):
            outcome = run_epoch(model, loader(BrightnessView(val_subset, factor), False), criterion, device)
            diagnostics["brightness_validation"][str(factor)] = {"loss": outcome.loss, "accuracy": outcome.accuracy}
        save_json(config.output_dir / "validation_diagnostics.json", diagnostics)
        print(f"Selected model, clean eval: train acc={clean_train.accuracy:.2%}; val acc={best_accuracy:.2%}; gap={diagnostics['accuracy_gap']:.2%}", flush=True)
        for factor, scores in diagnostics["brightness_validation"].items():
            print(f"Validation brightness x{factor}: acc={scores['accuracy']:.2%}", flush=True)
        if config.validation_only:
            print(f"Validation-only run completed: {config.output_dir}", flush=True)
            return

        # 重新初始化模型和优化器；此时训练轮数已锁定，不再进行调参。
        del model, optimizer, scheduler, train_loader, val_loader
        set_reproducibility(config.seed)
        model = BasicCNN(**model_kwargs).to(device)
        optimizer, scheduler = build_optimizer_and_scheduler(model, config)
        full_loader = loader(augmented_data, True)
        for epoch in range(1, best_epoch + 1):
            start = time.perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            train = run_epoch(model, full_loader, criterion, device, optimizer)
            if scheduler is not None:
                scheduler.step()
            elapsed = time.perf_counter() - start
            writer.writerow(dict(zip(columns, ["refit", epoch, learning_rate, train.loss, train.accuracy, "", "", elapsed])))
            file.flush()
            print(f"[refit {epoch:02d}/{best_epoch}] lr={learning_rate:.8f}; train loss={train.loss:.4f} acc={train.accuracy:.2%}; {elapsed:.1f}s", flush=True)

    # 先保存最终模型，再首次加载测试数据；测试结果不参与模型选择。
    save_checkpoint("final_model.pt", "refit", selection)
    test_data = load_cifar10(config.data_dir, "test")
    if test_data.class_names != train_data.class_names:
        raise ValueError("训练与测试的类别名称不一致")
    result = run_epoch(model, loader(test_data, False), criterion, device, collect_confusion=True)
    write_test_results(result, test_data.class_names, config.output_dir)
    print(f"Results saved to: {config.output_dir}", flush=True)


if __name__ == "__main__":
    main()
