"""加载已锁定的最终模型，独立复核测试集指标；不训练或调参。"""

import argparse
from pathlib import Path

import torch
from torch import nn

from config import TrainConfig
from data import load_cifar10, make_loader
from engine import run_epoch
from metrics import write_test_results
from model import BasicCNN
from utils import choose_device, set_reproducibility


def build_model_from_checkpoint(checkpoint: dict) -> BasicCNN:
    """恢复当前模型或历史无 SE 模型，禁止静默丢弃注意力权重。"""
    if (checkpoint.get("model_version") != "1.2" or checkpoint.get("stage") != "refit"
            or checkpoint.get("model_name") != "BasicCNN"
            or checkpoint.get("normalization") != {"mean": 0.5, "std": 0.5}):
        raise ValueError("请使用 1.2 版完成全量重训后的 final_model.pt")
    model_kwargs = dict(checkpoint["model_kwargs"])
    if (model_kwargs.get("attention", "none") != "none"
            or checkpoint["config"].get("attention", "none") != "none"
            or any(".excitation." in name for name in checkpoint["model_state_dict"])):
        raise ValueError("该历史权重包含 SE，当前 1.2 已移除 SE。请使用无 SE 的 final_model.pt 或重新训练。")
    # 历史 attention=none 的权重允许加载；仅移除当时没有实际作用的字段。
    model_kwargs.pop("attention", None)
    model_kwargs.pop("se_reduction", None)
    model_kwargs.setdefault("conv_layers", checkpoint["config"].get("conv_layers", 2))
    model_kwargs.setdefault("initialization", checkpoint["config"].get("initialization", "default"))
    model = BasicCNN(**model_kwargs)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def main() -> None:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="本版某次运行的 final_model.pt 路径")
    parser.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    parser.add_argument("--output-dir", type=Path,
                        help="评估输出目录，默认放在 checkpoint 所在目录的 evaluation 中")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.checkpoint.parent / "evaluation"
    # 在 CPU 上读取权重和配置，再按保存的种子初始化计算环境。
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    set_reproducibility(checkpoint["config"]["seed"])
    device = choose_device(args.device)
    model = build_model_from_checkpoint(checkpoint).to(device)
    test_data = load_cifar10(args.data_dir, "test")
    if checkpoint["class_names"] != test_data.class_names:
        raise ValueError("checkpoint 与数据集的类别名称不一致")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    loader = make_loader(test_data, checkpoint["config"]["batch_size"], False,
                         checkpoint["config"]["seed"], checkpoint["config"]["num_workers"], device)
    result = run_epoch(model, loader, nn.CrossEntropyLoss(), device, collect_confusion=True)
    write_test_results(result, test_data.class_names, args.output_dir)


if __name__ == "__main__":
    main()
