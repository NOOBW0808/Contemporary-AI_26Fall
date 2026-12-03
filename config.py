"""1.2 版：1.1 裁剪翻转/颜色组合增强基线 + 余弦退火。"""

from dataclasses import dataclass
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent


@dataclass
class TrainConfig:
    data_dir: Path = MODEL_DIR / "data" / "cifar-10-batches-py"
    output_dir: Path = MODEL_DIR / "results"
    epochs: int = 20
    batch_size: int = 128
    learning_rate: float = 0.001
    val_per_class: int = 500
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"
    dropout: float = 0.5
    weight_decay: float = 0.0001
    augmentation: str = "both"
    validation_only: bool = False
    scheduler: str = "cosine"
    min_lr: float = 0.00001
    conv_layers: int = 8
    initialization: str = "auto"
