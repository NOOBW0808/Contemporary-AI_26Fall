"""随机种子、运行环境与 JSON 保存。"""

import json
import os
import platform
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch


def create_run_directory(output_root: Path) -> Path:
    """在输出根目录下创建独立运行目录；时间采用北京时间，精确到微秒。"""
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    name = f"results_{timestamp}"
    suffix = 0
    while True:
        run_dir = output_root / (name if suffix == 0 else f"{name}_{suffix}")
        try:
            run_dir.mkdir(exist_ok=False)
            return run_dir
        except FileExistsError:
            # 即使并发运行的时间戳相同，也不会覆盖另一次运行。
            suffix += 1


def set_reproducibility(seed: int) -> None:
    # 在首次 CUDA 运算前设置 cuBLAS 的确定性工作区。
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(min(8, os.cpu_count() or 1))


def choose_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请安装兼容的 PyTorch CUDA 版本或使用 --device cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)


def save_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def environment_info(device: torch.device) -> dict:
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "cpu_threads": torch.get_num_threads(), "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }
