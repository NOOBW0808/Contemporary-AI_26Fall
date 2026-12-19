"""训练专用图像增强：空间变化与光照/色彩变化，不引入额外依赖。"""

import torch
from torch.nn import functional as F


AUGMENTATIONS = ("none", "crop_flip", "color_jitter", "both")


def augmentation_settings(strategy: str) -> dict:
    if strategy not in AUGMENTATIONS:
        raise ValueError(f"未知增强策略：{strategy}")
    return {
        "strategy": strategy,
        "crop_flip": {"padding": 4, "crop_size": 32, "horizontal_flip_probability": 0.5}
        if strategy in {"crop_flip", "both"} else None,
        "color_jitter": {"brightness": [0.8, 1.2], "contrast": [0.8, 1.2], "saturation": [0.8, 1.2]}
        if strategy in {"color_jitter", "both"} else None,
        "applied_to": "training only, before normalization",
    }


def augment_image(image: torch.Tensor, strategy: str) -> torch.Tensor:
    """输入/输出均为 [3,32,32]、[0,1] 浮点张量；不原地修改输入。"""
    if strategy not in AUGMENTATIONS:
        raise ValueError(f"未知增强策略：{strategy}")
    if strategy in {"crop_flip", "both"}:
        # 四周各补 4 个零像素，再随机裁回 32x32，模拟小幅平移。
        image = F.pad(image, (4, 4, 4, 4))
        top, left = torch.randint(0, 9, (2,)).tolist()
        image = image[:, top:top + 32, left:left + 32]
        if torch.rand(()).item() < 0.5:
            image = image.flip(-1)
    if strategy in {"color_jitter", "both"}:
        # 每张图独立采样三个系数，并打乱操作顺序，模拟温和成像变化。
        factors = torch.empty(3).uniform_(0.8, 1.2).tolist()
        for operation in torch.randperm(3).tolist():
            factor = factors[operation]
            if operation == 0:                       # 亮度
                image = image * factor
            else:
                gray = (image * image.new_tensor([0.2989, 0.5870, 0.1140])[:, None, None]).sum(dim=0, keepdim=True)
                reference = gray.mean() if operation == 1 else gray
                # 对比度围绕平均灰度变化，饱和度围绕逐像素灰度变化。
                image = reference + factor * (image - reference)
            image = image.clamp(0.0, 1.0)
    return image
