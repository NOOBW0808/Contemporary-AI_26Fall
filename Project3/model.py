"""默认 8 层卷积 CNN + Dropout；保留早期无注意力的两层结构。"""

import torch
from torch import nn


class BasicCNN(nn.Module):
    def __init__(self, dropout: float = 0.5, conv_layers: int = 8, initialization: str = "auto"):
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 范围内")
        if conv_layers not in {2, 8}:
            raise ValueError("conv_layers 必须为 2 或 8")
        if initialization not in {"auto", "default", "kaiming"}:
            raise ValueError("initialization 必须为 auto、default 或 kaiming")
        self.initialization = ("kaiming" if conv_layers == 8 else "default") if initialization == "auto" else initialization
        channels = (32, 64, 128, 256) if conv_layers == 8 else (32, 64)
        convolutions_per_block = 2 if conv_layers == 8 else 1
        layers = []
        in_channels, spatial_size = 3, 32
        for out_channels in channels:
            for _ in range(convolutions_per_block):
                layers.extend([
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.ReLU(),
                ])
                in_channels = out_channels
            layers.append(nn.MaxPool2d(kernel_size=2))
            spatial_size //= 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * spatial_size * spatial_size, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, 10),
        )
        if self.initialization == "kaiming":
            # 与修复后的 1.1 相同，保持深层 ReLU 网络的信号尺度。
            for layer in self.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
                    nn.init.zeros_(layer.bias)
            nn.init.kaiming_normal_(self.classifier[1].weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(self.classifier[1].bias)
            nn.init.xavier_uniform_(self.classifier[4].weight)
            nn.init.zeros_(self.classifier[4].bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # 输出 logits；CrossEntropyLoss 内部计算 log-softmax。
        return self.classifier(self.features(images))
