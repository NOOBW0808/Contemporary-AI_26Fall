"""Grad-CAM：解释固定模型某个类别 logit 对卷积特征的正向响应。"""

import torch
from torch import nn
from torch.nn import functional as F


class GradCAM:
    """批量计算；eval 下样本之间独立，目标 logit 求和不混合样本的梯度。"""

    def __init__(self, model: nn.Module, layer_names: list[str]):
        self.model = model
        self.layer_names = layer_names
        self.activations = {}
        self.handles = []
        modules = dict(model.named_modules())
        for name in layer_names:
            if name not in modules or not isinstance(modules[name], nn.Conv2d):
                raise ValueError(f"目标层必须是存在的 Conv2d：{name}")
            self.handles.append(modules[name].register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def capture(module, inputs, output):
            self.activations[name] = output
        return capture

    def _raw_cam(self, activation, gradient):
        weights = gradient.mean(dim=(-2, -1), keepdim=True)
        return torch.relu((weights * activation).sum(dim=1))

    def compute(self, images: torch.Tensor, targets: torch.Tensor | None = None) -> dict:
        if self.model.training:
            raise ValueError("Grad-CAM 必须使用 eval 模式，关闭 Dropout")
        self.activations.clear()
        with torch.enable_grad():
            inputs = images.detach().requires_grad_(True)
            logits = self.model(inputs)
            if targets is None:
                targets = logits.argmax(dim=1)
            targets = targets.to(device=images.device, dtype=torch.long)
            if targets.shape != (len(images),):
                raise ValueError("每张图像需要一个目标类别")
            scores = logits.gather(1, targets[:, None]).sum()
            activations = [self.activations[name] for name in self.layer_names]
            gradients = torch.autograd.grad(scores, activations, retain_graph=False)
            raw_maps, maps_32, positive = {}, {}, {}
            for name, activation, gradient in zip(self.layer_names, activations, gradients):
                raw = self._raw_cam(activation, gradient)
                maximum = raw.amax(dim=(-2, -1), keepdim=True)
                normalized = torch.where(maximum > 0, raw / maximum.clamp_min(1e-30), torch.zeros_like(raw))
                resized = F.interpolate(normalized[:, None], size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
                raw_maps[name] = raw.detach().cpu()
                maps_32[name] = resized.detach().cpu()
                positive[name] = (maximum[:, 0, 0] > 0).detach().cpu()
            result = {
                "logits": logits.detach().cpu(), "targets": targets.detach().cpu(),
                "raw_maps": raw_maps, "maps_32": maps_32, "positive": positive,
            }
        self.activations.clear()
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.activations.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LayerCAM(GradCAM):
    """保留空间梯度：正梯度逐位置乘以激活，再跨通道求和并取 ReLU。"""

    def _raw_cam(self, activation, gradient):
        return torch.relu((torch.relu(gradient) * activation).sum(dim=1))
