"""用可解析的小网络验证 Grad-CAM 公式、目标类别与零响应行为。"""

import unittest

import torch
from torch import nn

from gradcam import GradCAM, LayerCAM


class KnownNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1, bias=False)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.linear = nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0] = 1
            self.conv.weight[1, 1] = 1
            self.linear.weight.copy_(torch.tensor([[2., 0.], [0., 3.], [-1., -1.]]))

    def forward(self, images):
        return self.linear(self.pool(self.conv(images)).flatten(1))


class GradCAMTests(unittest.TestCase):
    def test_layercam_retains_spatial_gradients_that_cancel_in_gradcam(self):
        model = KnownNetwork().eval()
        model.pool = nn.Identity()
        model.linear = nn.Linear(8, 3, bias=False)
        with torch.no_grad():
            model.linear.weight.zero_()
            model.linear.weight[0, 0] = 2
            model.linear.weight[0, 3] = -2
        image = torch.ones(1, 3, 2, 2)
        with GradCAM(model, ["conv"]) as grad_cam:
            averaged = grad_cam.compute(image, torch.tensor([0]))
        with LayerCAM(model, ["conv"]) as layer_cam:
            spatial = layer_cam.compute(image, torch.tensor([0]))
        self.assertEqual(int(torch.count_nonzero(averaged["raw_maps"]["conv"])), 0)
        torch.testing.assert_close(spatial["raw_maps"]["conv"][0], torch.tensor([[2., 0.], [0., 0.]]))

    def test_known_positive_maps_and_class_targets(self):
        model = KnownNetwork().eval().requires_grad_(False)
        images = torch.zeros(2, 3, 2, 2)
        images[:, 0] = torch.tensor([[0., 1.], [2., 3.]])
        images[:, 1] = torch.tensor([[3., 2.], [1., 0.]])
        with GradCAM(model, ["conv"]) as cam:
            result = cam.compute(images, torch.tensor([0, 1]))
        torch.testing.assert_close(result["raw_maps"]["conv"][0], images[0, 0]*2/4)
        torch.testing.assert_close(result["raw_maps"]["conv"][1], images[1, 1]*3/4)
        self.assertTrue(result["positive"]["conv"].all())
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertFalse(model.conv._forward_hooks)

    def test_negative_class_produces_zero_cam_not_fabricated_heat(self):
        model = KnownNetwork().eval()
        with GradCAM(model, ["conv"]) as cam:
            result = cam.compute(torch.ones(1, 3, 2, 2), torch.tensor([2]))
        self.assertEqual(int(torch.count_nonzero(result["raw_maps"]["conv"])), 0)
        self.assertEqual(int(torch.count_nonzero(result["maps_32"]["conv"])), 0)
        self.assertFalse(result["positive"]["conv"].item())

    def test_training_mode_is_rejected_and_hook_cleaned(self):
        model = KnownNetwork().train()
        with self.assertRaises(ValueError):
            with GradCAM(model, ["conv"]) as cam:
                cam.compute(torch.ones(1, 3, 2, 2))
        self.assertFalse(model.conv._forward_hooks)


if __name__ == "__main__":
    unittest.main()
