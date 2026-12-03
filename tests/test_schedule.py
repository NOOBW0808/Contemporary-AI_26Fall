"""检查无 SE 基线、历史权重兼容与两阶段学习率轨迹。"""

import copy
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import TrainConfig
from evaluate import build_model_from_checkpoint
from model import BasicCNN
from optimization import build_optimizer_and_scheduler
from utils import set_reproducibility


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        set_reproducibility(42)

    def test_model_has_eight_convolutions_and_baseline_parameter_count(self):
        model = BasicCNN()
        self.assertEqual(sum(isinstance(layer, nn.Conv2d) for layer in model.modules()), 8)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1304746)
        self.assertFalse(any("excitation" in key for key in model.state_dict()))
        self.assertIsInstance(model.features[-1], nn.MaxPool2d)

    def make_checkpoint(self):
        model = BasicCNN(dropout=0.3, conv_layers=2).eval()
        checkpoint = {
            "model_version": "1.2", "stage": "refit", "model_name": "BasicCNN",
            "normalization": {"mean": 0.5, "std": 0.5},
            "config": {"conv_layers": 2, "initialization": "auto"},
            "model_kwargs": {"dropout": 0.3, "conv_layers": 2, "initialization": "auto"},
            "model_state_dict": model.state_dict(),
        }
        return model, checkpoint

    def test_current_and_legacy_no_attention_weights_restore_exact_predictions(self):
        original, checkpoint = self.make_checkpoint()
        images = torch.rand(2, 3, 32, 32)
        restored = build_model_from_checkpoint(checkpoint).eval()
        torch.testing.assert_close(original(images), restored(images), rtol=0, atol=0)
        checkpoint["model_kwargs"].update({"attention": "none", "se_reduction": 8})
        checkpoint["config"]["attention"] = "none"
        restored = build_model_from_checkpoint(checkpoint).eval()
        torch.testing.assert_close(original(images), restored(images), rtol=0, atol=0)
        # 兼容处理不能修改传入的历史元数据。
        self.assertEqual(checkpoint["model_kwargs"]["attention"], "none")

    def test_attention_checkpoint_rejected_even_when_metadata_is_missing(self):
        _, original = self.make_checkpoint()
        cases = [copy.deepcopy(original) for _ in range(3)]
        cases[0]["model_kwargs"]["attention"] = "se"
        cases[1]["config"]["attention"] = "se"
        cases[2]["model_state_dict"]["features.5.excitation.0.weight"] = torch.zeros(8, 64)
        for checkpoint in cases:
            with self.subTest():
                with self.assertRaisesRegex(ValueError, "包含 SE"):
                    build_model_from_checkpoint(checkpoint)

    def test_selection_only_weights_rejected(self):
        _, checkpoint = self.make_checkpoint()
        checkpoint["stage"] = "selection"
        with self.assertRaisesRegex(ValueError, "全量重训"):
            build_model_from_checkpoint(checkpoint)

    def test_cosine_formula_step_order_and_refit_prefix(self):
        config = TrainConfig(epochs=20, scheduler="cosine")

        def trace(count):
            model = nn.Linear(1, 1)
            optimizer, scheduler = build_optimizer_and_scheduler(model, config)
            used = []
            for _ in range(count):
                used.append(optimizer.param_groups[0]["lr"])
                optimizer.zero_grad(set_to_none=True)
                model(torch.ones(1, 1)).sum().backward()
                optimizer.step()
                scheduler.step()
            return used, optimizer.param_groups[0]["lr"], scheduler

        selection, last_lr, scheduler = trace(20)
        refit, _, _ = trace(12)
        self.assertEqual(refit, selection[:12])
        self.assertEqual(selection[0], config.learning_rate)
        self.assertAlmostEqual(last_lr, config.min_lr, places=14)
        for epoch, actual in enumerate(selection):
            expected = config.min_lr + (config.learning_rate-config.min_lr) * (1+math.cos(math.pi*epoch/20))/2
            self.assertAlmostEqual(actual, expected, places=14)
        self.assertTrue(all(left >= right for left, right in zip(selection, selection[1:])))
        self.assertEqual(scheduler.T_max, 20)

    def test_no_scheduler_keeps_baseline_learning_rate(self):
        config = TrainConfig(scheduler="none")
        model = nn.Linear(1, 1)
        optimizer, scheduler = build_optimizer_and_scheduler(model, config)
        self.assertIsNone(scheduler)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            model(torch.ones(1, 1)).sum().backward()
            optimizer.step()
            self.assertEqual(optimizer.param_groups[0]["lr"], config.learning_rate)

    def test_default_configuration_keeps_both_and_cosine_without_attention(self):
        from train import parse_args
        with patch.object(sys, "argv", ["train.py"]):
            config = parse_args()
        self.assertEqual(config.augmentation, "both")
        self.assertEqual(config.conv_layers, 8)
        self.assertEqual(config.initialization, "auto")
        self.assertEqual(config.scheduler, "cosine")
        self.assertFalse(hasattr(config, "attention"))
        self.assertFalse(hasattr(config, "se_reduction"))

if __name__ == "__main__":
    unittest.main()
