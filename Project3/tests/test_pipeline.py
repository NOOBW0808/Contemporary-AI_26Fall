"""检查增强隔离、评估模式和有随机增强的训练复现性。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from augmentation import AUGMENTATIONS, augment_image
from data import CIFAR10Dataset, make_loader, stratified_split
from engine import run_epoch
from model import BasicCNN
from utils import set_reproducibility


class PipelineTests(unittest.TestCase):
    def setUp(self):
        set_reproducibility(42)
        self.images = np.random.default_rng(42).integers(0, 256, (17, 3, 32, 32), dtype=np.uint8)
        self.labels = np.arange(17, dtype=np.int64) % 10
        self.names = [str(i) for i in range(10)]

    def test_default_eight_layer_geometry(self):
        model = BasicCNN()
        self.assertEqual(sum(isinstance(layer, nn.Conv2d) for layer in model.modules()), 8)
        image = torch.randn(2, 3, 32, 32)
        shapes = []
        with torch.no_grad():
            for layer in model.features:
                image = layer(image)
                if isinstance(layer, nn.MaxPool2d):
                    shapes.append(tuple(image.shape[1:]))
        self.assertEqual(shapes, [(32,16,16),(64,8,8),(128,4,4),(256,2,2)])
        self.assertEqual(model.classifier(image).shape, (2,10))

    def test_augmentation_keeps_shape_range_label_and_source(self):
        original = self.images.copy()
        for strategy in AUGMENTATIONS:
            dataset = CIFAR10Dataset(self.images, self.labels, self.names, strategy)
            image, label = dataset[0]
            self.assertEqual(image.shape, (3, 32, 32))
            self.assertEqual(label, self.labels[0])
            self.assertGreaterEqual(image.min().item(), -1.0)
            self.assertLessEqual(image.max().item(), 1.0)
        np.testing.assert_array_equal(self.images, original)

    def test_validation_does_not_apply_random_transforms(self):
        clean = CIFAR10Dataset(self.images, self.labels, self.names)
        augmented = CIFAR10Dataset(self.images, self.labels, self.names, "both")
        before, _ = clean[0]
        for _ in range(5):
            augmented[0]
        after, _ = clean[0]
        self.assertTrue(torch.equal(before, after))
        np.testing.assert_allclose(before.numpy(), self.images[0].astype(np.float32) / 127.5 - 1, atol=2e-7)
        # none 策略连随机数也不消耗，避免验证改变下一轮增强的随机序列。
        state = torch.get_rng_state().clone()
        clean[0]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_spatial_and_color_transforms_change_expected_properties(self):
        image = torch.zeros(3, 32, 32)
        image[:, 8:24, 10:20] = torch.tensor([0.2, 0.5, 0.8])[:, None, None]
        spatial = augment_image(image, "crop_flip")
        color = augment_image(image, "color_jitter")
        self.assertFalse(torch.equal(image, spatial))
        self.assertFalse(torch.equal(image, color))
        # 几何增强保留像素取值集合，颜色增强保留本例的边缘位置。
        self.assertTrue(set(spatial.unique().tolist()).issubset(set(image.unique().tolist())))
        original_edges = (image[:, 1:] - image[:, :-1]).abs().sum(0) > 0
        color_edges = (color[:, 1:] - color[:, :-1]).abs().sum(0) > 0
        self.assertTrue(torch.equal(original_edges, color_edges))

    def test_dropout_disabled_in_eval_and_evaluation_has_no_gradients(self):
        model = BasicCNN(0.5)
        images = torch.randn(8, 3, 32, 32)
        model.train()
        self.assertFalse(torch.equal(model(images), model(images)))
        model.eval()
        self.assertTrue(torch.equal(model(images), model(images)))
        dataset = CIFAR10Dataset(self.images, self.labels, self.names)
        loader = make_loader(dataset, 8, False, 42, 0, torch.device("cpu"))
        with patch.object(model, "forward", wraps=model.forward) as forward:
            result = run_epoch(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"), collect_confusion=True)
            self.assertEqual(forward.call_count, 3)
        self.assertFalse(model.training)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertEqual(result.sample_count, 17)
        self.assertEqual(int(result.confusion_matrix.sum()), 17)

    def test_augmented_regularized_training_repeats_with_same_seed(self):
        def repeat():
            set_reproducibility(42)
            model = BasicCNN(0.5)
            initial = model.classifier[1].weight.detach().clone()
            dataset = CIFAR10Dataset(self.images, self.labels, self.names, "both")
            loader = make_loader(dataset, 8, True, 42, 0, torch.device("cpu"))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
            result = run_epoch(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"), optimizer)
            self.assertFalse(torch.equal(initial, model.classifier[1].weight))
            return result, model.state_dict()

        first, first_state = repeat()
        second, second_state = repeat()
        self.assertEqual(first.loss, second.loss)
        self.assertEqual(first.accuracy, second.accuracy)
        self.assertTrue(all(torch.equal(first_state[key], second_state[key]) for key in first_state))

    def test_stratified_indices_are_reproducible_complete_and_disjoint(self):
        labels = np.repeat(np.arange(10), 5000)
        train, val = stratified_split(labels, 500, 42)
        train_again, val_again = stratified_split(labels, 500, 42)
        np.testing.assert_array_equal(train, train_again)
        np.testing.assert_array_equal(val, val_again)
        self.assertEqual(len(np.intersect1d(train, val)), 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([train, val])), np.arange(50000))
        np.testing.assert_array_equal(np.bincount(labels[val]), np.full(10, 500))


if __name__ == "__main__":
    unittest.main()
