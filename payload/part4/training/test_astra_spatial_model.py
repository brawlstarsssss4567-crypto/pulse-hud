from __future__ import annotations

import unittest

import torch
from torch.nn import functional as F

from astra_spatial_model import (
    ASTRA_SPATIAL_ARCHITECTURE_VERSION,
    AdaptiveReceptiveField,
    PULSEAstraSpatialReconstructionNet,
)


class AstraSpatialModelTests(unittest.TestCase):
    def make_model(self):
        return PULSEAstraSpatialReconstructionNet(
            channels=16, groups=2, blocks_per_group=1, growth_channels=8
        )

    def test_architecture_is_version_five(self):
        self.assertEqual(ASTRA_SPATIAL_ARCHITECTURE_VERSION, 6)

    def test_zero_initialized_head_preserves_bicubic_baseline(self):
        model = self.make_model().eval()
        low = torch.rand(1, 3, 12, 14)
        with torch.no_grad():
            prediction = model(low)
            expected = F.interpolate(low, scale_factor=2.0, mode="bicubic", align_corners=False).clamp(0, 1)
        torch.testing.assert_close(prediction, expected, rtol=0.0, atol=0.0)

    def test_x2_abi_and_output_bounds(self):
        model = self.make_model().eval()
        low = torch.rand(2, 3, 13, 17)
        with torch.no_grad():
            output = model(low)
        self.assertEqual(tuple(output.shape), (2, 3, 26, 34))
        self.assertGreaterEqual(output.min().item(), 0.0)
        self.assertLessEqual(output.max().item(), 1.0)

    def test_spatial_head_receives_finite_gradients(self):
        model = self.make_model().train()
        low = torch.rand(1, 3, 10, 10)
        output = model(low)
        output.square().mean().backward()
        gradient = model.output.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_gradient_checkpointing_preserves_trainable_path(self):
        model = self.make_model().train()
        model.set_gradient_checkpointing(True)
        low = torch.rand(1, 3, 10, 10)
        model(low).mean().backward()
        self.assertIsNotNone(model.output.weight.grad)
        self.assertTrue(torch.isfinite(model.output.weight.grad).all())

    def test_default_backbone_keeps_all_twelve_v4_dense_blocks(self):
        model = PULSEAstraSpatialReconstructionNet()
        self.assertEqual(model.architecture_config["groups"], 4)
        self.assertEqual(model.architecture_config["blocks_per_group"], 3)
        self.assertEqual(sum(1 for _ in model.groups), 4)
        self.assertEqual(
            sum(1 for group in model.groups for layer in group if hasattr(layer, "conv1")),
            12,
        )

    def test_group_boundaries_and_adaptive_branches_avoid_identity_convolutions(self):
        model = self.make_model()
        for group in model.groups:
            self.assertIsInstance(group[-1], torch.nn.Identity)
        for branch in model.context.local.branches:
            self.assertEqual(len(branch), 2)
            self.assertIsInstance(branch[1], torch.nn.LeakyReLU)

    def test_adaptive_receptive_field_selector_has_finite_trainable_gradients(self):
        module = AdaptiveReceptiveField(channels=16).train()
        features = torch.rand(2, 16, 12, 12, requires_grad=True)
        reconstructed, weights = module(features)
        self.assertEqual(tuple(weights.shape), (2, 3, 1, 1))
        torch.testing.assert_close(
            weights.sum(dim=1), torch.full((2, 1, 1), 3.0), rtol=1e-6, atol=1e-6
        )
        reconstructed.square().mean().backward()
        selector_gradient = module.selector[-1].weight.grad
        self.assertIsNotNone(selector_gradient)
        self.assertTrue(torch.isfinite(selector_gradient).all())

    def test_invalid_input_shape_is_rejected(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            model(torch.rand(1, 4, 10, 10))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 3, 0, 10))

    def test_auxiliary_output_exposes_adaptive_receptive_field_weights(self):
        model = self.make_model().eval()
        with torch.no_grad():
            result = model.forward_with_aux(torch.rand(1, 3, 8, 8))
        weights = result["receptive_field_weights"]
        self.assertEqual(tuple(weights.shape), (1, 3, 1, 1))
        torch.testing.assert_close(
            weights.sum(dim=1), torch.full((1, 1, 1), 3.0), rtol=1e-6, atol=1e-6
        )
        torch.testing.assert_close(
            weights, torch.ones_like(weights), rtol=1e-6, atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
