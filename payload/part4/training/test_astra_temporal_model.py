from __future__ import annotations

import unittest

import torch

from astra_temporal_model import PULSEAstraTemporalReconstructionNet
from model import PULSEReconstructionNet


class AstraTemporalModelTests(unittest.TestCase):
    def make_model(self):
        spatial = PULSEReconstructionNet(channels=8, blocks=4, growth_channels=4)
        return PULSEAstraTemporalReconstructionNet(
            spatial_model=spatial, channels=8, blocks=2, max_motion_pixels=16.0
        )

    def make_inputs(self, *, height=8, width=10):
        current = torch.rand(1, 3, height, width)
        previous = torch.rand_like(current)
        flow = torch.zeros(1, 2, height, width)
        confidence = torch.ones(1, 1, height, width)
        guides = torch.rand(1, 7, height, width)
        return current, previous, flow, confidence, guides

    def test_default_temporal_model_uses_astra_v5_spatial_backbone(self):
        from astra_spatial_model import PULSEAstraSpatialReconstructionNet

        model = PULSEAstraTemporalReconstructionNet(channels=8, blocks=1).eval()
        self.assertIsInstance(model.spatial_model, PULSEAstraSpatialReconstructionNet)
        current = torch.rand(1, 3, 8, 8)
        with torch.no_grad():
            spatial = model.spatial_model(current)
            output = model(current)
        torch.testing.assert_close(output, spatial, rtol=0.0, atol=0.0)
        self.assertEqual(tuple(output.shape), (1, 3, 16, 16))

    def test_single_frame_mode_is_exact_spatial_model_fallback(self):
        model = self.make_model().eval()
        current, *_ = self.make_inputs()
        with torch.no_grad():
            expected = model.spatial_model(current)
            actual = model(current)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_zero_initialized_temporal_head_preserves_spatial_output(self):
        model = self.make_model().eval()
        current, previous, flow, confidence, guides = self.make_inputs()
        with torch.no_grad():
            result = model.forward_with_aux(current, previous, flow, confidence, guides)
            expected = model.spatial_model(current)
        torch.testing.assert_close(result["prediction"], expected, rtol=0.0, atol=0.0)
        self.assertEqual(result["temporal_residual"].abs().max().item(), 0.0)
        self.assertEqual(tuple(result["warped_previous"].shape), tuple(current.shape))

    def test_zero_motion_warp_preserves_previous_frame(self):
        _, previous, flow, *_ = self.make_inputs()
        warped = self.make_model().warp_previous(previous, flow)
        torch.testing.assert_close(warped, previous, rtol=0.0, atol=1e-6)

    def test_zero_confidence_blocks_temporal_residual(self):
        model = self.make_model().eval()
        current, previous, flow, _, guides = self.make_inputs()
        confidence = torch.zeros(1, 1, *current.shape[-2:])
        with torch.no_grad():
            model.temporal_refine[-1].bias.fill_(0.5)
            expected = model.spatial_model(current)
            actual = model(current, previous, flow, confidence, guides)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_motion_confidence_scales_temporal_contribution(self):
        model = self.make_model().eval()
        current, previous, flow, _, guides = self.make_inputs()
        zero = torch.zeros(1, 1, *current.shape[-2:])
        full = torch.ones_like(zero)
        with torch.no_grad():
            model.temporal_refine[-1].bias.fill_(0.25)
            spatial = model.spatial_model(current)
            blocked = model(current, previous, flow, zero, guides)
            enabled = model(current, previous, flow, full, guides)
        torch.testing.assert_close(blocked, spatial, rtol=0.0, atol=0.0)
        self.assertGreater((enabled - spatial).abs().max().item(), 0.0)

    def test_temporal_path_returns_bounded_x2_output(self):
        model = self.make_model().eval()
        current, previous, flow, confidence, guides = self.make_inputs()
        with torch.no_grad():
            model.temporal_refine[-1].bias.fill_(0.25)
            output = model(current, previous, flow, confidence, guides)
        self.assertEqual(tuple(output.shape), (1, 3, 16, 20))
        self.assertGreaterEqual(output.min().item(), 0.0)
        self.assertLessEqual(output.max().item(), 1.0)

    def test_temporal_branch_is_trainable(self):
        model = self.make_model().train()
        current, previous, flow, confidence, guides = self.make_inputs()
        prediction = model(current, previous, flow, confidence, guides)
        loss = prediction.square().mean()
        loss.backward()
        self.assertIsNotNone(model.temporal_refine[-1].weight.grad)
        self.assertTrue(torch.isfinite(model.temporal_refine[-1].weight.grad).all())

    def test_gradient_checkpointing_keeps_temporal_path_trainable(self):
        model = self.make_model().train()
        model.set_gradient_checkpointing(True)
        current, previous, flow, confidence, guides = self.make_inputs()
        prediction = model(current, previous, flow, confidence, guides)
        prediction.square().mean().backward()
        self.assertTrue(model.gradient_checkpointing)
        self.assertIsNotNone(model.temporal_refine[-1].weight.grad)
        self.assertTrue(torch.isfinite(model.temporal_refine[-1].weight.grad).all())
        self.assertIsNotNone(next(model.spatial_model.parameters()).grad)

    def test_invalid_spatial_backbone_output_shape_is_rejected(self):
        class InvalidSpatialBackbone(torch.nn.Module):
            def forward(self, value):
                return value

        model = PULSEAstraTemporalReconstructionNet(spatial_model=InvalidSpatialBackbone())
        with self.assertRaisesRegex(ValueError, "exactly 2x input resolution"):
            model(torch.rand(1, 3, 8, 8))

    def test_missing_one_of_previous_frame_or_flow_is_rejected(self):
        model = self.make_model()
        current, previous, flow, *_ = self.make_inputs()
        with self.assertRaises(ValueError):
            model(current, previous_lr=previous)
        with self.assertRaises(ValueError):
            model(current, backward_flow=flow)

    def test_temporal_metadata_without_history_is_rejected(self):
        model = self.make_model()
        current, _, _, confidence, _ = self.make_inputs()
        with self.assertRaises(ValueError):
            model(current, motion_confidence=confidence)

    def test_confidence_range_and_scene_guide_shape_are_validated(self):
        model = self.make_model()
        current, previous, flow, confidence, guides = self.make_inputs()
        invalid_confidence = torch.full_like(confidence, 1.5)
        with self.assertRaises(ValueError):
            model(current, previous, flow, invalid_confidence, guides)
        invalid_guides = torch.zeros(1, 6, *current.shape[-2:])
        with self.assertRaises(ValueError):
            model(current, previous, flow, confidence, invalid_guides)

    def test_flow_shape_and_non_finite_values_are_rejected(self):
        model = self.make_model()
        current, previous, flow, confidence, guides = self.make_inputs()
        with self.assertRaises(ValueError):
            model(current, previous, flow[:, :1], confidence, guides)
        invalid_flow = flow.clone()
        invalid_flow[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            model(current, previous, invalid_flow, confidence, guides)

    def test_input_range_output_contract_handles_single_pixel_axes(self):
        current = torch.rand(1, 3, 1, 5)
        previous = torch.rand_like(current)
        flow = torch.zeros(1, 2, 1, 5)
        warped = self.make_model().warp_previous(previous, flow)
        self.assertEqual(tuple(warped.shape), tuple(previous.shape))


if __name__ == "__main__":
    unittest.main()
