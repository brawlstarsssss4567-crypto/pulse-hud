"""Shape, motion-warping and safe-baseline tests for neural frame interpolation."""
from __future__ import annotations

import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from frame_interpolation_model import (
        FRAMEGEN_ARCHITECTURE_VERSION,
        PULSEFrameInterpolationNet,
    )


@unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
class FrameInterpolationModelTests(unittest.TestCase):
    def test_architecture_version_is_motion_compensated_v2(self) -> None:
        self.assertEqual(FRAMEGEN_ARCHITECTURE_VERSION, 2)

    def test_zero_initialized_model_matches_linear_blend(self) -> None:
        torch.manual_seed(7)
        frame0 = torch.rand(2, 3, 128, 128)
        frame2 = torch.rand(2, 3, 128, 128)
        model = PULSEFrameInterpolationNet()
        output, motion = model.forward_with_motion(frame0, frame2)
        expected = (frame0 + frame2) * 0.5
        # grid_sample identity warps have small backend-dependent FP32 interpolation error.
        self.assertTrue(torch.allclose(output, expected, atol=2e-5, rtol=0.0))
        self.assertTrue(torch.allclose(motion["flow_to_frame0"], torch.zeros_like(frame0[:, :2])))
        self.assertTrue(torch.allclose(motion["flow_to_frame2"], torch.zeros_like(frame0[:, :2])))
        self.assertTrue(torch.allclose(motion["visibility"], torch.full_like(motion["visibility"], 0.5)))

    def test_output_shape_range_and_odd_dimensions(self) -> None:
        model = PULSEFrameInterpolationNet()
        frame0 = torch.rand(1, 3, 65, 71)
        frame2 = torch.rand(1, 3, 65, 71)
        with torch.no_grad():
            model.output.bias.fill_(0.25)
            output = model(frame0, frame2)
        self.assertEqual(tuple(output.shape), (1, 3, 65, 71))
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_learned_residual_has_a_gradient(self) -> None:
        model = PULSEFrameInterpolationNet()
        frame0 = torch.rand(1, 3, 32, 32)
        frame2 = torch.rand(1, 3, 32, 32)
        target = torch.rand(1, 3, 32, 32)
        loss = torch.nn.functional.mse_loss(model(frame0, frame2), target)
        loss.backward()
        self.assertIsNotNone(model.output.weight.grad)
        self.assertGreater(float(model.output.weight.grad.abs().sum()), 0.0)

    def test_motion_head_has_a_gradient(self) -> None:
        torch.manual_seed(19)
        model = PULSEFrameInterpolationNet()
        frame0 = torch.rand(1, 3, 32, 32)
        frame2 = torch.rand(1, 3, 32, 32)
        target = torch.rand(1, 3, 32, 32)
        loss = torch.nn.functional.mse_loss(model(frame0, frame2), target)
        loss.backward()
        self.assertIsNotNone(model.motion_head.weight.grad)
        self.assertGreater(float(model.motion_head.weight.grad.abs().sum()), 0.0)

    def test_motion_predictions_are_bounded(self) -> None:
        model = PULSEFrameInterpolationNet(max_motion_pixels=12.0)
        with torch.no_grad():
            model.motion_head.bias[0] = 100.0
            model.motion_head.bias[2] = -100.0
        frame0 = torch.rand(1, 3, 35, 39)
        frame2 = torch.rand(1, 3, 35, 39)
        _, motion = model.forward_with_motion(frame0, frame2)
        self.assertLessEqual(float(motion["flow_to_frame0"].abs().max().detach()), 12.0)
        self.assertLessEqual(float(motion["flow_to_frame2"].abs().max().detach()), 12.0)

    def test_rejects_mismatched_frames(self) -> None:
        model = PULSEFrameInterpolationNet()
        frame0 = torch.rand(1, 3, 64, 64)
        frame2 = torch.rand(1, 3, 128, 64)
        with self.assertRaisesRegex(ValueError, "identical"):
            model(frame0, frame2)

    def test_rejects_invalid_channel_shape(self) -> None:
        model = PULSEFrameInterpolationNet()
        frame0 = torch.rand(1, 1, 64, 64)
        with self.assertRaisesRegex(ValueError, "identical"):
            model(frame0, frame0)

    def test_rejects_invalid_motion_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_motion_pixels"):
            PULSEFrameInterpolationNet(max_motion_pixels=0.0)


if __name__ == "__main__":
    unittest.main()
