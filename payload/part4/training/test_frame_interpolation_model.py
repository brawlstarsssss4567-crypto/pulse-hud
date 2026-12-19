"""Shape and safe-baseline tests for the neural frame interpolation model."""
from __future__ import annotations

import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from frame_interpolation_model import PULSEFrameInterpolationNet


@unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
class FrameInterpolationModelTests(unittest.TestCase):
    def test_zero_initialized_model_matches_linear_blend(self) -> None:
        torch.manual_seed(7)
        frame0 = torch.rand(2, 3, 128, 128)
        frame2 = torch.rand(2, 3, 128, 128)
        model = PULSEFrameInterpolationNet()
        output = model(frame0, frame2)
        expected = (frame0 + frame2) * 0.5
        self.assertTrue(torch.equal(output, expected))

    def test_output_shape_and_range(self) -> None:
        model = PULSEFrameInterpolationNet()
        frame0 = torch.rand(1, 3, 64, 64)
        frame2 = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            model.output.bias.fill_(0.25)
            output = model(frame0, frame2)
        self.assertEqual(tuple(output.shape), (1, 3, 64, 64))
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


if __name__ == "__main__":
    unittest.main()
