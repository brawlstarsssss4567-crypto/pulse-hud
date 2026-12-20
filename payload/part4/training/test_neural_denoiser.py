"""Shape, identity initialization and gradient tests for RTX Neural Denoiser v3."""
from __future__ import annotations

import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from neural_denoiser import (
        INPUT_ABI,
        INPUT_CHANNELS,
        MODEL_ARCHITECTURE_VERSION,
        PULSENeuralDenoiser,
    )


@unittest.skipIf(torch is None, "PyTorch is installed only in model-training workflows")
class NeuralDenoiserModelTests(unittest.TestCase):
    def test_mobile_abi_and_zero_initialized_residual_preserve_noisy_radiance(self):
        torch.manual_seed(7)
        model = PULSENeuralDenoiser()
        noisy = torch.rand(2, 3, 64, 64)
        guides = torch.rand(2, INPUT_CHANNELS, 64, 64)
        guides[:, :3] = noisy
        output = model(guides)
        self.assertEqual(MODEL_ARCHITECTURE_VERSION, 3)
        self.assertEqual(INPUT_ABI, "PULSE_RTX_NEURAL_DENOISE_64X64_10CH")
        self.assertEqual(tuple(output.shape), (2, 3, 64, 64))
        self.assertTrue(torch.equal(output, noisy))

    def test_frequency_features_are_internal_and_per_rgb_channel(self):
        model = PULSENeuralDenoiser()
        self.assertEqual(model.stem.in_channels, INPUT_CHANNELS + 9)
        self.assertEqual(tuple(model.frequency_features.kernels.shape), (9, 1, 3, 3))
        radiance = torch.rand(1, 3, 64, 64)
        features = model.frequency_features(radiance)
        self.assertEqual(tuple(features.shape), (1, 9, 64, 64))

    def test_model_has_compact_parameter_budget(self):
        model = PULSENeuralDenoiser(base_channels=24)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        self.assertLess(parameter_count, 2_000_000)

    def test_guide_conditioning_and_multiscale_context_are_part_of_v3_graph(self):
        model = PULSENeuralDenoiser()
        self.assertIsInstance(model.guide_modulation, torch.nn.Module)
        self.assertIsInstance(model.radiance_context, torch.nn.Module)
        self.assertEqual(len(model.radiance_context.branches), 3)
        self.assertEqual(model.guide_modulation.encoder[0].in_channels, 7)

    def test_residual_head_receives_gradient_and_can_change_output(self):
        model = PULSENeuralDenoiser()
        guides = torch.rand(1, INPUT_CHANNELS, 64, 64)
        target = torch.full((1, 3, 64, 64), 0.1)
        prediction = model(guides)
        loss = torch.nn.functional.mse_loss(prediction, target)
        loss.backward()
        self.assertIsNotNone(model.output.weight.grad)
        self.assertGreater(float(model.output.weight.grad.abs().sum()), 0.0)

        with torch.no_grad():
            model.output.bias.fill_(0.25)
        changed = model(guides)
        self.assertFalse(torch.equal(changed, guides[:, :3]))

    def test_invalid_input_channels_and_tile_dimensions_are_rejected(self):
        model = PULSENeuralDenoiser()
        with self.assertRaisesRegex(ValueError, "exactly 10 channels"):
            model(torch.rand(1, 9, 64, 64))
        with self.assertRaisesRegex(ValueError, "divisible by 4"):
            model(torch.rand(1, 10, 63, 64))
        with self.assertRaisesRegex(ValueError, "NCHW"):
            model(torch.rand(10, 64, 64))


if __name__ == "__main__":
    unittest.main()
