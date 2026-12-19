import unittest

try:
    import torch
    from torch.nn import functional as F
except ImportError:
    torch = None
    F = None

if torch is not None:
    from model import PULSEReconstructionNet


@unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
class PULSEReconstructionModelTests(unittest.TestCase):
    def test_zero_initialized_residual_matches_bicubic_baseline(self):
        torch.manual_seed(7)
        model = PULSEReconstructionNet().eval()
        low = torch.rand(2, 3, 64, 64)
        with torch.no_grad():
            actual = model(low)
            expected = torch.clamp(
                F.interpolate(low, scale_factor=2.0, mode="bicubic", align_corners=False),
                0.0,
                1.0,
            )
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-7)

    def test_residual_head_learns_from_first_backward_pass(self):
        model = PULSEReconstructionNet().train()
        low = torch.rand(1, 3, 64, 64)
        target = torch.rand(1, 3, 128, 128)
        loss = F.mse_loss(model(low), target)
        loss.backward()
        self.assertIsNotNone(model.output.weight.grad)
        self.assertGreater(float(model.output.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
