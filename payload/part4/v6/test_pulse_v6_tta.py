"""CPU tests for deterministic V6 dihedral self-ensemble inference."""
from __future__ import annotations

import unittest

import torch
from torch.nn import functional as F

from evaluate_pulse_v6 import predict_dihedral_ensemble


class NearestUpscale(torch.nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.interpolate(value, scale_factor=2, mode="nearest")


class V6DihedralEnsembleTests(unittest.TestCase):
    def test_all_supported_view_counts_preserve_shape_and_finite_values(self):
        model = NearestUpscale().eval()
        low = torch.rand(1, 3, 64, 64)
        with torch.inference_mode():
            for views in (1, 4, 8):
                result = predict_dihedral_ensemble(model, low, tta_views=views)
                self.assertEqual(tuple(result.shape), (1, 3, 128, 128))
                self.assertTrue(torch.isfinite(result).all())

    def test_dihedral_average_matches_transform_equivariant_baseline(self):
        model = NearestUpscale().eval()
        low = torch.rand(1, 3, 64, 64)
        with torch.inference_mode():
            baseline = predict_dihedral_ensemble(model, low, tta_views=1)
            for views in (4, 8):
                result = predict_dihedral_ensemble(model, low, tta_views=views)
                torch.testing.assert_close(result, baseline, atol=1e-6, rtol=1e-6)

    def test_unsupported_view_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "tta_views"):
            predict_dihedral_ensemble(NearestUpscale(), torch.rand(1, 3, 64, 64), tta_views=2)


if __name__ == "__main__":
    unittest.main()
