"""Tests for detail-aware train-only V6 hard-example replay priority."""
from __future__ import annotations

import unittest

import torch

from quality_diagnostics import compute_per_sample_detail_errors
from train_pulse_v6_spatial import compute_replay_difficulty


class V6ReplayPriorityTests(unittest.TestCase):
    def test_detail_errors_increase_priority_when_mse_is_equal(self):
        mse = torch.tensor([0.01, 0.01, 0.01])
        edge = torch.tensor([0.00, 0.10, 0.00])
        high_frequency = torch.tensor([0.00, 0.00, 0.20])
        priority = compute_replay_difficulty(
            mse, edge, high_frequency, edge_weight=0.05, high_frequency_weight=0.05,
        )
        self.assertAlmostEqual(priority[0].item(), 0.01, places=7)
        self.assertGreater(priority[1].item(), priority[0].item())
        self.assertGreater(priority[2].item(), priority[0].item())

    def test_zero_detail_weights_preserve_original_mse_replay_order(self):
        mse = torch.tensor([0.02, 0.01, 0.03])
        edge = torch.tensor([1.0, 0.0, 4.0])
        high_frequency = torch.tensor([4.0, 2.0, 8.0])
        priority = compute_replay_difficulty(
            mse, edge, high_frequency, edge_weight=0.0, high_frequency_weight=0.0,
        )
        self.assertTrue(torch.equal(priority, mse))

    def test_replay_priority_rejects_mismatched_or_non_finite_scores(self):
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            compute_replay_difficulty(
                torch.ones(2), torch.ones(1), torch.ones(2),
            )
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            compute_replay_difficulty(
                torch.tensor([0.1]), torch.tensor([float("nan")]), torch.tensor([0.0]),
            )
        with self.assertRaisesRegex(ValueError, "weights"):
            compute_replay_difficulty(
                torch.ones(1), torch.ones(1), torch.ones(1), edge_weight=1.1,
            )

    def test_edge_and_high_frequency_signals_are_per_sample(self):
        flat = torch.full((1, 3, 32, 32), 0.5)
        checker = (
            (torch.arange(32).view(1, 1, 1, 32)
             + torch.arange(32).view(1, 1, 32, 1)) % 2
        ).float().repeat(1, 3, 1, 1)
        target = torch.cat((flat, checker), dim=0)
        blurred = torch.nn.functional.avg_pool2d(
            checker, 3, stride=1, padding=1, count_include_pad=False
        )
        prediction = torch.cat((flat, blurred), dim=0)
        edge, high = compute_per_sample_detail_errors(prediction, target)
        self.assertEqual(tuple(edge.shape), (2,))
        self.assertEqual(tuple(high.shape), (2,))
        priority = compute_replay_difficulty(
            torch.zeros(2), edge, high, edge_weight=0.05, high_frequency_weight=0.05,
        )
        self.assertGreater(priority[1].item(), priority[0].item())


if __name__ == "__main__":
    unittest.main()
