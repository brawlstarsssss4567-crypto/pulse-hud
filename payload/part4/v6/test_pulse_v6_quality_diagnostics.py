"""CPU-only tests for PULSE V6 detail-aware quality diagnostics."""
import unittest

import torch

from compare_pulse_v5_v6 import compare
from quality_diagnostics import (
    assign_detail_buckets,
    compute_detail_metrics,
    compute_per_sample_detail_errors,
    summarize_detail_buckets,
)


class DetailMetricTests(unittest.TestCase):
    def test_identical_reconstruction_has_zero_error(self):
        target = torch.rand(1, 3, 32, 32)
        result = compute_detail_metrics(target, target)
        self.assertGreater(result["target_detail_score"], 0.0)
        self.assertAlmostEqual(result["edge_l1"], 0.0, places=7)
        self.assertAlmostEqual(result["high_frequency_l1"], 0.0, places=7)

    def test_texture_has_more_detail_than_flat_image(self):
        flat = torch.full((1, 3, 32, 32), 0.5)
        checker = (torch.arange(32).view(1, 1, 1, 32) + torch.arange(32).view(1, 1, 32, 1)) % 2
        textured = checker.to(torch.float32).repeat(1, 3, 1, 1)
        flat_score = compute_detail_metrics(flat, flat)["target_detail_score"]
        textured_score = compute_detail_metrics(textured, textured)["target_detail_score"]
        self.assertLess(flat_score, textured_score)

    def test_per_sample_detail_errors_are_zero_for_exact_reconstruction(self):
        target = torch.rand(3, 3, 32, 32)
        edge, high_frequency = compute_per_sample_detail_errors(target, target)
        self.assertEqual(tuple(edge.shape), (3,))
        self.assertEqual(tuple(high_frequency.shape), (3,))
        self.assertTrue(torch.allclose(edge, torch.zeros_like(edge), atol=1e-7))
        self.assertTrue(torch.allclose(high_frequency, torch.zeros_like(high_frequency), atol=1e-7))

    def test_detail_replay_signal_prioritizes_edges_and_high_frequencies(self):
        flat = torch.full((1, 3, 32, 32), 0.5)
        checker = (
            (torch.arange(32).view(1, 1, 1, 32)
             + torch.arange(32).view(1, 1, 32, 1)) % 2
        ).to(torch.float32).repeat(1, 3, 1, 1)
        target = torch.cat((flat, checker), dim=0)
        blurred_checker = torch.nn.functional.avg_pool2d(
            checker, 3, stride=1, padding=1, count_include_pad=False
        )
        prediction = torch.cat((flat, blurred_checker), dim=0)
        edge, high_frequency = compute_per_sample_detail_errors(prediction, target)
        self.assertAlmostEqual(edge[0].item(), 0.0, places=7)
        self.assertAlmostEqual(high_frequency[0].item(), 0.0, places=7)
        self.assertGreater(edge[1].item(), edge[0].item())
        self.assertGreater(high_frequency[1].item(), high_frequency[0].item())

    def test_rejects_mismatched_and_non_finite_tensors(self):
        target = torch.rand(1, 3, 16, 16)
        with self.assertRaises(ValueError):
            compute_detail_metrics(target, torch.rand(1, 3, 15, 16))
        broken = target.clone()
        broken[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            compute_detail_metrics(broken, target)

    def test_detail_buckets_are_deterministic_and_balanced(self):
        rows = [
            {"image": f"scene-{index}", "target_detail_score": float(index),
             "pulse_psnr_db": 30.0 + index, "pulse_ssim": 0.9,
             "gain_db": 1.0, "edge_l1": 0.01, "high_frequency_l1": 0.02}
            for index in range(9)
        ]
        first = assign_detail_buckets(rows)
        second = assign_detail_buckets(list(reversed(rows)))
        first_map = {row["image"]: row["detail_bucket"] for row in first}
        second_map = {row["image"]: row["detail_bucket"] for row in second}
        self.assertEqual(first_map, second_map)
        counts = {key: sum(row["detail_bucket"] == key for row in first)
                  for key in ("low_detail", "medium_detail", "high_detail")}
        self.assertEqual(counts, {"low_detail": 3, "medium_detail": 3, "high_detail": 3})
        summary = summarize_detail_buckets(first)
        self.assertEqual(summary["high_detail"]["scenes"], 3)
        self.assertAlmostEqual(summary["high_detail"]["mean_pulse_psnr_db"], 37.0)

    def test_v5_v6_comparison_reports_detail_stratified_quality(self):
        v5_rows = []
        v6_rows = []
        buckets = ("low_detail", "medium_detail", "high_detail")
        for index in range(9):
            bucket = buckets[index // 3]
            v5_rows.append({"image": f"s{index}", "pulse_psnr_db": 30.0 + index, "pulse_ssim": 0.90})
            v6_rows.append({
                "image": f"s{index}", "pulse_psnr_db": 30.5 + index,
                "pulse_ssim": 0.91, "detail_bucket": bucket,
                "target_detail_score": float(index), "edge_l1": 0.01,
                "high_frequency_l1": 0.02,
            })
        v5 = {
            "benchmark_pairs_sha256": "a" * 64, "dataset_provenance": "same benchmark source",
            "images_evaluated": 9, "per_image": v5_rows,
            "pulse_global_psnr_db": 34.0, "pulse_mean_ssim": 0.90,
        }
        v6 = {
            **v5, "per_image": v6_rows,
            "pulse_global_psnr_db": 34.5, "pulse_mean_ssim": 0.91,
        }
        result = compare(v5, v6)
        grouped = result["detail_stratified_comparison"]
        self.assertAlmostEqual(grouped["high_detail"]["mean_image_psnr_delta_db"], 0.5)
        self.assertAlmostEqual(grouped["medium_detail"]["mean_ssim_delta"], 0.01)
        self.assertEqual(grouped["low_detail"]["scenes"], 3)


if __name__ == "__main__":
    unittest.main()
