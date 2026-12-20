"""Fast unit tests for the V6 latency summary contract."""
from __future__ import annotations

import unittest

from benchmark_pulse_v6_models import percentile, summarize_latencies


class V6LatencySummaryTests(unittest.TestCase):
    def test_percentile_uses_nearest_rank(self):
        self.assertEqual(percentile([5.0, 1.0, 4.0, 2.0, 3.0], 0.50), 3.0)
        self.assertEqual(percentile([5.0, 1.0, 4.0, 2.0, 3.0], 0.95), 5.0)

    def test_latency_summary_reports_mean_and_tails(self):
        result = summarize_latencies([2.0, 4.0, 6.0, 8.0, 10.0])
        self.assertEqual(result["mean_ms"], 6.0)
        self.assertEqual(result["p50_ms"], 6.0)
        self.assertEqual(result["p95_ms"], 10.0)

    def test_empty_or_invalid_latency_samples_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize_latencies([])
        with self.assertRaises(ValueError):
            summarize_latencies([1.0, float("nan")])

    def test_invalid_percentile_is_rejected(self):
        with self.assertRaises(ValueError):
            percentile([1.0], 1.5)


if __name__ == "__main__":
    unittest.main()
