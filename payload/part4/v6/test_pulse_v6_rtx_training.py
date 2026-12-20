"""Source-isolated V6 RTX dataset, CPU training and independent test smoke."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

from audit_rt_denoise_dataset import audit_rt_denoise_dataset
from evaluate_pulse_v6_neural_rtx import evaluate
from pulse_v6_rtx_reference_dataset import render_reference_rtx_dataset
from train_pulse_neural_denoiser import main as train_rtx_main


class PULSEV6RTXTrainingTests(unittest.TestCase):
    def test_synthetic_reference_dataset_audit_train_and_independent_test(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "rtx-reference"
            output = Path(temp) / "rtx-training"
            test_output = Path(temp) / "independent-test.json"
            summary = render_reference_rtx_dataset(
                root, sources_per_split=1, seed=177,
            )
            audit = audit_rt_denoise_dataset(root)
            self.assertEqual(summary["dataset_kind"], "synthetic_smoke_only")
            self.assertEqual(audit["train_tiles"], 1)
            self.assertEqual(audit["validation_tiles"], 1)
            self.assertEqual(audit["test_tiles"], 1)
            self.assertEqual(audit["source_group_split_leakage"], 0)
            self.assertGreater(audit["noisy_clean_pair_delta_mae_mean"], 0.01)

            previous_argv = sys.argv
            try:
                sys.argv = [
                    "train_pulse_neural_denoiser.py",
                    "--data", str(root),
                    "--output", str(output),
                    "--epochs", "1",
                    "--batch-size", "1",
                    "--learning-rate", "0.0001",
                    "--max-train-tiles", "1",
                    "--max-validation-tiles", "1",
                    "--active-learning-replay-fraction", "0",
                    "--active-learning-warmup-epochs", "1",
                    "--max-epochs-this-run", "1",
                    "--device", "cpu",
                    "--seed", "177",
                ]
                train_rtx_main()
            finally:
                sys.argv = previous_argv

            checkpoint = output / "best.pt"
            self.assertTrue(checkpoint.is_file())
            metrics = output / "training_metrics.json"
            self.assertTrue(metrics.is_file())
            trained = __import__("json").loads(metrics.read_text(encoding="utf-8"))
            self.assertEqual(trained["epochs"], 1)
            self.assertEqual(trained["independent_test_status"], "NOT_EVALUATED")

            report = evaluate(
                root, checkpoint, test_output,
                device_name="cpu", batch_size=1,
            )
            self.assertTrue(report["independent_benchmark"])
            self.assertEqual(report["benchmark_split"], "test")
            self.assertEqual(report["samples_evaluated"], 1)
            self.assertEqual(report["source_group_split_leakage"], 0)
            self.assertTrue(test_output.is_file())


if __name__ == "__main__":
    unittest.main()
