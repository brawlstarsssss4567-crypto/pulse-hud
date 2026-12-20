"""Tests for recording PULSE independent benchmark evidence."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from record_sr_benchmark import record_benchmark
from recursive_learning import read_experiment_ledger


class RecordSRBenchmarkTests(unittest.TestCase):
    def make_inputs(self, root: Path):
        checkpoint = root / "best.pt"
        checkpoint.write_bytes(b"synthetic-checkpoint")
        checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        metrics = {
            "model": "PULSEReconstructionNet-x2",
            "scale_factor": 2,
            "inference_abi": "PULSE_ANDROID_X2_TILE_64X64",
            "tile_size": 64,
            "checkpoint_sha256": checkpoint_hash,
            "dataset_provenance": "Phips/lucid-val-512 CC0-1.0; fixed independent test scenes.",
            "images_evaluated": 136,
            "pulse_global_psnr_db": 34.2,
            "bicubic_global_psnr_db": 33.9,
            "pulse_mean_ssim": 0.95,
            "bicubic_mean_ssim": 0.949,
            "p10_image_gain_db": -0.1,
            "p10_image_ssim_gain": 0.0,
            "psnr_regression_fraction": 0.05,
        }
        training = {
            "dataset_provenance": (
                "Phips/lucid-cc0-v2 CC0-1.0; Phips/lucid-val-512 CC0-1.0; immutable revisions."
            ),
            "train_sample_unit": "LUCID_TILE",
            "dataset_audit_sha256": hashlib.sha256(b"audit").hexdigest(),
            "train_images_audited": 8192,
            "train_images_used": 8192,
            "epochs": 2,
            "validation_images_audited": 136,
            "model_architecture_version": 3,
            "seed": 20261219,
        }
        metrics_path = root / "benchmark.json"
        training_path = root / "training.json"
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        training_path.write_text(json.dumps(training), encoding="utf-8")
        return checkpoint, metrics_path, training_path

    def test_records_independent_metrics_and_keeps_smoke_run_out_of_production(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint, metrics, training = self.make_inputs(root)
            output = record_benchmark(
                metrics_path=metrics,
                training_metrics_path=training,
                checkpoint_path=checkpoint,
                ledger_path=root / "experiment_ledger.jsonl",
                gate_output_path=root / "quality_gate.json",
                git_commit="c" * 40,
            )
            gate = output["quality_gate"]
            self.assertEqual(gate["status"], "INSUFFICIENT_TRAINING_SCALE")
            self.assertEqual(gate["absolute_psnr_db"], 34.2)
            self.assertFalse(gate.get("production_ready", False))
            records = read_experiment_ledger(root / "experiment_ledger.jsonl")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["gate"]["status"], "INSUFFICIENT_TRAINING_SCALE")
            self.assertEqual(records[0]["metrics"]["scenes_evaluated"], 136)
            self.assertEqual(records[0]["metrics"]["training_source_images_audited"], 8192)
            self.assertEqual(records[0]["metrics"]["training_tiles_audited"], 8192)

    def test_recording_is_idempotent_for_the_same_checkpoint_and_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint, metrics, training = self.make_inputs(root)
            kwargs = {
                "metrics_path": metrics,
                "training_metrics_path": training,
                "checkpoint_path": checkpoint,
                "ledger_path": root / "experiment_ledger.jsonl",
                "gate_output_path": root / "quality_gate.json",
                "git_commit": "d" * 40,
            }
            first = record_benchmark(**kwargs)
            second = record_benchmark(**kwargs)
            self.assertFalse(first["already_recorded"])
            self.assertTrue(second["already_recorded"])
            self.assertEqual(len(read_experiment_ledger(kwargs["ledger_path"])), 1)

    def test_mismatched_checkpoint_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint, metrics, training = self.make_inputs(root)
            payload = json.loads(metrics.read_text(encoding="utf-8"))
            payload["checkpoint_sha256"] = "0" * 64
            metrics.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkpoint hash"):
                record_benchmark(
                    metrics_path=metrics,
                    training_metrics_path=training,
                    checkpoint_path=checkpoint,
                    ledger_path=root / "experiment_ledger.jsonl",
                    gate_output_path=root / "quality_gate.json",
                    git_commit="e" * 40,
                )


if __name__ == "__main__":
    unittest.main()
