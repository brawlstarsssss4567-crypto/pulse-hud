"""Unit tests for PULSE recursive learning control plane."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from recursive_learning import (
    append_experiment, assess_candidate, rank_training_samples,
    read_experiment_ledger, validate_source_manifest,
)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class ActiveLearningTests(unittest.TestCase):
    def samples(self):
        return [
            {"sample_id": "easy", "split": "train", "sample_sha256": digest("easy"),
             "train_psnr_db": 35.0, "uncertainty_score": 0.1, "novelty_score": 0.1},
            {"sample_id": "hard", "split": "train", "sample_sha256": digest("hard"),
             "train_psnr_db": 20.0, "uncertainty_score": 0.9, "novelty_score": 0.9},
            {"sample_id": "mid", "split": "train", "sample_sha256": digest("mid"),
             "train_psnr_db": 28.0, "uncertainty_score": 0.5, "novelty_score": 0.4},
        ]

    def test_ranking_is_deterministic_and_prioritizes_hard_novel_samples(self):
        first = rank_training_samples(self.samples())
        second = rank_training_samples(reversed(self.samples()))
        self.assertEqual([x["sample_id"] for x in first], ["hard", "mid", "easy"])
        self.assertEqual(first, second)
        self.assertEqual(len(rank_training_samples(self.samples(), limit=1)), 1)

    def test_held_out_samples_cannot_enter_active_learning(self):
        sample = self.samples()[0]
        sample["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "leakage blocked"):
            rank_training_samples([sample])

    def test_duplicate_content_is_rejected(self):
        samples = self.samples()
        samples[1]["sample_sha256"] = samples[0]["sample_sha256"]
        with self.assertRaisesRegex(ValueError, "Duplicate sample content"):
            rank_training_samples(samples)

    def test_invalid_scores_and_weights_are_rejected(self):
        sample = self.samples()[0]
        sample["uncertainty_score"] = 1.1
        with self.assertRaises(ValueError):
            rank_training_samples([sample])
        with self.assertRaises(ValueError):
            rank_training_samples(self.samples(), weights={"difficulty": 0, "uncertainty": 0, "novelty": 0})


class ProvenanceTests(unittest.TestCase):
    def source(self, source_id, group, split, fingerprint):
        return {
            "source_id": source_id, "source_group_id": group, "split": split,
            "source_sha256": digest(fingerprint), "license": "CC0-1.0",
            "usage_confirmed": True, "training_use_confirmed": split == "train",
        }

    def test_manifest_reports_split_counts_after_rights_and_leakage_checks(self):
        result = validate_source_manifest([
            self.source("s1", "video-a", "train", "train-data"),
            self.source("s2", "video-b", "validation", "val-data"),
            self.source("s3", "video-c", "test", "test-data"),
        ])
        self.assertEqual(result["leakage_check"], "PASS")
        self.assertEqual(result["split_counts"], {"train": 1, "validation": 1, "test": 1})

    def test_source_group_cannot_cross_splits(self):
        with self.assertRaisesRegex(ValueError, "source group crosses"):
            validate_source_manifest([
                self.source("s1", "same-video", "train", "train-data"),
                self.source("s2", "same-video", "test", "test-data"),
            ])

    def test_unconfirmed_training_rights_are_rejected(self):
        source = self.source("s1", "video-a", "train", "train-data")
        source["training_use_confirmed"] = False
        with self.assertRaisesRegex(ValueError, "training rights"):
            validate_source_manifest([source])


class EvolutionGateTests(unittest.TestCase):
    def metrics(self, **overrides):
        candidate = {"psnr_db": 34.0, "ssim": 0.95, "lpips": 0.1,
                     "latency_ms": 8.0, "peak_memory_mb": 240.0}
        candidate.update(overrides)
        return {
            "track": "vision_sr", "benchmark_dataset": "PULSE-LUCID-136-fixed-v1",
            "benchmark_split": "test", "independent_benchmark": True, "scenes_evaluated": 136,
            "scene_ids": [f"scene-{index:03d}" for index in range(136)],
            "candidate": candidate,
            "incumbent": {"psnr_db": 33.9, "ssim": 0.949, "lpips": 0.11,
                          "latency_ms": 8.0, "peak_memory_mb": 240.0},
        }

    def test_research_improvement_below_35db_is_not_a_release(self):
        report = assess_candidate(self.metrics())
        self.assertEqual(report["status"], "RESEARCH_ACCEPTED")
        self.assertFalse(report["production_ready_by_psnr"])
        self.assertAlmostEqual(report["psnr_gain_db"], 0.1, places=6)

    def test_35db_boundary_is_reported_separately(self):
        self.assertTrue(assess_candidate(self.metrics(psnr_db=35.1))["production_ready_by_psnr"])

    def test_quality_and_device_regressions_reject_candidate(self):
        cases = [
            ({"psnr_db": 33.94}, "PSNR_GAIN_BELOW_THRESHOLD"),
            ({"ssim": 0.94}, "SSIM_REGRESSION"),
            ({"lpips": 0.12}, "LPIPS_REGRESSION"),
            ({"latency_ms": 9.0}, "LATENCY_REGRESSION"),
            ({"peak_memory_mb": 260.0}, "MEMORY_REGRESSION"),
        ]
        for overrides, reason in cases:
            report = assess_candidate(self.metrics(**overrides))
            self.assertEqual(report["status"], "REJECTED")
            self.assertIn(reason, report["reasons"])

    def test_independent_benchmark_and_scene_count_are_required(self):
        metrics = self.metrics()
        metrics["independent_benchmark"] = False
        with self.assertRaisesRegex(ValueError, "independent held-out"):
            assess_candidate(metrics)
        metrics = self.metrics()
        metrics["scenes_evaluated"] = 20
        metrics["scene_ids"] = [f"scene-{index:03d}" for index in range(20)]
        self.assertIn("INSUFFICIENT_INDEPENDENT_SCENES", assess_candidate(metrics)["reasons"])
        metrics = self.metrics()
        metrics["scene_ids"][1] = metrics["scene_ids"][0]
        with self.assertRaisesRegex(ValueError, "scene_ids must be unique"):
            assess_candidate(metrics)

    def test_scene_id_count_and_empty_ids_are_rejected(self):
        metrics = self.metrics()
        metrics["scene_ids"] = metrics["scene_ids"][:-1]
        with self.assertRaisesRegex(ValueError, "scene_ids must be unique"):
            assess_candidate(metrics)
        metrics = self.metrics()
        metrics["scene_ids"][0] = "   "
        with self.assertRaisesRegex(ValueError, "scene_ids must be unique"):
            assess_candidate(metrics)


class LedgerTests(unittest.TestCase):
    def test_jsonl_experiments_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ledger" / "experiments.jsonl"
            append_experiment(
                path, experiment_id="sr-v4-001", track="vision_sr",
                git_commit="a" * 40, dataset_fingerprint=digest("dataset-a"),
                config={"epochs": 4, "seed": 123}, metrics={"psnr_db": 34.1},
                gate={"status": "RESEARCH_ACCEPTED"},
            )
            append_experiment(
                path, experiment_id="motion-v4-001", track="motion_framegen",
                git_commit="b" * 40, dataset_fingerprint=digest("dataset-b"),
                config={"epochs": 2}, metrics={"psnr_db": 30.0}, gate={"status": "REJECTED"},
            )
            records = read_experiment_ledger(path)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["experiment_id"], "sr-v4-001")
            self.assertEqual(records[1]["track"], "motion_framegen")

    def test_corrupt_ledger_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.jsonl"
            path.write_text("{bad json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Corrupt experiment ledger"):
                read_experiment_ledger(path)


if __name__ == "__main__":
    unittest.main()
