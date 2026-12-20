from __future__ import annotations

import unittest

from astra_training_engine import AstraTrainingController, ASTRA_ENGINE_VERSION, rank_validation_trials


class AstraTrainingEngineTests(unittest.TestCase):
    def test_curriculum_runs_foundation_refinement_and_consolidation(self):
        controller = AstraTrainingController()
        plans = [controller.plan(epoch, 40, "mixed") for epoch in range(1, 41)]
        phases = {plan.phase for plan in plans}
        self.assertEqual(phases, {"foundation", "refinement", "consolidation"})
        self.assertEqual(plans[0].degradation_profile, "benchmark")
        self.assertEqual(plans[-1].degradation_profile, "benchmark")
        self.assertTrue(any(plan.degradation_profile == "mixed" for plan in plans))
        self.assertEqual(plans[0].replay_fraction_scale, 0.0)
        self.assertEqual(plans[-1].replay_fraction_scale, 0.25)

    def test_benchmark_profile_never_changes_distribution(self):
        controller = AstraTrainingController()
        plans = [controller.plan(epoch, 12, "benchmark") for epoch in range(1, 13)]
        self.assertEqual({plan.degradation_profile for plan in plans}, {"benchmark"})

    def test_single_epoch_run_has_a_valid_foundation_plan(self):
        plan = AstraTrainingController().plan(1, 1, "mixed")
        self.assertEqual(plan.phase, "foundation")
        self.assertEqual(plan.progress, 0.0)
        self.assertEqual(plan.degradation_profile, "benchmark")

    def test_controller_config_is_versioned(self):
        self.assertEqual(AstraTrainingController().config["engine_version"], ASTRA_ENGINE_VERSION)

    def test_invalid_epoch_and_profile_are_rejected(self):
        controller = AstraTrainingController()
        with self.assertRaises(ValueError):
            controller.plan(0, 10)
        with self.assertRaises(ValueError):
            controller.plan(11, 10)
        with self.assertRaises(ValueError):
            controller.plan(1, 10, "unknown")

    def test_validation_trial_ranking_uses_psnr_then_ssim(self):
        ranked = rank_validation_trials([
            {"trial_id": "fast", "split": "validation", "psnr_db": 30.0, "ssim": 0.92,
             "latency_ms": 5.0, "peak_memory_mb": 100.0},
            {"trial_id": "quality", "split": "validation", "psnr_db": 30.2, "ssim": 0.90,
             "latency_ms": 8.0, "peak_memory_mb": 150.0},
        ])
        self.assertEqual(ranked[0]["trial_id"], "quality")
        self.assertEqual([item["rank"] for item in ranked], [1, 2])

    def test_latency_and_memory_budgets_mark_ineligible_trials(self):
        ranked = rank_validation_trials([
            {"trial_id": "fits", "split": "validation", "psnr_db": 29.0, "ssim": 0.9,
             "latency_ms": 5.0, "peak_memory_mb": 100.0},
            {"trial_id": "too-large", "split": "validation", "psnr_db": 31.0, "ssim": 0.9,
             "latency_ms": 50.0, "peak_memory_mb": 900.0},
        ], latency_budget_ms=10.0, memory_budget_mb=256.0)
        self.assertEqual(ranked[0]["trial_id"], "fits")
        self.assertFalse(ranked[1]["eligible"])

    def test_test_split_is_never_used_for_hyperparameter_tuning(self):
        trial = {"trial_id": "leak", "split": "test", "psnr_db": 30.0, "ssim": 0.9,
                 "latency_ms": 5.0, "peak_memory_mb": 100.0}
        with self.assertRaises(ValueError):
            rank_validation_trials([trial])

    def test_duplicate_trial_ids_and_non_finite_metrics_are_rejected(self):
        trial = {"trial_id": "same", "split": "validation", "psnr_db": 30.0, "ssim": 0.9,
                 "latency_ms": 5.0, "peak_memory_mb": 100.0}
        with self.assertRaises(ValueError):
            rank_validation_trials([trial, dict(trial)])
        broken = dict(trial, psnr_db=float("nan"))
        with self.assertRaises(ValueError):
            rank_validation_trials([broken])


if __name__ == "__main__":
    unittest.main()
