"""Regression checks for the consent-gated PULSE RTX CPU pilot workflow."""
from __future__ import annotations

import unittest
from pathlib import Path


class RTXNeuralWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        workflow = Path(__file__).parents[3] / ".github" / "workflows" / "pulse-rtx-neural-cpu-smoke.yml"
        cls.workflow = workflow.read_text(encoding="utf-8")

    def test_expensive_render_job_requires_manual_dispatch_and_rights_attestation(self) -> None:
        self.assertIn("workflow_dispatch:", self.workflow)
        self.assertIn("confirm_generated_content_rights:", self.workflow)
        self.assertIn("default: false", self.workflow)
        self.assertIn(
            "if: github.event_name == 'workflow_dispatch' && inputs.confirm_generated_content_rights == true",
            self.workflow,
        )

    def test_push_runs_validation_only_and_never_blender_training(self) -> None:
        self.assertIn("  validate-workflow:", self.workflow)
        self.assertIn("  render-train-evaluate:", self.workflow)
        self.assertIn("needs: validate-workflow", self.workflow)
        self.assertIn("actionlint", self.workflow)
        validation_job = self.workflow.split("  validate-workflow:", 1)[1].split(
            "  render-train-evaluate:", 1
        )[0]
        self.assertNotIn("blender ", validation_job)
        self.assertNotIn("train_pulse_neural_denoiser.py", validation_job)

    def test_each_scene_seed_is_shared_by_geometry_and_cycles_sampling(self) -> None:
        self.assertIn('--output "$blend" --seed "$seed" --style "$style"', self.workflow)
        render_command = self.workflow.split('blender --background "$blend"', 1)[1].split(
            "test -s", 1
        )[0]
        self.assertIn('--seed "$seed"', render_command)

    def test_dataset_is_source_disjoint_and_keeps_real_hdr_gbuffer_guides(self) -> None:
        for item in (
            "--source-group-id",
            "--split",
            "--noisy-spp 4",
            "--reference-spp 32",
            "--radiance-peak 64",
            "audit_rt_denoise_dataset.py",
            "independent_test.json",
            "export_rt_denoiser.py",
        ):
            self.assertIn(item, self.workflow)

    def test_procedural_rights_are_not_mislabeled_as_cc0(self) -> None:
        self.assertIn("PULSE owner-granted commercial-use and ML-training permission", self.workflow)
        self.assertNotIn("CC0-1.0 (owner-confirmed procedural output)", self.workflow)


if __name__ == "__main__":
    unittest.main()
