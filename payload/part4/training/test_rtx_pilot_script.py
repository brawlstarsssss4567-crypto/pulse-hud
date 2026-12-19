"""Static contract tests for the Windows RTX paired-render pilot."""
from __future__ import annotations

import unittest
from pathlib import Path


class RTXPowerShellPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("generate_pulse_rt_pilot.ps1")
        cls.script = path.read_text(encoding="utf-8")

    def test_scene_counts_are_configurable_and_default_to_a_small_pilot(self):
        for parameter in ("TrainScenes", "ValidationScenes", "TestScenes"):
            self.assertIn("[int]$" + parameter, self.script)
            self.assertIn("$i -le $" + parameter, self.script)
        self.assertIn("[int]$TrainScenes = 6", self.script)
        self.assertIn("[int]$ValidationScenes = 2", self.script)
        self.assertIn("[int]$TestScenes = 2", self.script)
        self.assertIn("$TestScenes -lt 100", self.script)

    def test_pilot_requires_explicit_rights_and_an_empty_output_manifest(self):
        self.assertIn("[switch]$ConfirmGeneratedContentRights", self.script)
        self.assertIn("if (-not $ConfirmGeneratedContentRights)", self.script)
        self.assertIn("rt_denoise_manifest.json", self.script)
        self.assertIn("Use a new empty folder", self.script)

    def test_pipeline_uses_cpu_low_spp_reference_pairs_then_audits(self):
        self.assertIn("--cycles-device CPU", self.script)
        self.assertIn("--noisy-spp $NoisySpp", self.script)
        self.assertIn("--reference-spp $ReferenceSpp", self.script)
        self.assertIn("--commercial-use-allowed --training-use-confirmed", self.script)
        self.assertIn("audit_rt_denoise_dataset.py", self.script)
        self.assertIn("Remove-Item -LiteralPath $BlendFile -Force", self.script)


if __name__ == "__main__":
    unittest.main()
