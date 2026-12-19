"""Static contract tests for the free Kaggle RTX Neural notebook."""
from __future__ import annotations

import json
import unittest
from pathlib import Path


class KaggleRTXNotebookTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).with_name("kaggle_pulse_rtx_neural_training.ipynb")
        self.notebook = json.loads(self.path.read_text(encoding="utf-8"))
        self.code = "\n".join(
            "".join(cell.get("source", []))
            for cell in self.notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        )
        self.markdown = "\n".join(
            "".join(cell.get("source", []))
            for cell in self.notebook.get("cells", [])
            if cell.get("cell_type") == "markdown"
        )

    def test_notebook_is_valid_and_uses_gpu_without_credentials(self):
        self.assertEqual(self.notebook.get("nbformat"), 4)
        self.assertGreaterEqual(len(self.notebook.get("cells", [])), 8)
        self.assertIn("torch.cuda.is_available()", self.code)
        self.assertIn("--device", self.code)
        self.assertIn('"cuda"', self.code)
        self.assertIn("git", self.code)
        self.assertNotIn("GITHUB_TOKEN", self.code)
        self.assertNotIn("HF_TOKEN", self.code)
        self.assertNotIn("api_key", self.code.lower())

    def test_training_evaluation_and_export_use_the_current_repo_scripts(self):
        for script in (
            "audit_rt_denoise_dataset.py",
            "train_pulse_neural_denoiser.py",
            "export_rt_denoiser.py",
            "evaluate_rt_denoiser.py",
        ):
            self.assertIn(script, self.code)
        self.assertIn("active-learning-replay-fraction", self.code)
        self.assertIn("last_training_state", self.markdown)
        self.assertIn("independent test", self.markdown.lower())

    def test_dataset_is_read_from_kaggle_input_and_outputs_are_persisted(self):
        self.assertIn('Path("/kaggle/input")', self.code)
        self.assertIn('Path("/kaggle/working/pulse-rtx-neural-artifacts")', self.code)
        self.assertIn("Save Version", self.markdown)
        self.assertIn("attached input dataset is not copied", self.markdown.lower())
        self.assertIn("EXPERIMENTAL_ONLY", self.markdown)


if __name__ == "__main__":
    unittest.main()
