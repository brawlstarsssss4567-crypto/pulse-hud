import tempfile
import unittest
from pathlib import Path

from run_local_training import (
    build_training_command,
    choose_training_profile,
    is_within,
)


class LocalTrainingLauncherTests(unittest.TestCase):
    def test_four_gigabyte_rtx_profile_uses_micro_batch_amp_and_checkpointing(self):
        profile = choose_training_profile(True, 4 * (1024 ** 3), "NVIDIA GeForce RTX 3050 Laptop GPU")
        self.assertEqual(profile["device"], "cuda")
        self.assertEqual(profile["batch_size"], 1)
        self.assertEqual(profile["gradient_accumulation_steps"], 8)
        self.assertTrue(profile["amp"])
        self.assertTrue(profile["gradient_checkpointing"])

    def test_medium_vram_profile_is_conservative(self):
        profile = choose_training_profile(True, 8 * (1024 ** 3), "Test GPU")
        self.assertEqual(profile["batch_size"], 2)
        self.assertEqual(profile["gradient_accumulation_steps"], 4)
        self.assertTrue(profile["gradient_checkpointing"])

    def test_large_vram_profile_uses_larger_micro_batch(self):
        profile = choose_training_profile(True, 16 * (1024 ** 3), "Test GPU")
        self.assertEqual(profile["batch_size"], 8)
        self.assertEqual(profile["gradient_accumulation_steps"], 1)
        self.assertFalse(profile["gradient_checkpointing"])

    def test_cpu_profile_never_enables_amp(self):
        profile = choose_training_profile(False)
        self.assertEqual(profile["device"], "cpu")
        self.assertFalse(profile["amp"])
        self.assertFalse(profile["gradient_checkpointing"])

    def test_command_keeps_data_local_and_passes_resume_contract(self):
        profile = choose_training_profile(True, 4 * (1024 ** 3), "RTX 3050")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            resume = root / "last_training_state.pt"
            command = build_training_command(
                root / "train_pulse_sr.py",
                root / "dataset",
                root / "artifacts",
                40,
                profile,
                0,
                "Phips/lucid-cc0-v2 CC0-1.0; Phips/lucid-val-512 CC0-1.0; revisions pinned.",
                resume,
                True,
            )
        self.assertIn("--batch-size", command)
        self.assertEqual(command[command.index("--batch-size") + 1], "1")
        self.assertEqual(command[command.index("--gradient-accumulation-steps") + 1], "8")
        self.assertIn("--amp", command)
        self.assertIn("--gradient-checkpointing", command)
        self.assertIn("--resume", command)
        self.assertIn("--allow-dataset-extension", command)

    def test_streaming_command_passes_index_and_bounded_loader_options(self):
        profile = choose_training_profile(True, 4 * (1024 ** 3), "RTX 3050")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            command = build_training_command(
                root / "train_pulse_sr.py",
                root / "dataset",
                root / "artifacts",
                20,
                profile,
                4,
                "SQLite source registry and per-image provenance.",
                index_db=root / "corpus.sqlite",
                patches_per_image=3,
                shuffle_buffer_size=8192,
                prefetch_factor=5,
            )
        self.assertIn("--index-db", command)
        self.assertEqual(command[command.index("--index-db") + 1], str(root / "corpus.sqlite"))
        self.assertEqual(command[command.index("--patches-per-image") + 1], "3")
        self.assertEqual(command[command.index("--shuffle-buffer-size") + 1], "8192")
        self.assertEqual(command[command.index("--prefetch-factor") + 1], "5")
        self.assertEqual(command[command.index("--epochs") + 1], "20")

    def test_path_guard_detects_repository_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "repo"
            child = root / "artifacts"
            child.mkdir(parents=True)
            self.assertTrue(is_within(child, root))
            self.assertFalse(is_within(root.parent, root))


if __name__ == "__main__":
    unittest.main()
