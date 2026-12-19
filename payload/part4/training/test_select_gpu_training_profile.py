import tempfile
import unittest
from pathlib import Path

from select_gpu_training_profile import (
    github_env_values,
    select_training_profile,
)


class GpuTrainingProfileTests(unittest.TestCase):
    def test_four_gib_gpu_uses_single_sample_micro_batch_and_checkpointing(self):
        profile = select_training_profile(4096)
        self.assertEqual(profile.batch_size, 1)
        self.assertEqual(profile.gradient_accumulation_steps, 32)
        self.assertTrue(profile.gradient_checkpointing)
        self.assertEqual(profile.effective_batch_size, 32)

    def test_profiles_preserve_effective_batch_at_memory_boundaries(self):
        for memory_mib in (6144, 6145, 12288, 12289, 24576, 24577, 49152, 49153, 81920, 81921):
            with self.subTest(memory_mib=memory_mib):
                profile = select_training_profile(memory_mib)
                self.assertEqual(profile.effective_batch_size, 32)

    def test_twelve_gib_profile_keeps_checkpointing_enabled(self):
        profile = select_training_profile(12 * 1024)
        self.assertEqual((profile.batch_size, profile.gradient_accumulation_steps), (2, 16))
        self.assertTrue(profile.gradient_checkpointing)

    def test_large_gpu_uses_full_batch_without_accumulation(self):
        profile = select_training_profile(96 * 1024)
        self.assertEqual((profile.batch_size, profile.gradient_accumulation_steps), (32, 1))
        self.assertFalse(profile.gradient_checkpointing)

    def test_rejects_gpu_below_minimum_memory(self):
        with self.assertRaisesRegex(ValueError, "at least 2 GiB"):
            select_training_profile(1024)

    def test_rejects_non_integer_memory_values(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            select_training_profile(True)  # type: ignore[arg-type]

    def test_github_env_values_are_complete_and_deterministic(self):
        profile = select_training_profile(4096)
        values = github_env_values(profile)
        self.assertEqual(values["BATCH_SIZE"], "1")
        self.assertEqual(values["GRADIENT_ACCUMULATION_STEPS"], "32")
        self.assertEqual(values["GRADIENT_CHECKPOINTING"], "true")
        self.assertEqual(values["PULSE_X2_EFFECTIVE_BATCH_SIZE"], "32")


if __name__ == "__main__":
    unittest.main()
