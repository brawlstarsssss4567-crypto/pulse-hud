from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from active_learning_sampler import SQLiteAdaptiveReplaySampler


class AstraSQLiteSamplerTests(unittest.TestCase):
    def make_sampler(self, path: Path, **overrides):
        config = {
            "dataset_size": 12,
            "database_path": path,
            "dataset_fingerprint": "a" * 64,
            "patches_per_image": 2,
            "replay_fraction": 0.5,
            "warmup_epochs": 0,
            "shuffle_buffer_size": 4,
            "seed": 17,
            "max_tracked_samples": 100,
            "max_replay_candidates": 8,
            "flush_threshold": 2,
        }
        config.update(overrides)
        return SQLiteAdaptiveReplaySampler(**config)

    def test_every_index_is_visited_and_hard_replay_is_added(self):
        with tempfile.TemporaryDirectory() as temp:
            sampler = self.make_sampler(Path(temp) / "difficulty.sqlite")
            sampler.update(
                torch.tensor([0, 2, 4, 6]),
                torch.tensor([0.01, 0.02, 0.30, 0.40]),
            )
            sampler.set_epoch(1, replay_fraction_scale=0.5)
            draws = list(sampler)
            self.assertEqual(len(draws), 15)
            counts = torch.bincount(torch.tensor(draws), minlength=12)
            self.assertTrue(torch.all(counts[:12] >= 1))
            self.assertEqual(int((counts - 1).sum()), 3)
            replayed = set(torch.nonzero(counts > 1, as_tuple=False).flatten().tolist())
            self.assertTrue(replayed.issubset({4, 5, 6, 7}))
            sampler.close()

    def test_store_persists_and_checkpoint_state_is_validated(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "difficulty.sqlite"
            sampler = self.make_sampler(path)
            sampler.update(torch.tensor([0, 2, 4]), torch.tensor([0.1, 0.2, 0.3]))
            sampler.flush()
            state = sampler.state_dict()
            sampler.close()

            restored = self.make_sampler(path)
            restored.load_state_dict(state)
            self.assertEqual(restored.observed_sample_count, 3)
            restored.close()

    def test_checkpoint_rejects_missing_or_older_difficulty_store(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "difficulty.sqlite"
            sampler = self.make_sampler(path)
            sampler.update(torch.tensor([0, 2, 4]), torch.tensor([0.1, 0.2, 0.3]))
            sampler.flush()
            state = sampler.state_dict()
            sampler.close()

            path.unlink()
            stale = self.make_sampler(path)
            with self.assertRaises(ValueError):
                stale.load_state_dict(state)
            stale.close()

    def test_dataset_fingerprint_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "difficulty.sqlite"
            sampler = self.make_sampler(path)
            sampler.close()
            with self.assertRaises(ValueError):
                self.make_sampler(path, dataset_fingerprint="b" * 64)

    def test_tracked_rows_are_bounded_for_large_corpora(self):
        with tempfile.TemporaryDirectory() as temp:
            sampler = self.make_sampler(
                Path(temp) / "difficulty.sqlite",
                dataset_size=100,
                patches_per_image=1,
                max_tracked_samples=10,
                flush_threshold=100,
            )
            sampler.update(torch.arange(100), torch.linspace(0.0, 1.0, 100))
            sampler.flush()
            self.assertLessEqual(sampler.observed_sample_count, 10)
            sampler.close()

    def test_invalid_errors_and_indices_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            sampler = self.make_sampler(Path(temp) / "difficulty.sqlite")
            with self.assertRaises(ValueError):
                sampler.update(torch.tensor([0]), torch.tensor([float("nan")]))
            with self.assertRaises(ValueError):
                sampler.update(torch.tensor([12]), torch.tensor([0.1]))
            sampler.close()


if __name__ == "__main__":
    unittest.main()
