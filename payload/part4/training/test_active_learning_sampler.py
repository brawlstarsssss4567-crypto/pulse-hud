"""Tests for prioritized replay in the PULSE x2 training loop."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from active_learning_sampler import ActiveLearningReplaySampler
    from train_pulse_sr import HighResolutionPatches


@unittest.skipIf(torch is None, "PyTorch is installed only in model-training workflows")
class ActiveLearningSamplerTests(unittest.TestCase):
    def make_sampler(self, **overrides):
        config = {
            "dataset_size": 10,
            "replay_fraction": 0.20,
            "warmup_epochs": 2,
            "ema_decay": 0.90,
            "difficulty_power": 1.0,
            "generator": torch.Generator().manual_seed(7),
        }
        config.update(overrides)
        return ActiveLearningReplaySampler(**config)

    def test_warmup_covers_every_sample_once_without_replay(self):
        sampler = self.make_sampler()
        sampler.set_epoch(1)
        indices = list(sampler)
        self.assertEqual(len(indices), 10)
        self.assertEqual(sorted(indices), list(range(10)))
        self.assertEqual(sampler.last_epoch_stats["replay_draw_count"], 0)

    def test_replay_waits_until_real_training_errors_have_been_observed(self):
        sampler = self.make_sampler()
        sampler.set_epoch(5)
        self.assertEqual(len(sampler), 10)
        list(sampler)
        self.assertEqual(sampler.last_epoch_stats["replay_draw_count"], 0)

    def test_replay_epoch_keeps_full_coverage_and_adds_replay_draws(self):
        sampler = self.make_sampler()
        sampler.update(torch.arange(10), torch.arange(1, 11, dtype=torch.float32))
        sampler.set_epoch(3)
        indices = list(sampler)
        self.assertEqual(len(indices), 12)
        self.assertEqual(set(range(10)).issubset(set(indices)), True)
        self.assertEqual(sampler.last_epoch_stats["replay_draw_count"], 2)

    def test_difficult_samples_receive_more_replay_probability(self):
        sampler = self.make_sampler(dataset_size=100, replay_fraction=0.5)
        errors = torch.ones(100, dtype=torch.float32)
        errors[0] = 100.0
        sampler.update(torch.arange(100), errors)
        sampler.set_epoch(3)
        draws = list(sampler)
        draw_counts = torch.bincount(torch.tensor(draws), minlength=100)
        replay_counts = draw_counts - 1  # the base permutation contains each tile once
        self.assertGreater(replay_counts[0].item(), 0)
        self.assertEqual(int(replay_counts.sum().item()), 50)
        self.assertGreater(sampler.difficulty_ema[0].item(), sampler.difficulty_ema[1].item())

    def test_ema_updates_repeated_indices_by_batch_average(self):
        sampler = self.make_sampler(dataset_size=3)
        sampler.update(torch.tensor([1, 1]), torch.tensor([2.0, 4.0]))
        self.assertAlmostEqual(sampler.difficulty_ema[1].item(), 3.0, places=6)
        sampler.update(torch.tensor([1]), torch.tensor([5.0]))
        self.assertAlmostEqual(sampler.difficulty_ema[1].item(), 3.2, places=6)

    def test_checkpoint_round_trip_preserves_sampler_state(self):
        sampler = self.make_sampler()
        sampler.update(torch.arange(10), torch.arange(1, 11, dtype=torch.float32))
        sampler.set_epoch(4)
        restored = self.make_sampler()
        restored.load_state_dict(sampler.state_dict())
        self.assertTrue(torch.equal(restored.difficulty_ema, sampler.difficulty_ema))
        self.assertTrue(torch.equal(restored.observed, sampler.observed))
        self.assertEqual(restored.current_epoch, 4)

    def test_checkpoint_rejects_mismatched_dataset_or_configuration(self):
        sampler = self.make_sampler()
        state = sampler.state_dict()
        wrong_size = self.make_sampler(dataset_size=9)
        with self.assertRaisesRegex(ValueError, "dataset size"):
            wrong_size.load_state_dict(state)
        wrong_config = self.make_sampler(replay_fraction=0.30)
        with self.assertRaisesRegex(ValueError, "configuration"):
            wrong_config.load_state_dict(state)

    def test_invalid_configuration_and_losses_are_rejected(self):
        with self.assertRaises(ValueError):
            self.make_sampler(replay_fraction=1.1)
        sampler = self.make_sampler()
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            sampler.update(torch.tensor([0]), torch.tensor([float("nan")]))


    def test_training_dataset_can_return_tile_index_without_changing_default_abi(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (128, 128), (30, 60, 90)).save(root / "tile.png")
            indexed = HighResolutionPatches(root, training=False, return_index=True)
            tensor, index = indexed[0]
            self.assertEqual(tuple(tensor.shape), (3, 128, 128))
            self.assertEqual(index, 0)
            default = HighResolutionPatches(root, training=False)
            self.assertIsInstance(default[0], torch.Tensor)


if __name__ == "__main__":
    unittest.main()
