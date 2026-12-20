from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from astra_benchmark import compare_v4_v5
from astra_spatial_model import PULSEAstraSpatialReconstructionNet
from evaluate_astra_spatial import evaluate
from train_astra_spatial import build_astra_spatial_sampler, run_training
from active_learning_sampler import ActiveLearningReplaySampler, SQLiteAdaptiveReplaySampler
from streaming_dataset import BoundedShuffleSampler


class AstraSpatialTrainingTests(unittest.TestCase):
    def write_image(self, path: Path, seed: int) -> None:
        rng = np.random.default_rng(seed)
        pixels = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels, mode="RGB").save(path)

    def make_dataset(self, root: Path) -> None:
        self.write_image(root / "train" / "train-a.png", 101)
        self.write_image(root / "train" / "train-b.png", 102)
        self.write_image(root / "val" / "val-a.png", 201)
        self.write_image(root / "val" / "val-b.png", 202)

    def small_model(self) -> PULSEAstraSpatialReconstructionNet:
        return PULSEAstraSpatialReconstructionNet(
            channels=8, groups=2, blocks_per_group=1, growth_channels=4
        )

    def make_benchmark_pairs(self, root: Path) -> tuple[Path, Path]:
        hr_root, lr_root = root / "benchmark-hr", root / "benchmark-lr"
        lr_root.mkdir(parents=True, exist_ok=True)
        self.write_image(hr_root / "scene-a.png", 777)
        self.write_image(hr_root / "scene-b.png", 888)
        for path in hr_root.glob("*.png"):
            with Image.open(path) as image:
                image.resize((64, 64), Image.Resampling.BICUBIC).save(lr_root / path.name)
        return hr_root, lr_root

    def test_one_epoch_spatial_training_writes_v5_checkpoint_and_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            output = Path(temp) / "output"
            self.make_dataset(root)
            metrics = run_training(
                root,
                output,
                epochs=1,
                batch_size=1,
                gradient_accumulation_steps=2,
                learning_rate=1e-4,
                device_name="cpu",
                gradient_checkpointing=True,
                dataset_provenance="Synthetic test fixture with explicit test-only provenance and rights.",
                model=self.small_model(),
            )
            self.assertEqual(metrics["architecture"], "PULSEAstraSpatialReconstructionNet-x2")
            self.assertEqual(metrics["model_architecture_version"], 6)
            self.assertEqual(metrics["epochs"], 1)
            self.assertEqual(metrics["architecture_config"]["channels"], 8)
            self.assertTrue((output / "best.pt").is_file())
            self.assertTrue((output / "last_training_state.pt").is_file())
            self.assertTrue((output / "experiment_ledger.jsonl").is_file())

    def test_resume_from_checkpoint_restores_state_without_extra_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            output = Path(temp) / "output"
            self.make_dataset(root)
            first = run_training(
                root, output, epochs=1, batch_size=1, gradient_accumulation_steps=1,
                device_name="cpu", dataset_provenance="Synthetic test fixture with explicit provenance.",
                model=self.small_model(),
            )
            second = run_training(
                root, output, epochs=1, batch_size=1, gradient_accumulation_steps=1,
                device_name="cpu", dataset_provenance="Synthetic test fixture with explicit provenance.",
                resume=output / "last_training_state.pt", model=self.small_model(),
            )
            self.assertEqual(first["epochs"], 1)
            self.assertEqual(second["epochs"], 1)
            self.assertEqual(len(second["history"]), 1)

    def test_resume_can_extend_completed_schedule(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            output = Path(temp) / "output"
            self.make_dataset(root)
            first = run_training(
                root, output, epochs=1, batch_size=1, gradient_accumulation_steps=1,
                device_name="cpu", dataset_provenance="Synthetic test fixture with explicit provenance.",
                model=self.small_model(),
            )
            continued = run_training(
                root, output, epochs=2, batch_size=1, gradient_accumulation_steps=1,
                device_name="cpu", dataset_provenance="Synthetic test fixture with explicit provenance.",
                resume=output / "last_training_state.pt", extend_schedule=True,
                model=self.small_model(),
            )
            self.assertEqual(first["epochs"], 1)
            self.assertEqual(continued["epochs"], 2)
            self.assertEqual(continued["epochs_planned"], 2)
            self.assertTrue(continued["schedule_extended"])
            self.assertEqual([row["epoch"] for row in continued["history"]], [1, 2])
            self.assertEqual(continued["training_config"]["epochs"], 2)

    def test_schedule_extension_rejects_other_training_config_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            output = Path(temp) / "output"
            self.make_dataset(root)
            run_training(
                root, output, epochs=1, batch_size=1, gradient_accumulation_steps=1,
                device_name="cpu", dataset_provenance="Synthetic test fixture with explicit provenance.",
                model=self.small_model(),
            )
            with self.assertRaisesRegex(ValueError, "may change only the total epoch budget"):
                run_training(
                    root, output, epochs=2, batch_size=1, gradient_accumulation_steps=1,
                    learning_rate=3e-4, device_name="cpu",
                    dataset_provenance="Synthetic test fixture with explicit provenance.",
                    resume=output / "last_training_state.pt", extend_schedule=True,
                    model=self.small_model(),
                )

    def test_resume_rejects_changed_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            output = Path(temp) / "output"
            self.make_dataset(root)
            run_training(
                root, output, epochs=1, device_name="cpu",
                dataset_provenance="Synthetic test fixture with explicit provenance.",
                model=self.small_model(),
            )
            self.write_image(root / "train" / "train-c.png", 103)
            with self.assertRaisesRegex(ValueError, "exact same audited dataset"):
                run_training(
                    root, output, epochs=1, device_name="cpu",
                    dataset_provenance="Synthetic test fixture with explicit provenance.",
                    resume=output / "last_training_state.pt", model=self.small_model(),
                )

    def test_independent_paired_evaluator_emits_current_astra_android_abi_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset"
            output = root / "output"
            self.make_dataset(dataset)
            provenance = "Synthetic benchmark fixture with explicit provenance and rights."
            run_training(
                dataset, output, epochs=1, batch_size=1, device_name="cpu",
                dataset_provenance=provenance, model=self.small_model(),
            )
            hr, lr = self.make_benchmark_pairs(root)
            report = evaluate(
                output / "best.pt", hr, lr, provenance, output / "benchmark.json",
                device_name="cpu", model=self.small_model(),
            )
            self.assertEqual(report["model"], "PULSEAstraSpatialReconstructionNet-x2")
            self.assertEqual(report["model_architecture_version"], 6)
            self.assertEqual(report["inference_abi"], "PULSE_ANDROID_X2_TILE_64X64")
            self.assertEqual(report["images_evaluated"], 2)
            self.assertTrue((output / "benchmark.json").is_file())

    def test_v4_v5_comparator_accepts_different_architectures_with_same_abi(self):
        names = ("scene-a.png", "scene-b.png")

        def quality(model_name: str, architecture_version: int, psnr: float):
            rows = [
                {
                    "image": name,
                    "pulse_psnr_db": psnr,
                    "bicubic_psnr_db": psnr - 1.0,
                    "gain_db": 1.0,
                    "pulse_ssim": 0.9,
                    "bicubic_ssim": 0.8,
                    "ssim_gain": 0.1,
                }
                for name in names
            ]
            return {
                "model": model_name,
                "model_architecture_version": architecture_version,
                "scale_factor": 2,
                "checkpoint_sha256": "a" * 64,
                "dataset_provenance": "LUCID held-out CC0 benchmark revision X",
                "benchmark_pairs_sha256": "c" * 64,
                "inference_abi": "PULSE_ANDROID_X2_TILE_64X64",
                "tile_size": 64,
                "images_evaluated": 2,
                "pulse_global_psnr_db": psnr,
                "pulse_mean_ssim": 0.9,
                "per_image": rows,
            }

        runtime = {
            "device": "cpu",
            "torch_version": "2.10.0",
            "amp_enabled": False,
            "amp_dtype": "fp32",
            "effective_batch_size": 1,
            "num_workers": 0,
            "prefetch_factor": None,
            "gradient_checkpointing": False,
            "dataset_audit_sha256": "b" * 64,
            "train_content_sha256": "d" * 64,
            "validation_content_sha256": "e" * 64,
            "history": [{"training_samples_per_second": 10.0}],
        }
        report = compare_v4_v5(
            quality("PULSEReconstructionNet-x2", 4, 30.0),
            quality("PULSEAstraSpatialReconstructionNet-x2", 6, 30.1),
            runtime,
            runtime,
        )
        self.assertAlmostEqual(report["quality"]["psnr_gain_db"], 0.1)
        self.assertFalse(report["quality"]["twenty_x_quality_target_reached"])

    def test_large_lucid_folder_uses_bounded_shuffle_not_per_tile_priority_arrays(self):
        generator = torch.Generator().manual_seed(7)
        sampler = build_astra_spatial_sampler(
            10,
            index_db=None,
            database_path=Path("unused.sqlite"),
            dataset_fingerprint=None,
            patches_per_image=1,
            replay_fraction=0.1,
            warmup_epochs=2,
            ema_decay=0.9,
            shuffle_buffer_size=4,
            seed=7,
            generator=generator,
            large_corpus_threshold=5,
        )
        self.assertIsInstance(sampler, BoundedShuffleSampler)
        sampler.set_epoch(1)
        draws = list(sampler)
        self.assertEqual(sorted(draws), list(range(10)))
        self.assertEqual(len(draws), 10)
        self.assertEqual(sampler.config["strategy"], "bounded_shuffle_v1")

    def test_small_lucid_folder_keeps_active_learning_replay(self):
        sampler = build_astra_spatial_sampler(
            10,
            index_db=None,
            database_path=Path("unused.sqlite"),
            dataset_fingerprint=None,
            patches_per_image=1,
            replay_fraction=0.1,
            warmup_epochs=2,
            ema_decay=0.9,
            shuffle_buffer_size=4,
            seed=7,
            generator=torch.Generator().manual_seed(7),
            large_corpus_threshold=10,
        )
        self.assertIsInstance(sampler, ActiveLearningReplaySampler)

    def test_sqlite_dataset_uses_disk_backed_adaptive_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            sampler = build_astra_spatial_sampler(
                10,
                index_db=Path(temp) / "index.sqlite",
                database_path=Path(temp) / "difficulty.sqlite",
                dataset_fingerprint="a" * 64,
                patches_per_image=1,
                replay_fraction=0.1,
                warmup_epochs=2,
                ema_decay=0.9,
                shuffle_buffer_size=4,
                seed=7,
                generator=torch.Generator().manual_seed(7),
            )
            self.assertIsInstance(sampler, SQLiteAdaptiveReplaySampler)
            sampler.close()

    def test_sqlite_sampler_requires_an_audited_index_fingerprint(self):
        with self.assertRaisesRegex(ValueError, "index fingerprint"):
            build_astra_spatial_sampler(
                10,
                index_db=Path("index.sqlite"),
                database_path=Path("difficulty.sqlite"),
                dataset_fingerprint=None,
                patches_per_image=1,
                replay_fraction=0.1,
                warmup_epochs=2,
                ema_decay=0.9,
                shuffle_buffer_size=4,
                seed=7,
                generator=torch.Generator().manual_seed(7),
            )

    def test_loss_profile_and_provenance_are_validated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            self.make_dataset(root)
            with self.assertRaises(ValueError):
                run_training(
                    root,
                    Path(temp) / "output",
                    epochs=1,
                    loss_profile="unknown",
                    device_name="cpu",
                    dataset_provenance="valid provenance string",
                    model=self.small_model(),
                )


if __name__ == "__main__":
    unittest.main()
