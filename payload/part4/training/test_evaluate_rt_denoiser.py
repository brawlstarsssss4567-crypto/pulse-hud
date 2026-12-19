"""Independent test evaluator tests for PULSE RTX Neural Denoiser."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from evaluate_rt_denoiser import evaluate_checkpoint, ssim_per_image
from recursive_learning import read_experiment_ledger
from neural_denoiser import PULSENeuralDenoiser


class RTDenoiserEvaluatorTests(unittest.TestCase):
    def create_dataset(self, root: Path) -> None:
        scenes = []
        for split_index, split in enumerate(("train", "validation", "test")):
            scene_id = f"scene-{split}"
            relative = f"{split}/{scene_id}/tile.npz"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                noisy_color=np.full((64, 64, 3), 0.20 + 0.05 * split_index, dtype=np.float32),
                clean_color=np.full((64, 64, 3), 0.50, dtype=np.float32),
                linear_depth=np.full((64, 64, 1), 0.40 + 0.05 * split_index, dtype=np.float32),
                view_normals=np.broadcast_to(
                    np.array([0.0, 0.0, 1.0], dtype=np.float32), (64, 64, 3)
                ).copy(),
                diffuse_albedo=np.full((64, 64, 3), 0.5 + 0.05 * split_index, dtype=np.float32),
            )
            tile_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            scenes.append({
                "scene_id": scene_id,
                "source_group_id": f"source-{scene_id}",
                "split": split,
                "source_sha256": hashlib.sha256(scene_id.encode()).hexdigest(),
                "source_url": f"https://example.org/{scene_id}",
                "attribution": "Example creator",
                "license": "CC0-1.0",
                "commercial_use_allowed": True,
                "training_use_confirmed": True,
                "render_engine": "Blender Cycles",
                "render_engine_version": "4.x",
                "clean_reference_method": "128 spp",
                "noisy_spp": 4,
                "reference_spp": 128,
                "tiles": [{"tile_id": "tile-000001", "file": relative, "sha256": tile_hash}],
            })
        manifest = {
            "schema_version": 1,
            "pipeline": "PULSE_RTX_NEURAL_DENOISE",
            "tile_size": 64,
            "radiance_encoding": "linear_rgb_float32",
            "radiance_peak": 1.0,
            "depth_far": 100.0,
            "guide_order": [
                "noisy_color.rgb", "linear_depth.r", "view_normals.xyz", "diffuse_albedo.rgb"
            ],
            "scenes": scenes,
        }
        (root / "rt_denoise_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_ssim_identity_is_one(self):
        image = torch.rand(2, 3, 64, 64)
        score = ssim_per_image(image, image)
        self.assertTrue(torch.allclose(score, torch.ones_like(score), atol=1e-6))

    def test_evaluator_opens_only_test_split_and_never_promotes_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.create_dataset(root)
            output = root / "metrics" / "test.json"
            checkpoint = root / "best.pt"
            torch.save(PULSENeuralDenoiser().state_dict(), checkpoint)
            result = evaluate_checkpoint(
                root, checkpoint, batch_size=1, device_name="cpu", output_path=output
            )
            self.assertEqual(result["benchmark_split"], "test")
            self.assertTrue(result["independent_benchmark"])
            self.assertEqual(result["scenes_evaluated"], 1)
            self.assertEqual(result["tiles_evaluated"], 1)
            self.assertEqual(result["promotion_status"], "NOT_PROMOTABLE_MISSING_LPIPS_AND_ANDROID_BENCHMARK")
            self.assertEqual(result["lpips_status"], "NOT_MEASURED")
            self.assertEqual(result["android_latency_status"], "NOT_MEASURED")
            self.assertTrue(output.is_file())
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["checkpoint_sha256"], result["checkpoint_sha256"])
            self.assertTrue(result["experiment_id"].startswith("pulse-rtx-neural-test-v1-"))
            ledger_path = checkpoint.parent / "experiment_ledger.jsonl"
            records = read_experiment_ledger(ledger_path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["track"], "rtx_neural_denoise")
            self.assertEqual(records[0]["gate"]["status"], "NOT_PROMOTABLE_MISSING_LPIPS_AND_ANDROID_BENCHMARK")
            # Re-evaluating the same frozen checkpoint and test manifest is idempotent.
            repeated = evaluate_checkpoint(
                root, checkpoint, batch_size=1, device_name="cpu", output_path=output
            )
            self.assertEqual(repeated["experiment_id"], result["experiment_id"])
            self.assertEqual(len(read_experiment_ledger(ledger_path)), 1)


if __name__ == "__main__":
    unittest.main()
