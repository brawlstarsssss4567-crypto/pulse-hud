"""Provenance, split isolation and NPZ tile tests for RTX Neural data."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit_rt_denoise_dataset import audit_rt_denoise_dataset


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(path.read_bytes())
    return hasher.hexdigest()


class RTDenoiseDatasetAuditTests(unittest.TestCase):
    def write_tile(
        self, root: Path, relative: str, *, bad_shape: bool = False, level: float = 0.30,
        identical_pair: bool = False,
    ) -> str:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        size = 32 if bad_shape else 64
        np.savez_compressed(
            path,
            noisy_color=np.full((size, size, 3), level, dtype=np.float32),
            clean_color=np.full(
                (64, 64, 3),
                level if identical_pair else min(level + 0.05, 0.95),
                dtype=np.float32,
            ),
            linear_depth=np.full((64, 64, 1), min(level + 0.20, 0.95), dtype=np.float32),
            view_normals=np.broadcast_to(
                np.array([0.0, 0.0, 1.0], dtype=np.float32), (64, 64, 3)
            ).copy(),
            diffuse_albedo=np.full((64, 64, 3), min(level + 0.30, 0.95), dtype=np.float32),
        )
        return digest(path)

    def make_scene(self, root: Path, scene_id: str, split: str, offset: int) -> dict:
        relative = f"{split}/{scene_id}/tile-0001.npz"
        tile_hash = self.write_tile(root, relative, level=0.25 + 0.05 * offset)
        return {
            "scene_id": scene_id,
            "source_group_id": f"source-{scene_id}",
            "split": split,
            "source_sha256": hashlib.sha256(f"scene-source-{offset}".encode()).hexdigest(),
            "source_url": f"https://example.org/{scene_id}",
            "attribution": f"Example attribution {scene_id}",
            "license": "CC0-1.0",
            "commercial_use_allowed": True,
            "training_use_confirmed": True,
            "render_engine": "Blender Cycles",
            "render_engine_version": "4.x",
            "clean_reference_method": "1024 spp reference render",
            "noisy_spp": 4,
            "reference_spp": 1024,
            "tiles": [{"tile_id": "tile-0001", "file": relative, "sha256": tile_hash}],
        }

    def write_manifest(self, root: Path, scenes: list[dict]) -> None:
        payload = {
            "schema_version": 1,
            "pipeline": "PULSE_RTX_NEURAL_DENOISE",
            "tile_size": 64,
            "radiance_encoding": "linear_rgb_float32",
            "radiance_peak": 16.0,
            "depth_far": 1000.0,
            "guide_order": [
                "noisy_color.rgb", "linear_depth.r", "view_normals.xyz", "diffuse_albedo.rgb"
            ],
            "scenes": scenes,
        }
        (root / "rt_denoise_manifest.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def make_dataset(self, root: Path) -> list[dict]:
        scenes = [
            self.make_scene(root, "scene-train", "train", 1),
            self.make_scene(root, "scene-validation", "validation", 2),
            self.make_scene(root, "scene-test", "test", 3),
        ]
        self.write_manifest(root, scenes)
        return scenes

    def test_accepts_paired_hdr_tiles_and_reports_all_three_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_dataset(root)
            result = audit_rt_denoise_dataset(root)
            self.assertEqual(result["train_tiles"], 1)
            self.assertEqual(result["validation_tiles"], 1)
            self.assertEqual(result["test_tiles"], 1)
            self.assertEqual(result["source_group_split_leakage"], 0)
            self.assertTrue(result["independent_test_available"])
            self.assertEqual(result["radiance_peak"], 16.0)
            self.assertGreater(result["noisy_clean_pair_delta_mae_min"], 1e-8)
            self.assertGreater(result["noisy_clean_pair_delta_mae_mean"], 1e-8)

    def test_rejects_identical_noisy_and_clean_radiance_pairs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scenes = self.make_dataset(root)
            relative = scenes[0]["tiles"][0]["file"]
            scenes[0]["tiles"][0]["sha256"] = self.write_tile(
                root, relative, level=0.30, identical_pair=True
            )
            self.write_manifest(root, scenes)
            with self.assertRaisesRegex(RuntimeError, "identical or too close"):
                audit_rt_denoise_dataset(root)

    def test_rejects_source_group_leakage_between_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scenes = self.make_dataset(root)
            scenes[1]["source_group_id"] = scenes[0]["source_group_id"]
            self.write_manifest(root, scenes)
            with self.assertRaisesRegex(RuntimeError, "source_group_id crosses"):
                audit_rt_denoise_dataset(root)

    def test_rejects_unconfirmed_training_and_commercial_rights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scenes = self.make_dataset(root)
            scenes[0]["training_use_confirmed"] = False
            self.write_manifest(root, scenes)
            with self.assertRaisesRegex(RuntimeError, "ML training permission"):
                audit_rt_denoise_dataset(root)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scenes = self.make_dataset(root)
            scenes[0]["commercial_use_allowed"] = False
            self.write_manifest(root, scenes)
            with self.assertRaisesRegex(RuntimeError, "commercial-use permission"):
                audit_rt_denoise_dataset(root)

    def test_rejects_file_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scenes = self.make_dataset(root)
            path = root / scenes[0]["tiles"][0]["file"]
            with path.open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(RuntimeError, "Tile hash mismatch"):
                audit_rt_denoise_dataset(root)

    def test_rejects_incorrect_tile_shape_and_missing_test_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scenes = self.make_dataset(root)
            relative = scenes[0]["tiles"][0]["file"]
            scenes[0]["tiles"][0]["sha256"] = self.write_tile(root, relative, bad_shape=True)
            self.write_manifest(root, scenes)
            with self.assertRaisesRegex(RuntimeError, "has shape"):
                audit_rt_denoise_dataset(root)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scenes = [
                self.make_scene(root, "scene-train", "train", 1),
                self.make_scene(root, "scene-validation", "validation", 2),
            ]
            self.write_manifest(root, scenes)
            with self.assertRaisesRegex(RuntimeError, "all contain tiles"):
                audit_rt_denoise_dataset(root)


if __name__ == "__main__":
    unittest.main()
