"""End-to-end CPU smoke test for the SQLite-backed PULSE SR trainer."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from build_streaming_index import build_index


class StreamingTrainingIntegrationTests(unittest.TestCase):
    def test_streaming_index_runs_a_cpu_epoch_and_keeps_counts_distinct(self):
        with tempfile.TemporaryDirectory(prefix="pulse-streaming-train-") as temp:
            root = Path(temp)
            data_root = root / "corpus"
            (data_root / "train").mkdir(parents=True)
            (data_root / "val").mkdir(parents=True)

            Image.new("RGB", (160, 160), (30, 70, 110)).save(data_root / "train" / "tile-a.png")
            Image.new("RGB", (160, 160), (100, 140, 180)).save(data_root / "train" / "tile-b.png")
            Image.new("RGB", (160, 160), (190, 150, 90)).save(data_root / "val" / "validation.png")

            sidecar = data_root / "sources.jsonl"
            rows = [
                {
                    "split": "train",
                    "path": "tile-a.png",
                    "source_id": "original-photo-001",
                    "source_url": "https://example.org/original-photo-001",
                    "license": "CC0-1.0",
                },
                {
                    "split": "train",
                    "path": "tile-b.png",
                    "source_id": "original-photo-001",
                    "source_url": "https://example.org/original-photo-001",
                    "license": "CC0-1.0",
                },
                {
                    "split": "val",
                    "path": "validation.png",
                    "source_id": "validation-photo-001",
                    "source_url": "https://example.org/validation-photo-001",
                    "license": "CC0-1.0",
                },
            ]
            sidecar.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            index_path = root / "corpus.sqlite"
            index_report = build_index(data_root, index_path, sidecar)
            self.assertEqual(index_report["train_images"], 2)
            self.assertEqual(index_report["unique_original_source_groups"], 2)

            output = root / "artifacts"
            trainer = Path(__file__).with_name("train_pulse_sr.py")
            command = [
                sys.executable,
                str(trainer),
                "--data", str(data_root),
                "--index-db", str(index_path),
                "--output", str(output),
                "--epochs", "1",
                "--batch-size", "2",
                "--gradient-accumulation-steps", "1",
                "--patches-per-image", "2",
                "--shuffle-buffer-size", "2",
                "--num-workers", "0",
                "--device", "cpu",
                "--dataset-provenance",
                "SQLite source registry with CC0-1.0 per-image rights metadata.",
            ]
            result = subprocess.run(
                command,
                cwd=Path(__file__).parent,
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertTrue((output / "best.pt").is_file(), result.stdout + result.stderr)
            metrics = json.loads((output / "training_metrics.json").read_text(encoding="utf-8"))

            self.assertEqual(metrics["train_sample_unit"], "SOURCE_IMAGE_RANDOM_PATCH")
            self.assertEqual(metrics["train_source_images_used"], 1)
            self.assertEqual(metrics["train_index_tiles_used"], 2)
            self.assertEqual(metrics["train_images_used"], 4)
            self.assertEqual(metrics["training_tiles_per_epoch"], 4)
            self.assertEqual(metrics["patches_per_image"], 2)
            self.assertEqual(metrics["epochs"], 1)
            self.assertEqual(metrics["sampling_strategy"], "bounded_shuffle_v1")
            self.assertEqual(metrics["train_license_counts"], {"CC0-1.0": 2})
            self.assertTrue(metrics["source_group_split_verified"])
            self.assertGreater(metrics["history"][0]["training_samples_per_second"], 0)


if __name__ == "__main__":
    unittest.main()
