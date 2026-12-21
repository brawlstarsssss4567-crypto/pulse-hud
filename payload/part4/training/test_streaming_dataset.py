"""Tests for the SQLite streaming corpus and bounded shuffle sampler."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader

from build_streaming_index import build_index
from streaming_dataset import BoundedShuffleSampler, SQLiteImagePatchDataset, audit_streaming_index


class _WorkerProbeDataset(SQLiteImagePatchDataset):
    """Expose the worker and SQLite connection PIDs for multiprocessing tests."""

    def __getitem__(self, index: int):
        patch, sample_index = super().__getitem__(index)
        connection_pid = self._connection_pid
        query_only = int(self._db().execute("PRAGMA query_only").fetchone()[0])
        return patch, sample_index, os.getpid(), connection_pid or -1, query_only


class StreamingDatasetTests(unittest.TestCase):
    def _corpus(self, root: Path, *, cross_split_source: bool = False):
        (root / "train").mkdir()
        (root / "val").mkdir()
        Image.new("RGB", (192, 160), (10, 20, 30)).save(root / "train" / "a.png")
        Image.new("RGB", (192, 160), (40, 50, 60)).save(root / "train" / "b.png")
        Image.new("RGB", (192, 160), (70, 80, 90)).save(root / "val" / "c.png")
        records = [
            {"split": "train", "path": "a.png", "source_id": "photo-a", "source_url": "https://example.org/a", "license": "CC0-1.0"},
            {"split": "train", "path": "b.png", "source_id": "photo-b", "source_url": "https://example.org/b", "license": "CC0-1.0"},
            {"split": "val", "path": "c.png", "source_id": "photo-a" if cross_split_source else "photo-c", "source_url": "https://example.org/c", "license": "CC0-1.0"},
        ]
        sidecar = root / "sources.jsonl"
        sidecar.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
        return sidecar

    def test_build_index_and_random_patch_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sidecar = self._corpus(root)
            index = root / "index.sqlite"
            report = build_index(root, index, sidecar)
            self.assertEqual(report["train_images"], 2)
            self.assertEqual(report["validation_images"], 1)
            audit = audit_streaming_index(index)
            self.assertEqual(audit["train_images"], 2)
            dataset = SQLiteImagePatchDataset(root, index, "train", patches_per_image=3, return_index=True)
            self.assertEqual(len(dataset), 6)
            patch, sample_index = dataset[4]
            self.assertEqual(tuple(patch.shape), (3, 128, 128))
            self.assertEqual(sample_index, 4)
            validation = SQLiteImagePatchDataset(root, index, "val")
            self.assertEqual(tuple(validation[0].shape), (3, 128, 128))

    def test_audit_rechecks_source_split_isolation_from_image_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sidecar = self._corpus(root)
            index = root / "index.sqlite"
            build_index(root, index, sidecar)

            # Simulate post-build corruption: make a validation row reuse a
            # training source ID without changing the source registry.
            with sqlite3.connect(index) as connection:
                connection.execute(
                    "UPDATE images SET source_id=? WHERE split='val' AND relative_path='c.png'",
                    ("photo-a",),
                )

            with self.assertRaisesRegex(RuntimeError, "source-group overlap"):
                audit_streaming_index(index)

    def test_spawn_workers_use_independent_read_only_sqlite_connections(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sidecar = self._corpus(root)
            index = root / "index.sqlite"
            build_index(root, index, sidecar)

            dataset = _WorkerProbeDataset(
                root, index, "train", patches_per_image=4, return_index=True
            )
            loader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=2,
                multiprocessing_context="spawn",
                persistent_workers=False,
            )
            observed_indices = []
            worker_connections = set()
            query_only_values = set()

            for _, sample_indices, worker_pids, connection_pids, query_only in loader:
                observed_indices.append(int(sample_indices.item()))
                worker_pid = int(worker_pids.item())
                connection_pid = int(connection_pids.item())
                worker_connections.add((worker_pid, connection_pid))
                query_only_values.add(int(query_only.item()))

            dataset.close()
            self.assertEqual(observed_indices, list(range(len(dataset))))
            self.assertEqual(len({worker for worker, _ in worker_connections}), 2)
            self.assertTrue(all(worker == connection for worker, connection in worker_connections))
            self.assertEqual(query_only_values, {1})

    def test_source_id_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sidecar = self._corpus(root, cross_split_source=True)
            with self.assertRaisesRegex(RuntimeError, "Source-group leakage"):
                build_index(root, root / "index.sqlite", sidecar)

    def test_exact_pixel_duplicate_is_removed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sidecar = self._corpus(root)
            Image.open(root / "train" / "a.png").save(root / "train" / "duplicate.bmp")
            records = sidecar.read_text(encoding="utf-8")
            extra = {"split": "train", "path": "duplicate.bmp", "source_id": "photo-a", "source_url": "https://example.org/a", "license": "CC0-1.0"}
            sidecar.write_text(records + json.dumps(extra) + "\n", encoding="utf-8")
            report = build_index(root, root / "index.sqlite", sidecar)
            self.assertEqual(report["train_images"], 2)
            self.assertEqual(report["duplicate_images_removed"], 1)

    def test_missing_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sidecar = self._corpus(root)
            records = [line for line in sidecar.read_text(encoding="utf-8").splitlines() if '"b.png"' not in line]
            sidecar.write_text("\n".join(records) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Provenance coverage mismatch"):
                build_index(root, root / "index.sqlite", sidecar)

    def test_interrupted_initial_build_can_resume_idempotently(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sidecar = self._corpus(root)
            missing = root / "train" / "later.png"
            records = sidecar.read_text(encoding="utf-8")
            extra = {"split": "train", "path": "later.png", "source_id": "photo-later",
                     "source_url": "https://example.org/later", "license": "CC0-1.0"}
            sidecar.write_text(records + json.dumps(extra) + "\n", encoding="utf-8")
            index = root / "index.sqlite"
            with self.assertRaisesRegex(RuntimeError, "no corresponding image"):
                build_index(root, index, sidecar)
            self.assertTrue(index.is_file())
            Image.new("RGB", (192, 160), (150, 160, 170)).save(missing)
            report = build_index(root, index, sidecar, append=True)
            self.assertEqual(report["train_images"], 3)
            self.assertEqual(report["validation_images"], 1)
            self.assertEqual(report["new_images_indexed"], 4)

    def test_source_id_rejects_conflicting_license_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sidecar = self._corpus(root)
            records = sidecar.read_text(encoding="utf-8")
            conflicting = {"split": "train", "path": "b.png", "source_id": "photo-a",
                           "source_url": "https://another.example.org/a", "license": "CC0-1.0"}
            sidecar.write_text(records + json.dumps(conflicting) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Conflicting source rights metadata"):
                build_index(root, root / "index.sqlite", sidecar)

    def test_source_group_count_is_distinct_from_multiple_tiles(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "train").mkdir()
            (root / "val").mkdir()
            for filename, color in (("a.png", (10, 20, 30)), ("b.png", (20, 30, 40))):
                Image.new("RGB", (192, 160), color).save(root / "train" / filename)
            Image.new("RGB", (192, 160), (70, 80, 90)).save(root / "val" / "c.png")
            sidecar = root / "sources.jsonl"
            rows = [
                {"split": "train", "path": "a.png", "source_id": "one-photo", "source_url": "https://example.org/1", "license": "CC0-1.0"},
                {"split": "train", "path": "b.png", "source_id": "one-photo", "source_url": "https://example.org/1", "license": "CC0-1.0"},
                {"split": "val", "path": "c.png", "source_id": "validation-photo", "source_url": "https://example.org/2", "license": "CC0-1.0"},
            ]
            sidecar.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            index = root / "index.sqlite"
            build_index(root, index, sidecar)
            dataset = SQLiteImagePatchDataset(root, index, "train", patches_per_image=4)
            self.assertEqual(dataset.image_count, 2)
            self.assertEqual(dataset.source_group_count, 1)
            self.assertEqual(len(dataset), 8)

    def test_append_adds_new_rows_and_records_parent_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sidecar = self._corpus(root)
            index = root / "index.sqlite"
            first = build_index(root, index, sidecar)
            new_image = Image.new("RGB", (192, 160), (120, 130, 140))
            new_image.save(root / "train" / "new.png")
            extra = root / "new-batch.jsonl"
            extra.write_text(json.dumps({
                "split": "train", "path": "new.png", "source_id": "photo-new",
                "source_url": "https://example.org/new", "license": "CC0-1.0"
            }) + "\n", encoding="utf-8")
            second = build_index(root, index, extra, append=True)
            self.assertEqual(second["train_images"], 3)
            self.assertEqual(second["parent_index_fingerprint"], first["index_fingerprint"])
            self.assertNotEqual(second["index_fingerprint"], first["index_fingerprint"])

    def test_bounded_sampler_covers_dataset_without_duplicates(self):
        sampler = BoundedShuffleSampler(10000, buffer_size=127, seed=3)
        sampler.set_epoch(1)
        values = list(sampler)
        self.assertEqual(len(values), 10000)
        self.assertEqual(len(set(values)), 10000)
        self.assertEqual(set(values), set(range(10000)))
        self.assertEqual(sampler.last_epoch_stats["shuffle_buffer_size"], 127)

    def test_bounded_sampler_is_deterministic_and_checkpointable(self):
        first = BoundedShuffleSampler(1000, buffer_size=31, seed=9)
        first.set_epoch(2)
        expected = list(first)
        restored = BoundedShuffleSampler(1000, buffer_size=31, seed=9)
        restored.load_state_dict(first.state_dict())
        self.assertEqual(list(restored), expected)


if __name__ == "__main__":
    unittest.main()
