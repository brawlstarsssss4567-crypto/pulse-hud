"""SQLite-backed, bounded-memory dataset access for very large PULSE image corpora."""
from __future__ import annotations

import hashlib
from contextlib import closing
import json
import os
import random
import re
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

SCHEMA_VERSION = 2
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def connect_index(path: Path, *, readonly: bool = True) -> sqlite3.Connection:
    path = Path(path).resolve()
    if readonly:
        uri = path.as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=60)
        connection.execute("PRAGMA query_only=ON")
    else:
        connection = sqlite3.connect(path, timeout=60)
    connection.row_factory = sqlite3.Row
    return connection


def audit_streaming_index(index_path: Path) -> dict[str, object]:
    """Read counts and fingerprints without materializing corpus paths in memory."""
    with closing(connect_index(index_path)) as connection:
        meta = {row["key"]: row["value"] for row in connection.execute("SELECT key, value FROM corpus_meta")}
        if int(meta.get("schema_version", -1)) != SCHEMA_VERSION:
            raise RuntimeError("Unsupported streaming corpus index schema.")
        if not re.fullmatch(r"[a-f0-9]{64}", meta.get("index_fingerprint", "")):
            raise RuntimeError("Streaming index is incomplete or has no finalized fingerprint.")
        pending = int(connection.execute(
            "SELECT COUNT(*) FROM source_files WHERE processed=0"
        ).fetchone()[0])
        if pending:
            raise RuntimeError(f"Streaming index has {pending} unprocessed provenance records.")
        counts = {
            split: int(connection.execute("SELECT COUNT(*) FROM images WHERE split=?", (split,)).fetchone()[0])
            for split in ("train", "val", "test")
        }
        license_counts = {}
        source_counts = {}
        for split in ("train", "val", "test"):
            license_counts[split] = {
                str(row["license"]): int(row["count"])
                for row in connection.execute(
                    "SELECT license, COUNT(*) AS count FROM images WHERE split=? GROUP BY license",
                    (split,),
                )
            }
            source_counts[split] = int(
                connection.execute(
                    "SELECT COUNT(DISTINCT source_id) FROM images WHERE split=?", (split,)
                ).fetchone()[0]
            )
        total_original_source_groups = int(connection.execute(
            "SELECT COUNT(DISTINCT source_id) FROM images"
        ).fetchone()[0])
        # Re-check split isolation from the indexed image rows themselves. The
        # source registry is a build-time guard; this audit must also catch later
        # corruption or manual edits to the image table. These grouped queries
        # stream through the source/pixel indexes and do not load IDs into Python.
        exact_content_overlap = connection.execute(
            """SELECT 1 FROM images
               GROUP BY pixel_sha256
               HAVING MIN(split) <> MAX(split)
               LIMIT 1"""
        ).fetchone() is not None
        source_group_overlap = connection.execute(
            """SELECT 1 FROM images
               GROUP BY source_id
               HAVING MIN(split) <> MAX(split)
               LIMIT 1"""
        ).fetchone() is not None
        if exact_content_overlap:
            raise RuntimeError("Streaming index contains exact pixel content across splits.")
        if source_group_overlap:
            raise RuntimeError("Streaming index contains source-group overlap across splits.")

        fingerprints = {}
        for split in ("train", "val", "test"):
            value = meta.get(f"{split}_content_sha256")
            fingerprints[split] = value or hashlib.sha256(b"").hexdigest()
    if counts["train"] < 1 or counts["val"] < 1:
        raise RuntimeError("Streaming corpus requires non-empty train and validation splits.")
    return {
        "schema_version": SCHEMA_VERSION,
        "train_images": counts["train"],
        "validation_images": counts["val"],
        "test_images": counts["test"],
        "train_content_sha256": fingerprints["train"],
        "validation_content_sha256": fingerprints["val"],
        "test_content_sha256": fingerprints["test"],
        "dataset_provenance": "SQLite streaming index; per-image source, rights and decoded-pixel SHA-256 audited.",
        "exact_content_overlap": int(exact_content_overlap),
        "source_group_overlap": int(source_group_overlap),
        "source_group_validation": "source IDs are enforced as split-exclusive during index creation",
        "streaming_index_schema": SCHEMA_VERSION,
        "index_fingerprint": meta.get("index_fingerprint", ""),
        "parent_index_fingerprint": meta.get("parent_index_fingerprint", ""),
        "train_sample_unit": "SOURCE_IMAGE_RANDOM_PATCH",
        "train_license_counts": license_counts["train"],
        "validation_license_counts": license_counts["val"],
        "test_license_counts": license_counts["test"],
        "train_source_groups": source_counts["train"],
        "validation_source_groups": source_counts["val"],
        "test_source_groups": source_counts["test"],
        "total_original_source_groups": total_original_source_groups,
        "target_original_source_groups": 13_000_000,
        "source_group_split_verified": True,
    }


class SQLiteImagePatchDataset(Dataset):
    """Random-crop image dataset with O(1) resident path metadata and per-worker SQLite handles."""

    def __init__(
        self,
        data_root: Path,
        index_path: Path,
        split: str,
        *,
        patch_size: int = 128,
        patches_per_image: int = 1,
        max_images: int = 0,
        return_index: bool = False,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        if patch_size < 128 or patches_per_image < 1 or max_images < 0:
            raise ValueError("patch_size and patches_per_image must be positive; max_images cannot be negative")
        self.data_root = Path(data_root).resolve()
        self.index_path = Path(index_path).resolve()
        self.split = split
        self.patch_size = int(patch_size)
        self.patches_per_image = int(patches_per_image if split == "train" else 1)
        self.return_index = bool(return_index)
        self.training = split == "train"
        self._connection: sqlite3.Connection | None = None
        self._connection_pid: int | None = None
        with closing(connect_index(self.index_path)) as connection:
            count = int(connection.execute("SELECT COUNT(*) FROM images WHERE split=?", (split,)).fetchone()[0])
            self.image_count = min(count, max_images) if max_images else count
        if self.image_count < 1:
            raise RuntimeError(f"No indexed images available for split {split!r}")
        with closing(connect_index(self.index_path)) as connection:
            self.source_group_count = int(connection.execute(
                "SELECT COUNT(DISTINCT source_id) FROM images WHERE split=? AND ordinal < ?",
                (split, self.image_count),
            ).fetchone()[0])
        if self.source_group_count < 1:
            raise RuntimeError(f"No original source groups are available for split {split!r}")
        self.sample_count = self.image_count * self.patches_per_image

    def __len__(self) -> int:
        return self.sample_count

    def _db(self) -> sqlite3.Connection:
        pid = os.getpid()
        if self._connection is None or self._connection_pid != pid:
            if self._connection is not None:
                self._connection.close()
            self._connection = connect_index(self.index_path)
            self._connection_pid = pid
        return self._connection

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_connection"] = None
        state["_connection_pid"] = None
        return state

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
            self._connection_pid = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __getitem__(self, index: int):
        if index < 0 or index >= self.sample_count:
            raise IndexError(index)
        image_ordinal = index // self.patches_per_image
        row = self._db().execute(
            "SELECT relative_path, width, height FROM images WHERE split=? AND ordinal=?",
            (self.split, image_ordinal),
        ).fetchone()
        if row is None:
            raise RuntimeError(f"Streaming index is missing {self.split} ordinal {image_ordinal}")
        image_path = self.data_root / self.split / row["relative_path"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            max_x = image.width - self.patch_size
            max_y = image.height - self.patch_size
            if max_x < 0 or max_y < 0:
                raise RuntimeError(f"Indexed image became smaller than patch size: {image_path}")
            if self.training:
                left = random.randint(0, max_x) if max_x else 0
                top = random.randint(0, max_y) if max_y else 0
            else:
                left, top = max_x // 2, max_y // 2
            patch = image.crop((left, top, left + self.patch_size, top + self.patch_size))
            if self.training and random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if self.training and random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if self.training and random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.ROTATE_90)
            array = np.asarray(patch, dtype=np.float32).copy() / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return (tensor, index) if self.return_index else tensor


class BoundedShuffleSampler(Sampler[int]):
    """Shuffle a sequential corpus through a bounded replacement buffer (O(buffer), not O(dataset))."""

    STATE_SCHEMA_VERSION = 1

    def __init__(self, dataset_size: int, *, buffer_size: int = 65536, seed: int = 20261220) -> None:
        if dataset_size < 1 or buffer_size < 1:
            raise ValueError("dataset_size and buffer_size must be positive")
        self.dataset_size = int(dataset_size)
        self.buffer_size = min(int(buffer_size), self.dataset_size)
        self.seed = int(seed)
        self.current_epoch = 0
        self.last_epoch_stats: dict[str, int | str] = {}

    @property
    def config(self) -> dict[str, int | str]:
        return {"strategy": "bounded_shuffle_v1", "buffer_size": self.buffer_size, "seed": self.seed}

    def set_epoch(self, epoch: int) -> None:
        if epoch < 1:
            raise ValueError("epoch must be positive")
        self.current_epoch = int(epoch)

    def __len__(self) -> int:
        return self.dataset_size

    def __iter__(self):
        rng = random.Random(self.seed + self.current_epoch)
        initial = min(self.buffer_size, self.dataset_size)
        buffer = list(range(initial))
        for next_index in range(initial, self.dataset_size):
            slot = rng.randrange(len(buffer))
            yield buffer[slot]
            buffer[slot] = next_index
        rng.shuffle(buffer)
        yield from buffer
        self.last_epoch_stats = {
            "epoch": self.current_epoch,
            "dataset_size": self.dataset_size,
            "draw_count": self.dataset_size,
            "replay_draw_count": 0,
            "shuffle_strategy": "bounded_replacement_buffer",
            "shuffle_buffer_size": self.buffer_size,
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "dataset_size": self.dataset_size,
            "config": self.config,
            "current_epoch": self.current_epoch,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if state.get("schema_version") != self.STATE_SCHEMA_VERSION:
            raise ValueError("Unsupported bounded sampler checkpoint schema.")
        if int(state.get("dataset_size", -1)) != self.dataset_size:
            raise ValueError("Bounded sampler checkpoint dataset size does not match.")
        if state.get("config") != self.config:
            raise ValueError("Bounded sampler checkpoint configuration does not match.")
        epoch = int(state.get("current_epoch", 0))
        if epoch < 0:
            raise ValueError("Bounded sampler checkpoint epoch is invalid.")
        self.current_epoch = epoch
