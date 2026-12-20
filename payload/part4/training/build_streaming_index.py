#!/usr/bin/env python3
"""Build a bounded-memory SQLite index for licensed, source-disjoint PULSE image corpora."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path, PurePosixPath

from PIL import Image

from streaming_dataset import IMAGE_EXTENSIONS, SCHEMA_VERSION

ALLOWED_LICENSES = {"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "PUBLIC-DOMAIN", "OWNED"}
SPLITS = ("train", "val", "test")


def safe_relative_path(value: str) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe relative image path: {value!r}")
    return path.as_posix()


def pixel_digest(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(rgb.width.to_bytes(4, "big"))
    digest.update(rgb.height.to_bytes(4, "big"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def iter_images(folder: Path):
    """Walk directories incrementally; never create a corpus-sized path list."""
    for directory, subdirectories, filenames in os.walk(folder):
        subdirectories.sort()
        for filename in filenames:
            path = Path(directory) / filename
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path


def build_index(data_root: Path, index_path: Path, provenance_jsonl: Path, *, commit_every: int = 1000) -> dict:
    data_root = data_root.resolve()
    index_path = index_path.resolve()
    provenance_jsonl = provenance_jsonl.resolve()
    if index_path.exists():
        raise RuntimeError(f"Index already exists; choose a new path or explicitly remove it: {index_path}")
    if not provenance_jsonl.is_file():
        raise RuntimeError(f"Per-image provenance JSONL does not exist: {provenance_jsonl}")
    for split in ("train", "val"):
        if not (data_root / split).is_dir():
            raise RuntimeError(f"Required image split is missing: {data_root / split}")
    index_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(index_path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-65536")
    connection.executescript("""
        CREATE TABLE source_registry (
            source_id TEXT PRIMARY KEY,
            split TEXT NOT NULL CHECK(split IN ('train','val','test'))
        );
        CREATE TABLE source_files (
            split TEXT NOT NULL,
            relative_path TEXT NOT NULL,
            source_id TEXT NOT NULL,
            source_url TEXT NOT NULL,
            license TEXT NOT NULL,
            attribution TEXT NOT NULL,
            processed INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(split, relative_path)
        );
        CREATE INDEX source_files_processed_idx ON source_files(processed);
        CREATE TABLE images (
            split TEXT NOT NULL CHECK(split IN ('train','val','test')),
            ordinal INTEGER NOT NULL,
            relative_path TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            pixel_sha256 TEXT NOT NULL UNIQUE,
            source_id TEXT NOT NULL,
            source_url TEXT NOT NULL,
            license TEXT NOT NULL,
            attribution TEXT NOT NULL,
            PRIMARY KEY(split, ordinal),
            UNIQUE(split, relative_path)
        );
        CREATE TABLE corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """)
    try:
        # First pass streams rights/provenance records directly into SQLite.
        with provenance_jsonl.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    split = item["split"]
                    relative_path = safe_relative_path(item["path"])
                    source_id = str(item["source_id"]).strip()
                    source_url = str(item.get("source_url", "")).strip()
                    license_name = str(item["license"]).strip().upper()
                    attribution = str(item.get("attribution", "")).strip()
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                    raise RuntimeError(f"Invalid provenance JSONL line {line_number}: {error}") from error
                if split not in SPLITS or not source_id or len(source_id) > 256:
                    raise RuntimeError(f"Invalid split or source_id on provenance line {line_number}")
                if license_name not in ALLOWED_LICENSES:
                    raise RuntimeError(f"Unapproved or unrecognized license {license_name!r} on line {line_number}")
                if license_name not in {"OWNED", "PUBLIC-DOMAIN"} and not source_url.startswith(("https://", "http://")):
                    raise RuntimeError(f"Source URL is required for {license_name} on line {line_number}")
                if license_name.startswith("CC-BY") and not attribution:
                    raise RuntimeError(f"Attribution is required for {license_name} on line {line_number}")
                registered = connection.execute(
                    "SELECT split FROM source_registry WHERE source_id=?", (source_id,)
                ).fetchone()
                if registered and registered[0] != split:
                    raise RuntimeError(f"Source-group leakage: {source_id!r} appears in {registered[0]} and {split}")
                connection.execute(
                    "INSERT OR IGNORE INTO source_registry(source_id, split) VALUES (?, ?)",
                    (source_id, split),
                )
                connection.execute(
                    "INSERT INTO source_files(split, relative_path, source_id, source_url, license, attribution) VALUES (?, ?, ?, ?, ?, ?)",
                    (split, relative_path, source_id, source_url, license_name, attribution),
                )
                if line_number % commit_every == 0:
                    connection.commit()
        connection.commit()

        counts = {split: 0 for split in SPLITS}
        duplicates = 0
        processed_total = 0
        for split in SPLITS:
            folder = data_root / split
            if not folder.exists():
                continue
            for image_path in iter_images(folder):
                relative_path = image_path.relative_to(folder).as_posix()
                metadata = connection.execute(
                    "SELECT source_id, source_url, license, attribution FROM source_files WHERE split=? AND relative_path=?",
                    (split, relative_path),
                ).fetchone()
                if metadata is None:
                    raise RuntimeError(f"Image has no source/license metadata: {split}/{relative_path}")
                try:
                    with Image.open(image_path) as image:
                        image.load()
                        if image.width < 128 or image.height < 128:
                            raise RuntimeError(f"Image smaller than 128x128: {split}/{relative_path}")
                        width, height = image.size
                        digest = pixel_digest(image)
                except RuntimeError:
                    raise
                except Exception as error:
                    raise RuntimeError(f"Unreadable image {split}/{relative_path}: {error}") from error
                duplicate = connection.execute(
                    "SELECT split FROM images WHERE pixel_sha256=?", (digest,)
                ).fetchone()
                connection.execute(
                    "UPDATE source_files SET processed=1 WHERE split=? AND relative_path=?",
                    (split, relative_path),
                )
                if duplicate:
                    if duplicate[0] != split:
                        raise RuntimeError(f"Exact decoded-pixel duplicate crosses splits: {relative_path}")
                    duplicates += 1
                    continue
                ordinal = counts[split]
                connection.execute(
                    """INSERT INTO images(split, ordinal, relative_path, width, height, pixel_sha256,
                       source_id, source_url, license, attribution) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (split, ordinal, relative_path, width, height, digest, *metadata),
                )
                counts[split] += 1
                processed_total += 1
                if processed_total % commit_every == 0:
                    connection.commit()
        connection.commit()

        unmatched = int(connection.execute("SELECT COUNT(*) FROM source_files WHERE processed=0").fetchone()[0])
        if unmatched:
            raise RuntimeError(f"{unmatched} provenance records do not match an image file under the selected splits")
        if counts["train"] < 1 or counts["val"] < 1:
            raise RuntimeError("Indexed corpus must contain at least one train and validation image")

        fingerprints = {}
        for split in SPLITS:
            digest = hashlib.sha256()
            cursor = connection.execute(
                "SELECT relative_path, pixel_sha256 FROM images WHERE split=? ORDER BY relative_path", (split,)
            )
            for relative_path, pixel_hash in cursor:
                digest.update(relative_path.encode("utf-8"))
                digest.update(b"\0")
                digest.update(pixel_hash.encode("ascii"))
                digest.update(b"\n")
            fingerprints[split] = digest.hexdigest()
        index_fingerprint = hashlib.sha256(
            (str(SCHEMA_VERSION) + "".join(fingerprints.values())).encode("ascii")
        ).hexdigest()
        metadata = {
            "schema_version": str(SCHEMA_VERSION),
            **{f"{split}_content_sha256": fingerprints[split] for split in SPLITS},
            "index_fingerprint": index_fingerprint,
            "duplicate_images_removed": str(duplicates),
            "source_records": str(connection.execute("SELECT COUNT(*) FROM source_registry").fetchone()[0]),
        }
        connection.executemany("INSERT INTO corpus_meta(key, value) VALUES (?, ?)", metadata.items())
        connection.execute("CREATE INDEX images_split_ordinal_idx ON images(split, ordinal)")
        connection.execute("CREATE INDEX images_source_id_idx ON images(source_id)")
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        report = {
            "schema_version": SCHEMA_VERSION,
            "data_root": str(data_root),
            "index_path": str(index_path),
            "train_images": counts["train"],
            "validation_images": counts["val"],
            "test_images": counts["test"],
            "train_tiles_at_one_patch_per_image": counts["train"],
            "duplicate_images_removed": duplicates,
            "source_records": int(metadata["source_records"]),
            "index_fingerprint": index_fingerprint,
            "content_sha256": fingerprints,
            "memory_strategy": "SQLite streaming metadata; incremental directory walk; no corpus-sized Python path list",
        }
        report_path = index_path.with_suffix(index_path.suffix + ".report.json")
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Contains train/, val/ and optionally test/")
    parser.add_argument("--index", type=Path, required=True, help="Output SQLite database path")
    parser.add_argument("--provenance-jsonl", type=Path, required=True, help="One rights/source record per image path")
    parser.add_argument("--commit-every", type=int, default=1000)
    args = parser.parse_args()
    if args.commit_every < 1:
        parser.error("--commit-every must be positive")
    report = build_index(args.data_root, args.index, args.provenance_jsonl, commit_every=args.commit_every)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
