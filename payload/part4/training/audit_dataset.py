#!/usr/bin/env python3
"""Audit PULSE image data, exact-image leakage, and whole-source train/val splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def scan_split(folder: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    if not folder.is_dir():
        raise RuntimeError(f"Dataset split directory is missing: {folder}")
    hashes: dict[str, str] = {}
    rejected: list[dict[str, Any]] = []
    files = sorted(path for path in folder.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise RuntimeError(f"No supported images found in {folder}")
    for path in files:
        try:
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
            if width < 128 or height < 128:
                rejected.append({"file": str(path.relative_to(folder)), "reason": "image-smaller-than-128x128"})
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest] = str(path.relative_to(folder))
        except Exception as error:
            rejected.append({"file": str(path.relative_to(folder)), "reason": f"unreadable:{type(error).__name__}"})
    if not hashes:
        raise RuntimeError(f"No valid images at least 128x128 pixels in {folder}")
    return hashes, rejected


def audit_source_groups(data_root: Path) -> dict[str, Any] | None:
    manifest_path = data_root / "dataset_sources.json"
    if not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read source-group manifest: {error}") from error
    sources = payload.get("sources") if isinstance(payload, dict) else None
    if not isinstance(sources, list) or not sources:
        raise RuntimeError("Source-group manifest must contain a non-empty 'sources' array.")

    ids: set[str] = set()
    hashes: set[str] = set()
    expected = {"train": set(), "val": set()}
    for source in sources:
        if not isinstance(source, dict):
            raise RuntimeError("Source-group manifest entries must be objects.")
        source_id = source.get("id")
        split = source.get("split")
        digest = source.get("video_sha256")
        if not isinstance(source_id, str) or not SOURCE_ID_RE.fullmatch(source_id):
            raise RuntimeError("Source-group manifest contains an invalid source id.")
        if source_id in ids:
            raise RuntimeError(f"Source-group leakage: duplicate source id '{source_id}'.")
        if split not in expected:
            raise RuntimeError(f"Source '{source_id}' has invalid split '{split}'.")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise RuntimeError(f"Source '{source_id}' has no valid video SHA-256.")
        if digest in hashes:
            raise RuntimeError("Source-group leakage: identical source video content registered more than once.")
        ids.add(source_id)
        hashes.add(digest)
        expected[split].add(source_id)

        source_dir = data_root / split / source_id
        other_dir = data_root / ("val" if split == "train" else "train") / source_id
        if not source_dir.is_dir() or other_dir.exists():
            raise RuntimeError(f"Source-group leakage or missing frames for '{source_id}'.")
        usable = 0
        for path in source_dir.rglob("*"):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    image.verify()
                usable += int(width >= 128 and height >= 128)
            except Exception:
                pass
        if usable == 0:
            raise RuntimeError(f"Source '{source_id}' has no readable frames at least 128x128 pixels.")

    if not expected["train"] or not expected["val"]:
        raise RuntimeError("Source-group manifest must keep sources in both train and val.")
    for split, expected_ids in expected.items():
        folder = data_root / split
        actual_ids = {path.name for path in folder.iterdir() if path.is_dir()}
        root_images = [path for path in folder.iterdir()
                       if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        if actual_ids != expected_ids or root_images:
            raise RuntimeError(f"Source-group manifest does not account for every {split} image folder.")

    return {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_count": len(ids),
        "train_sources": len(expected["train"]),
        "validation_sources": len(expected["val"]),
        "source_group_overlap": 0,
    }


def audit_dataset(data_root: Path, provenance: str) -> dict[str, Any]:
    if len(provenance.strip()) < 12:
        raise RuntimeError("Dataset provenance must describe source and training/distribution rights.")
    train, train_rejected = scan_split(data_root / "train")
    validation, val_rejected = scan_split(data_root / "val")
    overlap = set(train).intersection(validation)
    if overlap:
        raise RuntimeError(f"Dataset leakage: {len(overlap)} byte-identical image(s) occur in train and val.")
    report: dict[str, Any] = {
        "schema_version": 1,
        "train_images": len(train),
        "validation_images": len(validation),
        "train_content_sha256": hashlib.sha256("".join(sorted(train)).encode()).hexdigest(),
        "validation_content_sha256": hashlib.sha256("".join(sorted(validation)).encode()).hexdigest(),
        "train_rejected": train_rejected,
        "validation_rejected": val_rejected,
        "dataset_provenance": provenance.strip(),
        "exact_content_overlap": 0,
    }
    groups = audit_source_groups(data_root)
    if groups is not None:
        report["source_groups"] = groups
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--dataset-provenance", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/dataset_audit.json"))
    args = parser.parse_args()
    report = audit_dataset(args.data, args.dataset_provenance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if not key.endswith("_sha256")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
