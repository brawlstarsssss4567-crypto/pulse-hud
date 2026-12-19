#!/usr/bin/env python3
"""Audit PULSE training/validation image splits before model training.

The audit is intentionally offline: it never downloads images or guesses licences.
It rejects corrupt/undersized images and exact-content leakage across train/val.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def scan_split(folder: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    if not folder.is_dir():
        raise RuntimeError(f"Dataset split directory is missing: {folder}")
    hashes: dict[str, str] = {}
    rejected: list[dict[str, Any]] = []
    candidates = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not candidates:
        raise RuntimeError(f"No supported images found in {folder}")
    for path in candidates:
        try:
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
            if width < 128 or height < 128:
                rejected.append({"file": path.name, "reason": "image-smaller-than-128x128"})
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest] = path.name
        except Exception as error:
            rejected.append({"file": path.name, "reason": f"unreadable:{type(error).__name__}"})
    if not hashes:
        raise RuntimeError(f"No valid images at least 128x128 pixels in {folder}")
    return hashes, rejected


def audit_dataset(data_root: Path, provenance: str) -> dict[str, Any]:
    if len(provenance.strip()) < 12:
        raise RuntimeError("Dataset provenance must describe source and training/distribution rights.")
    train, train_rejected = scan_split(data_root / "train")
    validation, val_rejected = scan_split(data_root / "val")
    overlap = sorted(set(train).intersection(validation))
    if overlap:
        raise RuntimeError(
            f"Dataset leakage: {len(overlap)} byte-identical image(s) occur in both train and val."
        )
    return {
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
