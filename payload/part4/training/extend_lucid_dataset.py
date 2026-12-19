#!/usr/bin/env python3
"""Append new CC0 LUCID-family tiles without replacing previously audited training data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from audit_dataset import audit_dataset
from prepare_lucid_dataset import (
    EXTS,
    REVISION_RE,
    card_license,
    extract_images,
    get_archive,
    release_cached_archive,
    sha256_file,
)

ALLOWED_SOURCES = {
    "Phips/lucid-cc0-v2-hc-512",
    "Phips/lucid-cc0-v2-hc",
}


def image_pixel_sha256(path: Path) -> str:
    """Hash decoded RGB pixels so re-encoded copies do not count as new data."""
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        digest = hashlib.sha256()
        digest.update(image.width.to_bytes(4, "big"))
        digest.update(image.height.to_bytes(4, "big"))
        digest.update(image.tobytes())
        return digest.hexdigest()


def collect_pixel_hashes(folder: Path) -> set[str]:
    hashes: set[str] = set()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTS:
            try:
                hashes.add(image_pixel_sha256(path))
            except Exception:
                # The canonical audit already records corrupt files. Do not let
                # an unreadable old file hide a valid new sample.
                continue
    return hashes


def extend_lucid_dataset(
    data_root: Path,
    previous_audit_path: Path,
    source_repo: str = "Phips/lucid-cc0-v2-hc-512",
    train_shards: int = 2,
    max_train_images: int = 0,
    cache_dir: Path | None = None,
    api: Any | None = None,
    download: Any | None = None,
) -> dict[str, Any]:
    """Append unseen shard content after proving the old audited dataset is intact.

    Existing train and validation files are retained byte-for-byte. The new
    source must declare CC0-1.0, and decoded-pixel duplicates (including
    re-encoded copies) are excluded against both existing splits.
    """
    if source_repo not in ALLOWED_SOURCES:
        raise RuntimeError(f"Supplemental source is not allow-listed: {source_repo}")
    if train_shards < 1 or max_train_images < 0:
        raise RuntimeError("train_shards must be positive and max_train_images cannot be negative.")
    if not data_root.is_dir() or not (data_root / "lucid_ingestion.json").is_file():
        raise RuntimeError(f"Existing LUCID dataset is missing: {data_root}")
    if not previous_audit_path.is_file():
        raise RuntimeError(f"Previous dataset audit is missing: {previous_audit_path}")

    try:
        previous_audit = json.loads(previous_audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read previous dataset audit: {error}") from error
    provenance = previous_audit.get("dataset_provenance") if isinstance(previous_audit, dict) else None
    if not isinstance(provenance, str) or len(provenance.strip()) < 12:
        raise RuntimeError("Previous audit has no usable dataset provenance.")

    # Refuse to extend a dataset that changed after the checkpoint was audited.
    current_audit = audit_dataset(data_root, provenance)
    if current_audit != previous_audit:
        raise RuntimeError("Existing dataset no longer matches the previous audit; refusing unsafe extension.")
    parent_audit_sha256 = sha256_file(previous_audit_path)

    manifest_path = data_root / "lucid_ingestion.json"
    original_manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(original_manifest_bytes.decode("utf-8"))
    training = manifest.get("training")
    if not isinstance(training, dict) or training.get("sample_unit") != "LUCID_TILE":
        raise RuntimeError("Only an audited LUCID tile dataset can be extended.")
    if training.get("license") != "cc0-1.0":
        raise RuntimeError("The base training dataset is not declared CC0-1.0.")

    if api is None or download is None:
        from huggingface_hub import HfApi, hf_hub_download
        api = api or HfApi()
        download = download or hf_hub_download

    info = api.dataset_info(source_repo, revision="main")
    revision = str(getattr(info, "sha", ""))
    license_id = card_license(info)
    if not REVISION_RE.fullmatch(revision):
        raise RuntimeError("Hub did not return an immutable supplemental dataset revision.")
    if license_id != "cc0-1.0":
        raise RuntimeError(f"Expected CC0-1.0 on supplemental source; got {license_id!r}.")

    repo_files = api.list_repo_files(source_repo, repo_type="dataset", revision=revision)
    archives = sorted(
        name for name in repo_files
        if re.fullmatch(r"shard-\d+\.tar", Path(name).name, re.IGNORECASE)
    )
    if not archives:
        raise RuntimeError(f"No shard-*.tar archives found in {source_repo}.")

    supplemental = training.setdefault("supplemental_sources", [])
    source_record = next(
        (item for item in supplemental
         if item.get("repo_id") == source_repo and item.get("revision") == revision),
        None,
    )
    if source_record is None:
        source_record = {
            "repo_id": source_repo,
            "revision": revision,
            "license": license_id,
            "dataset_card_url": f"https://huggingface.co/datasets/{source_repo}",
            "shards": [],
            "checked_shards": [],
        }
        supplemental.append(source_record)

    used_identities: set[tuple[str, str, str]] = set()
    known_archive_hashes: set[str] = set()
    for record in training.get("shards", []):
        if isinstance(record, dict):
            old_revision = str(record.get("revision") or training.get("revision") or "")
            if record.get("file"):
                used_identities.add((training.get("repo_id", "Phips/lucid-cc0-v2"), old_revision, record["file"]))
            if re.fullmatch(r"[a-f0-9]{64}", str(record.get("sha256", ""))):
                known_archive_hashes.add(record["sha256"])
    for source in supplemental:
        if not isinstance(source, dict):
            continue
        repo_id = source.get("repo_id")
        source_revision = source.get("revision", "")
        for group in ("shards", "checked_shards"):
            for record in source.get(group, []):
                if not isinstance(record, dict):
                    continue
                if record.get("file"):
                    used_identities.add((repo_id, source_revision, record["file"]))
                digest = record.get("sha256")
                if isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest):
                    known_archive_hashes.add(digest)

    candidates = [
        name for name in archives
        if (source_repo, revision, name) not in used_identities
    ]
    if not candidates:
        raise RuntimeError(
            f"No unused shards remain in {source_repo} at revision {revision}; refusing to recycle old images."
        )

    seen_pixels = collect_pixel_hashes(data_root / "train")
    seen_pixels.update(collect_pixel_hashes(data_root / "val"))
    new_count = 0
    added_shards: list[dict[str, Any]] = []
    staged: list[tuple[Path, Path]] = []
    checked_records: list[dict[str, str]] = []
    old_samples = list(training.get("samples", []))

    try:
        with tempfile.TemporaryDirectory(prefix="pulse-lucid-extension-", dir=data_root.parent) as temp:
            temp_root = Path(temp)
            for archive_name in candidates:
                if len(added_shards) >= train_shards:
                    break
                if max_train_images and new_count >= max_train_images:
                    break
                archive = get_archive(download, source_repo, archive_name, revision, cache_dir)
                try:
                    archive_hash = sha256_file(archive)
                    identity = {
                        "file": archive_name,
                        "revision": revision,
                        "sha256": archive_hash,
                    }
                    if archive_hash in known_archive_hashes:
                        checked_records.append({**identity, "status": "identical-archive-already-seen"})
                        used_identities.add((source_repo, revision, archive_name))
                        continue

                    scratch = temp_root / f"extract-{len(checked_records):04d}"
                    written = extract_images(
                        archive,
                        scratch,
                        crop_size=128,
                        seed=20261219,
                    )
                finally:
                    release_cached_archive(archive, cache_dir)

                unique_for_shard = 0
                shard_key = f"{Path(archive_name).stem}-{archive_hash[:10]}"
                # A shard is the atomic ingestion unit. The image cap is a
                # soft limit so a partial shard is never marked consumed.
                for key in written:
                    source_path = scratch / key
                    digest = image_pixel_sha256(source_path)
                    if digest in seen_pixels:
                        continue
                    seen_pixels.add(digest)
                    destination_relative = Path(
                        "supplemental",
                        re.sub(r"[^a-z0-9_-]+", "-", source_repo.lower()),
                        shard_key,
                        key,
                    )
                    staged.append((source_path, data_root / "train" / destination_relative))
                    unique_for_shard += 1
                    new_count += 1

                identity = {
                    "file": archive_name,
                    "revision": revision,
                    "sha256": archive_hash,
                }
                used_identities.add((source_repo, revision, archive_name))
                if unique_for_shard:
                    added_shards.append({
                        **identity,
                        "new_unique_images": unique_for_shard,
                    })
                    known_archive_hashes.add(archive_hash)
                else:
                    checked_records.append({**identity, "status": "no-new-unique-pixels"})

            if not added_shards:
                raise RuntimeError(
                    f"No new unique images were found in unused shards of {source_repo}; no dataset changes were made."
                )

            for source_path, destination in staged:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, destination)

        source_record["shards"].extend(added_shards)
        source_record["checked_shards"].extend(checked_records)
        training["samples"] = sorted(
            path.relative_to(data_root / "train").as_posix()
            for path in (data_root / "train").rglob("*")
            if path.is_file() and path.suffix.lower() in EXTS
        )
        manifest["extension"] = {
            "parent_dataset_audit_sha256": parent_audit_sha256,
            "source_repo": source_repo,
            "source_revision": revision,
            "added_shards": added_shards,
            "added_images": new_count,
        }
        manifest_tmp = manifest_path.with_suffix(".json.tmp")
        manifest_tmp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(manifest_tmp, manifest_path)

        updated_audit = audit_dataset(data_root, provenance)
        if updated_audit.get("train_images", 0) <= previous_audit.get("train_images", 0):
            raise RuntimeError("Dataset extension did not increase the unique training-image count.")
        return {
            "source_repo": source_repo,
            "source_revision": revision,
            "added_shards": added_shards,
            "added_images": new_count,
            "total_training_images": updated_audit["train_images"],
            "parent_dataset_audit_sha256": parent_audit_sha256,
        }
    except Exception:
        # Keep the original data/manifest pair intact when a staged extension
        # fails validation. Remove only files created by this invocation.
        for _, destination in staged:
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            manifest_path.write_bytes(original_manifest_bytes)
        except OSError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--previous-audit", type=Path, required=True)
    parser.add_argument("--source-repo", choices=sorted(ALLOWED_SOURCES), default="Phips/lucid-cc0-v2-hc-512")
    parser.add_argument("--train-shards", type=int, default=2, help="Number of previously unused shards to append.")
    parser.add_argument("--max-train-images", type=int, default=0, help="Soft cap checked between complete shards; 0 means no cap.")
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()
    result = extend_lucid_dataset(
        args.data,
        args.previous_audit,
        args.source_repo,
        args.train_shards,
        args.max_train_images,
        args.cache_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
