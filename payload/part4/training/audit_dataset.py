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
                image.load()
                width, height = image.size
                if width < 128 or height < 128:
                    rejected.append({"file": str(path.relative_to(folder)), "reason": "image-smaller-than-128x128"})
                    continue
                # Hash decoded RGB pixels plus their dimensions, not the encoded
                # file bytes. Re-encoding the same image as PNG/JPEG/BMP must not
                # inflate the unique-sample count or hide train/validation leakage.
                rgb = image.convert("RGB")
                digest_builder = hashlib.sha256()
                digest_builder.update(width.to_bytes(4, "big"))
                digest_builder.update(height.to_bytes(4, "big"))
                digest_builder.update(rgb.tobytes())
                digest = digest_builder.hexdigest()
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
    expected = {"train": set(), "val": set(), "test": set()}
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
        other_dirs = [
            data_root / other_split / source_id
            for other_split in expected
            if other_split != split
        ]
        if not source_dir.is_dir() or any(other_dir.exists() for other_dir in other_dirs):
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
        if not folder.exists():
            if expected_ids:
                raise RuntimeError(f"Source-group manifest declares missing {split} frames.")
            continue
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
        "test_sources": len(expected["test"]),
        "source_group_overlap": 0,
    }



def audit_lucid_ingestion(data_root: Path) -> dict[str, Any] | None:
    manifest_path = data_root / "lucid_ingestion.json"
    if not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read LUCID ingestion manifest: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise RuntimeError("Unsupported LUCID ingestion manifest schema.")
    training, validation = payload.get("training"), payload.get("validation")
    if not isinstance(training, dict) or not isinstance(validation, dict):
        raise RuntimeError("LUCID ingestion manifest must contain training and validation records.")
    if training.get("repo_id") != "Phips/lucid-cc0-v2" or validation.get("repo_id") != "Phips/lucid-val-512":
        raise RuntimeError("LUCID ingestion manifest references an unexpected dataset repository.")
    for label, item in (("training", training), ("validation", validation)):
        if str(item.get("license", "")).lower() != "cc0-1.0":
            raise RuntimeError(f"LUCID {label} dataset is not declared CC0-1.0.")
        if not isinstance(item.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40,64}", item["revision"], re.IGNORECASE):
            raise RuntimeError(f"LUCID {label} dataset revision is not immutable.")
    supplemental_sources = training.get("supplemental_sources", [])
    if not isinstance(supplemental_sources, list):
        raise RuntimeError("LUCID supplemental source registry must be an array.")
    supplemental_shards = 0
    for source in supplemental_sources:
        if not isinstance(source, dict):
            raise RuntimeError("LUCID supplemental source records must be objects.")
        repo_id = source.get("repo_id")
        if repo_id not in {"Phips/lucid-cc0-v2-hc", "Phips/lucid-cc0-v2-hc-512"}:
            raise RuntimeError(f"Unapproved LUCID supplemental source: {repo_id!r}.")
        if str(source.get("license", "")).lower() != "cc0-1.0":
            raise RuntimeError(f"Supplemental LUCID source {repo_id} is not CC0-1.0.")
        if not isinstance(source.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40,64}", source["revision"], re.IGNORECASE):
            raise RuntimeError(f"Supplemental LUCID source {repo_id} has no immutable revision.")
        for group in ("shards", "checked_shards"):
            records = source.get(group, [])
            if not isinstance(records, list):
                raise RuntimeError(f"Supplemental LUCID {group} must be an array.")
            for record in records:
                if not isinstance(record, dict) or not isinstance(record.get("file"), str):
                    raise RuntimeError(f"Supplemental LUCID {group} contains an invalid entry.")
                if not isinstance(record.get("sha256"), str) or not SHA256_RE.fullmatch(record["sha256"]):
                    raise RuntimeError(f"Supplemental LUCID shard {record.get('file')} has an invalid SHA-256.")
                if not isinstance(record.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40,64}", record["revision"], re.IGNORECASE):
                    raise RuntimeError(f"Supplemental LUCID shard {record.get('file')} has no immutable revision.")
        supplemental_shards += len(source.get("shards", []))

    extension = payload.get("extension")
    extension_parent = None
    extension_images = 0
    if extension is not None:
        if not isinstance(extension, dict):
            raise RuntimeError("LUCID extension provenance must be an object.")
        extension_parent = extension.get("parent_dataset_audit_sha256")
        if not isinstance(extension_parent, str) or not SHA256_RE.fullmatch(extension_parent):
            raise RuntimeError("LUCID extension must reference the previous dataset audit SHA-256.")
        extension_images = extension.get("added_images")
        if not isinstance(extension_images, int) or extension_images < 1:
            raise RuntimeError("LUCID extension must record at least one newly added image.")
        if not isinstance(extension.get("added_shards"), list) or not extension["added_shards"]:
            raise RuntimeError("LUCID extension must record its newly added shards.")

    split_policy = payload.get("split_policy")
    if not isinstance(split_policy, dict) or split_policy.get("status") != "UPSTREAM_DATASET_CARD_ASSERTION":
        raise RuntimeError("LUCID source-disjoint split provenance is missing or unrecognized.")

    def check_samples(label: str, values: Any, folder: Path) -> set[str]:
        if not isinstance(values, list) or not values or any(not isinstance(value, str) for value in values):
            raise RuntimeError(f"LUCID {label} sample list must be non-empty text paths.")
        if len(values) != len(set(values)):
            raise RuntimeError(f"LUCID {label} sample list contains duplicate keys.")
        expected = set(values)
        actual = {path.relative_to(folder).as_posix() for path in folder.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS}
        if expected != actual:
            raise RuntimeError(f"LUCID {label} files do not match the ingestion manifest.")
        return expected

    train_samples = check_samples("training", training.get("samples"), data_root / "train")
    val_samples = check_samples("validation", validation.get("samples"), data_root / "val")
    x2_samples = check_samples("x2 benchmark", validation.get("samples"), data_root / "benchmark" / "x2")
    if val_samples != x2_samples:
        raise RuntimeError("LUCID validation HR and x2 samples do not match.")
    for key in val_samples:
        with Image.open(data_root / "val" / key) as hr, Image.open(data_root / "benchmark" / "x2" / key) as lr:
            if (hr.width, hr.height) != (lr.width * 2, lr.height * 2):
                raise RuntimeError(f"LUCID validation pair {key!r} is not exact x2.")
    return {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "train_samples": len(train_samples),
        "train_sample_unit": training.get("sample_unit"),
        "validation_samples": len(val_samples),
        "train_license": training["license"],
        "validation_license": validation["license"],
        "upstream_source_disjoint_status": split_policy["status"],
        "source_disjoint_independently_verified": False,
        "supplemental_shards": supplemental_shards,
        "parent_dataset_audit_sha256": extension_parent,
        "extension_added_images": extension_images,
    }


def audit_uhd_iqa_manifest(data_root: Path) -> dict[str, Any] | None:
    """Verify source IDs, CC0 rights, byte hashes and source-level split isolation."""
    manifest_path = data_root / "uhd_iqa_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read UHD-IQA source manifest: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise RuntimeError("Unsupported UHD-IQA source manifest schema.")
    if payload.get("dataset_id") != "UHD-IQA" or str(payload.get("license", "")).upper() != "CC0-1.0":
        raise RuntimeError("UHD-IQA dataset identity or CC0-1.0 licence record is missing.")
    if payload.get("train_source_split") != "train":
        raise RuntimeError("UHD-IQA training data must use the official train split.")
    if set(payload.get("validation_source_splits", [])) != {"validation", "test"}:
        raise RuntimeError("UHD-IQA validation data must use only official validation/test splits.")
    if not isinstance(payload.get("archive"), dict) or not payload["archive"].get("range_requests_supported"):
        raise RuntimeError("UHD-IQA remote archive provenance is incomplete.")

    training = payload.get("training_samples")
    validation = payload.get("validation_samples")
    train_count = payload.get("train_images")
    validation_count = payload.get("validation_scenes")
    if not isinstance(training, list) or not isinstance(validation, list):
        raise RuntimeError("UHD-IQA source manifest must contain training_samples and validation_samples.")
    if len(training) != train_count or len(validation) != validation_count:
        raise RuntimeError("UHD-IQA source manifest counts do not match its sample records.")
    if train_count < 1 or validation_count < 1:
        raise RuntimeError("UHD-IQA training and validation splits must be non-empty.")

    def validate_ids(items: list[dict[str, Any]], label: str, expected_splits: set[str]) -> set[str]:
        ids: set[str] = set()
        files: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                raise RuntimeError(f"UHD-IQA {label} sample record must be an object.")
            source_id = item.get("source_id")
            file_name = item.get("file")
            split = item.get("source_split")
            if not isinstance(source_id, str) or not source_id.strip():
                raise RuntimeError(f"UHD-IQA {label} source ID is missing.")
            if source_id in ids:
                raise RuntimeError(f"UHD-IQA {label} contains a duplicate source ID: {source_id}")
            if not isinstance(file_name, str) or Path(file_name).name != file_name:
                raise RuntimeError(f"UHD-IQA {label} contains an unsafe image path.")
            if file_name in files:
                raise RuntimeError(f"UHD-IQA {label} contains a duplicate output filename.")
            if split not in expected_splits:
                raise RuntimeError(f"UHD-IQA {label} source {source_id} has invalid split {split!r}.")
            ids.add(source_id)
            files.add(file_name)
        return ids

    train_ids = validate_ids(training, "training", {"train"})
    validation_ids = validate_ids(validation, "validation", {"validation", "test"})
    if train_ids & validation_ids:
        raise RuntimeError("UHD-IQA source-level train/validation leakage was detected.")
    excluded = payload.get("previous_lucid_validation", {})
    if not isinstance(excluded, dict) or int(excluded.get("unique_source_ids_excluded", 0)) < 100:
        raise RuntimeError("The previous LUCID validation source IDs were not reliably excluded.")

    for item in training:
        path = data_root / "train" / item["file"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item.get("sha256"):
            raise RuntimeError(f"UHD-IQA training image hash mismatch: {item['file']}")
        with Image.open(path) as image:
            if image.size != (256, 256):
                raise RuntimeError(f"UHD-IQA training crop is not 256x256: {item['file']}")

    for item in validation:
        hr_path = data_root / "val" / item["file"]
        lr_name = item.get("lr_file")
        if not isinstance(lr_name, str) or Path(lr_name).name != lr_name:
            raise RuntimeError("UHD-IQA validation LR filename is invalid.")
        lr_path = data_root / "benchmark" / "x2" / lr_name
        if not hr_path.is_file() or hashlib.sha256(hr_path.read_bytes()).hexdigest() != item.get("hr_sha256"):
            raise RuntimeError(f"UHD-IQA validation HR hash mismatch: {item['file']}")
        if not lr_path.is_file() or hashlib.sha256(lr_path.read_bytes()).hexdigest() != item.get("lr_sha256"):
            raise RuntimeError(f"UHD-IQA validation LR hash mismatch: {lr_name}")
        with Image.open(hr_path) as hr, Image.open(lr_path) as lr:
            if hr.size != (512, 512) or lr.size != (256, 256):
                raise RuntimeError(f"UHD-IQA benchmark pair {item['file']} has unexpected dimensions.")
    if len({item["file"] for item in validation}) != validation_count:
        raise RuntimeError("UHD-IQA validation scene filenames are not unique.")

    return {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "train_source_photos": train_count,
        "validation_source_photos": validation_count,
        "train_source_overlap": 0,
        "validation_source_overlap": 0,
        "validation_source_splits": payload["validation_source_splits"],
        "previous_lucid_validation_scenes_excluded": excluded["unique_source_ids_excluded"],
        "license": "CC0-1.0",
        "archive_range_requests_supported": True,
        "archive_etag": payload["archive"].get("etag"),
    }





def audit_lucid_historical_union_manifest(
    data_root: Path, manifest_path: Path, payload: dict[str, Any]
) -> dict[str, Any]:
    """Audit the deduplicated historical-version photo union plus new HC512 data."""
    if payload.get("format") != "pulse.v6.historical-photo-union.v2":
        raise RuntimeError("Unsupported PULSE V6 historical photo-union format.")
    if payload.get("dataset_id") != "PULSE-HISTORICAL-LUCID-PLUS-HC512":
        raise RuntimeError("Unexpected PULSE historical-union dataset ID.")
    if str(payload.get("license", "")).lower() != "cc0-1.0":
        raise RuntimeError("Historical union is not declared CC0-1.0.")

    train = payload.get("training_samples")
    validation = payload.get("validation_samples")
    if not isinstance(train, list) or not isinstance(validation, list):
        raise RuntimeError("Historical union manifest is missing train/validation records.")
    if len(train) != int(payload.get("train_images", -1)):
        raise RuntimeError("Historical union training count does not match its manifest.")
    if len(validation) != int(payload.get("validation_scenes", -1)):
        raise RuntimeError("Historical union validation count does not match its manifest.")
    if not train or not validation:
        raise RuntimeError("Historical union has an empty train or validation split.")

    train_ids: set[str] = set()
    train_names: set[str] = set()
    train_pixel_hashes: set[str] = set()
    historical_count = 0
    new_count = 0

    def safe_relative_file(folder: Path, filename: Any, label: str) -> Path:
        if not isinstance(filename, str) or not filename or Path(filename).is_absolute():
            raise RuntimeError(f"Historical union {label} filename is invalid.")
        if any(part in ("", ".", "..") for part in Path(filename).parts):
            raise RuntimeError(f"Historical union {label} filename contains an unsafe path.")
        base = folder.resolve()
        candidate = (folder / filename).resolve()
        try:
            candidate.relative_to(base)
        except ValueError as error:
            raise RuntimeError(f"Historical union {label} path escapes its data directory.") from error
        return candidate

    for item in train:
        if not isinstance(item, dict):
            raise RuntimeError("Historical union training record must be an object.")
        source_id = item.get("source_id")
        if not isinstance(source_id, str) or not re.fullmatch(r"[0-9]{3,}", source_id):
            raise RuntimeError("Historical union training source ID is invalid.")
        if source_id in train_ids:
            raise RuntimeError(f"Historical union contains multiple images for source photo {source_id}.")
        filename = item.get("file")
        if filename in train_names:
            raise RuntimeError(f"Historical union training filename is duplicated: {filename}")
        image_path = safe_relative_file(data_root / "train", filename, "training")
        if not image_path.is_file() or hashlib.sha256(image_path.read_bytes()).hexdigest() != item.get("sha256"):
            raise RuntimeError(f"Historical union training SHA-256 mismatch: {filename}")
        try:
            with Image.open(image_path) as image:
                image.load()
                if image.width < 128 or image.height < 128:
                    raise RuntimeError(f"Historical union training photo is smaller than 128x128: {filename}")
                if [image.width, image.height] != [item.get("width"), item.get("height")]:
                    raise RuntimeError(f"Historical union training dimensions mismatch: {filename}")
                rgb = image.convert("RGB")
                digest = hashlib.sha256()
                digest.update(image.width.to_bytes(4, "big"))
                digest.update(image.height.to_bytes(4, "big"))
                digest.update(rgb.tobytes())
                pixel_hash = digest.hexdigest()
        except OSError as error:
            raise RuntimeError(f"Cannot decode historical union training image {filename}: {error}") from error
        if pixel_hash in train_pixel_hashes:
            raise RuntimeError(f"Historical union contains pixel-identical training photos: {filename}")
        train_pixel_hashes.add(pixel_hash)
        train_ids.add(source_id)
        train_names.add(filename)
        if item.get("source_kind") == "historical":
            historical_count += 1
            if item.get("source_dataset") != "Phips/lucid-cc0-v2":
                raise RuntimeError("Historical source photo does not identify the original LUCID dataset.")
            versions = item.get("historical_versions")
            if not isinstance(versions, list) or not versions:
                raise RuntimeError("Historical photo is missing its version-coverage tags.")
        elif item.get("source_kind") == "new_hc512":
            new_count += 1
            if item.get("source_dataset") != "Phips/lucid-cc0-v2-hc-512":
                raise RuntimeError("New training photo does not identify the HC512 dataset.")
        else:
            raise RuntimeError(f"Unknown historical union source kind: {item.get('source_kind')!r}")

    validation_ids: set[str] = set()
    validation_names: set[str] = set()
    for item in validation:
        if not isinstance(item, dict):
            raise RuntimeError("Historical union validation record must be an object.")
        source_id, filename = item.get("source_id"), item.get("file")
        if not isinstance(source_id, str) or not re.fullmatch(r"[0-9]{3,}", source_id):
            raise RuntimeError("Historical union validation source ID is invalid.")
        if source_id in validation_ids or source_id in train_ids:
            raise RuntimeError("Historical union has source-photo leakage across train/validation.")
        if filename in validation_names:
            raise RuntimeError("Historical union validation filename is duplicated.")
        hr_path = safe_relative_file(data_root / "val", filename, "validation HR")
        if not hr_path.is_file() or hashlib.sha256(hr_path.read_bytes()).hexdigest() != item.get("hr_sha256"):
            raise RuntimeError(f"Historical union validation HR SHA-256 mismatch: {filename}")
        with Image.open(hr_path) as image:
            if image.size != (512, 512):
                raise RuntimeError(f"Historical union validation HR is not 512x512: {filename}")
        lr_name = item.get("lr_file")
        lr_path = safe_relative_file(data_root / "benchmark" / "x2", lr_name, "validation LR")
        if not lr_path.is_file() or hashlib.sha256(lr_path.read_bytes()).hexdigest() != item.get("lr_sha256"):
            raise RuntimeError(f"Historical union validation LR SHA-256 mismatch: {lr_name}")
        with Image.open(lr_path) as image:
            if image.size != (256, 256):
                raise RuntimeError(f"Historical union validation LR is not 256x256: {lr_name}")
        validation_ids.add(source_id)
        validation_names.add(filename)

    if historical_count != int(payload.get("historical_source_photos", -1)):
        raise RuntimeError("Historical source-photo count does not match manifest.")
    if new_count != int(payload.get("new_source_photos", -1)):
        raise RuntimeError("New HC512 source-photo count does not match manifest.")
    if historical_count + new_count != len(train):
        raise RuntimeError("Historical and new source counts do not sum to the training set.")

    historical = payload.get("historical_training")
    expected_hashes = {
        "v3_raw_first_2048": "0dccedc26971f653f5f5b3ea2e58d4e491b42c7f4266fec2d232a7209912b4a9",
        "v5_astra_first_256_crops": "ea8b28766bdc7d87816538c94945596262c968634746a42e3f86cbb80cd754d4",
        "v4_v5_unified_8192_crops": "fdbfd0027c7e73ac471041e5f521fd9f6141e15365818c37a6b862b0c2b5b594",
    }
    if not isinstance(historical, dict) or historical.get("dataset_id") != "Phips/lucid-cc0-v2":
        raise RuntimeError("Historical LUCID source metadata is missing.")
    if historical.get("revision") != "b074d1c83ce156ea4cfac762a1090d02c9b52545":
        raise RuntimeError("Historical LUCID source revision is not pinned to the verified version.")
    if historical.get("license") != "cc0-1.0" or historical.get("verified_hashes") != expected_hashes:
        raise RuntimeError("Historical LUCID V3–V5 evidence hashes or licence do not match.")

    version_counts = historical.get("version_source_photo_counts")
    required_versions = ["V3", "V4", "V5_Unified", "V5_Astra", "V6_Baseline"]
    if not isinstance(version_counts, dict) or any(
        not isinstance(version_counts.get(version), int) or version_counts[version] < 1
        for version in required_versions
    ):
        raise RuntimeError("Historical union does not cover every verified prior model version.")

    new_source = payload.get("new_training")
    if not isinstance(new_source, dict) or new_source.get("dataset_id") != "Phips/lucid-cc0-v2-hc-512":
        raise RuntimeError("New HC512 source metadata is missing.")
    if new_source.get("license") != "cc0-1.0" or not re.fullmatch(
        r"[0-9a-f]{40,64}", str(new_source.get("revision", "")), re.IGNORECASE
    ):
        raise RuntimeError("New HC512 source metadata has an invalid licence/revision.")

    previous = payload.get("previous_v6_training")
    if (
        not isinstance(previous, dict)
        or not re.fullmatch(r"[0-9a-f]{64}", str(previous.get("manifest_sha256", "")))
        or previous.get("source_ids_included") != previous.get("source_ids_total")
        or previous.get("all_previous_v6_sources_restored") is not True
    ):
        raise RuntimeError("The previous V6 training photos were not all restored into the historical union.")

    return {
        "dataset_id": payload["dataset_id"],
        "license": "cc0-1.0",
        "historical_source_photos": historical_count,
        "new_source_photos": new_count,
        "train_source_photos": len(train_ids),
        "validation_source_photos": len(validation_ids),
        "train_source_overlap": 0,
        "validation_source_overlap": 0,
        "previous_v6_source_ids_included": previous["source_ids_included"],
        "historical_version_source_photo_counts": version_counts,
        "historical_hashes_verified": historical["verified_hashes"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }


def audit_lucid_source_split_manifest(data_root: Path) -> dict[str, Any] | None:
    """Validate pinned LUCID-HC512 source-group holdout and image file hashes."""
    manifest_path = data_root / "lucid_source_split.json"
    if not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read LUCID source split manifest: {error}") from error
    if not isinstance(payload, dict):
        raise RuntimeError("Unsupported LUCID source split manifest schema.")
    if payload.get("schema_version") == 2:
        return audit_lucid_historical_union_manifest(data_root, manifest_path, payload)
    if payload.get("schema_version") != 1:
        raise RuntimeError("Unsupported LUCID source split manifest schema.")
    if payload.get("dataset_id") != "Phips/lucid-cc0-v2-hc-512":
        raise RuntimeError("Unexpected LUCID source split dataset.")
    if str(payload.get("license", "")).lower() != "cc0-1.0":
        raise RuntimeError("LUCID source split is not declared CC0-1.0.")
    if not re.fullmatch(r"[0-9a-f]{40}", str(payload.get("revision", "")), re.IGNORECASE):
        raise RuntimeError("LUCID source split is not pinned to an immutable dataset revision.")
    train = payload.get("training_samples")
    validation = payload.get("validation_samples")
    if not isinstance(train, list) or not isinstance(validation, list):
        raise RuntimeError("LUCID source split manifest is missing sample arrays.")
    if len(train) != int(payload.get("train_images", -1)) or len(validation) != int(payload.get("validation_scenes", -1)):
        raise RuntimeError("LUCID source split sample counts do not match manifest counts.")
    if len(train) < 1 or len(validation) < 1:
        raise RuntimeError("LUCID source split requires non-empty train and validation sets.")

    def check_split(items: list[dict[str, Any]], label: str, folder: Path) -> set[str]:
        ids: set[str] = set()
        names: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                raise RuntimeError(f"LUCID {label} sample record must be an object.")
            source_id, filename = item.get("source_id"), item.get("file")
            if not isinstance(source_id, str) or not re.fullmatch(r"[0-9]{3,}", source_id):
                raise RuntimeError(f"LUCID {label} source ID is invalid.")
            if source_id in ids:
                raise RuntimeError(f"LUCID {label} contains multiple tiles for one source photo.")
            if not isinstance(filename, str) or Path(filename).name != filename or filename in names:
                raise RuntimeError(f"LUCID {label} filename is invalid or duplicated.")
            ids.add(source_id)
            names.add(filename)
            image_path = folder / filename
            digest_field = "sha256" if label == "training" else "hr_sha256"
            expected_hash = item.get(digest_field)
            if not image_path.is_file() or hashlib.sha256(image_path.read_bytes()).hexdigest() != expected_hash:
                raise RuntimeError(f"LUCID {label} SHA-256 mismatch: {filename}")
            with Image.open(image_path) as image:
                if image.size != (512, 512):
                    raise RuntimeError(f"LUCID {label} photo is not 512x512: {filename}")
        return ids

    train_ids = check_split(train, "training", data_root / "train")
    validation_ids = check_split(validation, "validation", data_root / "val")
    if train_ids & validation_ids:
        raise RuntimeError("LUCID source-photo train/validation leakage was detected.")
    previous = payload.get("previous_v6_training")
    if not isinstance(previous, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(previous.get("manifest_sha256", ""))):
        raise RuntimeError("LUCID source split is missing the previous V6 manifest fingerprint.")
    previous_count = previous.get("unique_source_ids_excluded")
    if not isinstance(previous_count, int) or previous_count < 50:
        raise RuntimeError("LUCID source split did not exclude enough previously trained photos.")

    for item in validation:
        lr_name = item.get("lr_file")
        if not isinstance(lr_name, str) or Path(lr_name).name != lr_name:
            raise RuntimeError("LUCID validation LR filename is invalid.")
        lr_path = data_root / "benchmark" / "x2" / lr_name
        if not lr_path.is_file() or hashlib.sha256(lr_path.read_bytes()).hexdigest() != item.get("lr_sha256"):
            raise RuntimeError(f"LUCID validation LR SHA-256 mismatch: {lr_name}")
        with Image.open(lr_path) as image:
            if image.size != (256, 256):
                raise RuntimeError(f"LUCID validation LR is not 256x256: {lr_name}")

    return {
        "dataset_id": payload["dataset_id"],
        "revision": payload["revision"],
        "license": payload["license"],
        "train_source_photos": len(train_ids),
        "validation_source_photos": len(validation_ids),
        "train_source_overlap": 0,
        "validation_source_overlap": 0,
        "previous_v6_training_source_photos_excluded": previous_count,
        "shards_used": len(payload.get("shards", [])),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }


def audit_dataset(data_root: Path, provenance: str) -> dict[str, Any]:
    if len(provenance.strip()) < 12:
        raise RuntimeError("Dataset provenance must describe source and training/distribution rights.")
    train, train_rejected = scan_split(data_root / "train")
    validation, val_rejected = scan_split(data_root / "val")
    overlap = set(train).intersection(validation)
    if overlap:
        raise RuntimeError(f"Dataset leakage: {len(overlap)} byte-identical image(s) occur in train and val.")
    test: dict[str, str] = {}
    test_rejected: list[dict[str, Any]] = []
    test_dir = data_root / "test"
    if test_dir.exists():
        test, test_rejected = scan_split(test_dir)
        if set(test).intersection(train):
            raise RuntimeError("Dataset leakage: test contains images already present in train.")
        if set(test).intersection(validation):
            raise RuntimeError("Dataset leakage: test contains images already present in val.")
    report: dict[str, Any] = {
        "schema_version": 1,
        "train_images": len(train),
        "validation_images": len(validation),
        "test_images": len(test),
        "train_content_sha256": hashlib.sha256("".join(sorted(train)).encode()).hexdigest(),
        "validation_content_sha256": hashlib.sha256("".join(sorted(validation)).encode()).hexdigest(),
        "test_content_sha256": hashlib.sha256("".join(sorted(test)).encode()).hexdigest(),
        "train_rejected": train_rejected,
        "validation_rejected": val_rejected,
        "test_rejected": test_rejected,
        "dataset_provenance": provenance.strip(),
        "exact_content_overlap": 0,
    }
    groups = audit_source_groups(data_root)
    if groups is not None:
        report["source_groups"] = groups
    lucid = audit_lucid_ingestion(data_root)
    if lucid is not None:
        report["lucid_ingestion"] = lucid
    uhd_iqa = audit_uhd_iqa_manifest(data_root)
    if uhd_iqa is not None:
        report["uhd_iqa"] = uhd_iqa
    lucid_source_split = audit_lucid_source_split_manifest(data_root)
    if lucid_source_split is not None:
        report["lucid_source_split"] = lucid_source_split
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
