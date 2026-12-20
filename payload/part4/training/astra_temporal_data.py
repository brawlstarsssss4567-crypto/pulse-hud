"""Audited sequence dataset for PULSE DLSS v5 Astra temporal reconstruction."""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MANIFEST_NAME = "astra_temporal_manifest.json"
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
SPLITS = ("train", "validation", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_asset(root: Path, value: Any, field: str) -> tuple[Path, str]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty relative path.")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{field} must not escape the temporal dataset directory.")
    resolved = (root / relative).resolve()
    if root != resolved and root not in resolved.parents:
        raise ValueError(f"{field} resolves outside the temporal dataset directory.")
    if not resolved.is_file():
        raise ValueError(f"{field} does not exist: {value}")
    return resolved, relative.as_posix()


def _read_image_size(path: Path, field: str) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
    except Exception as error:
        raise ValueError(f"{field} is not a readable image: {path.name}") from error
    if width < 2 or height < 2 or width % 2 or height % 2:
        raise ValueError(f"{field} must have positive even dimensions for exact x2 pairing.")
    return width, height


def _validate_motion_archive(path: Path, lr_width: int, lr_height: int, sample_id: str) -> None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "backward_flow" not in archive or "motion_confidence" not in archive:
                raise ValueError(
                    f"Temporal sample {sample_id} motion archive needs backward_flow and motion_confidence."
                )
            flow = np.asarray(archive["backward_flow"], dtype=np.float32)
            confidence = np.asarray(archive["motion_confidence"], dtype=np.float32)
            guides = (
                np.asarray(archive["scene_guides"], dtype=np.float32)
                if "scene_guides" in archive else None
            )
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"Cannot read motion archive for {sample_id}: {error}") from error

    if flow.shape != (2, lr_height, lr_width):
        raise ValueError(
            f"{sample_id} backward_flow must be [2,{lr_height},{lr_width}] in low-resolution pixel units."
        )
    if confidence.shape == (lr_height, lr_width):
        confidence = confidence[None, ...]
    if confidence.shape != (1, lr_height, lr_width):
        raise ValueError(f"{sample_id} motion_confidence must be [1,H,W] or [H,W].")
    if not np.isfinite(flow).all() or not np.isfinite(confidence).all():
        raise ValueError(f"{sample_id} motion archive contains non-finite values.")
    if np.any(confidence < 0.0) or np.any(confidence > 1.0):
        raise ValueError(f"{sample_id} motion_confidence values must be in [0,1].")
    if guides is not None:
        if guides.shape != (7, lr_height, lr_width) or not np.isfinite(guides).all():
            raise ValueError(f"{sample_id} scene_guides must be finite [7,H,W] or be omitted.")


def audit_astra_temporal_dataset(
    data_root: Path,
    *,
    patch_size: int = 64,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Validate licensing, whole-source splits, asset hashes, and motion tensor ABI."""
    root = Path(data_root).resolve()
    manifest = Path(manifest_path) if manifest_path else root / MANIFEST_NAME
    if patch_size < 1:
        raise ValueError("patch_size must be positive.")
    if not manifest.is_file():
        raise ValueError(f"Temporal manifest is missing: {manifest}")

    raw_manifest = manifest.read_bytes()
    try:
        payload = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot parse temporal manifest: {error}") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported Astra temporal manifest schema.")
    provenance = payload.get("dataset_provenance")
    split_policy = payload.get("split_policy")
    if not isinstance(provenance, str) or len(provenance.strip()) < 12:
        raise ValueError("dataset_provenance must identify the sources and licence terms.")
    if not isinstance(split_policy, str) or "whole-source" not in split_policy:
        raise ValueError("split_policy must declare a whole-source split with no clip leakage.")

    sources = payload.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("Temporal manifest must contain a non-empty sources list.")

    split_samples: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    split_source_ids: dict[str, set[str]] = {split: set() for split in SPLITS}
    source_ids: set[str] = set()
    source_hash_splits: dict[str, str] = {}
    asset_hash_splits: dict[str, str] = {}
    asset_path_splits: dict[str, str] = {}
    sample_ids: set[str] = set()

    for source_number, source in enumerate(sources, start=1):
        if not isinstance(source, dict):
            raise ValueError(f"Source entry {source_number} must be an object.")
        source_id = source.get("id")
        split = source.get("split")
        source_sha256 = source.get("source_sha256")
        if not isinstance(source_id, str) or not SOURCE_ID_RE.fullmatch(source_id):
            raise ValueError(f"Source entry {source_number} has an invalid source id.")
        if source_id in source_ids:
            raise ValueError(f"Duplicate source id: {source_id}")
        source_ids.add(source_id)
        if split not in SPLITS:
            raise ValueError(f"Source {source_id} has an invalid split.")
        if not isinstance(source_sha256, str) or not SHA256_RE.fullmatch(source_sha256):
            raise ValueError(f"Source {source_id} needs a lowercase source SHA-256.")
        previous_split = source_hash_splits.get(source_sha256)
        if previous_split is not None:
            if previous_split != split:
                raise ValueError("Identical source video hashes cross train/validation/test splits.")
            raise ValueError(f"Duplicate source video content is listed more than once: {source_id}")
        source_hash_splits[source_sha256] = split

        required_text = ("title", "source_url", "license", "license_url", "attribution")
        for field in required_text:
            value = source.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Source {source_id} is missing {field}.")
        for field in ("source_url", "license_url"):
            if not source[field].startswith(("https://", "http://")):
                raise ValueError(f"Source {source_id} has an invalid {field}.")
        if source.get("training_allowed") is not True:
            raise ValueError(f"Source {source_id} has no training-use attestation.")
        if source.get("commercial_use_allowed") is not True:
            raise ValueError(f"Source {source_id} has no commercial-use attestation.")

        samples = source.get("samples")
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"Source {source_id} must contain at least one temporal sample.")
        split_source_ids[split].add(source_id)

        for sample_number, sample in enumerate(samples, start=1):
            if not isinstance(sample, dict):
                raise ValueError(f"Sample {source_id}/{sample_number} must be an object.")
            sample_id = sample.get("id")
            if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in sample_ids:
                raise ValueError("Every temporal sample needs a unique, non-empty id.")
            sample_ids.add(sample_id)

            hashes = sample.get("sha256")
            if not isinstance(hashes, dict):
                raise ValueError(f"Sample {sample_id} must contain a sha256 map.")
            asset_paths: dict[str, str] = {}
            asset_hashes: dict[str, str] = {}
            for field in ("previous_hr", "current_hr", "motion_npz"):
                path, relative = _safe_asset(root, sample.get(field), f"{sample_id}.{field}")
                expected = hashes.get(field)
                if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
                    raise ValueError(f"{sample_id}.{field} needs a lowercase SHA-256.")
                actual = sha256_file(path)
                if actual != expected:
                    raise ValueError(f"{sample_id}.{field} SHA-256 does not match the manifest.")
                prior_path_split = asset_path_splits.setdefault(relative, split)
                if prior_path_split != split:
                    raise ValueError("A temporal asset path crosses dataset splits.")
                # Pixel-identical HR frames across splits are leakage. Motion
                # archives are auxiliary numeric labels: identical zero-flow or
                # confidence maps are valid across independent source videos.
                if field in {"previous_hr", "current_hr"}:
                    prior_hash_split = asset_hash_splits.setdefault(actual, split)
                    if prior_hash_split != split:
                        raise ValueError("Identical HR frame content crosses dataset splits.")
                asset_paths[field] = relative
                asset_hashes[field] = actual

            previous_path = root / asset_paths["previous_hr"]
            current_path = root / asset_paths["current_hr"]
            previous_size = _read_image_size(previous_path, f"{sample_id}.previous_hr")
            current_size = _read_image_size(current_path, f"{sample_id}.current_hr")
            if previous_size != current_size:
                raise ValueError(f"{sample_id} previous/current HR frame dimensions do not match.")
            width, height = current_size
            lr_width, lr_height = width // 2, height // 2
            if lr_width < patch_size or lr_height < patch_size:
                raise ValueError(
                    f"{sample_id} frames are too small for a {patch_size}px LR patch."
                )
            _validate_motion_archive(
                root / asset_paths["motion_npz"], lr_width, lr_height, sample_id
            )
            split_samples[split].append({
                "id": sample_id,
                "source_id": source_id,
                "source_sha256": source_sha256,
                "split": split,
                "previous_hr": asset_paths["previous_hr"],
                "current_hr": asset_paths["current_hr"],
                "motion_npz": asset_paths["motion_npz"],
                "sha256": asset_hashes,
                "license": source["license"],
                "source_url": source["source_url"],
                "license_url": source["license_url"],
                "attribution": source["attribution"],
            })

    missing = [split for split in SPLITS if not split_samples[split]]
    if missing:
        raise ValueError(f"Temporal dataset requires non-empty train, validation and test splits: {missing}")
    counts = {split: len(split_samples[split]) for split in SPLITS}
    source_counts = {split: len(split_source_ids[split]) for split in SPLITS}
    manifest_hash = hashlib.sha256(raw_manifest).hexdigest()
    asset_hashes = sorted(
        digest
        for split_records in split_samples.values()
        for item in split_records
        for digest in item["sha256"].values()
    )
    fingerprint_payload = json.dumps(
        {"manifest_sha256": manifest_hash, "asset_sha256": asset_hashes},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    dataset_fingerprint = hashlib.sha256(fingerprint_payload).hexdigest()
    return {
        "schema_version": 1,
        "manifest_sha256": manifest_hash,
        "dataset_fingerprint": dataset_fingerprint,
        "dataset_provenance": provenance.strip(),
        "split_policy": split_policy,
        "sample_counts": counts,
        "source_counts": source_counts,
        "source_group_split_verified": True,
        "train_samples": split_samples["train"],
        "validation_samples": split_samples["validation"],
        "test_samples": split_samples["test"],
    }


class AstraTemporalDataset(Dataset):
    """Load paired HR frames and aligned LR-space motion/G-buffer sidecars."""

    def __init__(
        self,
        data_root: Path,
        audit: dict[str, Any],
        split: str,
        *,
        patch_size: int = 64,
        max_samples: int = 0,
    ) -> None:
        if split not in SPLITS:
            raise ValueError("split must be train, validation or test.")
        if patch_size < 1 or max_samples < 0:
            raise ValueError("patch_size must be positive and max_samples cannot be negative.")
        self.data_root = Path(data_root).resolve()
        self.split = split
        self.training = split == "train"
        self.patch_size = int(patch_size)
        self.samples = list(audit[f"{split}_samples"])
        if max_samples:
            self.samples = self.samples[:max_samples]
        if not self.samples:
            raise ValueError(f"No temporal samples found in split {split}.")

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _tensor(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self.samples[index]
        with Image.open(self.data_root / record["previous_hr"]) as image:
            previous_hr = image.convert("RGB")
        with Image.open(self.data_root / record["current_hr"]) as image:
            current_hr = image.convert("RGB")
        if previous_hr.size != current_hr.size:
            raise RuntimeError(f"Temporal sample {record['id']} frame dimensions changed after audit.")

        width, height = current_hr.size
        lr_width, lr_height = width // 2, height // 2
        patch = self.patch_size
        max_x, max_y = lr_width - patch, lr_height - patch
        left = random.randint(0, max_x) if self.training and max_x else max_x // 2
        top = random.randint(0, max_y) if self.training and max_y else max_y // 2

        previous_lr = previous_hr.resize((lr_width, lr_height), Image.Resampling.BICUBIC)
        current_lr = current_hr.resize((lr_width, lr_height), Image.Resampling.BICUBIC)
        low_crop = (left, top, left + patch, top + patch)
        high_crop = (2 * left, 2 * top, 2 * (left + patch), 2 * (top + patch))

        with np.load(self.data_root / record["motion_npz"], allow_pickle=False) as archive:
            flow = np.asarray(archive["backward_flow"], dtype=np.float32)
            confidence = np.asarray(archive["motion_confidence"], dtype=np.float32)
            guides = (
                np.asarray(archive["scene_guides"], dtype=np.float32)
                if "scene_guides" in archive
                else np.zeros((7, lr_height, lr_width), dtype=np.float32)
            )

        if confidence.ndim == 2:
            confidence = confidence[None, ...]
        x0, y0, x1, y1 = low_crop
        flow = flow[:, y0:y1, x0:x1]
        confidence = confidence[:, y0:y1, x0:x1]
        guides = guides[:, y0:y1, x0:x1]

        def image_tensor(image: Image.Image) -> torch.Tensor:
            pixels = np.asarray(image, dtype=np.float32).copy() / 255.0
            return self._tensor(pixels).permute(2, 0, 1)

        sample = {
            "current_lr": image_tensor(current_lr.crop(low_crop)),
            "previous_lr": image_tensor(previous_lr.crop(low_crop)),
            "backward_flow": self._tensor(flow),
            "motion_confidence": self._tensor(confidence),
            "scene_guides": self._tensor(guides),
            "target_hr": image_tensor(current_hr.crop(high_crop)),
            "sample_id": record["id"],
            "source_id": record["source_id"],
        }

        # Apply the same geometric transform to every aligned tensor. Flow is a
        # vector field, so its corresponding component must change sign on flip.
        if self.training and random.random() < 0.5:
            for key in ("current_lr", "previous_lr", "backward_flow", "motion_confidence", "scene_guides", "target_hr"):
                sample[key] = torch.flip(sample[key], dims=(-1,))
            sample["backward_flow"][0].neg_()
        if self.training and random.random() < 0.5:
            for key in ("current_lr", "previous_lr", "backward_flow", "motion_confidence", "scene_guides", "target_hr"):
                sample[key] = torch.flip(sample[key], dims=(-2,))
            sample["backward_flow"][1].neg_()
        return sample
