"""Rebuild one audited 512-scene LUCID holdout from its immutable split manifest.

Only shards containing held-out images are downloaded. Both the HR PNG and
bicubic x2 LR PNG are reconstructed as in the training workflow and verified
against the manifest SHA-256 values before evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_photo_crop(image: Image.Image, source_id: str) -> Image.Image:
    rgb = image.convert("RGB")
    if rgb.size == (512, 512):
        return rgb
    if rgb.width < 512 or rgb.height < 512:
        raise ValueError(f"Validation source {source_id} is smaller than 512x512.")
    digest = hashlib.sha256(source_id.encode("utf-8")).digest()
    left = int.from_bytes(digest[:8], "big") % (rgb.width - 511)
    top = int.from_bytes(digest[8:16], "big") % (rgb.height - 511)
    return rgb.crop((left, top, left + 512, top + 512))


def prepare_validation(
    split_manifest: Path,
    output_dir: Path,
    *,
    cache_dir: Path,
) -> dict[str, Any]:
    manifest_path = Path(split_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_id = manifest.get("dataset_id")
    revision = manifest.get("revision")
    license_name = str(manifest.get("license", "")).lower()
    samples = manifest.get("validation_samples")
    shard_rows = manifest.get("shards")
    training_samples = manifest.get("training_samples")

    if not isinstance(dataset_id, str) or "/" not in dataset_id:
        raise ValueError("Split manifest does not declare a Hugging Face dataset id.")
    if not isinstance(revision, str) or len(revision) < 40:
        raise ValueError("Split manifest must pin an immutable dataset revision.")
    if license_name != "cc0-1.0":
        raise ValueError(f"Validation dataset must be CC0-1.0, got {license_name!r}.")
    if not isinstance(samples, list) or len(samples) != 512:
        raise ValueError("Expected exactly 512 independently held-out validation scenes.")
    if not isinstance(shard_rows, list) or not isinstance(training_samples, list):
        raise ValueError("Split manifest is missing shard or training-photo evidence.")
    if manifest.get("new_source_split_overlap") != 0:
        raise ValueError("Split manifest reports source-photo overlap.")

    train_ids = {str(row.get("source_id", "")) for row in training_samples if isinstance(row, dict)}
    source_ids = [str(row.get("source_id", "")) for row in samples if isinstance(row, dict)]
    if len(source_ids) != len(samples) or any(not value for value in source_ids):
        raise ValueError("Validation source IDs are missing.")
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Validation source IDs are duplicated.")
    if train_ids & set(source_ids):
        raise ValueError("Source-photo leakage exists between train and validation in the supplied manifest.")

    shard_hashes = {
        str(row.get("file")): str(row.get("sha256"))
        for row in shard_rows
        if isinstance(row, dict)
    }
    required_shards = sorted({str(row.get("source_shard", "")) for row in samples})
    if any(not shard for shard in required_shards):
        raise ValueError("A validation scene has no source shard reference.")
    missing_hashes = [shard for shard in required_shards if shard not in shard_hashes]
    if missing_hashes:
        raise ValueError(f"Validation manifest is missing shard SHA-256 evidence: {missing_hashes}")

    api = HfApi()
    info = api.dataset_info(dataset_id, revision=revision)
    resolved_revision = str(getattr(info, "sha", ""))
    if resolved_revision != revision:
        raise RuntimeError("Hugging Face dataset revision did not resolve to the manifest's exact commit.")
    card = getattr(info, "card_data", None)
    card_license = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
    if str(card_license or "").strip().lower() != "cc0-1.0":
        raise RuntimeError(f"Hugging Face dataset card licence is not CC0-1.0: {card_license!r}")

    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty diagnostic dataset: {output}")
    hr_root = output / "val"
    lr_root = output / "benchmark" / "x2"
    hr_root.mkdir(parents=True, exist_ok=True)
    lr_root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    samples_by_shard: dict[str, dict[str, dict[str, Any]]] = {}
    for row in samples:
        shard = str(row["source_shard"])
        member = str(row["source_member"])
        if member in samples_by_shard.setdefault(shard, {}):
            raise ValueError(f"Duplicate validation member in manifest: {shard}:{member}")
        samples_by_shard[shard][member] = row

    reconstructed = 0
    for shard in required_shards:
        archive_path = Path(hf_hub_download(
            repo_id=dataset_id,
            filename=shard,
            repo_type="dataset",
            revision=revision,
            cache_dir=str(cache_dir),
        ))
        actual_shard_hash = sha256_file(archive_path)
        if actual_shard_hash != shard_hashes[shard]:
            raise RuntimeError(f"Immutable shard hash mismatch for {shard}.")

        pending = dict(samples_by_shard[shard])
        with tarfile.open(archive_path, "r:*") as archive:
            for member in archive:
                if not member.isfile() or member.name not in pending:
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"Cannot extract {member.name!r} from {shard}.")
                row = pending.pop(member.name)
                with extracted:
                    with Image.open(extracted) as image:
                        high = source_photo_crop(image, str(row["source_id"]))
                file_name = str(row.get("file", ""))
                lr_file = str(row.get("lr_file", ""))
                if Path(file_name).name != file_name or not file_name.endswith(".png"):
                    raise ValueError(f"Invalid HR validation path in manifest: {file_name!r}")
                if Path(lr_file).name != lr_file or not lr_file.endswith(".png"):
                    raise ValueError(f"Invalid LR validation path in manifest: {lr_file!r}")
                hr_path = hr_root / file_name
                lr_path = lr_root / lr_file
                high.save(hr_path, format="PNG", compress_level=2)
                high.resize((256, 256), resample=Image.Resampling.BICUBIC).save(
                    lr_path, format="PNG", compress_level=2
                )
                if sha256_file(hr_path) != row.get("hr_sha256"):
                    raise RuntimeError(f"Reconstructed HR hash mismatch: {file_name}.")
                if sha256_file(lr_path) != row.get("lr_sha256"):
                    raise RuntimeError(f"Reconstructed bicubic LR hash mismatch: {lr_file}.")
                reconstructed += 1
        if pending:
            raise RuntimeError(
                f"Could not recover {len(pending)} validation members from immutable shard {shard}."
            )

    report = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "revision": revision,
        "license": license_name,
        "split_manifest_sha256": sha256_file(manifest_path),
        "validation_scenes": reconstructed,
        "unique_validation_source_ids": len(set(source_ids)),
        "train_validation_source_id_overlap": len(train_ids & set(source_ids)),
        "source_shards_downloaded": len(required_shards),
        "source_split_verified": True,
        "hr_and_lr_hashes_verified": True,
        "resize_method": "Pillow Image.Resampling.BICUBIC 512x512 -> 256x256, PNG compress_level=2",
        "hr_dir": str(hr_root),
        "lr_dir": str(lr_root),
    }
    (output / "validation_reconstruction_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(
        prepare_validation(args.manifest, args.output, cache_dir=args.cache_dir),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
