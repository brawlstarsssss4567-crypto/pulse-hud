"""Build a source-photo-disjoint 2048/512 CC0 LUCID-HC512 corpus.

The source-photo identifier is the numeric suffix of a WebDataset tile member,
e.g. 00001_1637072.png -> source_id 1637072. One tile per source ID is kept.
Previously trained source IDs are read from the pinned V6 training manifest
and excluded before the new train/validation split is selected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

DATASET_REPO = "Phips/lucid-cc0-v2-hc-512"
DATASET_URL = "https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc-512"
LICENSE = "cc0-1.0"
SOURCE_ID_RE = re.compile(r"^[0-9]{3,}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_photo_id(member_name: str) -> str | None:
    """Extract the original PxHere photo identifier from a LUCID tile key."""
    basename = PurePosixPath(member_name.replace("\\", "/")).name
    stem = Path(basename).stem
    if "_" not in stem:
        return None
    candidate = stem.rsplit("_", 1)[1]
    return candidate if SOURCE_ID_RE.fullmatch(candidate) else None


def load_previously_used_source_ids(manifest_path: Path) -> set[str]:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Previous V6 ingestion manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    training = payload.get("training") if isinstance(payload, dict) else None
    samples = training.get("samples") if isinstance(training, dict) else None
    if not isinstance(samples, list) or len(samples) < 100:
        raise RuntimeError("Previous V6 manifest does not contain enough source tile records to prevent reuse.")
    used: set[str] = set()
    for sample in samples:
        source_id = source_photo_id(str(sample))
        if source_id is None:
            raise RuntimeError(f"Cannot recover previous source-photo ID from tile key: {sample!r}")
        used.add(source_id)
    if len(used) < 50:
        raise RuntimeError("Previous V6 training manifest resolves to too few unique source-photo IDs.")
    return used


def card_license(info: Any) -> str | None:
    card = getattr(info, "card_data", None)
    value = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
    return str(value).strip().lower() if value else None


def _release_hub_file(path: Path, cache_dir: Path) -> None:
    """Release a processed HF cache symlink/blob without touching outside paths."""
    cache_root = Path(cache_dir).resolve()
    candidate = Path(path)
    try:
        candidate.absolute().relative_to(cache_root)
    except ValueError:
        return
    was_symlink = candidate.is_symlink()
    resolved = candidate.resolve()
    if candidate.exists() or was_symlink:
        candidate.unlink()
    if was_symlink:
        try:
            resolved.relative_to(cache_root)
        except ValueError:
            return
        if resolved.is_file() and resolved.parent.name == "blobs":
            resolved.unlink()


def prepare_lucid_source_split(
    output: Path,
    *,
    train_images: int = 2048,
    validation_scenes: int = 512,
    seed: int = 20261220,
    cache_dir: Path,
    previous_manifest: Path,
    max_shards: int = 12,
) -> dict[str, Any]:
    if train_images < 1 or validation_scenes < 1 or seed < 0 or max_shards < 1:
        raise ValueError("Counts and max_shards must be positive; seed cannot be negative.")
    output = Path(output).resolve()
    cache_dir = Path(cache_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset directory: {output}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    previous_ids = load_previously_used_source_ids(previous_manifest)

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(DATASET_REPO, revision="main")
    revision = str(getattr(info, "sha", ""))
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision, re.IGNORECASE):
        raise RuntimeError("Hugging Face did not return an immutable LUCID-HC512 revision.")
    license_value = card_license(info)
    if license_value != LICENSE:
        raise RuntimeError(f"Expected {LICENSE} licence, received {license_value!r}.")

    repo_files = api.list_repo_files(DATASET_REPO, repo_type="dataset", revision=revision)
    shards = sorted(
        name for name in repo_files
        if re.fullmatch(r"shard-\d+\.tar", Path(name).name, re.IGNORECASE)
    )
    if not shards:
        raise RuntimeError("Pinned LUCID-HC512 revision contains no shard-*.tar files.")

    target_candidates = train_images + validation_scenes
    candidate_records: dict[str, dict[str, Any]] = {}
    shard_records: list[dict[str, Any]] = []
    skipped_previous = 0
    skipped_small = 0
    skipped_bad_key = 0

    with tempfile.TemporaryDirectory(prefix="pulse-lucid-hc512-candidates-", dir=output.parent) as temp_dir:
        candidate_root = Path(temp_dir)
        for shard_name in shards[:max_shards]:
            download_args: dict[str, Any] = {
                "repo_id": DATASET_REPO,
                "filename": shard_name,
                "repo_type": "dataset",
                "revision": revision,
                "cache_dir": str(cache_dir),
            }
            archive_path = Path(hf_hub_download(**download_args))
            archive_sha256 = sha256_file(archive_path)
            shard_new = 0
            try:
                with tarfile.open(archive_path, "r:*") as archive:
                    for member in archive:
                        if not member.isfile():
                            continue
                        suffix = Path(member.name).suffix.lower()
                        if suffix != ".png":
                            continue
                        source_id = source_photo_id(member.name)
                        if source_id is None:
                            skipped_bad_key += 1
                            continue
                        if source_id in previous_ids:
                            skipped_previous += 1
                            continue
                        if source_id in candidate_records:
                            continue
                        raw = archive.extractfile(member)
                        if raw is None:
                            continue
                        try:
                            with Image.open(raw) as image:
                                image.load()
                                rgb = image.convert("RGB")
                                if rgb.width < 512 or rgb.height < 512:
                                    skipped_small += 1
                                    continue
                                if rgb.size != (512, 512):
                                    # Keep a deterministic 512x512 view if an upstream
                                    # shard member has non-standard dimensions.
                                    max_x = rgb.width - 512
                                    max_y = rgb.height - 512
                                    digest = hashlib.sha256(source_id.encode("utf-8")).digest()
                                    left = int.from_bytes(digest[:8], "big") % (max_x + 1)
                                    top = int.from_bytes(digest[8:16], "big") % (max_y + 1)
                                    rgb = rgb.crop((left, top, left + 512, top + 512))
                                candidate_path = candidate_root / f"{source_id}.png"
                                rgb.save(candidate_path, format="PNG", compress_level=2)
                        except Exception:
                            continue
                        candidate_records[source_id] = {
                            "source_id": source_id,
                            "source_shard": shard_name,
                            "source_member": member.name,
                            "candidate_path": str(candidate_path),
                            "sha256": sha256_file(candidate_path),
                        }
                        shard_new += 1
                        if len(candidate_records) >= target_candidates:
                            break
            finally:
                shard_records.append({
                    "file": shard_name,
                    "sha256": archive_sha256,
                    "new_source_photos": shard_new,
                })
                _release_hub_file(archive_path, cache_dir)
            print(
                json.dumps({
                    "event": "lucid_hc512_shard_processed",
                    "shard": shard_name,
                    "new_source_photos_this_shard": shard_new,
                    "unique_new_source_photos_total": len(candidate_records),
                    "required_total": train_images + validation_scenes,
                    "shards_processed": len(shard_records),
                }),
                flush=True,
            )

            if len(candidate_records) >= target_candidates:
                break

        if len(candidate_records) < train_images + validation_scenes:
            raise RuntimeError(
                f"Only {len(candidate_records)} new unique source photos were collected "
                f"from {len(shard_records)} shards; need {train_images + validation_scenes}. "
                "Increase max_shards or inspect source-key coverage."
            )

        candidates = list(candidate_records.values())
        random.Random(seed).shuffle(candidates)
        selected_train = candidates[:train_images]
        selected_validation = candidates[train_images:train_images + validation_scenes]
        train_ids = {row["source_id"] for row in selected_train}
        validation_ids = {row["source_id"] for row in selected_validation}
        if len(train_ids) != train_images or len(validation_ids) != validation_scenes:
            raise RuntimeError("LUCID source split contains duplicate photo identifiers.")
        if train_ids & validation_ids or (train_ids | validation_ids) & previous_ids:
            raise RuntimeError("LUCID source-photo overlap with train, validation or previous V6 training was detected.")

        (output / "train").mkdir(parents=True, exist_ok=True)
        (output / "val").mkdir(parents=True, exist_ok=True)
        (output / "benchmark" / "x2").mkdir(parents=True, exist_ok=True)
        train_manifest = []
        validation_manifest = []

        for index, row in enumerate(selected_train):
            name = f"train_{index:05d}.png"
            target = output / "train" / name
            Image.open(row["candidate_path"]).convert("RGB").save(target, format="PNG", compress_level=2)
            train_manifest.append({
                "source_id": row["source_id"],
                "source_split": "new_train",
                "source_shard": row["source_shard"],
                "source_member": row["source_member"],
                "file": name,
                "sha256": sha256_file(target),
            })

        for index, row in enumerate(selected_validation):
            name = f"scene_{index:04d}.png"
            hr_path = output / "val" / name
            lr_path = output / "benchmark" / "x2" / name
            with Image.open(row["candidate_path"]) as image:
                high = image.convert("RGB")
                high.save(hr_path, format="PNG", compress_level=2)
                low = high.resize((256, 256), resample=Image.Resampling.BICUBIC)
                low.save(lr_path, format="PNG", compress_level=2)
            validation_manifest.append({
                "source_id": row["source_id"],
                "source_split": "held_out_source_group",
                "source_shard": row["source_shard"],
                "source_member": row["source_member"],
                "file": name,
                "hr_sha256": sha256_file(hr_path),
                "lr_file": name,
                "lr_sha256": sha256_file(lr_path),
            })

    manifest = {
        "schema_version": 1,
        "dataset_id": DATASET_REPO,
        "dataset_url": DATASET_URL,
        "revision": revision,
        "license": license_value,
        "seed": seed,
        "train_images": train_images,
        "validation_scenes": validation_scenes,
        "source_id_rule": "numeric suffix after the final underscore in each LUCID WebDataset member filename",
        "split_policy": "one tile per source photo; source IDs held out before training; random deterministic split after exclusion of prior V6 training source IDs",
        "previous_v6_training": {
            "manifest_sha256": sha256_file(previous_manifest),
            "unique_source_ids_excluded": len(previous_ids),
            "source_ids_sha256": hashlib.sha256("\n".join(sorted(previous_ids)).encode()).hexdigest(),
        },
        "new_source_split_overlap": 0,
        "shards": shard_records,
        "skipped_previous_training_source_tiles": skipped_previous,
        "skipped_small_images": skipped_small,
        "skipped_unrecognized_source_keys": skipped_bad_key,
        "training_samples": train_manifest,
        "validation_samples": validation_manifest,
    }
    (output / "lucid_source_split.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "ATTRIBUTION.txt").write_text(
        "PULSE DLSS V6 expanded training corpus\n"
        f"Dataset: {DATASET_REPO}\n"
        "Licence: CC0-1.0 as declared by the dataset maintainers.\n"
        "One tile per original source-photo ID was selected from the pinned WebDataset shards.\n"
        f"Training: {train_images} source photos; validation: {validation_scenes} different source photos.\n"
        f"Previous V6 training source IDs excluded: {len(previous_ids)}.\n"
        "Per-source IDs, shard/member provenance, revisions and SHA-256 values are in lucid_source_split.json.\n",
        encoding="utf-8",
    )
    return {
        "train_images": len(train_manifest),
        "validation_scenes": len(validation_manifest),
        "train_unique_sources": len(train_ids),
        "validation_unique_sources": len(validation_ids),
        "source_overlap": 0,
        "previous_v6_sources_excluded": len(previous_ids),
        "shards_used": len(shard_records),
        "dataset_revision": revision,
        "license": license_value,
        "manifest_sha256": sha256_file(output / "lucid_source_split.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-images", type=int, default=2048)
    parser.add_argument("--validation-scenes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--previous-manifest", type=Path, required=True)
    parser.add_argument("--max-shards", type=int, default=12)
    args = parser.parse_args()
    result = prepare_lucid_source_split(
        args.output,
        train_images=args.train_images,
        validation_scenes=args.validation_scenes,
        seed=args.seed,
        cache_dir=args.cache_dir,
        previous_manifest=args.previous_manifest,
        max_shards=args.max_shards,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
