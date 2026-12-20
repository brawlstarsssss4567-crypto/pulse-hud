"""Reconstruct the verified historical LUCID training sources and unite them with new HC512 photos.

V3 trained on the first 2,048 un-cropped LUCID tiles. V4 and V5 Unified shared
the first 8,192 deterministic 128px crops. V5 Astra and the V6 baseline shared
the first 256 crops. This script reproduces those three historical pixel-hash
manifests, groups all tiles by original photo ID, keeps one crop per source
photo, then appends 2,048 new HC512 source photos and reserves 512 disjoint
HC512 scenes for validation.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

BASE_REPO = "Phips/lucid-cc0-v2"
BASE_REVISION = "b074d1c83ce156ea4cfac762a1090d02c9b52545"
NEW_REPO = "Phips/lucid-cc0-v2-hc-512"
LICENSE = "cc0-1.0"
CROP_SIZE = 128
CROP_SEED = 20261219
V3_TILE_COUNT = 2048
V5_ASTRA_TILE_COUNT = 256
V4_TILE_COUNT = 8192
EXPECTED_V3_HASH = "0dccedc26971f653f5f5b3ea2e58d4e491b42c7f4266fec2d232a7209912b4a9"
EXPECTED_V4_V5_HASH = "fdbfd0027c7e73ac471041e5f521fd9f6141e15365818c37a6b862b0c2b5b594"
EXPECTED_V5_ASTRA_HASH = "ea8b28766bdc7d87816538c94945596262c968634746a42e3f86cbb80cd754d4"
SOURCE_ID_RE = re.compile(r"^[0-9]{3,}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_photo_id(member_name: str) -> str | None:
    basename = PurePosixPath(member_name.replace("\\", "/")).name
    stem = Path(basename).stem
    if "_" not in stem:
        return None
    candidate = stem.rsplit("_", 1)[1]
    return candidate if SOURCE_ID_RE.fullmatch(candidate) else None


def pixel_digest(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(rgb.width.to_bytes(4, "big"))
    digest.update(rgb.height.to_bytes(4, "big"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def aggregate_content_hash(digests: list[str]) -> str:
    return hashlib.sha256("".join(sorted(set(digests))).encode("utf-8")).hexdigest()


def legacy_png_file_digest(image: Image.Image) -> str:
    """Reproduce V3's original audit: SHA-256 of its optimized RGB PNG bytes."""
    if image.mode != "RGB":
        raise ValueError("Historical V3 file hashing requires the exact RGB image from its extractor.")
    buffer = io.BytesIO()
    # V3 saved the already-converted RGB image directly; do not convert it a
    # second time because PNG ancillary metadata may be normalized differently.
    image.save(buffer, format="PNG", optimize=True)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def historical_crop(image: Image.Image, member_name: str) -> Image.Image:
    rgb = image.convert("RGB")
    if rgb.width < CROP_SIZE or rgb.height < CROP_SIZE:
        raise ValueError(f"Historical source tile is smaller than {CROP_SIZE}px: {member_name}")
    digest = hashlib.sha256(f"{CROP_SEED}:{member_name}".encode("utf-8")).digest()
    max_x, max_y = rgb.width - CROP_SIZE, rgb.height - CROP_SIZE
    left = int.from_bytes(digest[:8], "big") % (max_x + 1)
    top = int.from_bytes(digest[8:16], "big") % (max_y + 1)
    return rgb.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))


def _card_license(info: Any) -> str | None:
    card = getattr(info, "card_data", None)
    value = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
    return str(value).strip().lower() if value else None


def _release_cached_archive(path: Path, cache_dir: Path) -> None:
    root = cache_dir.resolve()
    candidate = Path(path)
    try:
        candidate.absolute().relative_to(root)
    except ValueError:
        return
    was_symlink = candidate.is_symlink()
    resolved = candidate.resolve()
    if candidate.exists() or was_symlink:
        candidate.unlink()
    if was_symlink:
        try:
            resolved.relative_to(root)
        except ValueError:
            return
        if resolved.is_file() and resolved.parent.name == "blobs":
            resolved.unlink()


def _load_previous_v6_ids(manifest_path: Path) -> tuple[set[str], str]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    training = payload.get("training") if isinstance(payload, dict) else None
    samples = training.get("samples") if isinstance(training, dict) else None
    if not isinstance(samples, list) or len(samples) < V5_ASTRA_TILE_COUNT:
        raise RuntimeError("Previous V6 ingestion manifest is incomplete; refusing to omit its training photos.")
    ids = {source_photo_id(str(sample)) for sample in samples}
    if None in ids or len(ids) < 50:
        raise RuntimeError("Could not reliably recover source-photo IDs from the previous V6 manifest.")
    return {str(value) for value in ids}, sha256_file(Path(manifest_path))


def _historical_tile_members(archive_path: Path, tile_limit: int):
    count = 0
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive:
            if not member.isfile() or Path(member.name).suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                continue
            raw = archive.extractfile(member)
            if raw is None:
                continue
            try:
                with Image.open(raw) as image:
                    rgb = image.convert("RGB")
                    if rgb.width < 128 or rgb.height < 128:
                        continue
                    count += 1
                    yield count, member.name, rgb.copy()
            except Exception:
                continue
            if count >= tile_limit:
                break


def _save_unique_image(
    image: Image.Image,
    target: Path,
    used_pixels: set[str],
) -> str | None:
    digest = pixel_digest(image)
    if digest in used_pixels:
        return None
    used_pixels.add(digest)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG", optimize=True)
    return digest


def prepare_historical_union(
    output: Path,
    *,
    previous_v6_manifest: Path,
    train_new_photos: int = 2048,
    validation_scenes: int = 512,
    max_new_shards: int = 64,
    seed: int = 20261220,
    cache_dir: Path,
    new_revision: str | None = None,
) -> dict[str, Any]:
    if train_new_photos < 1 or validation_scenes < 1 or max_new_shards < 1 or seed < 0:
        raise ValueError("Invalid training/validation count, shard limit or seed.")
    output = Path(output).resolve()
    cache_dir = Path(cache_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    previous_v6_ids, previous_v6_manifest_sha = _load_previous_v6_ids(previous_v6_manifest)
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    base_info = api.dataset_info(BASE_REPO, revision=BASE_REVISION)
    if str(getattr(base_info, "sha", "")) != BASE_REVISION:
        raise RuntimeError("Historical LUCID source did not resolve to the pinned V3–V5 revision.")
    base_license = _card_license(base_info)
    if base_license != LICENSE:
        raise RuntimeError(f"Historical LUCID licence mismatch: {base_license!r}")
    base_files = api.list_repo_files(BASE_REPO, repo_type="dataset", revision=BASE_REVISION)
    base_shards = sorted(
        name for name in base_files if re.fullmatch(r"shard-\d+\.tar", Path(name).name, re.I)
    )
    if len(base_shards) < 2:
        raise RuntimeError("The pinned historical LUCID revision no longer exposes its first two shards.")

    if new_revision is not None and not re.fullmatch(r"[0-9a-f]{40,64}", new_revision, re.I):
        raise ValueError("new_revision must be an immutable 40-64 character hexadecimal commit SHA.")
    requested_new_revision = new_revision
    new_info = api.dataset_info(NEW_REPO, revision=requested_new_revision or "main")
    new_revision = str(getattr(new_info, "sha", ""))
    if not re.fullmatch(r"[0-9a-f]{40,64}", new_revision, re.I):
        raise RuntimeError("The new HC512 dataset did not return an immutable revision.")
    if requested_new_revision is not None and new_revision.lower() != requested_new_revision.lower():
        raise RuntimeError("The new HC512 dataset did not resolve to the requested pinned revision.")
    new_license = _card_license(new_info)
    if new_license != LICENSE:
        raise RuntimeError(f"New HC512 dataset licence mismatch: {new_license!r}")
    new_files = api.list_repo_files(NEW_REPO, repo_type="dataset", revision=new_revision)
    new_shards = sorted(
        name for name in new_files if re.fullmatch(r"shard-\d+\.tar", Path(name).name, re.I)
    )
    if not new_shards:
        raise RuntimeError("No shards found in the HC512 dataset.")

    historical: dict[str, dict[str, Any]] = {}
    seen_pixels: set[str] = set()
    v3_raw_digests: list[str] = []
    v5_astra_crop_digests: list[str] = []
    v4_crop_digests: list[str] = []
    historical_shards: list[dict[str, str]] = []
    old_tile_count = 0

    with tempfile.TemporaryDirectory(prefix="pulse-historical-union-", dir=output.parent) as temp:
        temp_root = Path(temp)
        for shard_name in base_shards[:2]:
            archive_path = Path(hf_hub_download(
                repo_id=BASE_REPO,
                filename=shard_name,
                repo_type="dataset",
                revision=BASE_REVISION,
                cache_dir=str(cache_dir),
            ))
            shard_hash = sha256_file(archive_path)
            shard_start_count = old_tile_count
            try:
                remaining = V4_TILE_COUNT - old_tile_count
                for local_index, member_name, rgb in _historical_tile_members(archive_path, remaining):
                    tile_index = old_tile_count + 1
                    old_tile_count += 1
                    source_id = source_photo_id(member_name)
                    if source_id is None:
                        raise RuntimeError(f"Historical tile has no source-photo suffix: {member_name}")

                    if tile_index <= V3_TILE_COUNT:
                        v3_raw_digests.append(legacy_png_file_digest(rgb))
                    crop = historical_crop(rgb, member_name)
                    crop_digest = pixel_digest(crop)
                    if tile_index <= V5_ASTRA_TILE_COUNT:
                        v5_astra_crop_digests.append(crop_digest)
                    v4_crop_digests.append(crop_digest)

                    versions = []
                    if tile_index <= V3_TILE_COUNT:
                        versions.append("V3")
                    if tile_index <= V4_TILE_COUNT:
                        versions.extend(["V4", "V5_Unified"])
                    if source_id in previous_v6_ids:
                        versions.extend(["V5_Astra", "V6_Baseline"])

                    row = historical.get(source_id)
                    if row is None:
                        # Keep a single representative crop per original photograph.
                        target = temp_root / "historical" / f"{source_id}.png"
                        if _save_unique_image(crop, target, seen_pixels) is None:
                            # Pixel-identical image with a different source id is not
                            # allowed to inflate the unique-photo training set.
                            continue
                        historical[source_id] = {
                            "source_id": source_id,
                            "file": f"historical/{source_id}.png",
                            "sha256": sha256_file(target),
                            "width": crop.width,
                            "height": crop.height,
                            "source_dataset": BASE_REPO,
                            "source_revision": BASE_REVISION,
                            "source_shard": shard_name,
                            "source_member": member_name,
                            "historical_versions": versions,
                            "source_kind": "historical",
                        }
                    else:
                        row["historical_versions"] = sorted(set(row["historical_versions"]) | set(versions))
            finally:
                _release_cached_archive(archive_path, cache_dir)
            historical_shards.append({"file": shard_name, "sha256": shard_hash})
            print(json.dumps({
                "event": "historical_shard_processed",
                "shard": shard_name,
                "tiles_scanned": old_tile_count - shard_start_count,
                "tiles_scanned_total": old_tile_count,
                "unique_source_photos": len(historical),
            }), flush=True)
            if old_tile_count >= V4_TILE_COUNT:
                break

        if old_tile_count != V4_TILE_COUNT:
            raise RuntimeError(f"Expected {V4_TILE_COUNT} historical V4/V5 tiles; reconstructed {old_tile_count}.")
        historical_hashes = {
            "v3_raw_first_2048": aggregate_content_hash(v3_raw_digests),
            "v5_astra_first_256_crops": aggregate_content_hash(v5_astra_crop_digests),
            "v4_v5_unified_8192_crops": aggregate_content_hash(v4_crop_digests),
        }
        expected_hashes = {
            "v3_raw_first_2048": EXPECTED_V3_HASH,
            "v5_astra_first_256_crops": EXPECTED_V5_ASTRA_HASH,
            "v4_v5_unified_8192_crops": EXPECTED_V4_V5_HASH,
        }
        for key, expected in expected_hashes.items():
            if historical_hashes[key] != expected:
                raise RuntimeError(
                    f"Historical {key} reproduction failed: expected {expected}, got {historical_hashes[key]}. "
                    "Do not train on an unverified historical reconstruction."
                )
        if not previous_v6_ids.issubset(historical):
            missing = sorted(previous_v6_ids - set(historical))
            raise RuntimeError(f"Could not restore {len(missing)} previous V6 source photos from historical LUCID.")

        # New HC512 sources are selected only after the entire historical source-id
        # set has been recovered, so no old photograph can leak back into training.
        candidates: dict[str, dict[str, Any]] = {}
        processed_new_shards: list[dict[str, str]] = []
        skipped_historical = 0
        target_candidates = train_new_photos + validation_scenes
        for shard_name in new_shards[:max_new_shards]:
            archive_path = Path(hf_hub_download(
                repo_id=NEW_REPO,
                filename=shard_name,
                repo_type="dataset",
                revision=new_revision,
                cache_dir=str(cache_dir),
            ))
            shard_hash = sha256_file(archive_path)
            new_count = 0
            try:
                with tarfile.open(archive_path, "r:*") as archive:
                    for member in archive:
                        if not member.isfile() or Path(member.name).suffix.lower() != ".png":
                            continue
                        source_id = source_photo_id(member.name)
                        if source_id is None:
                            continue
                        if source_id in historical:
                            skipped_historical += 1
                            continue
                        if source_id in candidates:
                            continue
                        raw = archive.extractfile(member)
                        if raw is None:
                            continue
                        try:
                            with Image.open(raw) as image:
                                rgb = image.convert("RGB")
                                if rgb.size != (512, 512):
                                    if rgb.width < 512 or rgb.height < 512:
                                        continue
                                    digest = hashlib.sha256(source_id.encode("utf-8")).digest()
                                    left = int.from_bytes(digest[:8], "big") % (rgb.width - 511)
                                    top = int.from_bytes(digest[8:16], "big") % (rgb.height - 511)
                                    rgb = rgb.crop((left, top, left + 512, top + 512))
                                candidate_path = temp_root / "new_candidates" / f"{source_id}.png"
                                candidate_path.parent.mkdir(parents=True, exist_ok=True)
                                rgb.save(candidate_path, format="PNG", compress_level=2)
                        except Exception:
                            continue
                        candidates[source_id] = {
                            "source_id": source_id,
                            "candidate_path": str(candidate_path),
                            "source_shard": shard_name,
                            "source_member": member.name,
                        }
                        new_count += 1
                        if len(candidates) >= target_candidates:
                            break
            finally:
                _release_cached_archive(archive_path, cache_dir)
            processed_new_shards.append({"file": shard_name, "sha256": shard_hash})
            print(json.dumps({
                "event": "new_hc512_shard_processed",
                "shard": shard_name,
                "new_unique_source_photos": new_count,
                "candidate_total": len(candidates),
                "required": target_candidates,
            }), flush=True)
            if len(candidates) >= target_candidates:
                break
        if len(candidates) < target_candidates:
            raise RuntimeError(
                f"Only {len(candidates)} new HC512 source photos remain after historical exclusion; "
                f"need {target_candidates}. Increase max_new_shards or inspect the source corpus."
            )

        shuffled = list(candidates.values())
        random.Random(seed).shuffle(shuffled)
        selected_train = shuffled[:train_new_photos]
        selected_validation = shuffled[train_new_photos:target_candidates]
        if len(selected_train) != train_new_photos or len(selected_validation) != validation_scenes:
            raise RuntimeError("New HC512 train/validation split has incorrect counts.")
        new_train_ids = {row["source_id"] for row in selected_train}
        validation_ids = {row["source_id"] for row in selected_validation}
        historical_ids = set(historical)
        if historical_ids & new_train_ids or historical_ids & validation_ids or new_train_ids & validation_ids:
            raise RuntimeError("Historical, new-training and validation source IDs are not disjoint.")

        (output / "train").mkdir(parents=True, exist_ok=True)
        (output / "val").mkdir(parents=True, exist_ok=True)
        (output / "benchmark" / "x2").mkdir(parents=True, exist_ok=True)
        train_manifest: list[dict[str, Any]] = []
        used_train_pixels: set[str] = set()

        # Copy unique historical photos into the training set.
        for source_id, row in sorted(historical.items()):
            source_path = temp_root / row["file"]
            target_path = output / "train" / row["file"]
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(source_path.read_bytes())
            train_manifest.append({
                **row,
                "file": row["file"],
                "sha256": sha256_file(target_path),
            })
            used_train_pixels.add(pixel_digest(Image.open(target_path)))

        # Add the requested high-complexity photos, source-disjoint from every old version.
        for index, row in enumerate(selected_train):
            name = f"new_{index:05d}.png"
            target_path = output / "train" / "new" / name
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(row["candidate_path"]) as image:
                photo = image.convert("RGB")
                digest = pixel_digest(photo)
                if digest in used_train_pixels:
                    raise RuntimeError("Exact duplicate pixels detected across historical and new training photos.")
                used_train_pixels.add(digest)
                photo.save(target_path, format="PNG", compress_level=2)
            train_manifest.append({
                "source_id": row["source_id"],
                "file": f"new/{name}",
                "sha256": sha256_file(target_path),
                "width": 512,
                "height": 512,
                "source_dataset": NEW_REPO,
                "source_revision": new_revision,
                "source_shard": row["source_shard"],
                "source_member": row["source_member"],
                "historical_versions": [],
                "source_kind": "new_hc512",
            })

        validation_manifest: list[dict[str, Any]] = []
        for index, row in enumerate(selected_validation):
            name = f"scene_{index:04d}.png"
            hr_path = output / "val" / name
            lr_path = output / "benchmark" / "x2" / name
            with Image.open(row["candidate_path"]) as image:
                high = image.convert("RGB")
                high.save(hr_path, format="PNG", compress_level=2)
                high.resize((256, 256), resample=Image.Resampling.BICUBIC).save(
                    lr_path, format="PNG", compress_level=2
                )
            validation_manifest.append({
                "source_id": row["source_id"],
                "file": name,
                "hr_sha256": sha256_file(hr_path),
                "width": 512,
                "height": 512,
                "lr_file": name,
                "lr_sha256": sha256_file(lr_path),
                "source_dataset": NEW_REPO,
                "source_revision": new_revision,
                "source_shard": row["source_shard"],
                "source_member": row["source_member"],
            })

    previous_included = len(previous_v6_ids & set(historical))
    historical_version_counts = {
        version: sum(version in row["historical_versions"] for row in historical.values())
        for version in ["V3", "V4", "V5_Unified", "V5_Astra", "V6_Baseline"]
    }
    for version, count in historical_version_counts.items():
        if count < 1:
            raise RuntimeError(f"No historical source photos were attributed to {version}.")

    manifest = {
        "schema_version": 2,
        "format": "pulse.v6.historical-photo-union.v2",
        "dataset_id": "PULSE-HISTORICAL-LUCID-PLUS-HC512",
        "license": LICENSE,
        "seed": seed,
        "train_images": len(train_manifest),
        "historical_source_photos": len(historical),
        "new_source_photos": len(new_train_ids),
        "validation_scenes": len(validation_manifest),
        "source_id_rule": "numeric suffix after the final underscore in each LUCID WebDataset member filename",
        "split_policy": "one training photo per original source ID; all previous model-training source IDs are in train; new HC512 train and validation are disjoint from historical sources and each other",
        "historical_training": {
            "dataset_id": BASE_REPO,
            "revision": BASE_REVISION,
            "license": base_license,
            "verified_tiles": old_tile_count,
            "verified_hashes": historical_hashes,
            "expected_hashes": expected_hashes,
            "version_source_photo_counts": historical_version_counts,
            "unique_source_photos_after_deduplication": len(historical),
            "shards": historical_shards,
            "version_evidence": {
                "V3": {"run_id": 50460785375, "training_tiles": V3_TILE_COUNT, "content_sha256": EXPECTED_V3_HASH},
                "V4": {"run_id": 50608273872, "training_tiles": V4_TILE_COUNT, "content_sha256": EXPECTED_V4_V5_HASH},
                "V5_Unified": {"run_id": 50608543623, "training_tiles": V4_TILE_COUNT, "same_content_as_V4": True},
                "V5_Astra": {"run_id": 50626805320, "training_tiles": V5_ASTRA_TILE_COUNT, "content_sha256": EXPECTED_V5_ASTRA_HASH},
                "V6_Baseline": {"run_id": 50626239553, "same_training_content_as_V5_Astra": True},
            },
        },
        "new_training": {
            "dataset_id": NEW_REPO,
            "revision": new_revision,
            "license": new_license,
            "source_photos": len(new_train_ids),
            "shards": processed_new_shards,
            "historical_source_id_overlap": 0,
        },
        "previous_v6_training": {
            "manifest_sha256": previous_v6_manifest_sha,
            "source_ids_included": previous_included,
            "source_ids_total": len(previous_v6_ids),
            "all_previous_v6_sources_restored": previous_v6_ids.issubset(historical),
        },
        "train_source_overlap": 0,
        "validation_source_overlap": 0,
        "skipped_new_hc512_tiles_matching_historical_sources": skipped_historical,
        "training_samples": train_manifest,
        "validation_samples": validation_manifest,
    }
    (output / "lucid_source_split.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "ATTRIBUTION.txt").write_text(
        "PULSE DLSS V6 historical photo union\n"
        "Historical training: Phips/lucid-cc0-v2, CC0-1.0, immutable revision "
        f"{BASE_REVISION}. Reconstructed and hash-verified V3, V4, V5 Unified, V5 Astra and V6 baseline selections.\n"
        f"Historical unique source photos after deduplication: {len(historical)}.\n"
        f"New training: {NEW_REPO}, CC0-1.0, revision {new_revision}, {len(new_train_ids)} source photos.\n"
        f"Independent validation: {len(validation_manifest)} different HC512 source photos.\n"
        "Historical and new training photos are grouped by original source-photo ID; hashes and full provenance are in lucid_source_split.json.\n",
        encoding="utf-8",
    )
    return {
        "train_images": len(train_manifest),
        "historical_source_photos": len(historical),
        "new_source_photos": len(new_train_ids),
        "validation_scenes": len(validation_manifest),
        "historical_version_source_photo_counts": historical_version_counts,
        "previous_v6_source_ids_included": previous_included,
        "source_overlap": 0,
        "historical_hashes_verified": historical_hashes,
        "new_dataset_revision": new_revision,
        "manifest_sha256": sha256_file(output / "lucid_source_split.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous-v6-manifest", type=Path, required=True)
    parser.add_argument("--train-new-photos", type=int, default=2048)
    parser.add_argument("--validation-scenes", type=int, default=512)
    parser.add_argument("--max-new-shards", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--new-revision", default=None, help="Optional immutable HC512 dataset commit SHA to reproduce an existing source split.")
    args = parser.parse_args()
    result = prepare_historical_union(
        args.output,
        previous_v6_manifest=args.previous_v6_manifest,
        train_new_photos=args.train_new_photos,
        validation_scenes=args.validation_scenes,
        max_new_shards=args.max_new_shards,
        seed=args.seed,
        cache_dir=args.cache_dir,
        new_revision=args.new_revision,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
