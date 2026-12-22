"""Build a sealed, source-disjoint PULSE V6 x2 test set from the pinned CC0 HC512 corpus."""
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

DATASET_ID = "Phips/lucid-cc0-v2-hc-512"
LICENSE = "cc0-1.0"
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


def prepare_independent_test(
    training_manifest: Path,
    output: Path,
    *,
    scenes: int = 512,
    seed: int = 20261221,
    max_shards: int = 128,
    cache_dir: Path,
) -> dict[str, Any]:
    if scenes < 1 or max_shards < 1 or seed < 0:
        raise ValueError("Invalid independent-test scene count, shard limit or seed.")

    source_manifest = json.loads(Path(training_manifest).read_text(encoding="utf-8"))
    if source_manifest.get("format") != "pulse.v6.historical-photo-union.v2":
        raise RuntimeError("The training source manifest is not a verified PULSE V6 historical union.")
    if str(source_manifest.get("license", "")).lower() != LICENSE:
        raise RuntimeError("The training source manifest is not CC0-1.0.")

    train_rows = source_manifest.get("training_samples")
    val_rows = source_manifest.get("validation_samples")
    new_training = source_manifest.get("new_training")
    if not isinstance(train_rows, list) or not train_rows or not isinstance(val_rows, list) or not val_rows:
        raise RuntimeError("The training manifest is missing training/validation source records.")
    if not isinstance(new_training, dict) or new_training.get("dataset_id") != DATASET_ID:
        raise RuntimeError("The training manifest references an unexpected HC512 corpus.")

    excluded_train = {str(row.get("source_id", "")) for row in train_rows}
    excluded_val = {str(row.get("source_id", "")) for row in val_rows}
    if "" in excluded_train or "" in excluded_val:
        raise RuntimeError("The training manifest has an empty source ID.")
    if excluded_train & excluded_val:
        raise RuntimeError("Training manifest contains source-ID leakage between train and validation.")
    excluded = excluded_train | excluded_val

    revision = str(new_training.get("revision", ""))
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision, re.IGNORECASE):
        raise RuntimeError("The HC512 source revision is not immutable.")
    output = Path(output).resolve()
    cache_dir = Path(cache_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite independent test output: {output}")
    output.mkdir(parents=True, exist_ok=False)
    cache_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(DATASET_ID, revision=revision)
    if str(getattr(info, "sha", "")) != revision:
        raise RuntimeError("HC512 revision verification failed.")
    card = getattr(info, "card_data", None)
    card_license = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
    if str(card_license or "").strip().lower() != LICENSE:
        raise RuntimeError(f"HC512 licence mismatch: {card_license!r}.")

    repo_files = api.list_repo_files(DATASET_ID, repo_type="dataset", revision=revision)
    shards = sorted(
        name for name in repo_files
        if re.fullmatch(r"shard-\d+\.tar", Path(name).name, re.I)
    )
    if not shards:
        raise RuntimeError("No shards found in the pinned HC512 dataset.")

    candidates: dict[str, dict[str, Any]] = {}
    processed_shards: list[dict[str, str]] = []
    skipped_used = 0

    with tempfile.TemporaryDirectory(prefix="pulse-v6-test-", dir=output.parent) as temp:
        temp_root = Path(temp)
        for shard_name in shards[:max_shards]:
            archive_path = Path(hf_hub_download(
                repo_id=DATASET_ID,
                filename=shard_name,
                repo_type="dataset",
                revision=revision,
                cache_dir=str(cache_dir),
            ))
            shard_hash = sha256_file(archive_path)
            shard_new = 0
            try:
                with tarfile.open(archive_path, "r:*") as archive:
                    for member in archive:
                        if not member.isfile() or Path(member.name).suffix.lower() != ".png":
                            continue
                        source_id = source_photo_id(member.name)
                        if source_id is None:
                            continue
                        if source_id in excluded:
                            skipped_used += 1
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
                                candidate_path = temp_root / f"{source_id}.png"
                                rgb.save(candidate_path, format="PNG", compress_level=2)
                        except Exception:
                            continue
                        candidates[source_id] = {
                            "source_id": source_id,
                            "candidate_path": str(candidate_path),
                            "source_shard": shard_name,
                            "source_member": member.name,
                        }
                        shard_new += 1
                        if len(candidates) >= scenes:
                            break
            finally:
                _release_cached_archive(archive_path, cache_dir)
            processed_shards.append({"file": shard_name, "sha256": shard_hash})
            print(json.dumps({
                "event": "independent_test_shard_processed",
                "shard": shard_name,
                "new_source_photos": shard_new,
                "candidate_total": len(candidates),
                "required": scenes,
            }), flush=True)
            if len(candidates) >= scenes:
                break

        if len(candidates) < scenes:
            raise RuntimeError(
                f"Only {len(candidates)} unused HC512 source photos were found; need {scenes}. "
                "Increase --max-shards or inspect the pinned corpus."
            )

        selected = list(candidates.values())
        random.Random(seed).shuffle(selected)
        selected = selected[:scenes]
        selected_ids = {row["source_id"] for row in selected}
        if len(selected_ids) != scenes or selected_ids & excluded:
            raise RuntimeError("Independent test source IDs are duplicated or overlap train/validation.")

        hr_dir = output / "hr"
        lr_dir = output / "lr"
        hr_dir.mkdir(parents=True)
        lr_dir.mkdir(parents=True)
        (lr_dir / "x2").mkdir()
        test_samples: list[dict[str, Any]] = []
        used_pixels: set[str] = set()

        for index, row in enumerate(selected):
            name = f"test_{index:04d}.png"
            hr_path = hr_dir / name
            lr_path = lr_dir / "x2" / name
            with Image.open(row["candidate_path"]) as image:
                high = image.convert("RGB")
                digest = pixel_digest(high)
                if digest in used_pixels:
                    raise RuntimeError("Exact duplicate pixels detected within the independent test set.")
                used_pixels.add(digest)
                high.save(hr_path, format="PNG", compress_level=2)
                high.resize((256, 256), resample=Image.Resampling.BICUBIC).save(
                    lr_path, format="PNG", compress_level=2
                )
            test_samples.append({
                "source_id": row["source_id"],
                "file": name,
                "hr_sha256": sha256_file(hr_path),
                "lr_file": name,
                "lr_sha256": sha256_file(lr_path),
                "source_dataset": DATASET_ID,
                "source_revision": revision,
                "source_shard": row["source_shard"],
                "source_member": row["source_member"],
            })

    manifest = {
        "schema_version": 1,
        "format": "pulse.v6.independent-test.v1",
        "dataset_id": DATASET_ID,
        "revision": revision,
        "license": LICENSE,
        "seed": seed,
        "test_scenes": len(test_samples),
        "excluded_training_source_photos": len(excluded_train),
        "excluded_validation_source_photos": len(excluded_val),
        "train_test_source_overlap": 0,
        "validation_test_source_overlap": 0,
        "source_disjointness_basis": "original LUCID source-photo IDs, excluded from the complete frozen historical-union train and validation manifests",
        "skipped_tiles_from_already_used_sources": skipped_used,
        "shards": processed_shards,
        "samples": test_samples,
    }
    manifest_path = output / "independent_test_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "ATTRIBUTION.txt").write_text(
        "PULSE V6 independent x2 test set\n"
        f"Source: {DATASET_ID}, CC0-1.0, immutable revision {revision}.\n"
        f"Test scenes: {len(test_samples)} unique original source photos.\n"
        f"Excluded training sources: {len(excluded_train)}; excluded validation sources: {len(excluded_val)}.\n"
        "No test image was used for training or checkpoint selection.\n",
        encoding="utf-8",
    )
    return {
        "test_scenes": len(test_samples),
        "revision": revision,
        "train_test_source_overlap": 0,
        "validation_test_source_overlap": 0,
        "manifest_sha256": sha256_file(manifest_path),
        "test_ids_sha256": hashlib.sha256("\n".join(sorted(selected_ids)).encode()).hexdigest(),
        "shards_used": len(processed_shards),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--max-shards", type=int, default=128)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    result = prepare_independent_test(
        args.training_manifest,
        args.output,
        scenes=args.scenes,
        seed=args.seed,
        max_shards=args.max_shards,
        cache_dir=args.cache_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
