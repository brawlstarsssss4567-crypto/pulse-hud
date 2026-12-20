"""Prepare a source-disjoint UHD-IQA CC0 x2 training/validation corpus.

The source ZIP is read through HTTP byte ranges. Only the requested 2,560
original photos are transferred; the 10.7 GB archive is never downloaded as a
whole file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.parse import urlparse

import requests
from PIL import Image
from remotezip import RemoteZip

UHD_IQA_ARCHIVE_URL = "https://datasets.vqa.mmsp-kn.de/archives/UHD-IQA/UHD-IQA-database.zip"
UHD_IQA_DATASET_URL = "https://database.mmsp-kn.de/uhd-iqa-benchmark-database.html"
UHD_IQA_LICENSE = "CC0-1.0"
UHD_IQA_CITATION = (
    "V. Hosu, L. Agnolucci, O. Wiedemann, D. Iso, D. Saupe, "
    "UHD-IQA Benchmark Database: Pushing the Boundaries of Blind Photo Quality Assessment, 2024."
)
LUCID_VAL_REPO = "Phips/lucid-val-512"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def normalize_source_id(value: Any) -> str:
    """Normalize source IDs and image names without conflating directory paths."""
    if value is None:
        return ""
    text = str(value).strip().replace("\\", "/")
    if not text:
        return ""
    name = PurePosixPath(text).name
    stem = Path(name).stem
    return stem.strip().lower()


def source_id_aliases(value: Any) -> set[str]:
    """Return exact and common split-prefix aliases for an original photo ID."""
    normalized = normalize_source_id(value)
    if not normalized:
        return set()
    result = {normalized}
    for prefix in ("train_", "training_", "val_", "validation_", "test_"):
        if normalized.startswith(prefix):
            suffix = normalized[len(prefix):]
            if suffix:
                result.add(suffix)
    return result


def normalize_split(value: Any) -> str | None:
    raw = str(value or "").strip().lower()
    if raw in {"train", "training"}:
        return "train"
    if raw in {"val", "valid", "validation"}:
        return "validation"
    if raw in {"test", "testing"}:
        return "test"
    return None


def stratified_select(
    rows: list[dict[str, Any]],
    count: int,
    *,
    seed: int,
    group_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Deterministic proportional sampling with stable group allocation."""
    if count < 1:
        raise ValueError("requested sample count must be positive")
    if len(rows) < count:
        raise RuntimeError(f"Only {len(rows)} eligible source photos are available; {count} were requested.")

    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row.get(field, "") or "").strip().lower() for field in group_fields)
        groups[key].append(row)

    total = sum(len(group) for group in groups.values())
    allocations: dict[tuple[str, ...], int] = {}
    remainders: list[tuple[float, tuple[str, ...]]] = []
    allocated = 0
    for key in sorted(groups):
        exact = count * len(groups[key]) / total
        base = min(len(groups[key]), math.floor(exact))
        allocations[key] = base
        allocated += base
        remainders.append((exact - base, key))

    for _, key in sorted(remainders, key=lambda item: (-item[0], item[1]))[:count - allocated]:
        if allocations[key] < len(groups[key]):
            allocations[key] += 1

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for key in sorted(groups):
        members = list(groups[key])
        members.sort(key=lambda item: str(item["source_id"]))
        rng.shuffle(members)
        selected.extend(members[:allocations[key]])

    if len(selected) != count:
        raise RuntimeError(f"Stratified sampler returned {len(selected)} rows, expected {count}.")
    selected.sort(key=lambda item: str(item["source_id"]))
    return selected


def _probe_range(url: str) -> dict[str, Any]:
    response = requests.get(
        url,
        headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
        stream=True,
        allow_redirects=True,
        timeout=(20, 60),
    )
    try:
        content_range = response.headers.get("Content-Range", "")
        if response.status_code != 206 or not re.fullmatch(r"bytes 0-0/\d+", content_range):
            raise RuntimeError(
                "UHD-IQA host did not honor HTTP byte-range requests. "
                "Refusing to download the full 10.7 GB archive to a temporary runner."
            )
        total_bytes = int(content_range.rsplit("/", 1)[1])
        return {
            "url": url,
            "final_url": response.url,
            "total_bytes": total_bytes,
            "etag": response.headers.get("ETag"),
            "last_modified": response.headers.get("Last-Modified"),
            "range_requests_supported": True,
        }
    finally:
        response.close()


def _read_metadata_rows(archive: RemoteZip) -> tuple[list[dict[str, str]], str]:
    candidates = [
        name for name in archive.namelist()
        if PurePosixPath(name).name.lower() == "uhd-iqa-metadata.csv"
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one uhd-iqa-metadata.csv member in the UHD-IQA archive; "
            f"found {len(candidates)}."
        )
    member = candidates[0]
    content = archive.read(member)
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    rows = list(reader)
    required = {"image_name", "set"}
    if not rows or not required.issubset(set(reader.fieldnames or [])):
        raise RuntimeError("UHD-IQA metadata CSV is empty or missing image_name/set columns.")
    return rows, member


def _load_previous_lucid_validation_ids(cache_dir: Path | None) -> tuple[set[str], str]:
    """Pin the prior 136-scene holdout and keep it out of the new final benchmark."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(LUCID_VAL_REPO, revision="main")
    revision = str(getattr(info, "sha", ""))
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision, re.IGNORECASE):
        raise RuntimeError("Hugging Face did not return an immutable LUCID validation revision.")

    kwargs: dict[str, Any] = {
        "repo_id": LUCID_VAL_REPO,
        "filename": "val_scores.csv",
        "repo_type": "dataset",
        "revision": revision,
    }
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    csv_path = Path(hf_hub_download(**kwargs))
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "source_id" not in reader.fieldnames:
            raise RuntimeError("Pinned LUCID val_scores.csv has no source_id column.")
        source_ids = {
            normalize_source_id(row.get("source_id"))
            for row in reader
            if normalize_source_id(row.get("source_id"))
        }
    if len(source_ids) < 100:
        raise RuntimeError(
            f"Only {len(source_ids)} previous LUCID source IDs were found; "
            "cannot safely exclude the earlier validation scenes."
        )
    return source_ids, revision


def _build_member_index(names: Iterable[str]) -> dict[str, str]:
    index: dict[str, str] = {}
    collisions: set[str] = set()
    for name in names:
        path = PurePosixPath(name)
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        key = normalize_source_id(path.name)
        if not key:
            continue
        if key in index and index[key] != name:
            collisions.add(key)
        else:
            index[key] = name
    for key in collisions:
        index.pop(key, None)
    return index


def _member_for_row(row: dict[str, str], members: dict[str, str]) -> str | None:
    for field in ("image_name", "image_name_orig"):
        for alias in source_id_aliases(row.get(field)):
            member = members.get(alias)
            if member:
                return member
    return None


def _stable_crop(image: Image.Image, size: int, source_id: str) -> Image.Image:
    if image.width < size or image.height < size:
        raise ValueError(f"Source image {source_id} is smaller than the {size}px crop.")
    digest = hashlib.sha256(source_id.encode("utf-8")).digest()
    max_left = image.width - size
    max_top = image.height - size
    left = int.from_bytes(digest[:8], "big") % (max_left + 1)
    top = int.from_bytes(digest[8:16], "big") % (max_top + 1)
    return image.crop((left, top, left + size, top + size))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_uhd_iqa_dataset(
    output: Path,
    *,
    train_images: int = 2048,
    validation_scenes: int = 512,
    seed: int = 20261220,
    cache_dir: Path | None = None,
    archive_url: str = UHD_IQA_ARCHIVE_URL,
    remote_zip_factory=RemoteZip,
) -> dict[str, Any]:
    if train_images < 1 or validation_scenes < 1 or seed < 0:
        raise ValueError("Training/validation counts must be positive and seed cannot be negative.")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing dataset directory: {output}")

    range_info = _probe_range(archive_url)
    previous_lucid_ids, lucid_revision = _load_previous_lucid_validation_ids(cache_dir)

    with remote_zip_factory(archive_url) as archive:
        metadata_rows, metadata_member = _read_metadata_rows(archive)
        member_index = _build_member_index(archive.namelist())

        candidates: list[dict[str, Any]] = []
        unavailable_images = 0
        for row in metadata_rows:
            split = normalize_split(row.get("set"))
            if split is None:
                continue
            member = _member_for_row(row, member_index)
            if member is None:
                unavailable_images += 1
                continue
            image_id = normalize_source_id(row.get("image_name")) or normalize_source_id(row.get("image_name_orig"))
            if not image_id:
                continue
            candidates.append({
                "source_id": image_id,
                "split": split,
                "subset": str(row.get("subset", "") or "").strip().lower(),
                "quality_mos": str(row.get("quality_mos", "") or "").strip(),
                "member": member,
                "image_name": str(row.get("image_name", "") or ""),
                "image_name_orig": str(row.get("image_name_orig", "") or ""),
                "page_url": str(row.get("page_url", "") or ""),
            })

        seen_ids: set[str] = set()
        unique_candidates: list[dict[str, Any]] = []
        for candidate in candidates:
            source_id = candidate["source_id"]
            if source_id in seen_ids:
                raise RuntimeError(f"Duplicate UHD-IQA source ID in metadata: {source_id}")
            seen_ids.add(source_id)
            unique_candidates.append(candidate)

        training_candidates = [row for row in unique_candidates if row["split"] == "train"]
        holdout_candidates = [
            row for row in unique_candidates
            if row["split"] in {"validation", "test"}
            and not (source_id_aliases(row["source_id"]) & previous_lucid_ids)
        ]
        excluded_previous = len([
            row for row in unique_candidates
            if row["split"] in {"validation", "test"}
            and (source_id_aliases(row["source_id"]) & previous_lucid_ids)
        ])
        if excluded_previous < 100:
            raise RuntimeError(
                f"Only {excluded_previous} prior LUCID validation source IDs matched UHD-IQA metadata; "
                "refusing to build a potentially contaminated new benchmark."
            )

        selected_train = stratified_select(
            training_candidates,
            train_images,
            seed=seed,
            group_fields=("subset",),
        )
        selected_validation = stratified_select(
            holdout_candidates,
            validation_scenes,
            seed=seed + 1,
            group_fields=("split", "subset"),
        )

        train_ids = {row["source_id"] for row in selected_train}
        validation_ids = {row["source_id"] for row in selected_validation}
        if len(train_ids) != train_images or len(validation_ids) != validation_scenes:
            raise RuntimeError("UHD-IQA selection did not produce the requested number of unique source photos.")
        if train_ids & validation_ids:
            raise RuntimeError("UHD-IQA source IDs overlap between training and validation.")

        (output / "train").mkdir(parents=True, exist_ok=True)
        (output / "val").mkdir(parents=True, exist_ok=True)
        (output / "benchmark" / "x2").mkdir(parents=True, exist_ok=True)

        train_manifest: list[dict[str, Any]] = []
        validation_manifest: list[dict[str, Any]] = []

        for index, row in enumerate(selected_train):
            file_name = f"train_{index:05d}.png"
            target = output / "train" / file_name
            with archive.open(row["member"]) as raw:
                with Image.open(raw) as image:
                    crop = _stable_crop(image.convert("RGB"), 256, row["source_id"])
                    crop.save(target, format="PNG", compress_level=2)
            train_manifest.append({
                "source_id": row["source_id"],
                "source_split": "train",
                "image_name": row["image_name"],
                "file": file_name,
                "sha256": _sha256_file(target),
                "crop_size": 256,
                "page_url": row["page_url"],
            })

        for index, row in enumerate(selected_validation):
            file_name = f"scene_{index:04d}.png"
            high_path = output / "val" / file_name
            low_path = output / "benchmark" / "x2" / file_name
            with archive.open(row["member"]) as raw:
                with Image.open(raw) as image:
                    source = image.convert("RGB")
                    high = _stable_crop(source, 512, row["source_id"])
                    high.save(high_path, format="PNG", compress_level=2)
                    low = high.resize((256, 256), resample=Image.Resampling.BICUBIC)
                    low.save(low_path, format="PNG", compress_level=2)
            validation_manifest.append({
                "source_id": row["source_id"],
                "source_split": row["split"],
                "image_name": row["image_name"],
                "file": file_name,
                "hr_sha256": _sha256_file(high_path),
                "lr_file": file_name,
                "lr_sha256": _sha256_file(low_path),
                "crop_size": 512,
                "page_url": row["page_url"],
            })

        manifest = {
            "schema_version": 1,
            "dataset_id": "UHD-IQA",
            "dataset_url": UHD_IQA_DATASET_URL,
            "archive": range_info,
            "license": UHD_IQA_LICENSE,
            "citation": UHD_IQA_CITATION,
            "seed": seed,
            "train_images": train_images,
            "validation_scenes": validation_scenes,
            "train_source_split": "train",
            "validation_source_splits": ["validation", "test"],
            "previous_lucid_validation": {
                "dataset_id": LUCID_VAL_REPO,
                "immutable_revision": lucid_revision,
                "unique_source_ids_excluded": excluded_previous,
                "source_ids_sha256": hashlib.sha256(
                    "\n".join(sorted(previous_lucid_ids)).encode("utf-8")
                ).hexdigest(),
            },
            "metadata_member": metadata_member,
            "metadata_rows": len(metadata_rows),
            "metadata_rows_without_archive_member": unavailable_images,
            "source_group_overlap": 0,
            "training_samples": train_manifest,
            "validation_samples": validation_manifest,
        }

    (output / "uhd_iqa_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "ATTRIBUTION.txt").write_text(
        "PULSE DLSS V6 training and validation data\n"
        "Dataset: UHD-IQA Benchmark Database, University of Konstanz.\n"
        "Image license: CC0-1.0 (as stated by the dataset maintainers).\n"
        f"Citation: {UHD_IQA_CITATION}\n"
        f"Source: {UHD_IQA_DATASET_URL}\n"
        "Split: 2,048 original source photographs from train; 512 different source photographs "
        "from validation/test. The prior 136-scene LUCID holdout IDs were excluded.\n"
        "Per-image source IDs, split membership, page URLs and SHA-256 digests are recorded in "
        "uhd_iqa_manifest.json.\n",
        encoding="utf-8",
    )
    return {
        "train_images": len(train_manifest),
        "validation_scenes": len(validation_manifest),
        "excluded_previous_lucid_scenes": excluded_previous,
        "range_bytes": range_info["total_bytes"],
        "archive_etag": range_info.get("etag"),
        "manifest_sha256": _sha256_file(output / "uhd_iqa_manifest.json"),
        "train_content_sha256": hashlib.sha256(
            "".join(sorted(item["sha256"] for item in train_manifest)).encode()
        ).hexdigest(),
        "validation_content_sha256": hashlib.sha256(
            "".join(sorted(item["hr_sha256"] for item in validation_manifest)).encode()
        ).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-images", type=int, default=2048)
    parser.add_argument("--validation-scenes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--archive-url", default=UHD_IQA_ARCHIVE_URL)
    args = parser.parse_args()
    result = prepare_uhd_iqa_dataset(
        args.output,
        train_images=args.train_images,
        validation_scenes=args.validation_scenes,
        seed=args.seed,
        cache_dir=args.cache_dir,
        archive_url=args.archive_url,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
