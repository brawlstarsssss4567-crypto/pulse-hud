#!/usr/bin/env python3
"""Extract licensed video frames into leakage-safe PULSE SR train/val splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ogv"}
SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source_manifest(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read source manifest {path}: {error}") from error
    sources = payload.get("sources") if isinstance(payload, dict) else None
    if not isinstance(sources, list) or not sources:
        raise RuntimeError("Source manifest must contain a non-empty 'sources' array.")

    ids: set[str] = set()
    filenames: set[str] = set()
    required = ("id", "file", "title", "source_url", "license", "license_url", "attribution")
    for index, source in enumerate(sources):
        if not isinstance(source, dict):
            raise RuntimeError(f"Source entry {index} must be an object.")
        if any(not isinstance(source.get(key), str) or not source[key].strip() for key in required):
            raise RuntimeError(f"Source entry {index} is missing required text metadata.")
        source_id, filename = source["id"].strip(), source["file"].strip()
        if not SOURCE_ID_RE.fullmatch(source_id):
            raise RuntimeError(f"Invalid source id: {source_id}")
        if Path(filename).name != filename or Path(filename).suffix.lower() not in VIDEO_EXTENSIONS:
            raise RuntimeError(f"Source '{source_id}' file must be a video filename, not a path.")
        if not source["source_url"].startswith(("https://", "http://")):
            raise RuntimeError(f"Source '{source_id}' has an invalid source URL.")
        if not source["license_url"].startswith(("https://", "http://")):
            raise RuntimeError(f"Source '{source_id}' has an invalid license URL.")
        if source_id in ids or filename.casefold() in filenames:
            raise RuntimeError("Source ids and source filenames must be unique.")
        if source.get("commercial_use_allowed") is not True:
            raise RuntimeError(f"Commercial-use permission is not confirmed for '{source_id}'.")
        if source.get("training_use_confirmed") is not True:
            raise RuntimeError(f"Training permission is not confirmed for '{source_id}'.")
        start_seconds = source.get("start_seconds", 0.0)
        if isinstance(start_seconds, bool) or not isinstance(start_seconds, (int, float)):
            raise RuntimeError(f"Invalid start_seconds for '{source_id}'.")
        if not math.isfinite(float(start_seconds)) or float(start_seconds) < 0:
            raise RuntimeError(f"Invalid start_seconds for '{source_id}'.")
        ids.add(source_id)
        filenames.add(filename.casefold())
    return sources


def extract_frames(
    video: Path,
    destination: Path,
    fps: float,
    limit: int,
    ffmpeg: str,
    start_seconds: float = 0.0,
) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{start_seconds:g}", "-i", str(video),
        "-vf", f"fps={fps:g}", "-fps_mode", "vfr",
        "-start_number", "1",
    ]
    if limit:
        command.extend(["-frames:v", str(limit)])
    command.append(str(destination / "frame_%08d.png"))
    subprocess.run(command, check=True)

    valid = 0
    for frame_path in sorted(destination.glob("frame_*.png")):
        try:
            with Image.open(frame_path) as frame:
                width, height = frame.size
                frame.verify()
            if width < 128 or height < 128:
                frame_path.unlink(missing_ok=True)
            else:
                valid += 1
        except Exception:
            frame_path.unlink(missing_ok=True)
    return valid


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    manifest_path: Path,
    validation_sources: set[str],
    fps: float = 1.0,
    max_frames: int = 0,
    ffmpeg: str = "ffmpeg",
    test_sources: set[str] | None = None,
) -> dict[str, Any]:
    if fps <= 0 or max_frames < 0:
        raise RuntimeError("fps must be positive and max_frames cannot be negative.")
    if not input_dir.is_dir():
        raise RuntimeError(f"Video input directory does not exist: {input_dir}")
    if output_dir.exists():
        raise RuntimeError(f"Output directory already exists: {output_dir}")

    sources = load_source_manifest(manifest_path)
    source_ids = {source["id"] for source in sources}
    test_sources = set(test_sources or ())
    if not validation_sources or not validation_sources <= source_ids:
        raise RuntimeError("Validation sources must be a non-empty subset of the manifest source ids.")
    if not test_sources <= source_ids:
        raise RuntimeError("Test sources must be a subset of the manifest source ids.")
    if validation_sources.intersection(test_sources):
        raise RuntimeError("Validation and independent test sources must be disjoint.")
    if validation_sources.union(test_sources) == source_ids:
        raise RuntimeError("At least one source video must remain in the training split.")

    available: dict[str, list[Path]] = {}
    for path in input_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            available.setdefault(path.name.casefold(), []).append(path)
    duplicates = sorted(name for name, matches in available.items() if len(matches) > 1)
    if duplicates:
        raise RuntimeError("Duplicate video basenames found: " + ", ".join(duplicates))

    planned: list[tuple[dict[str, Any], Path, str]] = []
    for source in sources:
        matches = available.get(source["file"].casefold(), [])
        if not matches:
            raise RuntimeError(f"Missing video '{source['file']}'.")
        if source["id"] in test_sources:
            split = "test"
        elif source["id"] in validation_sources:
            split = "val"
        else:
            split = "train"
        planned.append((source, matches[0], split))
    extras = sorted(set(available) - {source["file"].casefold() for source in sources})
    if extras:
        raise RuntimeError("Unregistered video files: " + ", ".join(extras))

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pulse-video-frames-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "dataset"
        reports: list[dict[str, Any]] = []
        totals = {"train": 0, "val": 0}
        if test_sources:
            totals["test"] = 0
        video_hashes: set[str] = set()
        for source, video, split in planned:
            video_hash = sha256_file(video)
            if video_hash in video_hashes:
                raise RuntimeError(f"Duplicate source video content: {video.name}")
            video_hashes.add(video_hash)
            frame_dir = staging / split / source["id"]
            start_seconds = float(source.get("start_seconds", 0.0))
            count = extract_frames(video, frame_dir, fps, max_frames, ffmpeg, start_seconds)
            if count == 0:
                raise RuntimeError(f"No usable frames extracted from {video.name}.")
            totals[split] += count
            reports.append({
                "id": source["id"], "title": source["title"], "file": source["file"],
                "source_url": source["source_url"], "license": source["license"],
                "license_url": source["license_url"], "attribution": source["attribution"],
                "commercial_use_allowed": True, "training_use_confirmed": True,
                "video_sha256": video_hash, "split": split, "frames": count,
                "start_seconds": start_seconds,
            })

        if not totals["train"] or not totals["val"]:
            raise RuntimeError("Both train and validation must contain frames.")
        if test_sources and not totals.get("test"):
            raise RuntimeError("Independent test sources did not produce any frames.")
        split_policy = "whole-source-video; no source video crosses train/val"
        if test_sources:
            split_policy += "/test"
        report = {
            "schema_version": 2 if test_sources else 1,
            "split_policy": split_policy,
            "extraction_fps": fps,
            "max_frames_per_source": max_frames or None,
            "minimum_frame_size": [128, 128],
            "frame_counts": totals,
            "sources": reports,
        }
        (staging / "dataset_sources.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        credits = [
            "PULSE training-data source credits",
            "Video frames are extracted training material; source video files are not included in the app.",
            "",
        ]
        for item in reports:
            credits.extend([
                f"{item['title']} — {item['attribution']}",
                f"Source: {item['source_url']}",
                f"License: {item['license']} ({item['license_url']})",
                f"Changes: frames extracted at {fps:g} fps from {item['start_seconds']:g}s as PNG images.",
                "",
            ])
        (staging / "ATTRIBUTION.txt").write_text("\n".join(credits), encoding="utf-8")
        staging.rename(output_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-source", action="append", required=True)
    parser.add_argument("--test-source", action="append", default=[],
                        help="Optional source video IDs reserved exclusively for a final independent test.")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    result = prepare_dataset(
        args.videos, args.output, args.source_manifest, set(args.validation_source),
        args.fps, args.max_frames, args.ffmpeg, set(args.test_source),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
