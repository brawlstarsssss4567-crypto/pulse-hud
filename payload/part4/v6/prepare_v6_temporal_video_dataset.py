"""Create audited real-video training sets for V6 Temporal and Motion tracks.

The script accepts an explicit rights manifest, downloads licensed source videos,
extracts aligned HR frame pairs, estimates backward optical flow, and builds:
  * astra_temporal_manifest.json for the V6 Temporal trainer/evaluator;
  * framegen/dataset_sources.json plus train/val/test frame folders for FrameGen.

Source videos are indivisible split units. No clip or frame from one source can
cross train/validation/test. A small public-film cohort is a research bootstrap,
not the 100+ independent sequence release gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from PIL import Image

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ogv"}
SPLIT_MAP = {"train": "train", "validation": "validation", "val": "validation", "test": "test"}
FRAMEGEN_SPLIT_MAP = {"train": "train", "validation": "val", "val": "val", "test": "test"}
MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024 * 1024
USER_AGENT = "PULSE-V6-Research-Dataset/1.0 (licensed ML research)"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_source_manifest(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        raise ValueError("Source manifest must contain a sources array.")
    sources = payload["sources"]
    if len(sources) < 3:
        raise ValueError("At least three source videos are required for train/validation/test.")
    ids: set[str] = set()
    filenames: set[str] = set()
    hashes: set[str] = set()
    split_counts = {"train": 0, "validation": 0, "test": 0}
    required = ("id", "file", "title", "source_url", "download_url",
                "license", "license_url", "attribution")
    for item in sources:
        if not isinstance(item, dict):
            raise ValueError("Every source manifest entry must be an object.")
        if any(not isinstance(item.get(key), str) or not item[key].strip() for key in required):
            raise ValueError("Every source must include id, file, title, source/download URL, licence and attribution.")
        source_id = item["id"]
        filename = item["file"]
        if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}", source_id)
                or source_id in ids):
            raise ValueError(f"Invalid or duplicate source id: {source_id!r}")
        if Path(filename).name != filename or not Path(filename).suffix:
            raise ValueError(f"Source file must be a basename with an extension: {filename!r}")
        if filename.casefold() in filenames:
            raise ValueError(f"Duplicate source file name: {filename}")
        if not item["source_url"].startswith(("https://", "http://")):
            raise ValueError(f"{source_id} source_url must be HTTP(S).")
        if not item["download_url"].startswith(("https://", "http://")):
            raise ValueError(f"{source_id} download_url must be HTTP(S).")
        if not item["license_url"].startswith(("https://", "http://")):
            raise ValueError(f"{source_id} license_url must be HTTP(S).")
        if item.get("training_allowed") is not True:
            raise ValueError(f"{source_id} lacks explicit training permission.")
        if item.get("commercial_use_allowed") is not True:
            raise ValueError(f"{source_id} lacks explicit commercial-use permission.")
        start_seconds = item.get("start_seconds", 0.0)
        if isinstance(start_seconds, bool) or not isinstance(start_seconds, (int, float)) or not math.isfinite(float(start_seconds)) or start_seconds < 0:
            raise ValueError(f"{source_id} start_seconds must be finite and non-negative.")
        split = SPLIT_MAP.get(item.get("split"))
        if split is None:
            raise ValueError(f"{source_id} split must be train, validation or test.")
        split_counts[split] += 1
        ids.add(source_id)
        filenames.add(filename.casefold())
        expected_hash = item.get("expected_sha256")
        if expected_hash is not None:
            if (not isinstance(expected_hash, str) or len(expected_hash) != 64
                    or any(char not in "0123456789abcdef" for char in expected_hash)):
                raise ValueError(f"{source_id} expected_sha256 must be lowercase SHA-256.")
            if expected_hash in hashes:
                raise ValueError("Two source entries declare identical source hashes.")
            hashes.add(expected_hash)
    if any(count == 0 for count in split_counts.values()):
        raise ValueError("Source manifest must keep at least one source in each of train/validation/test.")
    return sources


def compute_backward_motion(previous_rgb: np.ndarray, current_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate current-to-previous LR flow and forward/backward/photo confidence."""
    if (previous_rgb.shape != current_rgb.shape or previous_rgb.ndim != 3
            or previous_rgb.shape[2] != 3 or previous_rgb.shape[0] < 16
            or previous_rgb.shape[1] < 16):
        raise ValueError("Motion inputs must be same-sized HWC RGB arrays at least 16x16.")
    if previous_rgb.dtype != np.uint8 or current_rgb.dtype != np.uint8:
        raise ValueError("Motion inputs must use uint8 RGB pixels.")
    previous_gray = cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2GRAY)
    current_gray = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
    options = dict(
        pyr_scale=0.5, levels=3, winsize=17, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0,
    )
    backward = cv2.calcOpticalFlowFarneback(
        current_gray, previous_gray, None, **options
    ).astype(np.float32, copy=False)
    forward = cv2.calcOpticalFlowFarneback(
        previous_gray, current_gray, None, **options
    ).astype(np.float32, copy=False)

    height, width = current_gray.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    previous_x = grid_x + backward[..., 0]
    previous_y = grid_y + backward[..., 1]
    sampled_forward = np.stack([
        cv2.remap(
            forward[..., channel], previous_x, previous_y,
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        for channel in range(2)
    ], axis=-1)
    fb_error = np.linalg.norm(backward + sampled_forward, axis=-1)

    warped_previous = cv2.remap(
        previous_rgb, previous_x, previous_y,
        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    photo_error = np.mean(
        np.abs(current_rgb.astype(np.float32) - warped_previous.astype(np.float32)),
        axis=2,
    ) / 255.0
    magnitude = np.linalg.norm(backward, axis=-1)
    consistency_scale = 0.5 + 0.05 * magnitude
    confidence = np.exp(-fb_error / consistency_scale) * np.exp(-photo_error / 0.08)
    confidence = np.clip(confidence, 0.0, 1.0).astype(np.float32, copy=False)
    flow_chw = np.ascontiguousarray(backward.transpose(2, 0, 1), dtype=np.float32)
    return flow_chw, confidence[None, ...]


def download_video(source: dict[str, Any], cache_dir: Path, *, timeout: int = 60) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    file_name = source["file"]
    destination = cache_dir / file_name
    if destination.is_file() and destination.stat().st_size:
        expected = source.get("expected_sha256")
        if expected and sha256_file(destination) != expected:
            destination.unlink()
        else:
            return destination

    url = source["download_url"]
    response = requests.get(
        url, stream=True, timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    length = response.headers.get("Content-Length")
    if length and int(length) > MAX_DOWNLOAD_BYTES:
        raise RuntimeError(f"{source['id']} download exceeds the 2 GiB safety limit.")
    temporary = destination.with_suffix(destination.suffix + ".part")
    total = 0
    try:
        with temporary.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError(f"{source['id']} download exceeds the 2 GiB safety limit.")
                stream.write(chunk)
        if not total:
            raise RuntimeError(f"{source['id']} download returned an empty file.")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        response.close()

    expected = source.get("expected_sha256")
    if expected and sha256_file(destination) != expected:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"{source['id']} downloaded file SHA-256 does not match the pinned manifest.")
    return destination


def resolve_video_file(downloaded: Path, source: dict[str, Any], cache_dir: Path) -> Path:
    if downloaded.suffix.lower() in VIDEO_EXTENSIONS:
        return downloaded
    if downloaded.suffix.lower() != ".zip":
        raise RuntimeError(f"Unsupported source archive type: {downloaded.name}")
    output_name = source.get("extracted_file")
    with zipfile.ZipFile(downloaded) as archive:
        candidates = [
            item for item in archive.infolist()
            if not item.is_dir()
            and Path(item.filename).suffix.lower() in VIDEO_EXTENSIONS
            and not item.filename.startswith(("/", "\\"))
            and ".." not in PurePosixPath(item.filename.replace("\\", "/")).parts
        ]
        if output_name:
            candidates = [item for item in candidates if Path(item.filename).name == output_name]
        if not candidates:
            raise RuntimeError(f"No supported video file found in {downloaded.name}.")
        chosen = max(candidates, key=lambda item: item.file_size)
        if chosen.file_size > MAX_DOWNLOAD_BYTES:
            raise RuntimeError("Selected video member exceeds the 2 GiB safety limit.")
        suffix = Path(chosen.filename).suffix.lower()
        target = cache_dir / f"{source['id']}{suffix}"
        with archive.open(chosen) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
    return target


def extract_video_frames(
    video: Path,
    destination: Path,
    *,
    fps: float,
    max_frames: int,
    width: int,
    height: int,
    start_seconds: float,
    ffmpeg: str,
) -> list[Path]:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    filter_graph = (
        f"fps={fps:g},scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,format=rgb24"
    )
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{start_seconds:g}", "-i", str(video),
        "-vf", filter_graph, "-fps_mode", "vfr", "-start_number", "1",
    ]
    if max_frames:
        command.extend(["-frames:v", str(max_frames)])
    command.append(str(destination / "frame_%06d.png"))
    subprocess.run(command, check=True)
    paths = sorted(destination.glob("frame_*.png"))
    valid: list[Path] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                if image.size != (width, height):
                    path.unlink(missing_ok=True)
                    continue
                image.convert("RGB").save(path, format="PNG", optimize=False)
            valid.append(path)
        except Exception:
            path.unlink(missing_ok=True)
    if len(valid) < 3:
        raise RuntimeError(f"{video.name} produced fewer than three valid frames.")
    return valid


def _write_temporal_source(
    source: dict[str, Any],
    video: Path,
    video_sha256: str,
    frame_paths: list[Path],
    output_root: Path,
    *,
    split: str,
    motion_scale: int = 2,
) -> dict[str, Any]:
    source_id = source["id"]
    source_dir = output_root / "frames" / source_id
    source_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    frame_manifest: list[Path] = []
    for index, frame_path in enumerate(frame_paths):
        frame_target = source_dir / f"frame_{index + 1:06d}.png"
        shutil.copy2(frame_path, frame_target)
        frame_manifest.append(frame_target)
        if index == 0:
            continue
        previous_path = frame_manifest[index - 1]
        current_path = frame_target
        with Image.open(previous_path) as image:
            previous_hr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(current_path) as image:
            current_hr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        low_size = (previous_hr.shape[1] // motion_scale, previous_hr.shape[0] // motion_scale)
        previous_lr = cv2.resize(previous_hr, low_size, interpolation=cv2.INTER_AREA)
        current_lr = cv2.resize(current_hr, low_size, interpolation=cv2.INTER_AREA)
        flow, confidence = compute_backward_motion(previous_lr, current_lr)
        sample_id = f"{source_id}_{index:06d}"
        motion_relative = Path("motion") / source_id / f"{sample_id}.npz"
        motion_path = output_root / motion_relative
        motion_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            motion_path,
            backward_flow=flow,
            motion_confidence=confidence,
        )
        sample = {
            "id": sample_id,
            "previous_hr": previous_path.relative_to(output_root).as_posix(),
            "current_hr": current_path.relative_to(output_root).as_posix(),
            "motion_npz": motion_relative.as_posix(),
            "sha256": {
                "previous_hr": sha256_file(previous_path),
                "current_hr": sha256_file(current_path),
                "motion_npz": sha256_file(motion_path),
            },
        }
        samples.append(sample)
    return {
        "id": source_id,
        "split": split,
        "source_sha256": video_sha256,
        "title": source["title"],
        "source_url": source["source_url"],
        "license": source["license"],
        "license_url": source["license_url"],
        "attribution": source["attribution"],
        "training_allowed": True,
        "commercial_use_allowed": True,
        "samples": samples,
    }


def _write_framegen_source(
    source: dict[str, Any],
    split: str,
    video_sha256: str,
    source_frames: list[Path],
    framegen_root: Path,
) -> dict[str, Any]:
    output_split = FRAMEGEN_SPLIT_MAP[split]
    source_dir = framegen_root / output_split / source["id"]
    source_dir.mkdir(parents=True, exist_ok=True)
    for index, frame_path in enumerate(source_frames):
        shutil.copy2(frame_path, source_dir / f"frame_{index + 1:06d}.png")
    return {
        "id": source["id"],
        "split": output_split,
        "video_sha256": video_sha256,
        "file": source["file"],
        "title": source["title"],
        "source_url": source["source_url"],
        "license": source["license"],
        "license_url": source["license_url"],
        "attribution": source["attribution"],
        "commercial_use_allowed": True,
        "training_use_confirmed": True,
    }


def build_video_datasets(
    source_manifest_path: Path,
    output_root: Path,
    cache_dir: Path,
    *,
    fps: float = 2.0,
    max_frames: int = 64,
    width: int = 256,
    height: int = 144,
    start_seconds: float = 0.0,
    ffmpeg: str = "ffmpeg",
    allow_download: bool = True,
) -> dict[str, Any]:
    if fps <= 0 or max_frames < 3 or width < 128 or height < 128 or width % 2 or height % 2:
        raise ValueError("fps must be positive, max_frames >=3, and even output dimensions >=128.")
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing video dataset: {output_root}")
    payload = json.loads(Path(source_manifest_path).read_text(encoding="utf-8"))
    sources = validate_source_manifest(payload)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=False)
    framegen_root = output_root / "framegen"
    framegen_root.mkdir(parents=True, exist_ok=True)

    temporal_sources: list[dict[str, Any]] = []
    framegen_sources: list[dict[str, Any]] = []
    source_summary: list[dict[str, Any]] = []
    source_hashes: set[str] = set()
    for source in sources:
        split = SPLIT_MAP[source["split"]]
        source_cache = cache_dir / source["id"]
        source_cache.mkdir(parents=True, exist_ok=True)
        if not allow_download:
            candidates = [
                source_cache / source["file"],
                cache_dir / source["file"],
                source_cache / source.get("extracted_file", ""),
            ]
            downloaded = next((path for path in candidates if path.is_file()), None)
            if downloaded is None:
                raise FileNotFoundError(f"No cached media found for {source['id']}.")
        else:
            downloaded = download_video(source, source_cache)
        video = resolve_video_file(downloaded, source, source_cache)
        video_hash = sha256_file(video)
        expected_hash = source.get("expected_video_sha256")
        if expected_hash and video_hash != expected_hash:
            raise RuntimeError(f"{source['id']} resolved video SHA-256 does not match the source manifest.")
        if video_hash in source_hashes:
            raise RuntimeError("Duplicate video content detected across source IDs.")
        source_hashes.add(video_hash)

        extracted_dir = source_cache / "frames"
        frames = extract_video_frames(
            video, extracted_dir, fps=fps, max_frames=max_frames,
            width=width, height=height,
            start_seconds=float(source.get("start_seconds", start_seconds)),
            ffmpeg=ffmpeg,
        )
        temporal_sources.append(_write_temporal_source(
            source, video, video_hash, frames, output_root, split=split
        ))
        framegen_sources.append(_write_framegen_source(
            source, FRAMEGEN_SPLIT_MAP[split], video_hash, frames, framegen_root
        ))
        source_summary.append({
            "id": source["id"],
            "title": source["title"],
            "split": split,
            "video_sha256": video_hash,
            "frames": len(frames),
            "temporal_samples": len(frames) - 1,
            "license": source["license"],
        })
        print(
            f"[{len(source_summary)}/{len(sources)}] {source['id']} split={split} "
            f"frames={len(frames)} temporal_pairs={len(frames) - 1}",
            flush=True,
        )

    temporal_manifest = {
        "schema_version": 1,
        "dataset_provenance": (
            "Real source videos from Blender Open Movies and Wikimedia Commons; "
            "each source has explicit Creative Commons commercial/training permissions; "
            "frames are resized and source-split; optical flow is estimated on LR frames."
        ),
        "split_policy": "whole-source-video; all frames from a source remain in one train/validation/test split",
        "sources": temporal_sources,
    }
    (output_root / "astra_temporal_manifest.json").write_text(
        json.dumps(temporal_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    framegen_manifest = {
        "schema_version": 1,
        "split_policy": "whole-source-video; all frames from each source remain in one split",
        "sources": framegen_sources,
    }
    (framegen_root / "dataset_sources.json").write_text(
        json.dumps(framegen_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    attribution_lines = [
        "PULSE V6 temporal and frame-generation research dataset",
        "Derived material: video frames resized to 256x144 PNG; optical-flow sidecars estimated on 128x72 LR frames.",
        "All sources are source-disjoint across train/validation/test. Source video hashes are recorded.",
        "",
    ]
    for item in temporal_sources:
        attribution_lines.extend([
            f"{item['title']} — {item['attribution']}",
            f"Source: {item['source_url']}",
            f"License: {item['license']} ({item['license_url']})",
            "",
        ])
    (output_root / "ATTRIBUTION.txt").write_text(
        "\n".join(attribution_lines), encoding="utf-8"
    )
    report = {
        "schema_version": 1,
        "dataset_fingerprint": hashlib.sha256(
            (output_root / "astra_temporal_manifest.json").read_bytes()
        ).hexdigest(),
        "source_count": len(source_summary),
        "sources": source_summary,
        "split_source_counts": {
            split: sum(item["split"] == split for item in source_summary)
            for split in ("train", "validation", "test")
        },
        "temporal_samples": sum(item["temporal_samples"] for item in source_summary),
        "output_root": str(output_root),
        "framegen_root": str(framegen_root),
        "note": (
            "This starter cohort is real video data but has fewer than 100 independent source sequences; "
            "it cannot pass the production release gate."
        ),
    }
    (output_root / "dataset_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/pulse-v6-video-cache"))
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    report = build_video_datasets(
        args.source_manifest, args.output, args.cache_dir,
        fps=args.fps, max_frames=args.max_frames,
        width=args.width, height=args.height,
        start_seconds=args.start_seconds, ffmpeg=args.ffmpeg,
        allow_download=not args.no_download,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
