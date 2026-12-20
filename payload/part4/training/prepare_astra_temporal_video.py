#!/usr/bin/env python3
"""Build a provenance-aware Astra temporal dataset from licensed video sources.

CI compiles this entry point without downloading or training on media.

OpenCV is used only for deterministic frame decoding and optical-flow sidecars.
Each source video is assigned wholly to one split; never split adjacent frames
from the same source across train/validation/test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

MANIFEST_NAME = "astra_temporal_manifest.json"
SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def consistency_confidence(backward: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Forward/backward flow consistency in current-frame pixel coordinates."""
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Install opencv-python-headless to build temporal motion sidecars.") from error
    height, width = backward.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    previous_x = grid_x + backward[..., 0]
    previous_y = grid_y + backward[..., 1]
    sampled_forward = cv2.remap(
        forward, previous_x, previous_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    error = np.linalg.norm(backward + sampled_forward, axis=2)
    magnitude = np.linalg.norm(backward, axis=2) + np.linalg.norm(sampled_forward, axis=2)
    confidence = np.exp(-error / (0.5 + 0.01 * magnitude)).astype(np.float32)
    in_bounds = (
        (previous_x >= 0) & (previous_x <= width - 1)
        & (previous_y >= 0) & (previous_y <= height - 1)
    )
    confidence *= in_bounds.astype(np.float32)
    return np.clip(confidence, 0.0, 1.0)


def build_source(
    video_path: Path,
    output_root: Path,
    *,
    source_id: str,
    split: str,
    source_url: str,
    title: str,
    license_name: str,
    license_url: str,
    attribution: str,
    training_allowed: bool,
    commercial_use_allowed: bool,
    frame_stride: int,
    max_pairs: int,
    flow_levels: int,
    flow_winsize: int,
    flow_iterations: int,
) -> dict[str, Any]:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Install opencv-python-headless to build temporal datasets.") from error

    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation or test.")
    if not SOURCE_ID_RE.fullmatch(source_id):
        raise ValueError("source_id must be 2-64 lowercase letters, digits, underscores or hyphens.")
    if not all((source_id, source_url, title, license_name, license_url, attribution)):
        raise ValueError("Source identity, URL, title, licence and attribution are required.")
    if not source_url.startswith(("https://", "http://")) or not license_url.startswith(("https://", "http://")):
        raise ValueError("Source and licence URLs must be HTTP(S).")
    if frame_stride < 1 or max_pairs < 0 or flow_levels < 1 or flow_winsize < 3 or flow_iterations < 1:
        raise ValueError("Frame/flow parameters are outside their valid ranges.")
    if not training_allowed or not commercial_use_allowed:
        raise ValueError("Only explicitly training- and commercial-use-cleared sources may enter this dataset.")

    video_path = video_path.resolve()
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    source_hash = sha256_file(video_path)
    source_dir = output_root / split / source_id
    source_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV cannot open source video: {video_path}")
    samples: list[dict[str, Any]] = []
    previous_frame: np.ndarray | None = None
    frame_index = 0
    selected_pairs = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_stride != 0:
                frame_index += 1
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if (frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 128
                    or frame.shape[0] % 2 or frame.shape[1] % 2):
                raise RuntimeError(
                    f"Frame {frame_index} must be RGB with even dimensions of at least 128x128."
                )
            if previous_frame is not None:
                if frame.shape != previous_frame.shape:
                    raise RuntimeError("Video resolution changed; split the source into stable-resolution clips.")
                # Keep original decoded frames as HR targets; the training loader
                # creates the aligned bicubic x2 LR pair from these files.
                previous_path = source_dir / f"frame-{frame_index - frame_stride:08d}.png"
                current_path = source_dir / f"frame-{frame_index:08d}.png"
                Image.fromarray(previous_frame, mode="RGB").save(previous_path, optimize=True)
                Image.fromarray(frame, mode="RGB").save(current_path, optimize=True)

                # Match AstraTemporalDataset exactly: PIL bicubic downsampling to x2 LR.
                previous_lr = np.asarray(
                    Image.fromarray(previous_frame, mode="RGB").resize(
                        (previous_frame.shape[1] // 2, previous_frame.shape[0] // 2),
                        Image.Resampling.BICUBIC,
                    ),
                    dtype=np.uint8,
                )
                current_lr = np.asarray(
                    Image.fromarray(frame, mode="RGB").resize(
                        (frame.shape[1] // 2, frame.shape[0] // 2),
                        Image.Resampling.BICUBIC,
                    ),
                    dtype=np.uint8,
                )
                previous_gray = cv2.cvtColor(previous_lr, cv2.COLOR_RGB2GRAY)
                current_gray = cv2.cvtColor(current_lr, cv2.COLOR_RGB2GRAY)
                # backward flow is defined at current pixels and points into previous_lr.
                backward = cv2.calcOpticalFlowFarneback(
                    current_gray, previous_gray, None, 0.5, flow_levels,
                    flow_winsize, flow_iterations, 5, 1.2, 0,
                )
                forward = cv2.calcOpticalFlowFarneback(
                    previous_gray, current_gray, None, 0.5, flow_levels,
                    flow_winsize, flow_iterations, 5, 1.2, 0,
                )
                confidence = consistency_confidence(backward, forward)
                motion_path = source_dir / f"motion-{frame_index:08d}.npz"
                np.savez_compressed(
                    motion_path,
                    backward_flow=np.ascontiguousarray(backward.transpose(2, 0, 1), dtype=np.float32),
                    motion_confidence=np.ascontiguousarray(confidence[None, ...], dtype=np.float32),
                )
                sample_id = f"{source_id}-{frame_index:08d}"
                samples.append({
                    "id": sample_id,
                    "previous_hr": previous_path.relative_to(output_root).as_posix(),
                    "current_hr": current_path.relative_to(output_root).as_posix(),
                    "motion_npz": motion_path.relative_to(output_root).as_posix(),
                    "sha256": {
                        "previous_hr": sha256_file(previous_path),
                        "current_hr": sha256_file(current_path),
                        "motion_npz": sha256_file(motion_path),
                    },
                })
                selected_pairs += 1
                if max_pairs and selected_pairs >= max_pairs:
                    break
            previous_frame = frame
            frame_index += 1
    finally:
        capture.release()

    if not samples:
        raise RuntimeError("Video yielded no frame pairs. Reduce --frame-stride or check the source.")
    return {
        "id": source_id,
        "split": split,
        "source_sha256": source_hash,
        "title": title,
        "source_url": source_url,
        "license": license_name,
        "license_url": license_url,
        "attribution": attribution,
        "training_allowed": True,
        "commercial_use_allowed": True,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--license-url", required=True)
    parser.add_argument("--attribution", required=True)
    parser.add_argument("--training-allowed", action="store_true", required=True)
    parser.add_argument("--commercial-use-allowed", action="store_true", required=True)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--max-pairs", type=int, default=0, help="0 means all decoded pairs.")
    parser.add_argument("--flow-levels", type=int, default=3)
    parser.add_argument("--flow-winsize", type=int, default=21)
    parser.add_argument("--flow-iterations", type=int, default=3)
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / MANIFEST_NAME
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or not isinstance(manifest.get("sources"), list):
            raise RuntimeError("Existing temporal manifest is invalid; refusing to overwrite it.")
        if any(source.get("id") == args.source_id for source in manifest["sources"]):
            raise RuntimeError(f"Source id {args.source_id!r} already exists in the manifest.")
    else:
        manifest = {
            "schema_version": 1,
            "dataset_provenance": "Built from explicitly rights-cleared source videos; see each source record.",
            "split_policy": "whole-source-video; each original video belongs to exactly one split",
            "sources": [],
        }

    source = build_source(
        args.video, output, source_id=args.source_id, split=args.split,
        source_url=args.source_url, title=args.title, license_name=args.license,
        license_url=args.license_url, attribution=args.attribution,
        training_allowed=args.training_allowed, commercial_use_allowed=args.commercial_use_allowed,
        frame_stride=args.frame_stride, max_pairs=args.max_pairs,
        flow_levels=args.flow_levels, flow_winsize=args.flow_winsize,
        flow_iterations=args.flow_iterations,
    )
    manifest["sources"].append(source)
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    print(json.dumps({
        "manifest": str(manifest_path),
        "source_id": args.source_id,
        "split": args.split,
        "samples": len(source["samples"]),
        "source_sha256": source["source_sha256"],
        "status": "PREPARED_NOT_YET_AUDITED",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
