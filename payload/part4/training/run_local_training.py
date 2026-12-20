#!/usr/bin/env python3
"""Run PULSE x2 training on a local CUDA GPU without cloud compute or data downloads.

The launcher only uses an already-prepared, audited dataset. It never installs
packages or downloads media. Training artifacts default outside the repository.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def local_output_default() -> Path:
    """Choose an application-data directory outside the Git working tree."""
    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(root) / "PULSE" / "training" / "x2"
    root = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(root) / "pulse" / "training" / "x2"


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def choose_training_profile(
    cuda_available: bool,
    total_memory_bytes: int = 0,
    device_name: str = "",
) -> dict[str, Any]:
    """Choose a conservative micro-batch based on actual visible VRAM."""
    if not cuda_available:
        return {
            "device": "cpu",
            "device_name": "CPU",
            "vram_bytes": 0,
            "batch_size": 2,
            "gradient_accumulation_steps": 1,
            "amp": False,
            "gradient_checkpointing": False,
        }

    gib = 1024 ** 3
    if total_memory_bytes < 6 * gib:
        batch_size, accumulation, checkpointing = 1, 8, True
    elif total_memory_bytes < 10 * gib:
        batch_size, accumulation, checkpointing = 2, 4, True
    elif total_memory_bytes < 16 * gib:
        batch_size, accumulation, checkpointing = 4, 2, False
    else:
        batch_size, accumulation, checkpointing = 8, 1, False

    return {
        "device": "cuda",
        "device_name": device_name or "NVIDIA CUDA device",
        "vram_bytes": int(total_memory_bytes),
        "batch_size": batch_size,
        "gradient_accumulation_steps": accumulation,
        "amp": True,
        "gradient_checkpointing": checkpointing,
    }


def read_dataset_provenance(data_dir: Path, index_db: Path | None = None) -> str:
    if index_db is not None:
        from streaming_dataset import audit_streaming_index
        report = audit_streaming_index(index_db)
        return (
            f"SQLite streaming corpus index {index_db.name}; "
            f"{report['train_images']} licensed training source images; "
            f"{report['validation_images']} held-out validation images; "
            "per-image source IDs, license records and decoded-pixel SHA-256 verified."
        )
    manifest_path = data_dir / "lucid_ingestion.json"
    if not manifest_path.is_file():
        raise ValueError(
            "lucid_ingestion.json is missing. Prepare and audit the CC0 dataset first; "
            "this local runner never downloads datasets automatically."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    training = manifest.get("training", {})
    validation = manifest.get("validation", {})
    for label, item in (("training", training), ("validation", validation)):
        if not isinstance(item, dict):
            raise ValueError(f"{label} dataset provenance is malformed.")
        if str(item.get("license", "")).lower() != "cc0-1.0":
            raise ValueError(f"{label} dataset must declare CC0-1.0 in lucid_ingestion.json.")
        if not item.get("repo_id") or not item.get("revision"):
            raise ValueError(f"{label} dataset must include its source repository and immutable revision.")
    return (
        f"{training['repo_id']} CC0-1.0 revision {training['revision']}; "
        f"{validation['repo_id']} CC0-1.0 revision {validation['revision']}; "
        "immutable revisions, shard hashes and source provenance recorded in lucid_ingestion.json."
    )


def validate_dataset_layout(data_dir: Path, *, require_benchmark: bool = True) -> None:
    required = [data_dir / "train", data_dir / "val"]
    if require_benchmark:
        required.append(data_dir / "benchmark" / "x2")
    missing = [str(path) for path in required if not path.is_dir()]
    if missing:
        raise ValueError("Prepared dataset is incomplete; missing directories: " + ", ".join(missing))


def build_training_command(
    training_script: Path,
    data_dir: Path,
    output_dir: Path,
    epochs: int,
    profile: dict[str, Any],
    num_workers: int,
    provenance: str,
    resume_path: Path | None = None,
    allow_dataset_extension: bool = False,
    disable_amp: bool = False,
    disable_gradient_checkpointing: bool = False,
    index_db: Path | None = None,
    patches_per_image: int = 1,
    shuffle_buffer_size: int = 65536,
    prefetch_factor: int = 4,
) -> list[str]:
    batch_size = int(profile["batch_size"])
    accumulation = int(profile["gradient_accumulation_steps"])
    command = [
        sys.executable,
        str(training_script),
        "--data", str(data_dir),
        "--output", str(output_dir),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--gradient-accumulation-steps", str(accumulation),
        "--num-workers", str(num_workers),
        "--device", str(profile["device"]),
        "--dataset-provenance", provenance,
    ]
    if profile["amp"] and not disable_amp:
        command.append("--amp")
    if profile["gradient_checkpointing"] and not disable_gradient_checkpointing:
        command.append("--gradient-checkpointing")
    if index_db is not None:
        command.extend([
            "--index-db", str(index_db),
            "--patches-per-image", str(patches_per_image),
            "--shuffle-buffer-size", str(shuffle_buffer_size),
            "--prefetch-factor", str(prefetch_factor),
        ])
    if resume_path is not None:
        command.extend(["--resume", str(resume_path)])
    if allow_dataset_extension:
        command.append("--allow-dataset-extension")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared corpus root containing train/ and val/ image splits.")
    parser.add_argument("--output", type=Path, default=None, help="Checkpoint/output directory; defaults to local app data.")
    parser.add_argument("--epochs", type=int, default=40, help="Total target epochs, including any resumed epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override the VRAM-based micro-batch.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None, help="Override the VRAM-based accumulation count.")
    parser.add_argument("--num-workers", type=int, default=0, help="Keep at zero on memory-constrained laptops.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow a slower CPU run when CUDA is unavailable.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA FP16 mixed precision.")
    parser.add_argument("--no-gradient-checkpointing", action="store_true", help="Disable activation recomputation.")
    parser.add_argument("--fresh", action="store_true", help="Do not resume an existing last_training_state.pt.")
    parser.add_argument("--allow-dataset-extension", action="store_true", help="Allow only an audited append-only dataset extension.")
    parser.add_argument("--index-db", type=Path, default=None, help="Prebuilt SQLite multi-million-image corpus index.")
    parser.add_argument("--patches-per-image", type=int, default=1, help="Virtual training crops sampled per source image per epoch.")
    parser.add_argument("--shuffle-buffer-size", type=int, default=65536, help="Bounded shuffle memory for streaming mode.")
    parser.add_argument("--prefetch-factor", type=int, default=4, help="Batches prefetched per worker.")
    args = parser.parse_args()

    if args.epochs < 1 or args.num_workers < 0:
        parser.error("epochs must be positive and num-workers cannot be negative.")
    if args.patches_per_image < 1 or args.shuffle_buffer_size < 1 or args.prefetch_factor < 1:
        parser.error("patches-per-image, shuffle-buffer-size and prefetch-factor must be positive.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch-size must be positive.")
    if args.gradient_accumulation_steps is not None and args.gradient_accumulation_steps < 1:
        parser.error("gradient-accumulation-steps must be positive.")
    if args.allow_dataset_extension and args.fresh:
        parser.error("--allow-dataset-extension requires resume; it cannot be combined with --fresh.")

    repository_root = Path(__file__).resolve().parents[3]
    training_dir = Path(__file__).resolve().parent
    training_script = training_dir / "train_pulse_sr.py"
    if not training_script.is_file():
        parser.error(f"Training script is missing: {training_script}")

    try:
        data_dir = args.data.expanduser().resolve(strict=True)
        index_db = args.index_db.expanduser().resolve(strict=True) if args.index_db else None
        validate_dataset_layout(data_dir, require_benchmark=index_db is None)
        provenance = read_dataset_provenance(data_dir, index_db)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    if is_within(data_dir, repository_root):
        parser.error("Keep the dataset outside the Git repository to avoid accidentally committing large media.")
    if args.index_db and is_within(index_db, repository_root):
        parser.error("Keep the SQLite corpus index outside the Git repository.")
    output_dir = (args.output.expanduser() if args.output else local_output_default()).resolve()
    if is_within(output_dir, repository_root):
        parser.error("Training output must stay outside the Git repository; choose a local app-data directory.")
    if is_within(output_dir, data_dir) or is_within(data_dir, output_dir):
        parser.error("Dataset and training-output directories must be separate.")
    output_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(output_dir).free
    if free_bytes < 256 * 1024 * 1024:
        parser.error("Less than 256 MiB is free at the output location; free space before training.")

    try:
        import torch
    except ImportError:
        print("PyTorch is missing. In the existing Python environment, install:", file=sys.stderr)
        print('  python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0"', file=sys.stderr)
        print("  python -m pip install -r payload/part4/training/requirements-local-training.txt", file=sys.stderr)
        print("The launcher will not create a duplicate environment or download packages.", file=sys.stderr)
        return 2

    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available and not args.allow_cpu:
        print("CUDA is not available in this Python environment.", file=sys.stderr)
        print("Check nvidia-smi and install a CUDA-enabled PyTorch build compatible with your NVIDIA driver.", file=sys.stderr)
        print("The repository CI uses PyTorch 2.8.0 with the CUDA 12.8 wheel as its tested GPU baseline.", file=sys.stderr)
        print('Install in this same Python environment with: python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0"', file=sys.stderr)
        print("Use --allow-cpu only for a slow functional run; no cloud GPU is used.", file=sys.stderr)
        return 2

    device_name = "CPU"
    vram_bytes = 0
    if cuda_available:
        try:
            device_index = torch.cuda.current_device()
            device_name = str(torch.cuda.get_device_name(device_index))
            vram_bytes = int(torch.cuda.get_device_properties(device_index).total_memory)
        except Exception as error:
            print(f"Could not inspect CUDA device memory: {type(error).__name__}", file=sys.stderr)
            return 2

    profile = choose_training_profile(cuda_available, vram_bytes, device_name)
    if args.batch_size is not None:
        profile["batch_size"] = args.batch_size
    if args.gradient_accumulation_steps is not None:
        profile["gradient_accumulation_steps"] = args.gradient_accumulation_steps

    resume_path = None
    if not args.fresh:
        resume_path = output_dir / "last_training_state.pt"
        if not resume_path.is_file():
            resume_path = None

    print(json.dumps({
        "device": profile["device"],
        "device_name": profile["device_name"],
        "vram_gib": round(profile["vram_bytes"] / (1024 ** 3), 2),
        "batch_size": profile["batch_size"],
        "gradient_accumulation_steps": profile["gradient_accumulation_steps"],
        "effective_batch_size": profile["batch_size"] * profile["gradient_accumulation_steps"],
        "amp": bool(profile["amp"] and not args.no_amp),
        "gradient_checkpointing": bool(profile["gradient_checkpointing"] and not args.no_gradient_checkpointing),
        "resume": str(resume_path) if resume_path else None,
        "dataset": str(data_dir),
        "output": str(output_dir),
        "automatic_dataset_download": False,
        "cloud_gpu": False,
    }, ensure_ascii=False, indent=2), flush=True)

    command = build_training_command(
        training_script=training_script,
        data_dir=data_dir,
        output_dir=output_dir,
        epochs=args.epochs,
        profile=profile,
        num_workers=args.num_workers,
        provenance=provenance,
        resume_path=resume_path,
        allow_dataset_extension=args.allow_dataset_extension,
        disable_amp=args.no_amp,
        disable_gradient_checkpointing=args.no_gradient_checkpointing,
        index_db=index_db,
        patches_per_image=args.patches_per_image,
        shuffle_buffer_size=args.shuffle_buffer_size,
        prefetch_factor=args.prefetch_factor,
    )
    completed = subprocess.run(command, cwd=training_dir, check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
