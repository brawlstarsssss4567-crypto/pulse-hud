#!/usr/bin/env python3
"""Train PULSE neural middle-frame interpolation from source-split licensed videos."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from active_learning_sampler import ActiveLearningReplaySampler
from audit_dataset import audit_dataset
from evaluate_paired_sr import percentile, ssim_score
from frame_interpolation_model import FRAMEGEN_ARCHITECTURE_VERSION, PULSEFrameInterpolationNet

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MIN_UNIQUE_FRAMES_PER_SPLIT = 16
MOTION_MASK_THRESHOLD = 0.02
MIN_MOTION_PIXEL_FRACTION = 0.005
MIN_VALIDATION_GAIN_DB = 0.05


class VideoFrameTriplets(Dataset):
    """Adjacent endpoint/middle/endpoint samples, never crossing source videos."""

    def __init__(
        self,
        folder: Path,
        patch_size: int = 128,
        training: bool = True,
        max_triplets: int = 0,
        return_index: bool = False,
    ) -> None:
        if patch_size < 32 or patch_size % 8:
            raise ValueError("patch_size must be >= 32 and divisible by 8")
        if max_triplets < 0:
            raise ValueError("max_triplets cannot be negative")
        if not folder.is_dir():
            raise RuntimeError(f"Video split directory is missing: {folder}")
        self.patch_size = patch_size
        self.training = training
        self.return_index = bool(return_index)
        self.triplets: list[tuple[Path, Path, Path]] = []
        clip_dirs = sorted(path for path in folder.iterdir() if path.is_dir())
        for clip_dir in clip_dirs:
            frames = sorted(
                path for path in clip_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            for index in range(len(frames) - 2):
                self.triplets.append((frames[index], frames[index + 1], frames[index + 2]))
        if max_triplets:
            self.triplets = self.triplets[:max_triplets]
        if not self.triplets:
            raise RuntimeError(f"No consecutive three-frame samples found in {folder}")

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        paths = self.triplets[index]
        with Image.open(paths[0]) as image:
            frame0 = image.convert("RGB")
        with Image.open(paths[1]) as image:
            target = image.convert("RGB")
        with Image.open(paths[2]) as image:
            frame2 = image.convert("RGB")
        sizes = {frame0.size, target.size, frame2.size}
        if len(sizes) != 1:
            raise RuntimeError(f"Video triplet has inconsistent frame dimensions: {[str(p) for p in paths]}")
        width, height = frame0.size
        if width < self.patch_size or height < self.patch_size:
            raise RuntimeError(f"Video frame is smaller than the {self.patch_size}px training patch.")

        max_x, max_y = width - self.patch_size, height - self.patch_size
        if self.training:
            left = random.randint(0, max_x) if max_x else 0
            top = random.randint(0, max_y) if max_y else 0
        else:
            left, top = max_x // 2, max_y // 2
        crop = (left, top, left + self.patch_size, top + self.patch_size)
        images = [image.crop(crop) for image in (frame0, target, frame2)]

        if self.training:
            if random.random() < 0.5:
                images = [ImageOps.mirror(image) for image in images]
            if random.random() < 0.5:
                images = [ImageOps.flip(image) for image in images]
            if random.random() < 0.5:
                images = [image.transpose(Image.Transpose.ROTATE_90) for image in images]

        tensors = []
        for image in images:
            array = np.asarray(image, dtype=np.float32).copy() / 255.0
            tensors.append(torch.from_numpy(array).permute(2, 0, 1).contiguous())
        triplet = (tensors[0], tensors[1], tensors[2])
        return (*triplet, index) if self.return_index else triplet


def edge_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    gray_pred = prediction.mean(dim=1, keepdim=True)
    gray_target = target.mean(dim=1, keepdim=True)
    kernel_x = prediction.new_tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    ).view(1, 1, 3, 3)
    kernel_y = kernel_x.transpose(2, 3)
    pred_x = F.conv2d(gray_pred, kernel_x, padding=1)
    pred_y = F.conv2d(gray_pred, kernel_y, padding=1)
    target_x = F.conv2d(gray_target, kernel_x, padding=1)
    target_y = F.conv2d(gray_target, kernel_y, padding=1)
    return F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y)


def psnr_from_mse(value: float) -> float:
    return -10.0 * math.log10(max(float(value), 1e-12))


def candidate_improves_quality(metrics: dict[str, float], current_best_psnr_db: float) -> bool:
    """Promote a trained checkpoint only when multiple held-out criteria improve."""
    try:
        values = (
            float(metrics.get("pulse_psnr_db", float("nan"))),
            float(metrics.get("psnr_gain_db", float("nan"))),
            float(metrics.get("mean_ssim_gain", float("nan"))),
            float(metrics.get("p10_triplet_gain_db", float("nan"))),
            float(metrics.get("triplet_regression_fraction", float("nan"))),
            float(metrics.get("motion_pixel_fraction", float("nan"))),
            float(metrics.get("motion_region_psnr_gain_db", float("nan"))),
            float(metrics.get("p10_motion_region_gain_db", float("nan"))),
            float(current_best_psnr_db),
        )
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(value) for value in values):
        return False
    return (
        values[0] > values[8]
        and values[1] >= MIN_VALIDATION_GAIN_DB
        and values[2] >= 0.0
        and values[3] >= -0.50
        and 0.0 <= values[4] <= 0.25
        and values[5] >= MIN_MOTION_PIXEL_FRACTION
        and values[6] >= MIN_VALIDATION_GAIN_DB
        and values[7] >= -0.50
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_video_sources(data: Path, provenance: str) -> dict[str, Any]:
    report = audit_dataset(data, provenance)
    split_requirements = [
        ("train", "train_images"),
        ("validation", "validation_images"),
    ]
    if int(report.get("test_images", 0)) > 0:
        split_requirements.append(("independent test", "test_images"))
    for split_name, count_key in split_requirements:
        unique_frames = int(report.get(count_key, 0))
        if unique_frames < MIN_UNIQUE_FRAMES_PER_SPLIT:
            raise RuntimeError(
                f"Frame interpolation requires at least {MIN_UNIQUE_FRAMES_PER_SPLIT} unique frames "
                f"in the {split_name} split; found {unique_frames}. "
                "Choose a more active source-video time window and re-extract the dataset."
            )
    groups = report.get("source_groups")
    if groups is None:
        raise RuntimeError("Source-group manifest is required for leakage-safe frame interpolation training.")
    if not isinstance(groups, dict) or groups.get("source_group_overlap") != 0:
        raise RuntimeError("Frame interpolation requires a verified whole-source-video train/val/test split.")
    if int(report.get("test_images", 0)) > 0 and int(groups.get("test_sources", 0)) < 1:
        raise RuntimeError("Independent test images require at least one source video reserved exclusively for testing.")

    manifest_path = data / "dataset_sources.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read video rights manifest: {error}") from error
    sources = manifest.get("sources") if isinstance(manifest, dict) else None
    if not isinstance(sources, list) or not sources:
        raise RuntimeError("Video source manifest must contain a non-empty sources list.")
    for source in sources:
        if not isinstance(source, dict):
            raise RuntimeError("Video source rights entries must be objects.")
        source_id = source.get("id", "<unknown>")
        required = ("file", "title", "source_url", "license", "license_url", "attribution")
        for field in required:
            if not isinstance(source.get(field), str) or not source[field].strip():
                raise RuntimeError(f"Source '{source_id}' is missing required rights metadata: {field}.")
        for field in ("source_url", "license_url"):
            if not source[field].startswith(("https://", "http://")):
                raise RuntimeError(f"Source '{source_id}' has an invalid {field}.")
        if Path(source["file"]).name != source["file"]:
            raise RuntimeError(f"Source '{source_id}' has an unsafe source filename.")
        if source.get("commercial_use_allowed") is not True:
            raise RuntimeError(f"Source '{source_id}' has no commercial-use rights attestation.")
        if source.get("training_use_confirmed") is not True:
            raise RuntimeError(f"Source '{source_id}' has no training-use rights attestation.")

    groups["rights_attested_sources"] = len(sources)
    report["source_groups"] = groups
    return report


@torch.inference_mode()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    pulse_squared_error = 0.0
    blend_squared_error = 0.0
    sample_count = 0
    pulse_ssim_total = 0.0
    blend_ssim_total = 0.0
    per_triplet_gain: list[float] = []
    motion_model_squared_error = 0.0
    motion_blend_squared_error = 0.0
    motion_pixels_total = 0
    all_pixels_total = 0
    per_triplet_motion_gain: list[float] = []
    endpoint_delta_total = 0.0

    for frame0, target, frame2 in loader:
        frame0 = frame0.to(device, non_blocking=device.type == "cuda")
        target = target.to(device, non_blocking=device.type == "cuda")
        frame2 = frame2.to(device, non_blocking=device.type == "cuda")
        prediction = model(frame0, frame2).clamp(0.0, 1.0)
        blend = ((frame0 + frame2) * 0.5).clamp(0.0, 1.0)
        endpoint_delta = (frame0 - frame2).abs().mean(dim=1)
        motion_mask = endpoint_delta > MOTION_MASK_THRESHOLD
        prediction_error = (prediction - target).square().mean(dim=1)
        blend_error = (blend - target).square().mean(dim=1)
        endpoint_delta_total += float(endpoint_delta.sum().item())
        motion_pixels = int(motion_mask.sum().item())
        motion_pixels_total += motion_pixels
        all_pixels_total += int(motion_mask.numel())

        for index in range(target.shape[0]):
            model_mse = F.mse_loss(prediction[index:index + 1], target[index:index + 1]).item()
            blend_mse = F.mse_loss(blend[index:index + 1], target[index:index + 1]).item()
            per_triplet_gain.append(psnr_from_mse(model_mse) - psnr_from_mse(blend_mse))
            sample_mask = motion_mask[index]
            sample_motion_pixels = int(sample_mask.sum().item())
            if sample_motion_pixels:
                sample_model_mse = float(
                    (prediction_error[index] * sample_mask).sum().item() / sample_motion_pixels
                )
                sample_blend_mse = float(
                    (blend_error[index] * sample_mask).sum().item() / sample_motion_pixels
                )
                per_triplet_motion_gain.append(
                    psnr_from_mse(sample_model_mse) - psnr_from_mse(sample_blend_mse)
                )

        if motion_pixels:
            motion_model_squared_error += float((prediction_error * motion_mask).sum().item())
            motion_blend_squared_error += float((blend_error * motion_mask).sum().item())

        pixels = target.numel()
        pulse_squared_error += F.mse_loss(prediction, target).item() * pixels
        blend_squared_error += F.mse_loss(blend, target).item() * pixels
        sample_count += int(target.shape[0])
        pulse_ssim_total += ssim_score(prediction, target) * int(target.shape[0])
        blend_ssim_total += ssim_score(blend, target) * int(target.shape[0])

    if sample_count == 0:
        raise RuntimeError("Validation video-triplet dataset is empty.")
    model_mse = pulse_squared_error / (sample_count * loader.dataset.patch_size ** 2 * 3)
    blend_mse = blend_squared_error / (sample_count * loader.dataset.patch_size ** 2 * 3)
    motion_model_mse = (
        motion_model_squared_error / motion_pixels_total if motion_pixels_total else None
    )
    motion_blend_mse = (
        motion_blend_squared_error / motion_pixels_total if motion_pixels_total else None
    )
    motion_region_gain = (
        psnr_from_mse(motion_model_mse) - psnr_from_mse(motion_blend_mse)
        if motion_model_mse is not None and motion_blend_mse is not None else None
    )
    return {
        "triplets_evaluated": float(sample_count),
        "pulse_psnr_db": psnr_from_mse(model_mse),
        "linear_blend_psnr_db": psnr_from_mse(blend_mse),
        "psnr_gain_db": psnr_from_mse(model_mse) - psnr_from_mse(blend_mse),
        "pulse_mean_ssim": pulse_ssim_total / sample_count,
        "linear_blend_mean_ssim": blend_ssim_total / sample_count,
        "mean_ssim_gain": (pulse_ssim_total - blend_ssim_total) / sample_count,
        "p10_triplet_gain_db": percentile(per_triplet_gain, 0.10),
        "triplet_regression_fraction": sum(value < -0.25 for value in per_triplet_gain) / len(per_triplet_gain),
        "mean_endpoint_frame_delta": endpoint_delta_total / max(1, all_pixels_total),
        "motion_mask_threshold": MOTION_MASK_THRESHOLD,
        "motion_pixel_fraction": motion_pixels_total / max(1, all_pixels_total),
        "motion_region_psnr_gain_db": motion_region_gain,
        "p10_motion_region_gain_db": (
            percentile(per_triplet_motion_gain, 0.10) if per_triplet_motion_gain else None
        ),
    }


def choose_device(name: str) -> torch.device:
    if name != "auto":
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def atomic_torch_save(payload: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Output directory from prepare_video_frames.py.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/framegen"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-triplets", type=int, default=0)
    parser.add_argument("--max-validation-triplets", type=int, default=0)
    parser.add_argument("--active-learning-replay-fraction", type=float, default=0.10)
    parser.add_argument("--active-learning-warmup-epochs", type=int, default=2)
    parser.add_argument("--active-learning-ema-decay", type=float, default=0.90)
    parser.add_argument("--active-learning-difficulty-power", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                        help="Use CUDA mixed precision (default: enabled only on CUDA).")
    parser.add_argument("--resume", type=Path, help="Resume from a last_training_state.pt checkpoint.")
    parser.add_argument("--max-epochs-this-run", type=int, default=0,
                        help="Optional interruption-test/batch-run limit; 0 trains all remaining epochs.")
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--dataset-provenance", required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.num_workers < 0:
        parser.error("epochs, batch-size and learning-rate must be positive; workers cannot be negative")
    if args.patch_size < 32 or args.patch_size % 8 or args.max_train_triplets < 0 or args.max_validation_triplets < 0:
        parser.error("patch-size must be >=32 and divisible by 8; triplet limits cannot be negative")
    if (
        not 0.0 <= args.active_learning_replay_fraction <= 1.0
        or args.active_learning_warmup_epochs < 0
        or not 0.0 <= args.active_learning_ema_decay < 1.0
        or not 0.0 < args.active_learning_difficulty_power <= 4.0
    ):
        parser.error("active-learning replay fraction must be in [0,1], warmup non-negative, EMA in [0,1), and power in (0,4].")
    if args.max_epochs_this_run < 0:
        parser.error("max-epochs-this-run cannot be negative")
    if len(args.dataset_provenance.strip()) < 12:
        parser.error("dataset-provenance must identify the source and training rights")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    use_amp = device.type == "cuda" if args.amp is None else bool(args.amp)
    if use_amp and device.type != "cuda":
        parser.error("AMP is supported only on CUDA devices.")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    audit = audit_video_sources(args.data, args.dataset_provenance)
    audit_path = args.output / "dataset_audit.json"
    args.output.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit_hash = sha256_file(audit_path)

    train_data = VideoFrameTriplets(
        args.data / "train", args.patch_size, True, args.max_train_triplets, return_index=True
    )
    val_data = VideoFrameTriplets(
        args.data / "val", args.patch_size, False, args.max_validation_triplets
    )
    train_sources = audit["source_groups"]["train_sources"]
    validation_sources = audit["source_groups"]["validation_sources"]
    test_sources = int(audit["source_groups"].get("test_sources", 0))
    if train_sources < 1 or validation_sources < 1:
        raise RuntimeError("Both training and validation require distinct source videos.")

    options: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers:
        options["persistent_workers"] = True
        options["prefetch_factor"] = 2
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_sampler = ActiveLearningReplaySampler(
        len(train_data),
        replay_fraction=args.active_learning_replay_fraction,
        warmup_epochs=args.active_learning_warmup_epochs,
        ema_decay=args.active_learning_ema_decay,
        difficulty_power=args.active_learning_difficulty_power,
        generator=generator,
    )
    train_loader = DataLoader(train_data, sampler=train_sampler, generator=generator, **options)
    val_loader = DataLoader(val_data, shuffle=False, **options)

    model = PULSEFrameInterpolationNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.10
    )
    baseline_metrics: dict[str, float]
    best_psnr: float
    best_checkpoint_source: str
    history: list[dict[str, Any]]
    start_epoch = 1

    def snapshot_rng() -> dict[str, Any]:
        state: dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "loader_generator": generator.get_state(),
        }
        if device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    if args.resume is not None:
        if not args.resume.is_file():
            raise RuntimeError(f"Resume checkpoint does not exist: {args.resume}")
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("schema_version") != 3
            or checkpoint.get("model_architecture_version") != FRAMEGEN_ARCHITECTURE_VERSION
        ):
            raise RuntimeError(
                "Resume checkpoint architecture is unsupported; expected motion-compensated "
                f"FrameGen v{FRAMEGEN_ARCHITECTURE_VERSION} with schema_version=3."
            )
        if checkpoint.get("dataset_audit_sha256") != audit_hash:
            raise RuntimeError("Resume checkpoint dataset audit hash does not match the current dataset.")
        if checkpoint.get("epochs_planned") != args.epochs:
            raise RuntimeError("Resume checkpoint epochs_planned must match --epochs.")
        saved_active_config = checkpoint.get("active_learning_config")
        if saved_active_config is not None and saved_active_config != train_sampler.config:
            raise RuntimeError("Resume checkpoint active-learning configuration must match the current run.")
        saved_sampler_state = checkpoint.get("active_learning_sampler_state")
        if saved_sampler_state is not None:
            train_sampler.load_state_dict(saved_sampler_state)
        if bool(checkpoint.get("amp_enabled", False)) != use_amp:
            raise RuntimeError("Resume checkpoint AMP mode must match the current training run.")
        completed_epoch = int(checkpoint.get("epoch", 0))
        if completed_epoch < 1 or completed_epoch >= args.epochs:
            raise RuntimeError("Resume checkpoint has no remaining epochs to train.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if use_amp:
            if not checkpoint.get("scaler_state_dict"):
                raise RuntimeError("AMP resume requires the saved GradScaler state.")
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        baseline_metrics = checkpoint["baseline_validation_metrics"]
        best_psnr = float(checkpoint["best_validation_psnr_db"])
        best_checkpoint_source = str(checkpoint["best_checkpoint_source"])
        history = list(checkpoint["history"])
        best_state = checkpoint["best_model_state_dict"]
        atomic_torch_save(best_state, args.output / "best.pt")
        rng_state = checkpoint.get("rng_state")
        if not isinstance(rng_state, dict):
            raise RuntimeError("Resume checkpoint does not contain deterministic RNG state.")
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        generator.set_state(rng_state["loader_generator"])
        if device.type == "cuda":
            if "cuda" not in rng_state:
                raise RuntimeError("CUDA resume checkpoint is missing CUDA RNG states.")
            torch.cuda.set_rng_state_all(rng_state["cuda"])
        start_epoch = completed_epoch + 1
    else:
        # Keep the exact, known-safe linear-blend checkpoint as the minimum
        # quality floor. Training may replace it only when held-out validation
        # proves a strict improvement.
        baseline_metrics = validate(model, val_loader, device)
        best_psnr = float(baseline_metrics["pulse_psnr_db"])
        best_checkpoint_source = "linear_blend_baseline"
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        atomic_torch_save(best_state, args.output / "best.pt")
        history = []

    stop_epoch = args.epochs
    if args.max_epochs_this_run:
        stop_epoch = min(args.epochs, start_epoch + args.max_epochs_this_run - 1)

    for epoch in range(start_epoch, stop_epoch + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        epoch_error_sum = torch.zeros(len(train_data), dtype=torch.float32, device=device)
        epoch_error_count = torch.zeros(len(train_data), dtype=torch.float32, device=device)
        train_loss_total = 0.0
        samples_seen = 0
        for frame0, target, frame2, sample_indices in train_loader:
            sample_indices = sample_indices.to(device=device, dtype=torch.long, non_blocking=device.type == "cuda")
            frame0 = frame0.to(device, non_blocking=device.type == "cuda")
            target = target.to(device, non_blocking=device.type == "cuda")
            frame2 = frame2.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                prediction, motion = model.forward_with_motion(frame0, frame2)
                motion_mask = (
                    (frame0 - frame2).abs().mean(dim=1, keepdim=True)
                    > MOTION_MASK_THRESHOLD
                ).to(dtype=prediction.dtype)
                flow0 = motion["flow_to_frame0"]
                flow1 = motion["flow_to_frame2"]
                flow_smoothness = (
                    (flow0[:, :, :, 1:] - flow0[:, :, :, :-1]).abs().mean()
                    + (flow0[:, :, 1:, :] - flow0[:, :, :-1, :]).abs().mean()
                    + (flow1[:, :, :, 1:] - flow1[:, :, :, :-1]).abs().mean()
                    + (flow1[:, :, 1:, :] - flow1[:, :, :-1, :]).abs().mean()
                )
                pixel_weights = 1.0 + 3.0 * motion_mask
                absolute_error = (prediction - target).abs()
                squared_error = (prediction - target).square()
                per_sample_mse = (
                    squared_error.float() * pixel_weights.float()
                ).mean(dim=(1, 2, 3))
                weighted_l1 = (absolute_error * pixel_weights).mean()
                weighted_mse = (squared_error * pixel_weights).mean()
                loss = (
                    weighted_l1
                    + 6.0 * weighted_mse
                    + 0.04 * edge_loss(prediction, target)
                    + 0.001 * flow_smoothness
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            batch_size = int(target.shape[0])
            epoch_error_sum.index_add_(0, sample_indices, per_sample_mse.detach())
            epoch_error_count.index_add_(0, sample_indices, torch.ones_like(per_sample_mse))
            train_loss_total += float(loss.detach().item()) * batch_size
            samples_seen += batch_size

        observed_indices = torch.nonzero(epoch_error_count > 0, as_tuple=False).flatten()
        if observed_indices.numel():
            observed_errors = epoch_error_sum[observed_indices] / epoch_error_count[observed_indices]
            train_sampler.update(observed_indices.detach().cpu(), observed_errors.detach().cpu())
        sampling_stats = dict(train_sampler.last_epoch_stats)
        metrics = validate(model, val_loader, device)
        metrics["epoch"] = float(epoch)
        metrics["train_loss"] = train_loss_total / max(1, samples_seen)
        metrics["training_draws"] = samples_seen
        metrics["active_learning_replay_draws"] = int(sampling_stats.get("replay_draw_count", 0))
        metrics["active_learning_observed_triplets"] = int(train_sampler.observed.sum().item())
        metrics["active_learning_coverage_fraction"] = float(train_sampler.observed.float().mean().item())
        metrics["active_learning_replay_enabled"] = bool(sampling_stats.get("replay_enabled", False))
        history.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False), flush=True)

        if candidate_improves_quality(metrics, best_psnr):
            best_psnr = metrics["pulse_psnr_db"]
            best_checkpoint_source = f"trained_epoch_{epoch}"
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            atomic_torch_save(best_state, args.output / "best.pt")
        scheduler.step()

        resume_state = {
            "schema_version": 3,
            "model_architecture_version": FRAMEGEN_ARCHITECTURE_VERSION,
            "epoch": epoch,
            "epochs_planned": args.epochs,
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "best_model_state_dict": best_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "amp_enabled": use_amp,
            "baseline_validation_metrics": baseline_metrics,
            "best_validation_psnr_db": best_psnr,
            "best_checkpoint_source": best_checkpoint_source,
            "dataset_audit_sha256": audit_hash,
            "active_learning_config": train_sampler.config,
            "active_learning_sampler_state": train_sampler.state_dict(),
            "history": history,
            "rng_state": snapshot_rng(),
        }
        atomic_torch_save(resume_state, args.output / "last_training_state.pt")
        report = {
            "schema_version": 1,
            "model": "PULSEFrameInterpolationNet-v2",
            "model_architecture_version": FRAMEGEN_ARCHITECTURE_VERSION,
            "model_abi": "PULSE_FRAMEGEN_PAIR_128X128_MOTION_COMPENSATED",
            "dataset_audit_sha256": audit_hash,
            "train_sources": train_sources,
            "validation_sources": validation_sources,
            "independent_test_sources_available": test_sources,
            "independent_test_images_available": int(audit.get("test_images", 0)),
            "source_group_overlap": audit["source_groups"]["source_group_overlap"],
            "train_triplets": len(train_data),
            "validation_triplets": len(val_data),
            "epochs": epoch,
            "epochs_planned": args.epochs,
            "device": str(device),
            "amp_enabled": use_amp,
            "active_learning_config": train_sampler.config,
            "active_learning_last_epoch": sampling_stats,
            "resume_checkpoint": str(args.resume) if args.resume is not None else None,
            "baseline_validation_metrics": baseline_metrics,
            "best_validation_psnr_db": best_psnr,
            "best_checkpoint_source": best_checkpoint_source,
            "validation_quality_gate": (
                "EXPERIMENTAL_VALIDATION_GAIN"
                if best_checkpoint_source != "linear_blend_baseline"
                else "BASELINE_RETAINED_NO_VALIDATED_MODEL_GAIN"
            ),
            "history": history,
            "status": "EXPERIMENTAL_TRAINING_ONLY",
            "android_package_eligible": False,
        }
        (args.output / "training_metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
