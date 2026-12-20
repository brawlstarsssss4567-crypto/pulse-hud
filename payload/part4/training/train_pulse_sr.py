#!/usr/bin/env python3
"""Train the PULSE x2 RGB reconstruction model on owned/licensed high-resolution tiles."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from active_learning_sampler import ActiveLearningReplaySampler, SQLiteAdaptiveReplaySampler
from astra_training_engine import ASTRA_ENGINE_VERSION, AstraTrainingController
from audit_dataset import audit_dataset
from model import MODEL_ARCHITECTURE_VERSION, PULSEReconstructionNet
from recursive_learning import append_experiment
from streaming_dataset import (
    BoundedShuffleSampler,
    SQLiteImagePatchDataset,
    audit_streaming_index,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class HighResolutionPatches(Dataset):
    def __init__(
        self,
        folder: Path,
        training: bool,
        max_images: int = 0,
        already_audited: bool = False,
        return_index: bool = False,
    ) -> None:
        if max_images < 0:
            raise ValueError("max_images cannot be negative")
        self.files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        self.training = training
        self.return_index = bool(return_index)
        if not self.files:
            raise RuntimeError(f"No supported images found in {folder}")
        if already_audited:
            self.valid_files = self.files
        else:
            self.valid_files = []
            for path in self.files:
                try:
                    with Image.open(path) as image:
                        if image.width >= 128 and image.height >= 128:
                            self.valid_files.append(path)
                except Exception:
                    continue
        if max_images:
            self.valid_files = self.valid_files[:max_images]
        if not self.valid_files:
            raise RuntimeError(f"No readable images at least 128x128 pixels in {folder}")

    def __len__(self) -> int:
        return len(self.valid_files)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.valid_files[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
            max_x = image.width - 128
            max_y = image.height - 128
            if self.training:
                left = random.randint(0, max_x) if max_x else 0
                top = random.randint(0, max_y) if max_y else 0
            else:
                left, top = max_x // 2, max_y // 2
            patch = image.crop((left, top, left + 128, top + 128))
            if self.training and random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if self.training and random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if self.training and random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.ROTATE_90)
            array = np.asarray(patch, dtype=np.float32).copy() / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return (tensor, index) if self.return_index else tensor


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


def combine_training_losses(
    l1: torch.Tensor,
    mse: torch.Tensor,
    edges: torch.Tensor,
    profile: str,
    mse_weight: float,
    edge_weight: float,
) -> torch.Tensor:
    """Select the objective aligned with the benchmark or a balanced renderer loss."""
    if profile == "psnr":
        return mse_weight * mse
    if profile == "balanced":
        return l1 + mse_weight * mse + edge_weight * edges
    raise ValueError("loss profile must be 'psnr' or 'balanced'.")


def _resize_axis_pillow_bicubic_x2(source: torch.Tensor, axis: int) -> torch.Tensor:
    """Apply Pillow's a=-0.5 bicubic half-scale filter along one image axis."""
    input_size = int(source.shape[axis])
    if input_size < 2 or input_size % 2:
        raise ValueError("Pillow bicubic x2 downsampling requires positive even dimensions.")

    output_size = input_size // 2
    centers = (torch.arange(output_size, device=source.device, dtype=torch.float32) + 0.5) * 2.0 - 0.5
    offsets = torch.arange(-3, 5, device=source.device, dtype=torch.long)
    indices = torch.floor(centers).to(torch.long)[:, None] + offsets[None, :]
    distance = (indices.to(torch.float32) - centers[:, None]).abs() / 2.0

    first = ((1.5 * distance - 2.5) * distance) * distance + 1.0
    second = (((-0.5 * distance + 2.5) * distance - 4.0) * distance) + 2.0
    weights = torch.where(
        distance < 1.0,
        first,
        torch.where(distance < 2.0, second, torch.zeros_like(distance)),
    )
    # Pillow truncates the filter support at image boundaries and renormalizes
    # the remaining taps; clamping indices without masking changes edge pixels.
    valid = (indices >= 0) & (indices < input_size)
    weights = weights * valid.to(dtype=weights.dtype)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)

    safe_indices = indices.clamp(0, input_size - 1)
    moved = source.movedim(axis, -1)
    resized = (moved[..., safe_indices] * weights.to(dtype=source.dtype)).sum(dim=-1)
    resized = resized.movedim(-1, axis)
    # Pillow's 8-bit resampling path rounds after each separable pass.
    return (resized.mul(255.0).round().clamp(0.0, 255.0) / 255.0)


def pillow_bicubic_downsample_x2(source: torch.Tensor) -> torch.Tensor:
    """Downsample NCHW RGB tensors with Pillow BICUBIC's Keys a=-0.5 kernel."""
    if source.ndim != 4 or source.shape[1] != 3:
        raise ValueError("Expected NCHW RGB tensors for Pillow bicubic x2 downsampling.")
    if source.shape[-2] % 2 or source.shape[-1] % 2:
        raise ValueError("Pillow bicubic x2 downsampling requires even image dimensions.")
    # Pillow resizes horizontally first, then vertically, quantizing after
    # each pass. Keep this order so the training degradation matches LUCID.
    horizontal = _resize_axis_pillow_bicubic_x2(source, axis=3)
    return _resize_axis_pillow_bicubic_x2(horizontal, axis=2)


def make_low_resolution(
    target: torch.Tensor,
    training: bool,
    degradation_profile: str = "benchmark",
) -> torch.Tensor:
    """Create aligned x2 inputs using the benchmark-matched or mixed renderer profile."""
    if degradation_profile not in {"benchmark", "mixed"}:
        raise ValueError("degradation_profile must be 'benchmark' or 'mixed'.")

    source = target
    mode = "bicubic"
    use_mixed_augmentations = training and degradation_profile == "mixed"
    if use_mixed_augmentations:
        mode = random.choices(("bicubic", "bilinear", "area"), weights=(0.80, 0.15, 0.05), k=1)[0]
        if random.random() < 0.10:
            channels = target.shape[1]
            kernel = target.new_tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16.0
            kernel = kernel.view(1, 1, 3, 3).expand(channels, 1, 3, 3).contiguous()
            source = F.conv2d(target, kernel, padding=1, groups=channels)

    if mode == "bicubic":
        low = pillow_bicubic_downsample_x2(source)
    elif mode == "area":
        low = F.interpolate(source, size=(source.shape[-2] // 2, source.shape[-1] // 2), mode=mode)
    else:
        low = F.interpolate(
            source,
            size=(source.shape[-2] // 2, source.shape[-1] // 2),
            mode=mode,
            align_corners=False,
            antialias=True,
        )

    if use_mixed_augmentations:
        if random.random() < 0.20:
            levels = random.choice((63.0, 127.0, 255.0))
            low = torch.round(low * levels) / levels
        if random.random() < 0.30:
            low = low + torch.randn_like(low) * random.uniform(0.0005, 0.003)
    return torch.clamp(low, 0.0, 1.0)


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


def resolve_amp_precision(
    device: torch.device,
    requested: str,
    bf16_supported: bool | None = None,
) -> tuple[torch.dtype, str]:
    """Choose a safe CUDA autocast dtype; CPU and disabled AMP stay FP32."""
    if requested not in {"auto", "fp16", "bf16"}:
        raise ValueError("AMP dtype must be 'auto', 'fp16', or 'bf16'.")
    if device.type != "cuda":
        return torch.float32, "fp32"
    supported = (
        bool(torch.cuda.is_bf16_supported())
        if bf16_supported is None
        else bool(bf16_supported)
    )
    if requested == "bf16" and not supported:
        raise ValueError("BF16 AMP was requested, but this CUDA device does not report BF16 support.")
    if requested == "auto":
        requested = "bf16" if supported else "fp16"
    return (torch.bfloat16, "bf16") if requested == "bf16" else (torch.float16, "fp16")


def build_adamw_optimizer(
    parameters,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, str]:
    """Prefer fused AdamW on CUDA, then foreach, with a portable fallback."""
    if device.type == "cuda":
        try:
            return (
                torch.optim.AdamW(
                    parameters,
                    lr=learning_rate,
                    weight_decay=weight_decay,
                    fused=True,
                ),
                "fused",
            )
        except (TypeError, RuntimeError, NotImplementedError):
            try:
                return (
                    torch.optim.AdamW(
                        parameters,
                        lr=learning_rate,
                        weight_decay=weight_decay,
                        foreach=True,
                    ),
                    "foreach",
                )
            except (TypeError, RuntimeError, NotImplementedError):
                pass
    return (
        torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay),
        "standard",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gradient_accumulation_window(
    step: int,
    total_steps: int,
    accumulation_steps: int,
    batch_size: int,
    total_samples: int,
) -> tuple[int, bool]:
    """Return exact samples in this accumulation window and whether to step."""
    if total_steps < 1 or not 1 <= step <= total_steps:
        raise ValueError("step must be within a non-empty training epoch")
    if accumulation_steps < 1 or batch_size < 1 or total_samples < 1:
        raise ValueError("accumulation_steps, batch_size and total_samples must be positive")
    expected_steps = (total_samples + batch_size - 1) // batch_size
    if total_steps != expected_steps:
        raise ValueError("total_steps does not match the non-dropping DataLoader sample count")

    first_step = ((step - 1) // accumulation_steps) * accumulation_steps + 1
    last_step = min(first_step + accumulation_steps - 1, total_steps)
    first_sample = (first_step - 1) * batch_size
    window_capacity = (last_step - first_step + 1) * batch_size
    window_samples = min(window_capacity, total_samples - first_sample)
    if window_samples < 1:
        raise ValueError("gradient accumulation window contains no samples")
    return window_samples, step == last_step


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Update an EMA shadow model after a successful optimizer step."""
    if not 0.0 <= float(decay) < 1.0:
        raise ValueError("EMA decay must be in the range [0, 1).")

    source_parameters = dict(model.named_parameters())
    ema_parameters = dict(ema_model.named_parameters())
    if source_parameters.keys() != ema_parameters.keys():
        raise ValueError("EMA and source models must expose matching parameter names.")
    for name, source in source_parameters.items():
        target = ema_parameters[name]
        if target.shape != source.shape or target.device != source.device:
            raise ValueError(f"EMA parameter shape/device mismatch: {name}")
        target.mul_(decay).add_(source.detach(), alpha=1.0 - decay)

    source_buffers = dict(model.named_buffers())
    ema_buffers = dict(ema_model.named_buffers())
    if source_buffers.keys() != ema_buffers.keys():
        raise ValueError("EMA and source models must expose matching buffer names.")
    for name, source in source_buffers.items():
        target = ema_buffers[name]
        if target.shape != source.shape or target.device != source.device:
            raise ValueError(f"EMA buffer shape/device mismatch: {name}")
        target.copy_(source)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    memory_format: torch.memory_format,
) -> tuple[float, float]:
    model.eval()
    absolute_error = 0.0
    squared_error = 0.0
    element_count = 0
    for target in loader:
        target = target.to(device, non_blocking=device.type == "cuda", memory_format=memory_format)
        prediction = model(make_low_resolution(target, training=False)).float()
        target = target.float()
        difference = prediction - target
        absolute_error += float(difference.abs().sum().item())
        squared_error += float(difference.square().sum().item())
        element_count += target.numel()
    if not element_count:
        raise RuntimeError("Validation dataset is empty.")
    mean_l1 = absolute_error / element_count
    mean_mse = max(squared_error / element_count, 1e-12)
    psnr = -10.0 * float(torch.log10(torch.tensor(mean_mse)).item())
    return mean_l1, psnr


def atomic_torch_save(payload: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def restore_training_scheduler(
    optimizer: torch.optim.Optimizer,
    saved_state: dict[str, object],
    saved_planned_epochs: int,
    target_epochs: int,
    base_learning_rate: float,
    saved_completed_epochs: int | None = None,
) -> tuple[torch.optim.lr_scheduler.CosineAnnealingLR, bool]:
    """Restore a schedule or create a controlled cosine extension for more epochs."""
    if target_epochs < saved_planned_epochs:
        raise ValueError("A resumed training run cannot reduce its previous epoch target.")

    if target_epochs == saved_planned_epochs:
        current_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(saved_state.get("T_max", target_epochs)),
            eta_min=float(saved_state.get("eta_min", base_learning_rate * 0.10)),
        )
        scheduler.load_state_dict(saved_state)
        # Scheduler construction performs an initial step. Restore the exact
        # optimizer LR from its checkpoint so a normal resume does not jump.
        for group, learning_rate in zip(optimizer.param_groups, current_lrs):
            group["lr"] = learning_rate
        return scheduler, False

    completed_epochs = (
        int(saved_completed_epochs)
        if saved_completed_epochs is not None
        else int(saved_state.get("last_epoch", 0))
    )
    remaining_epochs = target_epochs - completed_epochs
    if remaining_epochs < 1:
        raise ValueError("The extended epoch target must exceed the completed epoch count.")

    current_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    # Restart at a conservative fraction of the original LR, never above the
    # configured base rate. Preserve AdamW moment state while giving the longer
    # run enough learning-rate headroom to improve beyond its first training phase.
    restart_lrs = [min(base_learning_rate, max(lr, base_learning_rate * 0.25)) for lr in current_lrs]
    for group, learning_rate in zip(optimizer.param_groups, restart_lrs):
        group["lr"] = learning_rate
        group["initial_lr"] = learning_rate

    eta_min = max(base_learning_rate * 0.005, min(restart_lrs) * 0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=remaining_epochs,
        eta_min=eta_min,
    )
    return scheduler, True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=40, help="Total target epochs, including any resumed epochs.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Accumulate micro-batches before each optimizer update; effective batch = batch-size x steps.",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--mse-weight", type=float, default=8.0, help="PSNR-aligned MSE loss weight.")
    parser.add_argument(
        "--loss-profile",
        choices=("psnr", "balanced"),
        default="psnr",
        help="Optimize weighted MSE for absolute PSNR, or combine L1, MSE and edge losses.",
    )
    parser.add_argument("--edge-weight", type=float, default=0.04)
    parser.add_argument(
        "--degradation-profile",
        choices=("benchmark", "mixed"),
        default="benchmark",
        help="Use exact Pillow bicubic pairs for PSNR tuning, or mixed synthetic rendering degradations.",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.995,
        help="Exponential moving-average decay for validation candidate weights; must be in [0, 1).",
    )
    parser.add_argument("--max-train-images", type=int, default=0)
    parser.add_argument("--max-validation-images", type=int, default=0)
    parser.add_argument("--index-db", type=Path, default=None, help="Use a prebuilt SQLite streaming index instead of scanning all image paths into RAM.")
    parser.add_argument("--patches-per-image", type=int, default=1, help="Virtual random crops generated from each source image per epoch.")
    parser.add_argument("--shuffle-buffer-size", type=int, default=65536, help="Bounded shuffle memory in samples; used with --index-db.")
    parser.add_argument("--prefetch-factor", type=int, default=4, help="Batches prefetched per worker process.")
    parser.add_argument(
        "--active-learning-replay-fraction", type=float, default=0.10,
        help="Extra hard-tile replay per epoch as a fraction of the training set; 0 disables replay.",
    )
    parser.add_argument("--active-learning-warmup-epochs", type=int, default=2)
    parser.add_argument("--active-learning-ema-decay", type=float, default=0.90)
    parser.add_argument("--active-learning-difficulty-power", type=float, default=1.0)
    parser.add_argument(
        "--astra", action="store_true",
        help="Enable PULSE DLSS v5 Astra curriculum and bounded disk-backed hard-example replay.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision.")
    parser.add_argument(
        "--amp-dtype",
        choices=("auto", "fp16", "bf16"),
        default="auto",
        help="Choose BF16 when supported, otherwise FP16; explicit modes are available for controlled comparisons.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Recompute residual-block activations during backward to reduce training VRAM at some speed cost.",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Resume from last_training_state.pt.")
    parser.add_argument(
        "--allow-dataset-extension",
        action="store_true",
        help="Resume only when the audited previous dataset is an exact preserved parent of this appended dataset.",
    )
    parser.add_argument("--log-every-steps", type=int, default=500)
    parser.add_argument("--dataset-provenance", required=True)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    astra_controller = AstraTrainingController() if args.astra else None
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.gradient_accumulation_steps < 1
        or args.learning_rate <= 0
        or args.mse_weight < 0
        or args.edge_weight < 0
        or not 0.0 <= args.ema_decay < 1.0
        or args.max_train_images < 0
        or args.max_validation_images < 0
        or not 0.0 <= args.active_learning_replay_fraction <= 1.0
        or args.active_learning_warmup_epochs < 0
        or not 0.0 <= args.active_learning_ema_decay < 1.0
        or not 0.0 < args.active_learning_difficulty_power <= 4.0
        or args.num_workers < 0
        or args.patches_per_image < 1
        or args.shuffle_buffer_size < 1
        or args.prefetch_factor < 1
        or args.log_every_steps < 1
    ):
        parser.error("epochs/batch-size/learning-rate must be positive; EMA decay must be in [0,1); loss weights, image caps and workers cannot be negative")
    if len(args.dataset_provenance.strip()) < 12:
        parser.error("dataset-provenance must identify the source and training/distribution rights")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    if args.amp and not use_amp:
        parser.error("--amp requires a CUDA device.")
    if not args.amp and args.amp_dtype != "auto":
        parser.error("--amp-dtype requires --amp.")
    try:
        if use_amp:
            amp_dtype, amp_dtype_name = resolve_amp_precision(device, args.amp_dtype)
        else:
            amp_dtype, amp_dtype_name = torch.float32, "fp32"
    except ValueError as error:
        parser.error(str(error))
    scaler_enabled = use_amp and amp_dtype is torch.float16
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        memory_format = torch.channels_last
    else:
        memory_format = torch.contiguous_format

    args.output.mkdir(parents=True, exist_ok=True)
    audit = audit_streaming_index(args.index_db) if args.index_db else audit_dataset(args.data, args.dataset_provenance)
    audit_path = args.output / "dataset_audit.json"
    audit_payload = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    audit_hash = hashlib.sha256(audit_payload.encode("utf-8")).hexdigest()

    ingestion_path = args.data / "lucid_ingestion.json"
    sample_unit = "SOURCE_IMAGE_RANDOM_PATCH" if args.index_db else "IMAGE_FILE"
    if not args.index_db and ingestion_path.is_file():
        ingestion = json.loads(ingestion_path.read_text(encoding="utf-8"))
        sample_unit = str(ingestion.get("training", {}).get("sample_unit", "LUCID_TILE"))

    if args.index_db:
        train_data = SQLiteImagePatchDataset(
            args.data, args.index_db, "train", patch_size=128,
            patches_per_image=args.patches_per_image, max_images=args.max_train_images,
            return_index=True,
        )
        val_data = SQLiteImagePatchDataset(
            args.data, args.index_db, "val", patch_size=128,
            max_images=args.max_validation_images,
        )
    else:
        train_data = HighResolutionPatches(
            args.data / "train", training=True, max_images=args.max_train_images,
            already_audited=True, return_index=True
        )
        val_data = HighResolutionPatches(
            args.data / "val", training=False, max_images=args.max_validation_images, already_audited=True
        )
    train_index_tiles_used = int(getattr(train_data, "image_count", len(train_data)))
    train_source_images_used = (
        int(train_data.source_group_count) if args.index_db else None
    )
    training_tiles_per_epoch = len(train_data)
    pin_memory = device.type == "cuda"
    loader_options: dict[str, object] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": pin_memory,
    }
    if args.num_workers:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = args.prefetch_factor
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    if args.index_db and args.astra:
        # Keep the audited index read-only; difficulty scores live in a separate,
        # bounded SQLite database keyed to this exact immutable index fingerprint.
        train_sampler = SQLiteAdaptiveReplaySampler(
            len(train_data),
            database_path=(
                args.output
                / f"astra_difficulty_{str(audit['index_fingerprint'])[:12]}_{len(train_data)}_{args.patches_per_image}.sqlite"
            ),
            dataset_fingerprint=str(audit["index_fingerprint"]),
            patches_per_image=args.patches_per_image,
            replay_fraction=args.active_learning_replay_fraction,
            warmup_epochs=args.active_learning_warmup_epochs,
            ema_decay=args.active_learning_ema_decay,
            shuffle_buffer_size=args.shuffle_buffer_size,
            seed=args.seed,
        )
    elif args.index_db:
        train_sampler = BoundedShuffleSampler(
            len(train_data), buffer_size=args.shuffle_buffer_size, seed=args.seed
        )
    else:
        train_sampler = ActiveLearningReplaySampler(
            len(train_data),
            replay_fraction=args.active_learning_replay_fraction,
            warmup_epochs=args.active_learning_warmup_epochs,
            ema_decay=args.active_learning_ema_decay,
            difficulty_power=args.active_learning_difficulty_power,
            generator=train_generator,
        )
    train_loader = DataLoader(
        train_data,
        sampler=train_sampler,
        generator=train_generator,
        **loader_options,
    )
    val_loader = DataLoader(val_data, shuffle=False, **loader_options)

    model = PULSEReconstructionNet().to(device)
    model.set_gradient_checkpointing(args.gradient_checkpointing)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    ema_model = deepcopy(model).eval()
    ema_model.set_gradient_checkpointing(False)
    ema_model.requires_grad_(False)
    optimizer, optimizer_implementation = build_adamw_optimizer(
        model.parameters(),
        learning_rate=args.learning_rate,
        weight_decay=1e-5,
        device=device,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.10
    )
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    best_psnr = float("-inf")
    best_model_source = "none"
    history: list[dict[str, float | int | str]] = []
    start_epoch = 1
    schedule_extended = False

    if args.resume is not None:
        if not args.resume.is_file():
            parser.error(f"Resume checkpoint does not exist: {args.resume}")
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved.get("schema_version") != 1:
            parser.error("Resume checkpoint uses an unsupported state schema.")
        saved_architecture_version = int(saved.get("model_architecture_version", 1))
        if saved_architecture_version != MODEL_ARCHITECTURE_VERSION:
            parser.error(
                f"Resume checkpoint uses model architecture v{saved_architecture_version}; "
                f"current code uses v{MODEL_ARCHITECTURE_VERSION}. Start a new run without --resume."
            )
        saved_astra_enabled = bool(saved.get("astra_enabled", False))
        if saved_astra_enabled != bool(args.astra):
            parser.error("Resume must preserve whether PULSE DLSS v5 Astra is enabled.")
        if args.astra and saved.get("astra_engine_version") != ASTRA_ENGINE_VERSION:
            parser.error("Resume checkpoint uses a different Astra engine version; start a fresh run or use the matching code.")
        saved_effective_batch = saved.get("effective_batch_size")
        requested_effective_batch = args.batch_size * args.gradient_accumulation_steps
        if saved_effective_batch is not None and int(saved_effective_batch) != requested_effective_batch:
            parser.error(
                "Resume must preserve effective batch size "
                f"({saved_effective_batch}); requested {requested_effective_batch}."
            )
        saved_audit_hash = saved.get("dataset_audit_sha256")
        dataset_extended = saved_audit_hash != audit_hash
        if dataset_extended:
            lucid_audit = audit.get("lucid_ingestion", {})
            streaming_parent_matches = (
                bool(args.index_db)
                and bool(saved.get("index_fingerprint"))
                and audit.get("parent_index_fingerprint") == saved.get("index_fingerprint")
            )
            lucid_parent_matches = (
                lucid_audit.get("parent_dataset_audit_sha256") == saved_audit_hash
            )
            extension_is_linked = (
                args.allow_dataset_extension
                and (streaming_parent_matches or lucid_parent_matches)
                and saved.get("validation_content_sha256") == audit.get("validation_content_sha256")
                and isinstance(saved.get("train_images_audited"), int)
                and audit.get("train_images", 0) > saved["train_images_audited"]
            )
            if not extension_is_linked:
                parser.error(
                    "Resume checkpoint belongs to a different dataset. Only an audited append-only extension "
                    "with unchanged validation images can be resumed."
                )
        saved_sampling_config = saved.get("sampling_config", saved.get("active_learning_config"))
        if (
            saved_sampling_config is not None
            and saved_sampling_config != train_sampler.config
            and not (dataset_extended and isinstance(train_sampler, SQLiteAdaptiveReplaySampler))
        ):
            parser.error(
                "Resume must preserve sampler configuration "
                f"({saved_sampling_config}); requested {train_sampler.config}."
            )
        saved_sampler_state = saved.get("train_sampler_state", saved.get("active_learning_sampler_state"))
        if saved_sampler_state is not None and not dataset_extended:
            try:
                train_sampler.load_state_dict(saved_sampler_state)
            except (TypeError, ValueError) as error:
                parser.error(f"Cannot restore training sampler: {error}")
        elif saved_sampler_state is not None and dataset_extended:
            print(
                "Dataset extension detected: resetting sampler state because the appended corpus may change sample indices.",
                flush=True,
            )
        saved_amp_enabled = saved.get("amp_enabled")
        if saved_amp_enabled is not None and bool(saved_amp_enabled) != use_amp:
            parser.error("Resume must preserve whether CUDA AMP is enabled.")
        saved_amp_dtype = saved.get("amp_dtype")
        if saved_amp_dtype is not None and saved_amp_dtype != amp_dtype_name:
            parser.error(
                f"Resume must preserve AMP dtype ({saved_amp_dtype}); requested {amp_dtype_name}."
            )
        if saved_amp_dtype is None and use_amp and amp_dtype_name != "fp16":
            parser.error(
                "Legacy AMP checkpoints use FP16; resume them with --amp-dtype fp16 or start a fresh run."
            )
        model.load_state_dict(saved["model_state_dict"], strict=True)
        # Legacy checkpoints used mixed synthetic degradations; changing the
        # degradation distribution mid-run would make the resumed schedule incomparable.
        saved_loss_profile = saved.get("loss_profile", "balanced")
        if saved_loss_profile != args.loss_profile:
            parser.error(
                "Resume must preserve loss profile "
                f"({saved_loss_profile}); requested {args.loss_profile}. Use --fresh to restart."
            )
        saved_degradation_profile = saved.get("degradation_profile", "mixed")
        if saved_degradation_profile != args.degradation_profile:
            parser.error(
                "Resume must preserve degradation profile "
                f"({saved_degradation_profile}); requested {args.degradation_profile}. Use --fresh to restart."
            )
        saved_ema_decay = saved.get("ema_decay")
        if saved_ema_decay is not None and abs(float(saved_ema_decay) - args.ema_decay) > 1e-12:
            parser.error(
                "Resume must preserve EMA decay "
                f"({saved_ema_decay}); requested {args.ema_decay}."
            )
        # Legacy checkpoints had no EMA state; seed the shadow from the resumed model.
        ema_model.load_state_dict(saved.get("ema_model_state_dict", saved["model_state_dict"]), strict=True)
        ema_model.eval()
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        previous_plan = int(
            saved.get("epochs_planned", saved["scheduler_state_dict"].get("T_max", args.epochs))
        )
        if args.epochs < previous_plan:
            parser.error(
                f"Resume target cannot decrease from {previous_plan} epochs to {args.epochs}."
            )
        scheduler, schedule_extended_now = restore_training_scheduler(
            optimizer,
            saved["scheduler_state_dict"],
            previous_plan,
            args.epochs,
            args.learning_rate,
            saved_completed_epochs=int(saved["epoch"]),
        )
        schedule_extended = bool(schedule_extended_now or saved.get("schedule_extended", False))
        if dataset_extended and args.epochs <= int(saved["epoch"]):
            parser.error(
                "A dataset extension requires a higher --epochs target so the newly added images are actually trained."
            )
        scaler.load_state_dict(saved.get("scaler_state_dict", {}))
        best_psnr = float(saved.get("best_validation_psnr_db", float("-inf")))
        best_model_source = str(saved.get("best_validation_model", "legacy-checkpoint"))
        history = list(saved.get("history", []))
        start_epoch = int(saved["epoch"]) + 1
        if "python_rng_state" in saved:
            random.setstate(saved["python_rng_state"])
        if "numpy_rng_state" in saved:
            np.random.set_state(saved["numpy_rng_state"])
        if "torch_rng_state" in saved:
            torch.set_rng_state(saved["torch_rng_state"])
        if "train_generator_state" in saved:
            train_generator.set_state(saved["train_generator_state"])
        if device.type == "cuda" and saved.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(saved["cuda_rng_state_all"])
        model.to(device)
        ema_model.to(device)
        if device.type == "cuda":
            model.to(memory_format=torch.channels_last)
            ema_model.to(memory_format=torch.channels_last)

    # Commit the new audit only after the resume chain has passed validation.
    audit_path.write_text(audit_payload, encoding="utf-8")

    for epoch in range(start_epoch, args.epochs + 1):
        astra_plan = (
            astra_controller.plan(epoch, args.epochs, args.degradation_profile)
            if astra_controller is not None else None
        )
        replay_scale = astra_plan.replay_fraction_scale if astra_plan is not None else 1.0
        if isinstance(train_sampler, (ActiveLearningReplaySampler, SQLiteAdaptiveReplaySampler)):
            train_sampler.set_epoch(epoch, replay_fraction_scale=replay_scale)
        else:
            train_sampler.set_epoch(epoch)
        epoch_degradation_profile = (
            astra_plan.degradation_profile if astra_plan is not None else args.degradation_profile
        )
        model.train()
        track_tile_difficulty = isinstance(
            train_sampler, (ActiveLearningReplaySampler, SQLiteAdaptiveReplaySampler)
        )
        in_memory_tile_tracking = isinstance(train_sampler, ActiveLearningReplaySampler)
        epoch_error_sum = (
            torch.zeros(len(train_data), dtype=torch.float32, device=device)
            if in_memory_tile_tracking else None
        )
        epoch_error_count = (
            torch.zeros(len(train_data), dtype=torch.float32, device=device)
            if in_memory_tile_tracking else None
        )
        epoch_started = time.perf_counter()
        train_total = torch.zeros((), dtype=torch.float32, device=device)
        mse_total = torch.zeros((), dtype=torch.float32, device=device)
        samples_seen = 0
        # Avoid synchronizing CUDA to CPU for every micro-batch. Keep only a
        # small detached score window on the current device and flush in chunks.
        astra_score_indices: list[torch.Tensor] = []
        astra_score_errors: list[torch.Tensor] = []
        astra_score_flush_batches = 128
        for step, batch in enumerate(train_loader, start=1):
            target, sample_indices = batch
            target = target.to(device, non_blocking=pin_memory, memory_format=memory_format)
            sample_indices = sample_indices.to(device=device, dtype=torch.long, non_blocking=pin_memory)
            batch_samples = int(target.shape[0])
            window_samples, should_optimizer_step = gradient_accumulation_window(
                step,
                len(train_loader),
                args.gradient_accumulation_steps,
                args.batch_size,
                len(train_sampler),
            )
            if (step - 1) % args.gradient_accumulation_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            low = make_low_resolution(target, training=True, degradation_profile=epoch_degradation_profile)
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
                if use_amp
                else nullcontext()
            )
            with autocast_context:
                prediction = model(low)
                prediction_fp32 = prediction.float()
                target_fp32 = target.float()
                l1 = F.l1_loss(prediction_fp32, target_fp32)
                per_sample_mse = F.mse_loss(
                    prediction_fp32, target_fp32, reduction="none"
                ).mean(dim=(1, 2, 3))
                mse = per_sample_mse.mean()
                edges = edge_loss(prediction_fp32, target_fp32)
                loss = combine_training_losses(
                    l1, mse, edges, args.loss_profile, args.mse_weight, args.edge_weight
                )
            # Keep each sample equally weighted, including a short final batch.
            scaler.scale(loss * (batch_samples / window_samples)).backward()
            if should_optimizer_step:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scale_before_step = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # GradScaler lowers its scale when it skips an overflowing update.
                # Only advance EMA when the live optimizer step was accepted.
                if scaler.get_scale() >= scale_before_step:
                    update_ema(ema_model, model, args.ema_decay)
            if in_memory_tile_tracking:
                epoch_error_sum.index_add_(0, sample_indices, per_sample_mse.detach())
                epoch_error_count.index_add_(0, sample_indices, torch.ones_like(per_sample_mse))
            elif isinstance(train_sampler, SQLiteAdaptiveReplaySampler):
                astra_score_indices.append(sample_indices.detach())
                astra_score_errors.append(per_sample_mse.detach())
                if len(astra_score_indices) >= astra_score_flush_batches:
                    train_sampler.update(
                        torch.cat(astra_score_indices).cpu(),
                        torch.cat(astra_score_errors).cpu(),
                    )
                    astra_score_indices.clear()
                    astra_score_errors.clear()
            train_total += loss.detach().float() * batch_samples
            mse_total += mse.detach().float() * batch_samples
            samples_seen += batch_samples
            if step % args.log_every_steps == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "step": step,
                            "steps_per_epoch": len(train_loader),
                            "loss": float((train_total / max(1, samples_seen)).item()),
                            "mse": float((mse_total / max(1, samples_seen)).item()),
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "samples_per_second": samples_seen / max(time.perf_counter() - epoch_started, 1e-9),
                        }
                    ),
                    flush=True,
                )

        if isinstance(train_sampler, SQLiteAdaptiveReplaySampler) and astra_score_indices:
            train_sampler.update(
                torch.cat(astra_score_indices).cpu(),
                torch.cat(astra_score_errors).cpu(),
            )
            astra_score_indices.clear()
            astra_score_errors.clear()

        if in_memory_tile_tracking:
            observed_indices = torch.nonzero(epoch_error_count > 0, as_tuple=False).flatten()
            if observed_indices.numel():
                observed_errors = epoch_error_sum[observed_indices] / epoch_error_count[observed_indices]
                train_sampler.update(observed_indices.detach().cpu(), observed_errors.detach().cpu())
            active_observed = int(train_sampler.observed.sum().item())
            active_coverage = float(train_sampler.observed.float().mean().item())
        elif isinstance(train_sampler, SQLiteAdaptiveReplaySampler):
            train_sampler.flush()
            active_observed = train_sampler.observed_sample_count
            tracked_image_capacity = (
                train_sampler.image_count + train_sampler.track_stride - 1
            ) // train_sampler.track_stride
            active_coverage = min(1.0, active_observed / max(1, tracked_image_capacity))
        else:
            active_observed = 0
            active_coverage = 0.0
        # CUDA launches are asynchronous; synchronize once per epoch so the
        # reported throughput includes queued GPU work without syncing each step.
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_duration = time.perf_counter() - epoch_started
        sampling_stats = dict(train_sampler.last_epoch_stats)
        raw_val_l1, raw_val_psnr = validate(model, val_loader, device, memory_format)
        ema_val_l1, ema_val_psnr = validate(ema_model, val_loader, device, memory_format)
        if ema_val_psnr > raw_val_psnr:
            selected_model = ema_model
            val_l1, val_psnr = ema_val_l1, ema_val_psnr
            selected_model_source = "ema"
        else:
            selected_model = model
            val_l1, val_psnr = raw_val_l1, raw_val_psnr
            selected_model_source = "raw"

        row = {
            "epoch": epoch,
            "train_loss": float((train_total / max(1, samples_seen)).item()),
            "train_mse": float((mse_total / max(1, samples_seen)).item()),
            "raw_validation_l1": raw_val_l1,
            "raw_validation_psnr_db": raw_val_psnr,
            "ema_validation_l1": ema_val_l1,
            "ema_validation_psnr_db": ema_val_psnr,
            "selected_validation_weights": selected_model_source,
            "validation_l1": val_l1,
            "validation_psnr_db": val_psnr,
            "training_draws": samples_seen,
            "epoch_duration_seconds": epoch_duration,
            "training_samples_per_second": samples_seen / max(epoch_duration, 1e-9),
            "amp_enabled": use_amp,
            "amp_dtype": amp_dtype_name,
            "optimizer_implementation": optimizer_implementation,
            "channels_last_enabled": device.type == "cuda",
            "cudnn_benchmark_enabled": bool(device.type == "cuda"),
            "tf32_enabled": bool(device.type == "cuda"),
            "num_workers": args.num_workers,
            "prefetch_factor": args.prefetch_factor if args.num_workers else None,
            "sampling_strategy": train_sampler.config.get("strategy", "active_learning_replay"),
            "active_learning_replay_draws": int(sampling_stats.get("replay_draw_count", 0)),
            "active_learning_observed_tiles": active_observed,
            "active_learning_coverage_fraction": active_coverage,
            "active_learning_replay_enabled": bool(sampling_stats.get("replay_enabled", False)),
            "astra_engine_version": ASTRA_ENGINE_VERSION if astra_plan is not None else None,
            "astra_phase": astra_plan.phase if astra_plan is not None else None,
            "astra_degradation_profile": epoch_degradation_profile if astra_plan is not None else None,
            "astra_replay_fraction_scale": replay_scale if astra_plan is not None else None,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            best_model_source = selected_model_source
            best_state = {key: value.detach().cpu() for key, value in selected_model.state_dict().items()}
            atomic_torch_save(best_state, args.output / "best.pt")
        scheduler.step()

        resume_state = {
            "schema_version": 1,
            "model_architecture_version": MODEL_ARCHITECTURE_VERSION,
            "astra_enabled": bool(args.astra),
            "astra_engine_version": ASTRA_ENGINE_VERSION if args.astra else None,
            "astra_config": astra_controller.config if astra_controller is not None else None,
            "astra_last_plan": astra_plan.to_dict() if astra_plan is not None else None,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
            "gradient_checkpointing": args.gradient_checkpointing,
            "degradation_profile": args.degradation_profile,
            "loss_profile": args.loss_profile,
            "amp_enabled": use_amp,
            "amp_dtype": amp_dtype_name,
            "optimizer_implementation": optimizer_implementation,
            "ema_decay": args.ema_decay,
            "ema_model_state_dict": {key: value.detach().cpu() for key, value in ema_model.state_dict().items()},
            "best_validation_model": best_model_source,
            "epoch": epoch,
            "epochs_planned": args.epochs,
            "schedule_extended": schedule_extended,
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_validation_psnr_db": best_psnr,
            "history": history,
            "dataset_audit_sha256": audit_hash,
            "index_fingerprint": audit.get("index_fingerprint"),
            "active_learning_config": train_sampler.config if track_tile_difficulty else None,
            "active_learning_sampler_state": train_sampler.state_dict() if track_tile_difficulty else None,
            "sampling_config": train_sampler.config,
            "train_sampler_state": train_sampler.state_dict(),
            "train_images_audited": audit["train_images"],
            "validation_content_sha256": audit["validation_content_sha256"],
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "train_generator_state": train_generator.get_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        atomic_torch_save(resume_state, args.output / "last_training_state.pt")
        metadata = {
            "architecture": "PULSEReconstructionNet-x2",
            "model_architecture_version": MODEL_ARCHITECTURE_VERSION,
            "training_engine": "PULSE DLSS v5 Astra" if args.astra else "PULSE DLSS v4",
            "astra_enabled": bool(args.astra),
            "astra_engine_version": ASTRA_ENGINE_VERSION if args.astra else None,
            "astra_config": astra_controller.config if astra_controller is not None else None,
            "astra_last_plan": astra_plan.to_dict() if astra_plan is not None else None,
            "astra_difficulty_store": (
                str(train_sampler.database_path)
                if isinstance(train_sampler, SQLiteAdaptiveReplaySampler) else None
            ),
            "dataset_provenance": args.dataset_provenance.strip(),
            "dataset_audit": "dataset_audit.json",
            "dataset_audit_sha256": audit_hash,
            "train_images_audited": audit["train_images"],
            "validation_images_audited": audit["validation_images"],
            "train_images_used": len(train_data),
            "train_index_tiles_used": train_index_tiles_used,
            "train_source_images_used": train_source_images_used,
            "training_tiles_per_epoch": training_tiles_per_epoch,
            "patches_per_image": args.patches_per_image if args.index_db else 1,
            "train_sample_unit": sample_unit,
            "streaming_index_schema": audit.get("streaming_index_schema"),
            "index_fingerprint": audit.get("index_fingerprint"),
            "train_license_counts": audit.get("train_license_counts", {}),
            "source_group_split_verified": bool(audit.get("source_group_split_verified", False)),
            "corpus_original_source_images": audit.get("total_original_source_groups"),
            "target_original_source_images": audit.get("target_original_source_groups", 13_000_000),
            "validation_images_used": len(val_data),
            "seed": args.seed,
            "epochs": epoch,
            "epochs_planned": args.epochs,
            "best_validation_psnr_db": best_psnr,
            "history": history,
            "torch_version": torch.__version__,
            "device": str(device),
            "amp_enabled": use_amp,
            "amp_dtype": amp_dtype_name,
            "optimizer_implementation": optimizer_implementation,
            "channels_last_enabled": device.type == "cuda",
            "cudnn_benchmark_enabled": bool(device.type == "cuda"),
            "tf32_enabled": bool(device.type == "cuda"),
            "num_workers": args.num_workers,
            "prefetch_factor": args.prefetch_factor if args.num_workers else None,
            "schedule_extended": schedule_extended,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
            "gradient_checkpointing": args.gradient_checkpointing,
            "degradation_profile": args.degradation_profile,
            "loss_profile": args.loss_profile,
            "ema_decay": args.ema_decay,
            "active_learning_config": train_sampler.config if track_tile_difficulty else None,
            "sampling_config": train_sampler.config,
            "sampling_strategy": train_sampler.config.get("strategy", "active_learning_replay"),
            "active_learning_last_epoch": sampling_stats,
            "best_validation_model": best_model_source,
        }
        (args.output / "training_metrics.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if isinstance(train_sampler, SQLiteAdaptiveReplaySampler):
        # Close only after the final checkpoint has flushed all buffered scores.
        train_sampler.close()

    # Regenerate metrics after every invocation, including a resume that already
    # reached its target epoch. This file is intentionally not cached, so a fresh
    # runner can always continue to evaluation/export from the restored checkpoint.
    if not (args.output / "best.pt").is_file():
        raise RuntimeError("Training completed without a best.pt checkpoint.")
    completed_epochs = int(history[-1]["epoch"]) if history else start_epoch - 1
    metadata = {
        "architecture": "PULSEReconstructionNet-x2",
        "model_architecture_version": MODEL_ARCHITECTURE_VERSION,
        "training_engine": "PULSE DLSS v5 Astra" if args.astra else "PULSE DLSS v4",
        "astra_enabled": bool(args.astra),
        "astra_engine_version": ASTRA_ENGINE_VERSION if args.astra else None,
        "astra_config": astra_controller.config if astra_controller is not None else None,
        "astra_last_plan": (
            astra_controller.plan(completed_epochs, args.epochs, args.degradation_profile).to_dict()
            if astra_controller is not None and completed_epochs > 0 else None
        ),
        "astra_difficulty_store": (
            str(train_sampler.database_path)
            if isinstance(train_sampler, SQLiteAdaptiveReplaySampler) else None
        ),
        "dataset_provenance": args.dataset_provenance.strip(),
        "dataset_audit": "dataset_audit.json",
        "dataset_audit_sha256": audit_hash,
        "train_content_sha256": audit.get("train_content_sha256"),
        "validation_content_sha256": audit.get("validation_content_sha256"),
        "train_images_audited": audit["train_images"],
        "validation_images_audited": audit["validation_images"],
        "train_images_used": len(train_data),
        "train_index_tiles_used": train_index_tiles_used,
        "train_source_images_used": train_source_images_used,
        "training_tiles_per_epoch": training_tiles_per_epoch,
        "patches_per_image": args.patches_per_image if args.index_db else 1,
        "train_sample_unit": sample_unit,
        "streaming_index_schema": audit.get("streaming_index_schema"),
        "index_fingerprint": audit.get("index_fingerprint"),
        "train_license_counts": audit.get("train_license_counts", {}),
        "source_group_split_verified": bool(audit.get("source_group_split_verified", False)),
        "corpus_original_source_images": audit.get("total_original_source_groups"),
        "target_original_source_images": audit.get("target_original_source_groups", 13_000_000),
        "validation_images_used": len(val_data),
        "seed": args.seed,
        "epochs": completed_epochs,
        "epochs_planned": args.epochs,
        "best_validation_psnr_db": best_psnr,
        "history": history,
        "torch_version": torch.__version__,
        "device": str(device),
        "amp_enabled": use_amp,
        "amp_dtype": amp_dtype_name,
        "optimizer_implementation": optimizer_implementation,
        "channels_last_enabled": device.type == "cuda",
        "cudnn_benchmark_enabled": bool(device.type == "cuda"),
        "tf32_enabled": bool(device.type == "cuda"),
        "num_workers": args.num_workers,
        "prefetch_factor": args.prefetch_factor if args.num_workers else None,
        "schedule_extended": schedule_extended,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "gradient_checkpointing": args.gradient_checkpointing,
        "ema_decay": args.ema_decay,
        "active_learning_config": train_sampler.config if isinstance(train_sampler, ActiveLearningReplaySampler) else None,
        "sampling_config": train_sampler.config,
        "sampling_strategy": train_sampler.config.get("strategy", "active_learning_replay"),
        "active_learning_last_epoch": dict(train_sampler.last_epoch_stats),
        "best_validation_model": best_model_source,
    }
    (args.output / "training_metrics.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    checkpoint_hash = sha256_file(args.output / "best.pt")
    append_experiment(
        args.output / "experiment_ledger.jsonl",
        experiment_id=f"pulse-sr-v{MODEL_ARCHITECTURE_VERSION}-{checkpoint_hash[:16]}",
        track="vision_sr",
        git_commit=os.environ.get("GITHUB_SHA", "LOCAL_UNPINNED"),
        dataset_fingerprint=audit_hash,
        config={
            "seed": args.seed,
            "epochs": completed_epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "amp_enabled": use_amp,
            "amp_dtype": amp_dtype_name,
            "optimizer_implementation": optimizer_implementation,
            "loss_profile": args.loss_profile,
            "degradation_profile": args.degradation_profile,
            "active_learning": train_sampler.config,
            "astra": astra_controller.config if astra_controller is not None else None,
        },
        metrics={
            "best_validation_psnr_db": best_psnr,
            "validation_images": len(val_data),
            "training_tiles": len(train_data),
            "checkpoint_sha256": checkpoint_hash,
            "device": str(device),
        },
        gate={
            "status": "PENDING_INDEPENDENT_BENCHMARK",
            "reason": "Training validation is not the independent model-promotion benchmark.",
        },
    )
    if start_epoch > args.epochs:
        print(f"Checkpoint already reached target epoch {args.epochs}; no training steps were needed.")
    print(
        f"Best checkpoint: {args.output / 'best.pt'} | "
        f"validation PSNR: {best_psnr:.3f} dB | epochs completed: {completed_epochs}",
        flush=True,
    )


if __name__ == "__main__":
    main()
