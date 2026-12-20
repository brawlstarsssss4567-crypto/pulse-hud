#!/usr/bin/env python3
"""Train PULSE RTX Neural Denoiser on paired low-spp / high-spp render tiles."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from active_learning_sampler import ActiveLearningReplaySampler, BoundedShuffleSampler
from audit_rt_denoise_dataset import audit_rt_denoise_dataset
from neural_denoiser import (
    INPUT_ABI,
    MODEL_ARCHITECTURE_VERSION,
    PULSENeuralDenoiser,
)
from recursive_learning import append_experiment, read_experiment_ledger


NORMAL_X_CHANNEL = 4
NORMAL_Y_CHANNEL = 5


def augment_view_guides(
    guides: torch.Tensor,
    target: torch.Tensor,
    *,
    horizontal_flip: bool = False,
    vertical_flip: bool = False,
    rotate_quarters: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply aligned image transforms and the matching view-space normal rotation.

    The 10-channel guide ABI stores normals at channels 4..6. Spatially flipping
    or rotating a G-buffer without transforming normal X/Y would create
    physically inconsistent supervision.
    """
    if (
        guides.ndim != 3
        or guides.shape[0] != 10
        or target.ndim != 3
        or target.shape[0] != 3
        or guides.shape[1:] != target.shape[1:]
    ):
        raise ValueError("Expected aligned CHW guides (10 channels) and RGB target (3 channels).")
    if isinstance(rotate_quarters, bool) or not isinstance(rotate_quarters, int):
        raise ValueError("rotate_quarters must be an integer.")
    rotation = rotate_quarters % 4
    if not (horizontal_flip or vertical_flip or rotation):
        return guides, target

    guides = guides.clone()
    target = target.clone()
    if horizontal_flip:
        guides = torch.flip(guides, dims=(2,))
        target = torch.flip(target, dims=(2,))
        guides[NORMAL_X_CHANNEL].neg_()
    if vertical_flip:
        guides = torch.flip(guides, dims=(1,))
        target = torch.flip(target, dims=(1,))
        guides[NORMAL_Y_CHANNEL].neg_()
    if rotation:
        guides = torch.rot90(guides, k=rotation, dims=(1, 2))
        target = torch.rot90(target, k=rotation, dims=(1, 2))
        for _ in range(rotation):
            normal_x = guides[NORMAL_X_CHANNEL].clone()
            normal_y = guides[NORMAL_Y_CHANNEL].clone()
            # A counter-clockwise image rotation maps (nx, ny) -> (-ny, nx).
            guides[NORMAL_X_CHANNEL].copy_(-normal_y)
            guides[NORMAL_Y_CHANNEL].copy_(normal_x)
    return guides, target


class RTDenoiseTileDataset(Dataset):
    """Load paired linear-HDR tiles and aligned G-buffer guides from the manifest."""

    def __init__(
        self,
        data_root: Path,
        split: str,
        radiance_peak: float,
        *,
        training: bool = False,
        max_tiles: int = 0,
        return_index: bool = False,
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test.")
        if not np.isfinite(radiance_peak) or radiance_peak <= 0:
            raise ValueError("radiance_peak must be positive and finite.")
        if max_tiles < 0:
            raise ValueError("max_tiles cannot be negative.")
        self.data_root = data_root
        self.split = split
        self.radiance_peak = float(radiance_peak)
        self.training = bool(training)
        self.return_index = bool(return_index)
        manifest_path = data_root / "rt_denoise_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.files = [
            data_root / tile["file"]
            for scene in manifest["scenes"]
            if scene["split"] == split
            for tile in scene["tiles"]
        ]
        if max_tiles:
            self.files = self.files[:max_tiles]
        if not self.files:
            raise RuntimeError(f"No RTX denoising tiles found in split {split!r}.")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        path = self.files[index]
        with np.load(path, allow_pickle=False) as archive:
            noisy = archive["noisy_color"].astype(np.float32, copy=False) / self.radiance_peak
            clean = archive["clean_color"].astype(np.float32, copy=False) / self.radiance_peak
            depth = archive["linear_depth"].astype(np.float32, copy=False)
            normals = archive["view_normals"].astype(np.float32, copy=False)
            albedo = archive["diffuse_albedo"].astype(np.float32, copy=False)

            # ABI channel order exactly matches neural_denoiser.py and the SDK guide contract.
            guides_array = np.concatenate((noisy, depth, normals, albedo), axis=2)
            guides = torch.from_numpy(np.ascontiguousarray(guides_array)).permute(2, 0, 1).contiguous()
            target = torch.from_numpy(np.ascontiguousarray(clean)).permute(2, 0, 1).contiguous()

        if self.training:
            guides, target = augment_view_guides(
                guides,
                target,
                horizontal_flip=random.random() < 0.5,
                vertical_flip=random.random() < 0.5,
                rotate_quarters=1 if random.random() < 0.5 else 0,
            )

        return (guides, target, index) if self.return_index else (guides, target)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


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


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    squared_error = 0.0
    noisy_squared_error = 0.0
    elements = 0
    for guides, target in loader:
        guides = guides.to(device, non_blocking=device.type == "cuda")
        target = target.to(device, non_blocking=device.type == "cuda")
        prediction = model(guides).float()
        target = target.float()
        noisy_baseline = guides[:, :3].float()
        squared_error += float((prediction - target).square().sum().item())
        noisy_squared_error += float((noisy_baseline - target).square().sum().item())
        elements += target.numel()
    if elements < 1:
        raise RuntimeError("RTX denoising validation split is empty.")
    model_mse = max(squared_error / elements, 1e-12)
    noisy_mse = max(noisy_squared_error / elements, 1e-12)
    return {
        "model_mse": model_mse,
        "noisy_input_mse": noisy_mse,
        "model_psnr_db": -10.0 * float(np.log10(model_mse)),
        "noisy_input_psnr_db": -10.0 * float(np.log10(noisy_mse)),
        "psnr_gain_over_noisy_db": -10.0 * float(np.log10(model_mse / noisy_mse)),
    }


def combine_denoising_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    profile: str = "psnr",
    gradient_weight: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return optimization loss and per-tile MSE used by the PSNR replay sampler."""
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("prediction and target must be matching NCHW RGB tensors.")
    if profile not in {"psnr", "detail"}:
        raise ValueError("loss profile must be 'psnr' or 'detail'.")
    if not np.isfinite(gradient_weight) or gradient_weight < 0:
        raise ValueError("gradient_weight must be finite and non-negative.")
    prediction = prediction.float()
    target = target.float()
    per_sample_mse = F.mse_loss(prediction, target, reduction="none").mean(dim=(1, 2, 3))
    mse_loss = per_sample_mse.mean()
    if profile == "psnr" or gradient_weight == 0:
        return mse_loss, per_sample_mse
    prediction_dx = prediction[..., :, 1:] - prediction[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    prediction_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    gradient_loss = 0.5 * (
        F.l1_loss(prediction_dx, target_dx) + F.l1_loss(prediction_dy, target_dy)
    )
    return mse_loss + gradient_weight * gradient_loss, per_sample_mse


def atomic_torch_save(payload: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/rtx-neural"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--loss-profile", choices=("psnr", "detail"), default="psnr")
    parser.add_argument("--gradient-loss-weight", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--streaming-sampler-threshold", type=int, default=1_000_000)
    parser.add_argument("--shuffle-buffer-size", type=int, default=8192)
    parser.add_argument("--amp-dtype", choices=("auto", "float16", "bfloat16"), default="auto")
    parser.add_argument("--max-train-tiles", type=int, default=0)
    parser.add_argument("--max-validation-tiles", type=int, default=0)
    parser.add_argument("--active-learning-replay-fraction", type=float, default=0.10)
    parser.add_argument("--active-learning-warmup-epochs", type=int, default=2)
    parser.add_argument("--active-learning-ema-decay", type=float, default=0.90)
    parser.add_argument("--active-learning-difficulty-power", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-epochs-this-run", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()

    if (
        args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0
        or args.num_workers < 0 or args.max_train_tiles < 0 or args.max_validation_tiles < 0
        or args.prefetch_factor < 1 or args.gradient_accumulation_steps < 1
        or args.streaming_sampler_threshold < 1 or args.shuffle_buffer_size < 2
        or not np.isfinite(args.gradient_loss_weight) or args.gradient_loss_weight < 0
        or not 0.0 <= args.active_learning_replay_fraction <= 1.0
        or args.active_learning_warmup_epochs < 0
        or not 0.0 <= args.active_learning_ema_decay < 1.0
        or not 0.0 < args.active_learning_difficulty_power <= 4.0
        or args.max_epochs_this_run < 0
    ):
        parser.error("Training sizes, replay settings, and learning rate are outside supported ranges.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    if args.amp and not use_amp:
        parser.error("--amp requires CUDA.")
    amp_dtype = (
        torch.bfloat16
        if args.amp_dtype == "bfloat16" or (
            args.amp_dtype == "auto" and use_amp and torch.cuda.is_bf16_supported()
        )
        else torch.float16
    )
    if args.amp_dtype == "bfloat16" and use_amp and not torch.cuda.is_bf16_supported():
        parser.error("--amp-dtype bfloat16 requested but the CUDA device does not support BF16.")
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    loss_config = {"profile": args.loss_profile, "gradient_weight": float(args.gradient_loss_weight)}
    args.output.mkdir(parents=True, exist_ok=True)
    audit = audit_rt_denoise_dataset(args.data)
    audit_payload = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    audit_path = args.output / "dataset_audit.json"
    audit_path.write_text(audit_payload, encoding="utf-8")
    audit_hash = hashlib.sha256(audit_payload.encode("utf-8")).hexdigest()
    manifest = json.loads((args.data / "rt_denoise_manifest.json").read_text(encoding="utf-8"))
    radiance_peak = float(manifest["radiance_peak"])

    train_data = RTDenoiseTileDataset(
        args.data, "train", radiance_peak,
        training=True, max_tiles=args.max_train_tiles, return_index=True,
    )
    validation_data = RTDenoiseTileDataset(
        args.data, "validation", radiance_peak,
        training=False, max_tiles=args.max_validation_tiles,
    )
    # The independent test split is audited for provenance but never loaded here.

    pin_memory = device.type == "cuda"
    loader_options: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": pin_memory,
    }
    if args.num_workers:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = args.prefetch_factor
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    streaming_sampler = len(train_data) >= args.streaming_sampler_threshold
    if streaming_sampler:
        sampler = BoundedShuffleSampler(
            len(train_data), buffer_size=args.shuffle_buffer_size, seed=args.seed
        )
        sampler_kind = "bounded_shuffle_v1"
    else:
        sampler = ActiveLearningReplaySampler(
            len(train_data),
            replay_fraction=args.active_learning_replay_fraction,
            warmup_epochs=args.active_learning_warmup_epochs,
            ema_decay=args.active_learning_ema_decay,
            difficulty_power=args.active_learning_difficulty_power,
            generator=generator,
        )
        sampler_kind = "active_learning_replay_v1"
    train_loader = DataLoader(train_data, sampler=sampler, generator=generator, **loader_options)
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)

    model = PULSENeuralDenoiser().to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.10
    )

    best_metrics = evaluate(model, validation_loader, device)
    best_psnr = best_metrics["model_psnr_db"]
    best_source = "noisy_input_identity_initialization"
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    atomic_torch_save(best_state, args.output / "best.pt")
    history: list[dict[str, Any]] = []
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
            or checkpoint.get("schema_version") != 1
            or checkpoint.get("model_architecture_version") != MODEL_ARCHITECTURE_VERSION
        ):
            raise RuntimeError("RTX Neural resume checkpoint uses an unsupported architecture/schema.")
        if checkpoint.get("dataset_audit_sha256") != audit_hash:
            raise RuntimeError("RTX Neural resume checkpoint audit hash does not match the dataset.")
        if checkpoint.get("epochs_planned") != args.epochs:
            raise RuntimeError("RTX Neural resume checkpoint epochs_planned must match --epochs.")
        if checkpoint.get("active_learning_config") != sampler.config:
            raise RuntimeError("RTX Neural resume active-learning configuration must match.")
        saved_loss_config = checkpoint.get("loss_config", {"profile": "psnr", "gradient_weight": 0.05})
        if saved_loss_config != loss_config:
            raise RuntimeError("RTX Neural resume loss configuration must match the saved checkpoint.")
        sampler.load_state_dict(checkpoint["active_learning_sampler_state"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if use_amp:
            if not checkpoint.get("scaler_state_dict"):
                raise RuntimeError("AMP resume requires the saved GradScaler state.")
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        completed = int(checkpoint.get("epoch", 0))
        if completed < 1 or completed >= args.epochs:
            raise RuntimeError("RTX Neural resume checkpoint has no remaining epochs.")
        best_state = checkpoint["best_model_state_dict"]
        model.load_state_dict(best_state, strict=True)
        atomic_torch_save(best_state, args.output / "best.pt")
        best_metrics = checkpoint["best_validation_metrics"]
        best_psnr = float(best_metrics["model_psnr_db"])
        best_source = str(checkpoint["best_checkpoint_source"])
        history = list(checkpoint["history"])
        state = checkpoint.get("rng_state")
        if not isinstance(state, dict):
            raise RuntimeError("RTX Neural checkpoint has no deterministic RNG state.")
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        generator.set_state(state["loader_generator"])
        if device.type == "cuda":
            if "cuda" not in state:
                raise RuntimeError("CUDA resume checkpoint is missing CUDA RNG states.")
            torch.cuda.set_rng_state_all(state["cuda"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        start_epoch = completed + 1

    stop_epoch = args.epochs
    if args.max_epochs_this_run:
        stop_epoch = min(args.epochs, start_epoch + args.max_epochs_this_run - 1)

    for epoch in range(start_epoch, stop_epoch + 1):
        sampler.set_epoch(epoch)
        model.train()
        epoch_started = time.perf_counter()
        error_sums = None if streaming_sampler else torch.zeros(len(train_data), dtype=torch.float32, device=device)
        error_counts = None if streaming_sampler else torch.zeros(len(train_data), dtype=torch.float32, device=device)
        loss_sum = 0.0
        mse_sum = 0.0
        samples_seen = 0
        optimizer.zero_grad(set_to_none=True)
        total_batches = len(train_loader)

        for batch_index, (guides, target, indices) in enumerate(train_loader):
            guides = guides.to(device, non_blocking=pin_memory)
            target = target.to(device, non_blocking=pin_memory)
            if device.type == "cuda":
                guides = guides.contiguous(memory_format=torch.channels_last)
                target = target.contiguous(memory_format=torch.channels_last)
            indices = indices.to(device=device, dtype=torch.long, non_blocking=pin_memory)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                prediction = model(guides)
                loss, per_sample_mse = combine_denoising_losses(
                    prediction, target,
                    profile=args.loss_profile,
                    gradient_weight=args.gradient_loss_weight,
                )
            window_start = (batch_index // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
            window_size = min(args.gradient_accumulation_steps, total_batches - window_start)
            scaler.scale(loss / window_size).backward()

            should_step = (
                (batch_index + 1) % args.gradient_accumulation_steps == 0
                or batch_index + 1 == total_batches
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if not streaming_sampler:
                error_sums.index_add_(0, indices, per_sample_mse.detach())
                error_counts.index_add_(0, indices, torch.ones_like(per_sample_mse))
            batch_size = int(target.shape[0])
            loss_sum += float(loss.detach().item()) * batch_size
            mse_sum += float(per_sample_mse.detach().mean().item()) * batch_size
            samples_seen += batch_size

        if not streaming_sampler:
            observed = torch.nonzero(error_counts > 0, as_tuple=False).flatten()
            if observed.numel():
                sampler.update(
                    observed.detach().cpu(),
                    (error_sums[observed] / error_counts[observed]).detach().cpu(),
                )
        sampling_stats = dict(sampler.last_epoch_stats)
        validation_metrics = evaluate(model, validation_loader, device)
        epoch_seconds = max(time.perf_counter() - epoch_started, 1e-9)
        observed_tiles = 0 if streaming_sampler else int(sampler.observed.sum().item())
        coverage_fraction = 0.0 if streaming_sampler else float(sampler.observed.float().mean().item())
        row = {
            "epoch": epoch,
            "train_mse": mse_sum / max(1, samples_seen),
            "train_optimization_loss": loss_sum / max(1, samples_seen),
            "loss_config": loss_config,
            **validation_metrics,
            "training_draws": samples_seen,
            "training_tiles_per_second": samples_seen / epoch_seconds,
            "epoch_duration_seconds": epoch_seconds,
            "sampler_kind": sampler_kind,
            "active_learning_replay_draws": int(sampling_stats.get("replay_draw_count", 0)),
            "active_learning_observed_tiles": observed_tiles,
            "active_learning_coverage_fraction": coverage_fraction,
            "active_learning_replay_enabled": bool(sampling_stats.get("replay_enabled", False)),
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "amp_dtype": str(amp_dtype).replace("torch.", "") if use_amp else "disabled",
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        # The zero-residual identity is the quality floor; keep only validation improvements.
        if validation_metrics["model_psnr_db"] > best_psnr:
            best_metrics = validation_metrics
            best_psnr = float(validation_metrics["model_psnr_db"])
            best_source = f"trained_epoch_{epoch}"
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            atomic_torch_save(best_state, args.output / "best.pt")
        scheduler.step()

        resume_state = {
            "schema_version": 1,
            "model_architecture_version": MODEL_ARCHITECTURE_VERSION,
            "input_abi": INPUT_ABI,
            "epoch": epoch,
            "epochs_planned": args.epochs,
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "best_model_state_dict": best_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "amp_enabled": use_amp,
            "active_learning_config": sampler.config,
            "loss_config": loss_config,
            "sampler_kind": sampler_kind,
            "active_learning_sampler_state": sampler.state_dict(),
            "dataset_audit_sha256": audit_hash,
            "best_validation_metrics": best_metrics,
            "best_validation_psnr_db": best_psnr,
            "best_checkpoint_source": best_source,
            "history": history,
            "rng_state": snapshot_rng(),
        }
        atomic_torch_save(resume_state, args.output / "last_training_state.pt")

        metadata = {
            "schema_version": 1,
            "model": "PULSENeuralDenoiser",
            "model_architecture_version": MODEL_ARCHITECTURE_VERSION,
            "input_abi": INPUT_ABI,
            "input_channels": 10,
            "tile_size": 64,
            "radiance_peak": radiance_peak,
            "dataset_audit_sha256": audit_hash,
            "train_tiles_audited": audit["train_tiles"],
            "train_tiles_used": len(train_data),
            "validation_tiles": len(validation_data),
            "test_tiles_audited_not_loaded": audit["test_tiles"],
            "epochs": epoch,
            "epochs_planned": args.epochs,
            "device": str(device),
            "amp_enabled": use_amp,
            "active_learning_config": sampler.config,
            "loss_config": loss_config,
            "sampler_kind": sampler_kind,
            "active_learning_last_epoch": sampling_stats,
            "training_tiles_per_second": history[-1].get("training_tiles_per_second", 0.0),
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "amp_dtype": str(amp_dtype).replace("torch.", "") if use_amp else "disabled",
            "baseline_validation_metrics": {
                "noisy_input_psnr_db": best_metrics["noisy_input_psnr_db"],
            },
            "best_validation_metrics": best_metrics,
            "best_checkpoint_source": best_source,
            "history": history,
            "status": "EXPERIMENTAL_TRAINING_ONLY",
            "independent_test_status": "NOT_EVALUATED",
            "android_package_eligible": False,
        }
        (args.output / "training_metrics.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if not (args.output / "best.pt").is_file():
        raise RuntimeError("RTX Neural training completed without best.pt.")
    checkpoint_hash = sha256_file(args.output / "best.pt")
    completed_epochs = int(history[-1]["epoch"]) if history else start_epoch - 1
    source_commit = os.environ.get("GITHUB_SHA", "LOCAL_UNPINNED")
    experiment_id = (
        f"pulse-rtx-neural-v{MODEL_ARCHITECTURE_VERSION}-{checkpoint_hash[:16]}"
        f"-e{completed_epochs}-t{args.epochs}-{source_commit[:7]}"
    )
    ledger_path = args.output / "experiment_ledger.jsonl"
    gate_status = (
        "PENDING_INDEPENDENT_TEST"
        if completed_epochs >= args.epochs
        else "TRAINING_INCOMPLETE"
    )
    summary_metrics = {
        "best_validation_psnr_db": best_psnr,
        "best_checkpoint_sha256": checkpoint_hash,
        "training_tiles": len(train_data),
        "validation_tiles": len(validation_data),
        "completed_epochs": completed_epochs,
        "target_epochs": args.epochs,
    }
    summary_config = {
        "seed": args.seed,
        "epochs": completed_epochs,
        "target_epochs": args.epochs,
        "batch_size": args.batch_size,
        "active_learning": sampler.config,
        "loss_config": loss_config,
        "sampler_kind": sampler_kind,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "amp_dtype": str(amp_dtype).replace("torch.", "") if use_amp else "disabled",
        "radiance_peak": radiance_peak,
        "input_abi": INPUT_ABI,
    }
    summary_gate = {
        "status": gate_status,
        "reason": (
            "Validation is not the independent path-traced test split."
            if gate_status == "PENDING_INDEPENDENT_TEST"
            else "Training stopped before the configured epoch target."
        ),
    }
    existing_records = read_experiment_ledger(ledger_path)
    prior_records = [item for item in existing_records if item.get("experiment_id") == experiment_id]
    if prior_records:
        previous = prior_records[-1]
        if (
            previous.get("metrics") != summary_metrics
            or previous.get("config") != summary_config
            or previous.get("gate") != summary_gate
            or previous.get("git_commit") != source_commit
        ):
            raise RuntimeError("An existing RTX experiment ID has different evidence; refusing to overwrite the ledger.")
    else:
        append_experiment(
            ledger_path,
            experiment_id=experiment_id,
            track="rtx_neural_denoise",
            git_commit=source_commit,
            dataset_fingerprint=audit_hash,
            config=summary_config,
            metrics=summary_metrics,
            gate=summary_gate,
        )
    print(
        f"RTX Neural candidate saved: {args.output / 'best.pt'} | "
        f"validation PSNR: {best_psnr:.3f} dB | independent test: NOT_EVALUATED",
        flush=True,
    )


if __name__ == "__main__":
    main()
