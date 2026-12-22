"""Train the PULSE DLSS V6 Astra spatial x2 research model."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

_TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from active_learning_sampler import ActiveLearningReplaySampler
from audit_dataset import audit_dataset
from pulse_v6_spatial_model import PULSEV6SpatialNet, PULSE_V6_SPATIAL_ARCHITECTURE_VERSION
from quality_diagnostics import compute_per_sample_detail_errors
from train_pulse_sr import HighResolutionPatches, choose_device, make_low_resolution


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def compute_replay_difficulty(
    per_sample_mse: torch.Tensor,
    per_sample_edge: torch.Tensor,
    per_sample_high_frequency: torch.Tensor,
    *,
    edge_weight: float = 0.05,
    high_frequency_weight: float = 0.05,
) -> torch.Tensor:
    """Rank training examples by pixel error plus bounded detail-error signals."""
    weights = (float(edge_weight), float(high_frequency_weight))
    if not all(np.isfinite(value) and 0.0 <= value <= 1.0 for value in weights):
        raise ValueError("Detail replay weights must be finite values in [0, 1].")
    values = tuple(
        torch.as_tensor(value).detach().float()
        for value in (per_sample_mse, per_sample_edge, per_sample_high_frequency)
    )
    if any(value.ndim != 1 for value in values):
        raise ValueError("Per-sample replay metrics must be one-dimensional.")
    if not (values[0].shape == values[1].shape == values[2].shape):
        raise ValueError("Per-sample replay metrics must have matching shapes.")
    if any(not bool(torch.isfinite(value).all()) or bool((value < 0).any()) for value in values):
        raise ValueError("Per-sample replay metrics must be finite and non-negative.")
    return values[0] + weights[0] * values[1] + weights[1] * values[2]


@torch.inference_mode()
def _validate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    squared_error = torch.zeros((), dtype=torch.float64, device=device)
    absolute_error = torch.zeros((), dtype=torch.float64, device=device)
    elements = 0
    for target in loader:
        target = target.to(device, non_blocking=device.type == "cuda")
        low = make_low_resolution(target, training=False, degradation_profile="benchmark")
        difference = model(low).float() - target.float()
        squared_error += difference.square().sum(dtype=torch.float64)
        absolute_error += difference.abs().sum(dtype=torch.float64)
        elements += target.numel()
    if elements < 1:
        raise RuntimeError("PULSE V6 validation split is empty.")
    mse = max(float((squared_error / elements).item()), 1e-12)
    l1 = float((absolute_error / elements).item())
    return l1, -10.0 * float(np.log10(mse))


def compute_spatial_reconstruction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    edge_loss_weight: float = 0.0,
    laplacian_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MSE-primary loss with optional gradient and Laplacian detail terms.

    Per-sample MSE is returned separately so hard-example replay continues to
    rank examples by the metric most directly tied to PSNR. Detail terms are
    deliberately small auxiliary signals, not substitutes for pixel fidelity.
    """
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("Prediction and target must have identical NCHW shapes.")
    if edge_loss_weight < 0.0 or laplacian_loss_weight < 0.0:
        raise ValueError("Detail-loss weights cannot be negative.")
    if edge_loss_weight > 0.1 or laplacian_loss_weight > 0.05:
        raise ValueError("Detail-loss weights exceed the bounded research profile.")

    prediction = prediction.float()
    target = target.float()
    per_sample_mse = F.mse_loss(prediction, target, reduction="none").mean(dim=(1, 2, 3))
    pixel_mse = per_sample_mse.mean()
    edge_loss = pixel_mse.new_zeros(())
    laplacian_loss = pixel_mse.new_zeros(())

    if edge_loss_weight > 0.0:
        pred_dx = prediction[..., :, 1:] - prediction[..., :, :-1]
        target_dx = target[..., :, 1:] - target[..., :, :-1]
        pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
        target_dy = target[..., 1:, :] - target[..., :-1, :]
        edge_loss = 0.5 * (F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy))

    if laplacian_loss_weight > 0.0 and prediction.shape[-2] >= 3 and prediction.shape[-1] >= 3:
        def laplacian(value: torch.Tensor) -> torch.Tensor:
            center = value[..., 1:-1, 1:-1]
            return (
                value[..., :-2, 1:-1] + value[..., 2:, 1:-1]
                + value[..., 1:-1, :-2] + value[..., 1:-1, 2:] - 4.0 * center
            )
        laplacian_loss = F.l1_loss(laplacian(prediction), laplacian(target))

    total = pixel_mse + edge_loss_weight * edge_loss + laplacian_loss_weight * laplacian_loss
    return total, per_sample_mse, edge_loss.detach(), laplacian_loss.detach()


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
        ema_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.copy_(buffer.detach())


def run_training(
    data_root: Path,
    output_dir: Path,
    *,
    epochs: int = 10,
    batch_size: int = 1,
    learning_rate: float = 1.5e-4,
    num_workers: int = 0,
    device_name: str = "cpu",
    max_train_images: int = 256,
    max_validation_images: int = 0,
    seed: int = 20261220,
    dataset_provenance: str,
    replay_fraction: float = 0.05,
    warmup_epochs: int = 2,
    ema_decay: float = 0.995,
    gradient_checkpointing: bool = True,
    model_config: dict[str, int] | None = None,
    resume: Path | None = None,
    initialize_from: Path | None = None,
    validation_interval: int = 2,
    edge_loss_weight: float = 0.0,
    laplacian_loss_weight: float = 0.0,
    replay_edge_weight: float = 0.05,
    replay_high_frequency_weight: float = 0.05,
) -> dict[str, Any]:
    """Run bounded-memory V6 training using audited train/validation folders."""

    if (
        epochs < 1 or batch_size < 1 or learning_rate <= 0 or num_workers < 0
        or max_train_images < 0 or max_validation_images < 0
        or not 0.0 <= replay_fraction <= 1.0 or warmup_epochs < 0
        or not 0.0 <= ema_decay < 1.0 or seed < 0
        or validation_interval < 1
        or not np.isfinite(edge_loss_weight) or not np.isfinite(laplacian_loss_weight)
        or edge_loss_weight < 0.0 or laplacian_loss_weight < 0.0
        or edge_loss_weight > 0.1 or laplacian_loss_weight > 0.05
        or not np.isfinite(replay_edge_weight) or not 0.0 <= replay_edge_weight <= 1.0
        or not np.isfinite(replay_high_frequency_weight) or not 0.0 <= replay_high_frequency_weight <= 1.0
    ):
        raise ValueError("Invalid PULSE V6 training configuration.")
    if len(dataset_provenance.strip()) < 12:
        raise ValueError("dataset_provenance must state source and redistribution rights.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(device_name)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.manual_seed_all(seed)

    data_root = Path(data_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = audit_dataset(data_root, dataset_provenance.strip())
    audit_payload = json.dumps(audit, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    audit_sha256 = hashlib.sha256(audit_payload.encode("utf-8")).hexdigest()
    (output_dir / "dataset_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    train_data = HighResolutionPatches(
        data_root / "train", training=True, max_images=max_train_images,
        already_audited=True, return_index=True,
    )
    validation_data = HighResolutionPatches(
        data_root / "val", training=False, max_images=max_validation_images,
        already_audited=True,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = ActiveLearningReplaySampler(
        len(train_data),
        replay_fraction=replay_fraction,
        warmup_epochs=warmup_epochs,
        ema_decay=0.90,
        difficulty_power=1.0,
        generator=generator,
    )
    loader_options: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(train_data, sampler=sampler, generator=generator, **loader_options)
    validation_loader_options = dict(loader_options)
    validation_loader_options["batch_size"] = 1
    validation_loader = DataLoader(validation_data, shuffle=False, **validation_loader_options)

    model_config = dict(model_config or {
        "channels": 48, "depth": 4, "heads": 4, "window_size": 8
    })
    model = PULSEV6SpatialNet(**model_config).to(device)
    model.set_gradient_checkpointing(gradient_checkpointing)
    ema_model = deepcopy(model).eval().requires_grad_(False)
    ema_model.set_gradient_checkpointing(False)

    if initialize_from is not None and resume is not None:
        raise ValueError("initialize_from and resume are mutually exclusive.")
    initial_weights_sha256 = None
    if initialize_from is not None:
        initial_path = Path(initialize_from)
        if not initial_path.is_file():
            raise FileNotFoundError(f"V6 warm-start weights do not exist: {initial_path}")
        initial_weights_sha256 = _sha256_file(initial_path)
        initial_state = torch.load(initial_path, map_location="cpu", weights_only=True)
        if not isinstance(initial_state, dict) or not initial_state:
            raise ValueError("V6 warm-start file must contain a model state_dict.")
        model.load_state_dict(initial_state, strict=True)
        ema_model.load_state_dict(model.state_dict(), strict=True)

    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=1e-5,
            fused=(device.type == "cuda"),
        )
        optimizer_name = "adamw_fused" if device.type == "cuda" else "adamw"
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        optimizer_name = "adamw_portable"
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=learning_rate * 0.05
    )
    training_config = {
        "architecture_version": PULSE_V6_SPATIAL_ARCHITECTURE_VERSION,
        "architecture_config": model_config,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "optimizer": optimizer_name,
        "replay_fraction": replay_fraction,
        "warmup_epochs": warmup_epochs,
        "ema_decay": ema_decay,
        "gradient_checkpointing": gradient_checkpointing,
        "validation_interval": validation_interval,
        "loss_profile": "mse_only" if edge_loss_weight == 0.0 and laplacian_loss_weight == 0.0 else "mse_plus_edge_laplacian",
        "edge_loss_weight": edge_loss_weight,
        "laplacian_loss_weight": laplacian_loss_weight,
        "replay_edge_weight": replay_edge_weight,
        "replay_high_frequency_weight": replay_high_frequency_weight,
        "initial_weights_sha256": initial_weights_sha256,
        "seed": seed,
    }

    best_validation_psnr = float("-inf")
    history: list[dict[str, Any]] = []
    start_epoch = 1
    state_path = output_dir / "last_training_state.pt"
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler_enabled = device.type == "cuda" and amp_dtype is torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    if resume is not None:
        resume_path = Path(resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"V6 resume checkpoint does not exist: {resume_path}")
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved.get("schema_version") != 1 or saved.get("architecture_version") != 6:
            raise ValueError("Unsupported PULSE V6 resume checkpoint.")
        if saved.get("dataset_audit_sha256") != audit_sha256:
            raise ValueError("V6 resume requires the exact same audited dataset content.")
        if saved.get("training_config") != training_config:
            raise ValueError("V6 resume requires an identical training configuration.")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        ema_model.load_state_dict(saved["ema_model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        sampler.load_state_dict(saved["sampler_state_dict"])
        scaler.load_state_dict(saved.get("scaler_state_dict", {}))
        best_validation_psnr = float(saved["best_validation_psnr_db"])
        history = list(saved.get("history", []))
        start_epoch = int(saved["epoch"]) + 1
        random.setstate(saved["python_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        generator.set_state(saved["sampler_generator_state"])
        model.to(device)
        ema_model.to(device)

    for epoch in range(start_epoch, epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        epoch_started = time.perf_counter()
        loss_total = 0.0
        squared_total = 0.0
        edge_total = 0.0
        laplacian_total = 0.0
        replay_edge_total = 0.0
        replay_high_frequency_total = 0.0
        replay_priority_total = 0.0
        samples_seen = 0
        for target, sample_indices in train_loader:
            target = target.to(device, non_blocking=device.type == "cuda")
            indices = sample_indices.to(device="cpu", dtype=torch.long)
            low = make_low_resolution(target, training=True, degradation_profile="benchmark")
            autocast = (
                torch.autocast(device_type="cuda", dtype=amp_dtype)
                if device.type == "cuda" else nullcontext()
            )
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                prediction = model(low)
                loss, per_sample_mse, edge_component, laplacian_component = compute_spatial_reconstruction_loss(
                    prediction, target,
                    edge_loss_weight=edge_loss_weight,
                    laplacian_loss_weight=laplacian_loss_weight,
                )
            # Detail-aware replay affects only which TRAIN samples are revisited.
            # The reconstruction objective and its gradients remain unchanged.
            with torch.no_grad():
                per_sample_edge, per_sample_high_frequency = compute_per_sample_detail_errors(
                    prediction.detach().float(), target.detach().float()
                )
                replay_difficulty = compute_replay_difficulty(
                    per_sample_mse.detach(),
                    per_sample_edge,
                    per_sample_high_frequency,
                    edge_weight=replay_edge_weight,
                    high_frequency_weight=replay_high_frequency_weight,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            _update_ema(ema_model, model, ema_decay)
            sampler.update(indices, replay_difficulty.detach().cpu())
            batch_count = int(target.shape[0])
            loss_total += float(loss.detach().item()) * batch_count
            squared_total += float(per_sample_mse.detach().sum().item())
            edge_total += float(edge_component.item()) * batch_count
            laplacian_total += float(laplacian_component.item()) * batch_count
            replay_edge_total += float(per_sample_edge.sum().item())
            replay_high_frequency_total += float(per_sample_high_frequency.sum().item())
            replay_priority_total += float(replay_difficulty.sum().item())
            samples_seen += batch_count

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        duration = max(time.perf_counter() - epoch_started, 1e-9)
        should_validate = (epoch % validation_interval == 0) or (epoch == epochs)
        validation_l1 = None
        validation_psnr = None
        selected_source = "not_validated"
        if should_validate:
            # EMA-only full validation avoids a second complete CPU pass over
            # 512 independent scenes. The final epoch is always validated.
            validation_l1, validation_psnr = _validate(ema_model, validation_loader, device)
            selected_source = "ema"
            if validation_psnr > best_validation_psnr:
                best_validation_psnr = validation_psnr
                _atomic_torch_save(
                    {key: value.detach().cpu() for key, value in ema_model.state_dict().items()},
                    output_dir / "best.pt",
                )

        row = {
            "epoch": epoch,
            "training_mse": squared_total / max(1, samples_seen),
            "training_loss": loss_total / max(1, samples_seen),
            "training_edge_loss": edge_total / max(1, samples_seen),
            "training_laplacian_loss": laplacian_total / max(1, samples_seen),
            "training_replay_edge_l1": replay_edge_total / max(1, samples_seen),
            "training_replay_high_frequency_l1": replay_high_frequency_total / max(1, samples_seen),
            "training_replay_priority": replay_priority_total / max(1, samples_seen),
            "replay_edge_weight": replay_edge_weight,
            "replay_high_frequency_weight": replay_high_frequency_weight,
            "loss_profile": "mse_only" if edge_loss_weight == 0.0 and laplacian_loss_weight == 0.0 else "mse_plus_edge_laplacian",
            "validation_performed": should_validate,
            "raw_validation_l1": None,
            "raw_validation_psnr_db": None,
            "ema_validation_l1": validation_l1,
            "ema_validation_psnr_db": validation_psnr,
            "validation_l1": validation_l1,
            "validation_psnr_db": validation_psnr,
            "selected_weights": selected_source,
            "samples_seen": samples_seen,
            "samples_per_second": samples_seen / duration,
            "epoch_duration_seconds": duration,
            "replay_draws": int(sampler.last_epoch_stats.get("replay_draw_count", 0)),
            "difficulty_samples_observed": int(sampler.observed.sum().item()),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        scheduler.step()
        checkpoint = {
            "schema_version": 1,
            "architecture_version": PULSE_V6_SPATIAL_ARCHITECTURE_VERSION,
            "architecture_config": model_config,
            "training_config": training_config,
            "dataset_audit_sha256": audit_sha256,
            "epoch": epoch,
            "epochs_planned": epochs,
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "ema_model_state_dict": {key: value.detach().cpu() for key, value in ema_model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "sampler_state_dict": sampler.state_dict(),
            "best_validation_psnr_db": best_validation_psnr,
            "history": history,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "sampler_generator_state": generator.get_state(),
        }
        _atomic_torch_save(checkpoint, state_path)

    if not (output_dir / "best.pt").is_file():
        raise RuntimeError("V6 training did not produce best.pt.")

    metrics = {
        "schema_version": 1,
        "architecture": "PULSEV6SpatialNet-x2",
        "model_architecture_version": PULSE_V6_SPATIAL_ARCHITECTURE_VERSION,
        "training_engine": "PULSE DLSS V6 Astra Spatial",
        "dataset_provenance": dataset_provenance.strip(),
        "dataset_audit_sha256": audit_sha256,
        "train_content_sha256": audit.get("train_content_sha256"),
        "validation_content_sha256": audit.get("validation_content_sha256"),
        "train_images_audited": int(audit["train_images"]),
        "validation_images_audited": int(audit["validation_images"]),
        "train_images_used": len(train_data),
        "validation_images_used": len(validation_data),
        "seed": seed,
        "epochs": int(history[-1]["epoch"]) if history else start_epoch - 1,
        "epochs_planned": epochs,
        "best_validation_psnr_db": best_validation_psnr,
        "device": str(device),
        "torch_version": torch.__version__,
        "optimizer": optimizer_name,
        "gradient_checkpointing": gradient_checkpointing,
        "validation_interval": validation_interval,
        "loss_profile": training_config["loss_profile"],
        "edge_loss_weight": edge_loss_weight,
        "laplacian_loss_weight": laplacian_loss_weight,
        "replay_edge_weight": replay_edge_weight,
        "replay_high_frequency_weight": replay_high_frequency_weight,
        "initial_weights_sha256": initial_weights_sha256,
        "warm_started": initial_weights_sha256 is not None,
        "effective_batch_size": batch_size,
        "architecture_config": model_config,
        "training_config": training_config,
        "sampling_strategy": sampler.config,
        "history": history,
    }
    # Only mark a checkpoint as source-photo eligible when the audited,
    # immutable LUCID split exactly matches every image consumed by this run.
    source_split = audit.get("lucid_source_split")
    if isinstance(source_split, dict):
        train_source_count = int(source_split.get("train_source_photos", -1))
        validation_source_count = int(source_split.get("validation_source_photos", -1))
        split_manifest_sha256 = source_split.get("manifest_sha256")
        split_license = str(source_split.get("license", "")).lower()
        if (
            split_license != "cc0-1.0"
            or source_split.get("train_source_overlap") != 0
            or train_source_count != len(train_data)
            or validation_source_count != len(validation_data)
            or not isinstance(split_manifest_sha256, str)
            or not __import__("re").fullmatch(r"[a-fA-F0-9]{64}", split_manifest_sha256)
        ):
            raise RuntimeError(
                "V6 source-photo export metadata requires full-dataset CC0 provenance, "
                "zero source overlap and an exact split-manifest SHA-256."
            )
        metrics.update({
            "dataset_audit": "dataset_audit.json",
            "dataset_audit_file_sha256": _sha256_file(output_dir / "dataset_audit.json"),
            "train_sample_unit": "LUCID_SOURCE_PHOTO",
            "train_source_images_used": train_source_count,
            "train_index_tiles_used": train_source_count,
            "source_group_split_verified": True,
            "source_group_split_manifest_sha256": split_manifest_sha256,
            "train_license_counts": {"CC0-1.0": train_source_count},
            "validation_license_counts": {"CC0-1.0": validation_source_count},
        })

    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metrics["checkpoint_sha256"] = _sha256_file(output_dir / "best.pt")
    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-train-images", type=int, default=256)
    parser.add_argument("--max-validation-images", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--dataset-provenance", required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialize-from", type=Path, help="Warm-start model weights only; optimizer and schedule are reset.")
    parser.add_argument("--validation-interval", type=int, default=2)
    parser.add_argument("--edge-loss-weight", type=float, default=0.0)
    parser.add_argument("--laplacian-loss-weight", type=float, default=0.0)
    parser.add_argument("--replay-edge-weight", type=float, default=0.05)
    parser.add_argument("--replay-high-frequency-weight", type=float, default=0.05)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=8)
    args = parser.parse_args()
    metrics = run_training(
        args.data,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        device_name=args.device,
        max_train_images=args.max_train_images,
        max_validation_images=args.max_validation_images,
        seed=args.seed,
        dataset_provenance=args.dataset_provenance,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        model_config={
            "channels": args.channels,
            "depth": args.depth,
            "heads": args.heads,
            "window_size": args.window_size,
        },
        resume=args.resume,
        initialize_from=args.initialize_from,
        validation_interval=args.validation_interval,
        edge_loss_weight=args.edge_loss_weight,
        laplacian_loss_weight=args.laplacian_loss_weight,
        replay_edge_weight=args.replay_edge_weight,
        replay_high_frequency_weight=args.replay_high_frequency_weight,
    )
    print(json.dumps({key: value for key, value in metrics.items() if key != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
