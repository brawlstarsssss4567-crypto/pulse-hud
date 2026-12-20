"""Train the PULSE DLSS v5 Astra temporal reconstruction branch."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from astra_temporal_data import AstraTemporalDataset, audit_astra_temporal_dataset
from astra_temporal_model import (
    ASTRA_TEMPORAL_ARCHITECTURE_VERSION,
    PULSEAstraTemporalReconstructionNet,
)
from train_pulse_sr import build_adamw_optimizer, gradient_accumulation_window


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch environment.")
    return device


def resolve_amp(device: torch.device, enabled: bool, requested: str) -> tuple[bool, torch.dtype, str]:
    if requested not in {"auto", "fp16", "bf16"}:
        raise ValueError("amp_dtype must be auto, fp16 or bf16.")
    use_amp = bool(enabled and device.type == "cuda")
    if enabled and not use_amp:
        raise ValueError("AMP requires CUDA.")
    if not use_amp:
        return False, torch.float32, "fp32"
    supports_bf16 = bool(torch.cuda.is_bf16_supported())
    if requested == "bf16" and not supports_bf16:
        raise ValueError("BF16 was requested but the selected CUDA device does not support it.")
    name = "bf16" if requested == "bf16" or (requested == "auto" and supports_bf16) else "fp16"
    return True, torch.bfloat16 if name == "bf16" else torch.float16, name


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    if not 0.0 <= decay < 1.0:
        raise ValueError("EMA decay must be in [0, 1).")
    for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
        ema_parameter.lerp_(parameter, 1.0 - decay)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.copy_(buffer)


def atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _batch_inputs(batch: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, ...]:
    return tuple(
        batch[key].to(device, non_blocking=device.type == "cuda")
        for key in (
            "current_lr",
            "previous_lr",
            "backward_flow",
            "motion_confidence",
            "scene_guides",
            "target_hr",
        )
    )


@torch.inference_mode()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    squared_error = torch.zeros((), dtype=torch.float64, device=device)
    absolute_error = torch.zeros((), dtype=torch.float64, device=device)
    pixels_total = 0
    for batch in loader:
        current, previous, flow, confidence, guides, target = _batch_inputs(batch, device)
        prediction = model(current, previous, flow, confidence, guides).float()
        target = target.float()
        difference = prediction - target
        squared_error += difference.square().sum(dtype=torch.float64)
        absolute_error += difference.abs().sum(dtype=torch.float64)
        pixels_total += target.numel()
    if pixels_total < 1:
        raise RuntimeError("Temporal validation split is empty.")
    mse = max(float((squared_error / pixels_total).item()), 1e-12)
    return {
        "mse": mse,
        "psnr_db": -10.0 * float(np.log10(mse)),
        "mae": float((absolute_error / pixels_total).item()),
        "pixels": pixels_total,
    }


def run_training(
    data_root: Path,
    output_dir: Path,
    *,
    epochs: int = 20,
    batch_size: int = 1,
    patch_size: int = 64,
    learning_rate: float = 2e-4,
    gradient_accumulation_steps: int = 1,
    num_workers: int = 0,
    device_name: str = "auto",
    amp: bool = False,
    amp_dtype: str = "auto",
    seed: int = 20261220,
    ema_decay: float = 0.995,
    edge_weight: float = 0.0,
    gradient_checkpointing: bool = True,
    max_train_samples: int = 0,
    max_validation_samples: int = 0,
    resume: Path | None = None,
    model: PULSEAstraTemporalReconstructionNet | None = None,
) -> dict[str, Any]:
    if (
        epochs < 1 or batch_size < 1 or patch_size < 1 or learning_rate <= 0
        or gradient_accumulation_steps < 1 or num_workers < 0
    ):
        raise ValueError(
            "epochs, batch_size, patch_size, learning_rate and gradient_accumulation_steps "
            "must be positive; workers cannot be negative."
        )
    if max_train_samples < 0 or max_validation_samples < 0 or edge_weight < 0:
        raise ValueError("sample caps and edge_weight cannot be negative.")
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError("ema_decay must be in [0, 1).")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(device_name)
    use_amp, amp_torch_dtype, amp_name = resolve_amp(device, amp, amp_dtype)
    scaler_enabled = use_amp and amp_torch_dtype is torch.float16

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = audit_astra_temporal_dataset(Path(data_root), patch_size=patch_size)
    audit_path = output_dir / "temporal_dataset_audit.json"
    audit_json = json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    audit_path.write_text(audit_json, encoding="utf-8")
    dataset_fingerprint = str(audit["dataset_fingerprint"])

    train_data = AstraTemporalDataset(
        Path(data_root), audit, "train", patch_size=patch_size, max_samples=max_train_samples
    )
    validation_data = AstraTemporalDataset(
        Path(data_root), audit, "validation", patch_size=patch_size,
        max_samples=max_validation_samples,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_options: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(
        train_data,
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)

    model = (model or PULSEAstraTemporalReconstructionNet()).to(device)
    if hasattr(model, "set_gradient_checkpointing"):
        model.set_gradient_checkpointing(gradient_checkpointing)
    ema_model = deepcopy(model).eval().requires_grad_(False)
    if hasattr(ema_model, "set_gradient_checkpointing"):
        ema_model.set_gradient_checkpointing(False)
    optimizer, optimizer_implementation = build_adamw_optimizer(
        model.parameters(), learning_rate, 1e-5, device
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=learning_rate * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    training_config = {
        "architecture_config": dict(model.architecture_config),
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "patch_size": patch_size,
        "learning_rate": learning_rate,
        "gradient_checkpointing": bool(gradient_checkpointing),
        "optimizer_implementation": optimizer_implementation,
        "amp_enabled": use_amp,
        "amp_dtype": amp_name,
        "ema_decay": ema_decay,
        "edge_weight": edge_weight,
        "num_workers": num_workers,
    }

    best_validation_psnr = float("-inf")
    best_source = "none"
    history: list[dict[str, Any]] = []
    start_epoch = 1
    state_path = output_dir / "last_training_state.pt"
    if resume is not None:
        resume_path = Path(resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved.get("schema_version") != 1:
            raise ValueError("Unsupported Astra temporal checkpoint schema.")
        if saved.get("architecture_version") != ASTRA_TEMPORAL_ARCHITECTURE_VERSION:
            raise ValueError("Astra temporal architecture version does not match.")
        if saved.get("dataset_fingerprint") != dataset_fingerprint:
            raise ValueError("Temporal dataset changed; refusing to resume incompatible weights.")
        if saved.get("training_config") != training_config:
            raise ValueError("Temporal training configuration changed; resume requires an identical configuration.")
        if int(saved.get("epochs_planned", 0)) != epochs:
            raise ValueError("Temporal resume must preserve its original total epoch target.")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        ema_model.load_state_dict(saved["ema_model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        scaler.load_state_dict(saved.get("scaler_state_dict", {}))
        best_validation_psnr = float(saved["best_validation_psnr_db"])
        best_source = str(saved.get("best_validation_source", "resume"))
        history = list(saved.get("history", []))
        start_epoch = int(saved["epoch"]) + 1
        random.setstate(saved["python_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        generator.set_state(saved["loader_generator_state"])
        if device.type == "cuda" and saved.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(saved["cuda_rng_state_all"])
        model.to(device)
        ema_model.to(device)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        loss_total = torch.zeros((), dtype=torch.float32, device=device)
        sample_total = 0

        for step, batch in enumerate(train_loader, start=1):
            current, previous, flow, confidence, guides, target = _batch_inputs(batch, device)
            window_samples, should_step = gradient_accumulation_window(
                step,
                len(train_loader),
                gradient_accumulation_steps,
                batch_size,
                len(train_data),
            )
            if (step - 1) % gradient_accumulation_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            autocast = (
                torch.autocast(device_type="cuda", dtype=amp_torch_dtype)
                if use_amp else torch.autocast(device_type="cpu", enabled=False)
            )
            with autocast:
                prediction = model(current, previous, flow, confidence, guides)
                prediction_fp32 = prediction.float()
                target_fp32 = target.float()
                mse = F.mse_loss(prediction_fp32, target_fp32)
                if edge_weight:
                    gray_prediction = prediction_fp32.mean(dim=1, keepdim=True)
                    gray_target = target_fp32.mean(dim=1, keepdim=True)
                    dx_prediction = gray_prediction[..., :, 1:] - gray_prediction[..., :, :-1]
                    dx_target = gray_target[..., :, 1:] - gray_target[..., :, :-1]
                    dy_prediction = gray_prediction[..., 1:, :] - gray_prediction[..., :-1, :]
                    dy_target = gray_target[..., 1:, :] - gray_target[..., :-1, :]
                    edge = F.l1_loss(dx_prediction, dx_target) + F.l1_loss(dy_prediction, dy_target)
                    loss = mse + edge_weight * edge
                else:
                    loss = mse
            batch_size_actual = int(target.shape[0])
            scaler.scale(loss * (batch_size_actual / window_samples)).backward()
            if should_step:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    update_ema(ema_model, model, ema_decay)
            loss_total += loss.detach().float() * batch_size_actual
            sample_total += batch_size_actual

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        duration = max(time.perf_counter() - epoch_started, 1e-9)
        raw_validation = validate(model, validation_loader, device)
        ema_validation = validate(ema_model, validation_loader, device)
        if ema_validation["psnr_db"] > raw_validation["psnr_db"]:
            selected = ema_model
            selected_validation = ema_validation
            selected_source = "ema"
        else:
            selected = model
            selected_validation = raw_validation
            selected_source = "raw"

        row = {
            "epoch": epoch,
            "train_loss": float((loss_total / max(sample_total, 1)).item()),
            "validation_psnr_db": selected_validation["psnr_db"],
            "raw_validation_psnr_db": raw_validation["psnr_db"],
            "ema_validation_psnr_db": ema_validation["psnr_db"],
            "validation_mae": selected_validation["mae"],
            "selected_validation_weights": selected_source,
            "training_samples": sample_total,
            "training_samples_per_second": sample_total / duration,
            "epoch_duration_seconds": duration,
            "amp_enabled": use_amp,
            "amp_dtype": amp_name,
            "effective_batch_size": batch_size * gradient_accumulation_steps,
            "optimizer_implementation": optimizer_implementation,
            "gradient_checkpointing": bool(gradient_checkpointing),
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        if selected_validation["psnr_db"] > best_validation_psnr:
            best_validation_psnr = selected_validation["psnr_db"]
            best_source = selected_source
            atomic_torch_save(
                {key: value.detach().cpu() for key, value in selected.state_dict().items()},
                output_dir / "best.pt",
            )
        scheduler.step()

        checkpoint = {
            "schema_version": 1,
            "architecture_version": ASTRA_TEMPORAL_ARCHITECTURE_VERSION,
            "dataset_fingerprint": dataset_fingerprint,
            "manifest_sha256": audit["manifest_sha256"],
            "training_config": training_config,
            "epochs_planned": epochs,
            "epoch": epoch,
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "ema_model_state_dict": {key: value.detach().cpu() for key, value in ema_model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_validation_psnr_db": best_validation_psnr,
            "best_validation_source": best_source,
            "history": history,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "loader_generator_state": generator.get_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        atomic_torch_save(checkpoint, state_path)

    if not (output_dir / "best.pt").is_file():
        raise RuntimeError("Astra temporal training finished without a best checkpoint.")
    completed = int(history[-1]["epoch"]) if history else start_epoch - 1
    report = {
        "engine": "PULSE DLSS v5 Astra Temporal",
        "architecture_version": ASTRA_TEMPORAL_ARCHITECTURE_VERSION,
        "dataset_fingerprint": dataset_fingerprint,
        "dataset_audit": str(audit_path.name),
        "dataset_provenance": audit["dataset_provenance"],
        "train_samples_audited": audit["sample_counts"]["train"],
        "validation_samples_audited": audit["sample_counts"]["validation"],
        "test_samples_audited": audit["sample_counts"]["test"],
        "test_split_used_for_training": False,
        "test_split_used_for_checkpoint_selection": False,
        "epochs": completed,
        "best_validation_psnr_db": best_validation_psnr,
        "best_validation_source": best_source,
        "device": str(device),
        "torch_version": torch.__version__,
        "training_config": training_config,
        "history": history,
    }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/astra-temporal"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--edge-weight", type=float, default=0.0)
    parser.add_argument("--no-gradient-checkpointing", action="store_false", dest="gradient_checkpointing")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-validation-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    report = run_training(
        args.data,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_workers=args.num_workers,
        device_name=args.device,
        amp=args.amp,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
        ema_decay=args.ema_decay,
        edge_weight=args.edge_weight,
        gradient_checkpointing=args.gradient_checkpointing,
        max_train_samples=args.max_train_samples,
        max_validation_samples=args.max_validation_samples,
        resume=args.resume,
    )
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
