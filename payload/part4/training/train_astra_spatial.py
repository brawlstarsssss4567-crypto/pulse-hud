"""Train the PULSE DLSS v5 Astra spatial x2 reconstruction model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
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

from active_learning_sampler import ActiveLearningReplaySampler, SQLiteAdaptiveReplaySampler
from astra_spatial_model import ASTRA_SPATIAL_ARCHITECTURE_VERSION, PULSEAstraSpatialReconstructionNet
from astra_training_engine import ASTRA_ENGINE_VERSION, AstraTrainingController
from audit_dataset import audit_dataset
from recursive_learning import append_experiment
from streaming_dataset import BoundedShuffleSampler, SQLiteImagePatchDataset, audit_streaming_index
from train_pulse_sr import (
    HighResolutionPatches,
    build_adamw_optimizer,
    choose_device,
    combine_training_losses,
    edge_loss,
    gradient_accumulation_window,
    make_low_resolution,
    resolve_amp_precision,
    update_ema,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.inference_mode()
def validate_spatial(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    memory_format: torch.memory_format,
) -> tuple[float, float]:
    model.eval()
    absolute_error = torch.zeros((), dtype=torch.float64, device=device)
    squared_error = torch.zeros((), dtype=torch.float64, device=device)
    element_count = 0
    for target in loader:
        target = target.to(
            device,
            non_blocking=device.type == "cuda",
            memory_format=memory_format,
        )
        prediction = model(make_low_resolution(target, training=False)).float()
        difference = prediction - target.float()
        absolute_error += difference.abs().sum(dtype=torch.float64)
        squared_error += difference.square().sum(dtype=torch.float64)
        element_count += target.numel()
    if element_count < 1:
        raise RuntimeError("Astra spatial validation dataset is empty.")
    l1 = float((absolute_error / element_count).item())
    mse = max(float((squared_error / element_count).item()), 1e-12)
    return l1, -10.0 * float(np.log10(mse))


def _architecture_config(model: PULSEAstraSpatialReconstructionNet) -> dict[str, int]:
    return dict(model.architecture_config)


ASTRA_MAX_IN_MEMORY_REPLAY_SAMPLES = 500_000


def build_astra_spatial_sampler(
    dataset_size: int,
    *,
    index_db: Path | None,
    database_path: Path,
    dataset_fingerprint: str | None,
    patches_per_image: int,
    replay_fraction: float,
    warmup_epochs: int,
    ema_decay: float,
    shuffle_buffer_size: int,
    seed: int,
    generator: torch.Generator,
    large_corpus_threshold: int = ASTRA_MAX_IN_MEMORY_REPLAY_SAMPLES,
):
    """Choose a bounded sampler for large LUCID tile folders or indexed corpora."""
    if dataset_size < 1 or large_corpus_threshold < 0:
        raise ValueError("dataset_size must be positive and threshold cannot be negative.")
    if index_db is not None:
        if not isinstance(dataset_fingerprint, str) or len(dataset_fingerprint) != 64:
            raise ValueError("SQLite Astra sampling requires an audited index fingerprint.")
        return SQLiteAdaptiveReplaySampler(
            dataset_size,
            database_path=database_path,
            dataset_fingerprint=dataset_fingerprint,
            patches_per_image=patches_per_image,
            replay_fraction=replay_fraction,
            warmup_epochs=warmup_epochs,
            ema_decay=ema_decay,
            shuffle_buffer_size=shuffle_buffer_size,
            seed=seed,
        )
    if dataset_size > large_corpus_threshold:
        # LUCID's prepared tile folders do not include per-tile original-source
        # IDs, so avoid allocating one difficulty record per tile. The bounded
        # sampler guarantees one complete pass and O(buffer) shuffle memory.
        return BoundedShuffleSampler(
            dataset_size,
            buffer_size=shuffle_buffer_size,
            seed=seed,
        )
    return ActiveLearningReplaySampler(
        dataset_size,
        replay_fraction=replay_fraction,
        warmup_epochs=warmup_epochs,
        ema_decay=ema_decay,
        generator=generator,
    )


def run_training(
    data_root: Path,
    output_dir: Path,
    *,
    epochs: int = 40,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 2e-4,
    num_workers: int = 0,
    prefetch_factor: int = 2,
    device_name: str = "auto",
    amp: bool = False,
    amp_dtype: str = "auto",
    gradient_checkpointing: bool = True,
    loss_profile: str = "psnr",
    mse_weight: float = 8.0,
    edge_weight: float = 0.04,
    degradation_profile: str = "benchmark",
    ema_decay: float = 0.995,
    max_train_images: int = 0,
    max_validation_images: int = 0,
    index_db: Path | None = None,
    patches_per_image: int = 1,
    shuffle_buffer_size: int = 65536,
    active_learning_replay_fraction: float = 0.05,
    active_learning_warmup_epochs: int = 2,
    active_learning_ema_decay: float = 0.90,
    seed: int = 20261220,
    dataset_provenance: str = "",
    resume: Path | None = None,
    extend_schedule: bool = False,
    warm_start_checkpoint: Path | None = None,
    warm_start_metrics: Path | None = None,
    warm_start_astra_checkpoint: Path | None = None,
    warm_start_astra_metrics: Path | None = None,
    model: PULSEAstraSpatialReconstructionNet | None = None,
) -> dict[str, Any]:
    """Run a bounded-memory v5 still-image training experiment."""
    if (
        epochs < 1 or batch_size < 1 or gradient_accumulation_steps < 1
        or learning_rate <= 0 or num_workers < 0 or prefetch_factor < 1
        or max_train_images < 0 or max_validation_images < 0
        or patches_per_image < 1 or shuffle_buffer_size < 1
        or mse_weight < 0 or edge_weight < 0
        or not 0.0 <= ema_decay < 1.0
        or not 0.0 <= active_learning_replay_fraction <= 1.0
        or not 0.0 <= active_learning_ema_decay < 1.0
        or active_learning_warmup_epochs < 0
    ):
        raise ValueError("Invalid Astra spatial training configuration.")
    if loss_profile not in {"psnr", "balanced"}:
        raise ValueError("loss_profile must be psnr or balanced.")
    if degradation_profile not in {"benchmark", "mixed"}:
        raise ValueError("degradation_profile must be benchmark or mixed.")
    if len(dataset_provenance.strip()) < 12:
        raise ValueError("dataset_provenance must identify sources and image rights.")
    if extend_schedule and resume is None:
        raise ValueError("extend_schedule requires a resume checkpoint.")
    if (warm_start_checkpoint is None) != (warm_start_metrics is None):
        raise ValueError("V4 warm-start requires both --warm-start and --warm-start-metrics.")
    if (warm_start_astra_checkpoint is None) != (warm_start_astra_metrics is None):
        raise ValueError("Astra seed warm-start requires both --warm-start-astra and its metrics.")
    if warm_start_checkpoint is not None and warm_start_astra_checkpoint is not None:
        raise ValueError("V4 and Astra seed warm-starts are mutually exclusive.")
    if resume is not None and (warm_start_checkpoint is not None or warm_start_astra_checkpoint is not None):
        raise ValueError("Checkpoint warm-start and Astra resume are mutually exclusive.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(device_name)
    use_amp = bool(amp and device.type == "cuda")
    if amp and not use_amp:
        raise ValueError("AMP requires CUDA.")
    amp_torch_dtype, amp_name = (
        resolve_amp_precision(device, amp_dtype) if use_amp
        else (torch.float32, "fp32")
    )
    scaler_enabled = use_amp and amp_torch_dtype is torch.float16

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        memory_format = torch.channels_last
    else:
        memory_format = torch.contiguous_format

    data_root = Path(data_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = (
        audit_streaming_index(Path(index_db))
        if index_db is not None
        else audit_dataset(data_root, dataset_provenance)
    )
    audit_json = json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    audit_hash = hashlib.sha256(audit_json.encode("utf-8")).hexdigest()
    audit_path = output_dir / "dataset_audit.json"

    if index_db is not None:
        train_data = SQLiteImagePatchDataset(
            data_root, Path(index_db), "train", patch_size=128,
            patches_per_image=patches_per_image, max_images=max_train_images,
            return_index=True,
        )
        validation_data = SQLiteImagePatchDataset(
            data_root, Path(index_db), "val", patch_size=128,
            max_images=max_validation_images,
        )
        sample_unit = "SOURCE_IMAGE_RANDOM_PATCH"
        train_tiles_used = int(train_data.image_count)
        train_source_images_used = int(train_data.source_group_count)
        index_fingerprint = str(audit["index_fingerprint"])
    else:
        train_data = HighResolutionPatches(
            data_root / "train", training=True, max_images=max_train_images,
            already_audited=True, return_index=True,
        )
        validation_data = HighResolutionPatches(
            data_root / "val", training=False, max_images=max_validation_images,
            already_audited=True,
        )
        ingestion_path = data_root / "lucid_ingestion.json"
        sample_unit = "IMAGE_FILE"
        if ingestion_path.is_file():
            ingestion = json.loads(ingestion_path.read_text(encoding="utf-8"))
            sample_unit = str(ingestion.get("training", {}).get("sample_unit", "LUCID_TILE"))
        train_tiles_used = len(train_data)
        train_source_images_used = None
        index_fingerprint = None
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    loader_options: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = prefetch_factor

    difficulty_path = output_dir / (
        f"astra_spatial_difficulty_{str(index_fingerprint or 'folder')[:12]}_"
        f"{len(train_data)}_{patches_per_image}.sqlite"
    )
    sampler = build_astra_spatial_sampler(
        len(train_data),
        index_db=index_db,
        database_path=difficulty_path,
        dataset_fingerprint=index_fingerprint,
        patches_per_image=patches_per_image,
        replay_fraction=active_learning_replay_fraction,
        warmup_epochs=active_learning_warmup_epochs,
        ema_decay=active_learning_ema_decay,
        shuffle_buffer_size=shuffle_buffer_size,
        seed=seed,
        generator=train_generator,
    )
    train_loader = DataLoader(
        train_data, sampler=sampler, generator=train_generator, **loader_options
    )
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)

    model = model or PULSEAstraSpatialReconstructionNet()
    architecture_config = _architecture_config(model)
    warm_start_report = None
    if warm_start_checkpoint is not None and warm_start_metrics is not None:
        from astra_warm_start import warm_start_v4_to_astra

        warm_start_report = warm_start_v4_to_astra(
            model,
            warm_start_checkpoint,
            warm_start_metrics,
            expected_train_content_sha256=str(audit.get("train_content_sha256", "")),
            expected_validation_content_sha256=str(audit.get("validation_content_sha256", "")),
        )
    elif warm_start_astra_checkpoint is not None and warm_start_astra_metrics is not None:
        from astra_warm_start import warm_start_astra_v6_to_astra_v6

        warm_start_report = warm_start_astra_v6_to_astra_v6(
            model,
            warm_start_astra_checkpoint,
            warm_start_astra_metrics,
            expected_validation_content_sha256=str(audit.get("validation_content_sha256", "")),
        )
    model = model.to(device)
    model.set_gradient_checkpointing(gradient_checkpointing)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    ema_model = deepcopy(model).eval().requires_grad_(False)
    ema_model.set_gradient_checkpointing(False)

    optimizer, optimizer_implementation = build_adamw_optimizer(
        model.parameters(), learning_rate, 1e-5, device
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=learning_rate * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    controller = AstraTrainingController()

    training_config = {
        "architecture_version": ASTRA_SPATIAL_ARCHITECTURE_VERSION,
        "architecture_config": architecture_config,
        "epochs": epochs,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "loss_profile": loss_profile,
        "mse_weight": mse_weight,
        "edge_weight": edge_weight,
        "degradation_profile": degradation_profile,
        "ema_decay": ema_decay,
        "gradient_checkpointing": gradient_checkpointing,
        "amp_enabled": use_amp,
        "amp_dtype": amp_name,
        "num_workers": num_workers,
        "prefetch_factor": prefetch_factor if num_workers else None,
        "patches_per_image": patches_per_image if index_db is not None else 1,
        "sampler_config": sampler.config,
        "seed": seed,
    }

    best_validation_psnr = float("-inf")
    best_validation_source = "none"
    history: list[dict[str, Any]] = []
    start_epoch = 1
    schedule_extended = False
    saved_planned_epochs = 0
    state_path = output_dir / "last_training_state.pt"

    if resume is not None:
        resume_path = Path(resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved.get("schema_version") != 1:
            raise ValueError("Unsupported Astra spatial resume checkpoint schema.")
        if saved.get("architecture_version") != ASTRA_SPATIAL_ARCHITECTURE_VERSION:
            raise ValueError("Astra spatial checkpoint architecture version does not match.")
        if saved.get("dataset_audit_sha256") != audit_hash:
            raise ValueError("Astra spatial resume requires the exact same audited dataset.")
        saved_config = saved.get("training_config")
        saved_epoch = int(saved.get("epoch", 0))
        if not isinstance(saved_config, dict):
            raise ValueError("Astra spatial resume checkpoint has no valid training configuration.")
        saved_planned_epochs = int(saved.get("epochs_planned", saved_config.get("epochs", saved_epoch)))
        if extend_schedule:
            expected_config = dict(saved_config)
            expected_config["epochs"] = epochs
            if epochs <= saved_planned_epochs or saved_epoch < saved_planned_epochs:
                raise ValueError("Schedule extension requires a completed checkpoint and a larger epoch budget.")
            if expected_config != training_config:
                raise ValueError("Astra spatial schedule extension may change only the total epoch budget.")
            schedule_extended = True
        elif saved_config != training_config:
            raise ValueError("Astra spatial resume requires the exact same training configuration.")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        ema_model.load_state_dict(saved["ema_model_state_dict"], strict=True)
        warm_start_report = saved.get("warm_start_report")
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        if schedule_extended:
            continuation_lrs = [float(group["lr"]) for group in optimizer.param_groups]
            if not continuation_lrs or any(not np.isfinite(value) or value <= 0.0 for value in continuation_lrs):
                raise ValueError("Astra spatial checkpoint has invalid learning rates for schedule extension.")
            for group, base_lr in zip(optimizer.param_groups, continuation_lrs):
                group["initial_lr"] = base_lr
            extension_floor = max(min(continuation_lrs) * 0.1, learning_rate * 0.005)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, epochs - saved_epoch),
                eta_min=extension_floor,
            )
        else:
            scheduler.load_state_dict(saved["scheduler_state_dict"])
        scaler.load_state_dict(saved.get("scaler_state_dict", {}))
        sampler.load_state_dict(saved["sampler_state_dict"])
        best_validation_psnr = float(saved["best_validation_psnr_db"])
        best_validation_source = str(saved.get("best_validation_source", "resume"))
        history = list(saved.get("history", []))
        start_epoch = int(saved["epoch"]) + 1
        random.setstate(saved["python_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        train_generator.set_state(saved["train_generator_state"])
        if device.type == "cuda" and saved.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(saved["cuda_rng_state_all"])
        model.to(device)
        ema_model.to(device)
        if device.type == "cuda":
            model.to(memory_format=torch.channels_last)
            ema_model.to(memory_format=torch.channels_last)

    # Commit the audit only after the requested resume has been verified.
    audit_path.write_text(audit_json, encoding="utf-8")

    try:
        for epoch in range(start_epoch, epochs + 1):
            plan = (
                controller.plan(epochs, epochs, degradation_profile)
                if schedule_extended and epoch > saved_planned_epochs
                else controller.plan(epoch, epochs, degradation_profile)
            )
            if isinstance(sampler, (ActiveLearningReplaySampler, SQLiteAdaptiveReplaySampler)):
                sampler.set_epoch(epoch, replay_fraction_scale=plan.replay_fraction_scale)
            else:
                sampler.set_epoch(epoch)
            model.train()
            in_memory_tracking = isinstance(sampler, ActiveLearningReplaySampler)
            disk_tracking = isinstance(sampler, SQLiteAdaptiveReplaySampler)
            error_sum = torch.zeros(len(train_data), dtype=torch.float32, device=device) if in_memory_tracking else None
            error_count = torch.zeros(len(train_data), dtype=torch.float32, device=device) if in_memory_tracking else None
            score_indices: list[torch.Tensor] = []
            score_errors: list[torch.Tensor] = []
            epoch_started = time.perf_counter()
            loss_total = torch.zeros((), dtype=torch.float32, device=device)
            mse_total = torch.zeros((), dtype=torch.float32, device=device)
            samples_seen = 0

            for step, batch in enumerate(train_loader, start=1):
                target, sample_indices = batch
                target = target.to(
                    device, non_blocking=device.type == "cuda", memory_format=memory_format
                )
                sample_indices = sample_indices.to(
                    device=device, dtype=torch.long, non_blocking=device.type == "cuda"
                )
                batch_samples = int(target.shape[0])
                window_samples, should_step = gradient_accumulation_window(
                    step, len(train_loader), gradient_accumulation_steps,
                    batch_size, len(sampler),
                )
                if (step - 1) % gradient_accumulation_steps == 0:
                    optimizer.zero_grad(set_to_none=True)
                low = make_low_resolution(
                    target, training=True, degradation_profile=plan.degradation_profile
                )
                autocast = (
                    torch.autocast(device_type="cuda", dtype=amp_torch_dtype)
                    if use_amp else nullcontext()
                )
                with autocast:
                    prediction = model(low)
                    prediction_fp32 = prediction.float()
                    target_fp32 = target.float()
                    per_sample_mse = F.mse_loss(
                        prediction_fp32, target_fp32, reduction="none"
                    ).mean(dim=(1, 2, 3))
                    mse = per_sample_mse.mean()
                    l1 = F.l1_loss(prediction_fp32, target_fp32)
                    edges = edge_loss(prediction_fp32, target_fp32)
                    loss = combine_training_losses(
                        l1, mse, edges, loss_profile, mse_weight, edge_weight
                    )
                scaler.scale(loss * (batch_samples / window_samples)).backward()
                if should_step:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale_before:
                        update_ema(ema_model, model, ema_decay)

                if in_memory_tracking:
                    error_sum.index_add_(0, sample_indices, per_sample_mse.detach())
                    error_count.index_add_(0, sample_indices, torch.ones_like(per_sample_mse))
                elif disk_tracking:
                    score_indices.append(sample_indices.detach())
                    score_errors.append(per_sample_mse.detach())
                    if len(score_indices) >= 128:
                        sampler.update(torch.cat(score_indices).cpu(), torch.cat(score_errors).cpu())
                        score_indices.clear()
                        score_errors.clear()
                loss_total += loss.detach().float() * batch_samples
                mse_total += mse.detach().float() * batch_samples
                samples_seen += batch_samples

            if disk_tracking and score_indices:
                sampler.update(torch.cat(score_indices).cpu(), torch.cat(score_errors).cpu())
                score_indices.clear()
                score_errors.clear()
            if in_memory_tracking:
                observed = torch.nonzero(error_count > 0, as_tuple=False).flatten()
                if observed.numel():
                    sampler.update(observed.cpu(), (error_sum[observed] / error_count[observed]).cpu())
                observed_count = int(sampler.observed.sum().item())
            elif disk_tracking:
                sampler.flush()
                observed_count = sampler.observed_sample_count
            else:
                observed_count = 0

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            duration = max(time.perf_counter() - epoch_started, 1e-9)
            raw_l1, raw_psnr = validate_spatial(model, validation_loader, device, memory_format)
            ema_l1, ema_psnr = validate_spatial(ema_model, validation_loader, device, memory_format)
            if ema_psnr > raw_psnr:
                chosen, val_l1, val_psnr, source = ema_model, ema_l1, ema_psnr, "ema"
            else:
                chosen, val_l1, val_psnr, source = model, raw_l1, raw_psnr, "raw"
            row = {
                "epoch": epoch,
                "phase": plan.phase,
                "degradation_profile": plan.degradation_profile,
                "replay_fraction_scale": plan.replay_fraction_scale,
                "training_loss": float((loss_total / max(1, samples_seen)).item()),
                "training_mse": float((mse_total / max(1, samples_seen)).item()),
                "raw_validation_l1": raw_l1,
                "raw_validation_psnr_db": raw_psnr,
                "ema_validation_l1": ema_l1,
                "ema_validation_psnr_db": ema_psnr,
                "validation_l1": val_l1,
                "validation_psnr_db": val_psnr,
                "selected_validation_weights": source,
                "training_draws": samples_seen,
                "training_samples_per_second": samples_seen / duration,
                "epoch_duration_seconds": duration,
                "amp_enabled": use_amp,
                "amp_dtype": amp_name,
                "optimizer_implementation": optimizer_implementation,
                "channels_last_enabled": device.type == "cuda",
                "tf32_enabled": device.type == "cuda",
                "num_workers": num_workers,
                "prefetch_factor": prefetch_factor if num_workers else None,
                "sampler_strategy": sampler.config.get("strategy", "active_learning_replay"),
                "replay_draws": int(sampler.last_epoch_stats.get("replay_draw_count", 0)),
                "difficulty_samples_observed": observed_count,
            }
            history.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

            if val_psnr > best_validation_psnr:
                best_validation_psnr = val_psnr
                best_validation_source = source
                atomic_torch_save(
                    {key: value.detach().cpu() for key, value in chosen.state_dict().items()},
                    output_dir / "best.pt",
                )
            scheduler.step()
            checkpoint = {
                "schema_version": 1,
                "architecture_version": ASTRA_SPATIAL_ARCHITECTURE_VERSION,
                "architecture_config": architecture_config,
                "warm_start_report": warm_start_report,
                "training_config": training_config,
                "dataset_audit_sha256": audit_hash,
                "index_fingerprint": index_fingerprint,
                "epoch": epoch,
                "epochs_planned": epochs,
                "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "ema_model_state_dict": {key: value.detach().cpu() for key, value in ema_model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "sampler_state_dict": sampler.state_dict(),
                "best_validation_psnr_db": best_validation_psnr,
                "best_validation_source": best_validation_source,
                "history": history,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "train_generator_state": train_generator.get_state(),
                "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            }
            atomic_torch_save(checkpoint, state_path)

        if not (output_dir / "best.pt").is_file():
            raise RuntimeError("Astra spatial training completed without a best.pt checkpoint.")
        completed = int(history[-1]["epoch"]) if history else start_epoch - 1
        metrics = {
            "architecture": "PULSEAstraSpatialReconstructionNet-x2",
            "model_architecture_version": ASTRA_SPATIAL_ARCHITECTURE_VERSION,
            "training_engine": "PULSE DLSS v5 Astra Spatial",
            "astra_engine_version": ASTRA_ENGINE_VERSION,
            "dataset_provenance": dataset_provenance.strip(),
            "dataset_audit": "dataset_audit.json",
            "dataset_audit_sha256": audit_hash,
            "train_content_sha256": audit.get("train_content_sha256"),
            "validation_content_sha256": audit.get("validation_content_sha256"),
            "train_images_audited": int(audit["train_images"]),
            "validation_images_audited": int(audit["validation_images"]),
            "train_images_used": len(train_data),
            "train_index_tiles_used": train_tiles_used,
            "train_source_images_used": train_source_images_used,
            "train_sample_unit": sample_unit,
            "validation_images_used": len(validation_data),
            "index_fingerprint": index_fingerprint,
            "streaming_index_schema": audit.get("streaming_index_schema"),
            "train_license_counts": audit.get("train_license_counts", {}),
            "validation_license_counts": audit.get("validation_license_counts", {}),
            "source_group_split_verified": bool(audit.get("source_group_split_verified", False)),
            "seed": seed,
            "epochs": completed,
            "epochs_planned": epochs,
            "schedule_extended": schedule_extended,
            "best_validation_psnr_db": best_validation_psnr,
            "best_validation_model": best_validation_source,
            "device": str(device),
            "torch_version": torch.__version__,
            "amp_enabled": use_amp,
            "amp_dtype": amp_name,
            "optimizer_implementation": optimizer_implementation,
            "effective_batch_size": batch_size * gradient_accumulation_steps,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "gradient_checkpointing": gradient_checkpointing,
            "num_workers": num_workers,
            "prefetch_factor": prefetch_factor if num_workers else None,
            "training_config": training_config,
            "architecture_config": architecture_config,
            "warm_start": warm_start_report,
            "loss_profile": loss_profile,
            "degradation_profile": degradation_profile,
            "ema_decay": ema_decay,
            "sampling_config": sampler.config,
            "sampling_strategy": sampler.config.get("strategy", "active_learning_replay"),
            "history": history,
        }
        (output_dir / "training_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        checkpoint_hash = sha256_file(output_dir / "best.pt")
        append_experiment(
            output_dir / "experiment_ledger.jsonl",
            experiment_id=f"pulse-astra-spatial-v5-{checkpoint_hash[:16]}",
            track="vision_sr",
            git_commit=os.environ.get("GITHUB_SHA", "LOCAL_UNPINNED"),
            dataset_fingerprint=audit_hash,
            config=training_config,
            metrics={
                "best_validation_psnr_db": best_validation_psnr,
                "validation_images": len(validation_data),
                "training_tiles": len(train_data),
                "checkpoint_sha256": checkpoint_hash,
                "device": str(device),
                "warm_start_source_checkpoint_sha256": (
                    warm_start_report.get("source_checkpoint_sha256")
                    if warm_start_report else None
                ),
                "warm_start_target_parameter_coverage": (
                    warm_start_report.get("target_parameter_coverage")
                    if warm_start_report else None
                ),
            },
            gate={
                "status": "PENDING_INDEPENDENT_BENCHMARK",
                "reason": "Validation is not the final independent benchmark.",
            },
        )
        return metrics
    finally:
        if isinstance(sampler, SQLiteAdaptiveReplaySampler):
            sampler.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/astra-spatial"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--loss-profile", choices=("psnr", "balanced"), default="psnr")
    parser.add_argument("--mse-weight", type=float, default=8.0)
    parser.add_argument("--edge-weight", type=float, default=0.04)
    parser.add_argument("--degradation-profile", choices=("benchmark", "mixed"), default="benchmark")
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--max-train-images", type=int, default=0)
    parser.add_argument("--max-validation-images", type=int, default=0)
    parser.add_argument("--index-db", type=Path)
    parser.add_argument("--patches-per-image", type=int, default=1)
    parser.add_argument("--shuffle-buffer-size", type=int, default=65536)
    parser.add_argument("--active-learning-replay-fraction", type=float, default=0.05)
    parser.add_argument("--active-learning-warmup-epochs", type=int, default=2)
    parser.add_argument("--active-learning-ema-decay", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--dataset-provenance", required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--extend-schedule", action="store_true")
    parser.add_argument("--warm-start", type=Path, help="Audited PULSE V4 checkpoint for one-time V5 Astra initialization.")
    parser.add_argument("--warm-start-metrics", type=Path, help="V4 training_metrics.json proving architecture and dataset fingerprints.")
    parser.add_argument("--warm-start-astra", type=Path, help="Measured Astra schema-6 checkpoint used to seed training on a new training split.")
    parser.add_argument("--warm-start-astra-metrics", type=Path, help="Astra training metrics proving schema, configuration and unchanged validation fingerprint.")
    args = parser.parse_args()
    metrics = run_training(
        args.data, args.output, epochs=args.epochs, batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate, num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor, device_name=args.device,
        amp=args.amp, amp_dtype=args.amp_dtype,
        gradient_checkpointing=args.gradient_checkpointing,
        loss_profile=args.loss_profile, mse_weight=args.mse_weight,
        edge_weight=args.edge_weight, degradation_profile=args.degradation_profile,
        ema_decay=args.ema_decay, max_train_images=args.max_train_images,
        max_validation_images=args.max_validation_images, index_db=args.index_db,
        patches_per_image=args.patches_per_image,
        shuffle_buffer_size=args.shuffle_buffer_size,
        active_learning_replay_fraction=args.active_learning_replay_fraction,
        active_learning_warmup_epochs=args.active_learning_warmup_epochs,
        active_learning_ema_decay=args.active_learning_ema_decay, seed=args.seed,
        dataset_provenance=args.dataset_provenance, resume=args.resume,
        extend_schedule=args.extend_schedule,
        warm_start_checkpoint=args.warm_start,
        warm_start_metrics=args.warm_start_metrics,
        warm_start_astra_checkpoint=args.warm_start_astra,
        warm_start_astra_metrics=args.warm_start_astra_metrics,
    )
    print(json.dumps({key: value for key, value in metrics.items() if key != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
