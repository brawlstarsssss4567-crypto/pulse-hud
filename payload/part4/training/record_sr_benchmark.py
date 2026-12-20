"""Record the independent PULSE x2 benchmark and its production-gate decision."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from quality_gate import assess_quality_gate
from recursive_learning import append_experiment, read_experiment_ledger


def _read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read {label} JSON at {path}: {error}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"{label} JSON must contain an object.")
    return value


def record_benchmark(
    *,
    metrics_path: Path,
    training_metrics_path: Path,
    checkpoint_path: Path,
    ledger_path: Path,
    gate_output_path: Path,
    git_commit: str,
) -> dict[str, Any]:
    """Append measured benchmark evidence once, keyed by the exact checkpoint hash."""
    metrics = _read_object(metrics_path, "benchmark metrics")
    training = _read_object(training_metrics_path, "training metrics")
    if not checkpoint_path.is_file():
        raise RuntimeError(f"Checkpoint does not exist: {checkpoint_path}")
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    gate = assess_quality_gate(metrics, checkpoint_hash, training)

    summary_metrics = {
        "checkpoint_sha256": checkpoint_hash,
        "absolute_psnr_db": gate["absolute_psnr_db"],
        "gain_over_bicubic_db": gate["gain_db"],
        "db_gain_analysis": gate["db_gain_analysis"],
        "ssim_gain": gate["ssim_gain"],
        "p10_image_gain_db": gate["p10_image_gain_db"],
        "p10_image_ssim_gain": gate["p10_image_ssim_gain"],
        "psnr_regression_fraction": gate["psnr_regression_fraction"],
        "scenes_evaluated": gate["images"],
        "training_source_images_audited": gate["train_images"] if gate["training_source_type"] == "streaming" else None,
        "training_tiles_audited": gate["training_tiles"],
        "training_draws_per_epoch": gate["train_files"],
        "training_database_original_source_images": training.get("corpus_original_source_images"),
        "target_original_source_images": training.get("target_original_source_images") if gate["training_source_type"] == "streaming" else None,
        "epochs_completed": gate["epochs"],
    }
    config = {
        "model_architecture_version": training.get("model_architecture_version"),
        "seed": training.get("seed"),
        "benchmark_dataset": metrics.get("dataset_provenance"),
        "inference_abi": gate["inference_abi"],
        "tile_size": gate["tile_size"],
    }
    experiment_id = f"pulse-sr-benchmark-{checkpoint_hash[:16]}"
    existing = read_experiment_ledger(ledger_path)
    matched = [item for item in existing if item.get("experiment_id") == experiment_id]
    if matched:
        prior = matched[-1]
        if prior.get("metrics") != summary_metrics or prior.get("gate") != gate:
            raise RuntimeError(
                "This checkpoint already has a different benchmark record; "
                "use a new independent benchmark dataset/version rather than overwriting evidence."
            )
        record = prior
        already_recorded = True
    else:
        record = append_experiment(
            ledger_path,
            experiment_id=experiment_id,
            track="vision_sr",
            git_commit=git_commit or "LOCAL_UNPINNED",
            dataset_fingerprint=str(training.get("dataset_audit_sha256", "")),
            config=config,
            metrics=summary_metrics,
            gate=gate,
        )
        already_recorded = False

    gate_payload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "already_recorded": already_recorded,
        "quality_gate": gate,
    }
    gate_output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = gate_output_path.with_suffix(gate_output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(gate_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, gate_output_path)
    return gate_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--gate-output", type=Path, required=True)
    parser.add_argument("--git-commit", default=os.environ.get("GITHUB_SHA", "LOCAL_UNPINNED"))
    args = parser.parse_args()
    result = record_benchmark(
        metrics_path=args.metrics,
        training_metrics_path=args.training_metrics,
        checkpoint_path=args.checkpoint,
        ledger_path=args.ledger,
        gate_output_path=args.gate_output,
        git_commit=args.git_commit,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
