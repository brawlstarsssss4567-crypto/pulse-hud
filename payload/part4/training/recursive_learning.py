"""PULSE Recursive Learning Architecture v4 control plane (stdlib only)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
TRACKS = frozenset({"vision_sr", "motion_framegen", "rtx_neural_denoise"})
SPLITS = frozenset({"train", "validation", "test"})
PRODUCTION_MINIMUM_PSNR_DB = 35.0


def _finite(value: Any, field: str, minimum: float | None = None,
            maximum: float | None = None) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite number.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{field} must be >= {minimum}.")
    if maximum is not None and result > maximum:
        raise ValueError(f"{field} must be <= {maximum}.")
    return result


def _sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a 64-character SHA-256.")
    value = value.lower()
    if any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{field} must be a 64-character SHA-256.")
    return value


def _percentile(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted((value, key) for key, value in values.items())
    if len(ordered) == 1:
        return {ordered[0][1]: 0.5}
    output: dict[str, float] = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        rank = ((start + end - 1) / 2) / (len(ordered) - 1)
        for _, key in ordered[start:end]:
            output[key] = rank
        start = end
    return output


def rank_training_samples(
    samples: Iterable[dict[str, Any]],
    *,
    limit: int | None = None,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Rank training-only examples; lower training PSNR means harder content.

    Required fields: sample_id, split='train', sample_sha256, train_psnr_db,
    uncertainty_score, novelty_score. Held-out samples fail closed.
    """
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer or None.")
    weights = dict(weights or {"difficulty": 0.5, "uncertainty": 0.25, "novelty": 0.25})
    if set(weights) != {"difficulty", "uncertainty", "novelty"}:
        raise ValueError("weights must define difficulty, uncertainty, and novelty.")
    weights = {key: _finite(value, f"weights.{key}", 0.0) for key, value in weights.items()}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("At least one sample-ranking weight must be positive.")
    weights = {key: value / total for key, value in weights.items()}

    rows, seen_ids, seen_hashes = [], set(), set()
    for item in samples:
        if not isinstance(item, dict):
            raise ValueError("Every sample must be an object.")
        sample_id = item.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in seen_ids:
            raise ValueError("Every sample needs a unique, non-empty sample_id.")
        seen_ids.add(sample_id)
        if item.get("split") != "train":
            raise ValueError("Active learning may rank train samples only; validation/test leakage blocked.")
        digest = _sha256(item.get("sample_sha256"), f"{sample_id}.sample_sha256")
        if digest in seen_hashes:
            raise ValueError(f"Duplicate sample content detected: {sample_id}")
        seen_hashes.add(digest)
        rows.append({
            "sample_id": sample_id,
            "sample_sha256": digest,
            "train_psnr_db": _finite(item.get("train_psnr_db"), f"{sample_id}.train_psnr_db"),
            "uncertainty_score": _finite(item.get("uncertainty_score"), f"{sample_id}.uncertainty_score", 0.0, 1.0),
            "novelty_score": _finite(item.get("novelty_score"), f"{sample_id}.novelty_score", 0.0, 1.0),
        })
    if not rows:
        return []

    ids = [row["sample_id"] for row in rows]
    psnr = _percentile({row["sample_id"]: row["train_psnr_db"] for row in rows})
    uncertainty = _percentile({row["sample_id"]: row["uncertainty_score"] for row in rows})
    novelty = _percentile({row["sample_id"]: row["novelty_score"] for row in rows})
    ranked = []
    for row in rows:
        components = {
            "difficulty": 1.0 - psnr[row["sample_id"]],
            "uncertainty": uncertainty[row["sample_id"]],
            "novelty": novelty[row["sample_id"]],
        }
        score = sum(weights[key] * components[key] for key in weights)
        ranked.append({**row, "active_learning_score": round(score, 8),
                       "score_components": {k: round(v, 8) for k, v in components.items()}})
    ranked.sort(key=lambda row: (-row["active_learning_score"], row["sample_id"]))
    return ranked[:limit] if limit is not None else ranked


def validate_source_manifest(sources: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Validate rights, content identity, and source-group split isolation."""
    source_ids, hashes, groups = set(), {}, {}
    counts = {split: 0 for split in SPLITS}
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Every source manifest entry must be an object.")
        source_id, group_id, split = source.get("source_id"), source.get("source_group_id"), source.get("split")
        if not isinstance(source_id, str) or not source_id.strip() or source_id in source_ids:
            raise ValueError("Source IDs must be non-empty and unique.")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"{source_id} needs a source_group_id.")
        if split not in SPLITS:
            raise ValueError(f"{source_id} has an unsupported split.")
        source_ids.add(source_id)
        digest = _sha256(source.get("source_sha256"), f"{source_id}.source_sha256")
        if not isinstance(source.get("license"), str) or not source["license"].strip():
            raise ValueError(f"{source_id} is missing license information.")
        if source.get("usage_confirmed") is not True:
            raise ValueError(f"{source_id} has no confirmed usage rights.")
        if split == "train" and source.get("training_use_confirmed") is not True:
            raise ValueError(f"{source_id} has no confirmed training rights.")
        if digest in hashes and hashes[digest] != split:
            raise ValueError("Identical source content crosses dataset splits.")
        if group_id in groups and groups[group_id] != split:
            raise ValueError("A source group crosses dataset splits.")
        hashes[digest], groups[group_id] = split, split
        counts[split] += 1
    return {"schema_version": SCHEMA_VERSION, "source_count": len(source_ids),
            "source_groups": len(groups), "split_counts": counts, "leakage_check": "PASS"}


def assess_candidate(
    metrics: dict[str, Any],
    *,
    minimum_scenes: int = 100,
    minimum_gain_db: float = 0.05,
    max_latency_regression: float = 0.05,
    max_memory_regression: float = 0.05,
) -> dict[str, Any]:
    """Evaluate an incumbent/candidate pair on one independent held-out test set."""
    if not isinstance(metrics, dict) or metrics.get("track") not in TRACKS:
        raise ValueError(f"track must be one of {sorted(TRACKS)}.")
    if metrics.get("independent_benchmark") is not True or metrics.get("benchmark_split") != "test":
        raise ValueError("Candidate promotion requires an independent held-out test benchmark.")
    dataset = metrics.get("benchmark_dataset")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("A fixed benchmark_dataset identifier is required.")
    scenes = metrics.get("scenes_evaluated")
    if isinstance(scenes, bool) or not isinstance(scenes, int) or scenes < 0:
        raise ValueError("scenes_evaluated must be a non-negative integer.")
    scene_ids = metrics.get("scene_ids")
    if (
        not isinstance(scene_ids, list)
        or len(scene_ids) != scenes
        or any(not isinstance(scene_id, str) or not scene_id.strip() for scene_id in scene_ids)
        or len(set(scene_ids)) != len(scene_ids)
    ):
        raise ValueError("Independent benchmark scene_ids must be unique, non-empty, and match scenes_evaluated.")
    candidate, incumbent = metrics.get("candidate"), metrics.get("incumbent")
    if not isinstance(candidate, dict) or not isinstance(incumbent, dict):
        raise ValueError("Both candidate and incumbent metric objects are required.")

    names = ("psnr_db", "ssim", "lpips", "latency_ms", "peak_memory_mb")
    c = {name: _finite(candidate.get(name), f"candidate.{name}", 0.0) for name in names}
    b = {name: _finite(incumbent.get(name), f"incumbent.{name}", 0.0) for name in names}
    if not (0 <= c["ssim"] <= 1 and 0 <= b["ssim"] <= 1):
        raise ValueError("SSIM values must be in [0, 1].")
    if min(c["latency_ms"], b["latency_ms"], c["peak_memory_mb"], b["peak_memory_mb"]) <= 0:
        raise ValueError("Latency and peak memory must be positive.")
    minimum_scenes = int(_finite(minimum_scenes, "minimum_scenes", 1))
    minimum_gain_db = _finite(minimum_gain_db, "minimum_gain_db", 0.0)
    max_latency_regression = _finite(max_latency_regression, "max_latency_regression", 0.0)
    max_memory_regression = _finite(max_memory_regression, "max_memory_regression", 0.0)

    deltas = {
        "psnr_gain_db": c["psnr_db"] - b["psnr_db"],
        "ssim_gain": c["ssim"] - b["ssim"],
        "lpips_improvement": b["lpips"] - c["lpips"],
        "latency_regression_fraction": c["latency_ms"] / b["latency_ms"] - 1.0,
        "memory_regression_fraction": c["peak_memory_mb"] / b["peak_memory_mb"] - 1.0,
    }
    reasons = []
    if scenes < minimum_scenes:
        reasons.append("INSUFFICIENT_INDEPENDENT_SCENES")
    if deltas["psnr_gain_db"] < minimum_gain_db:
        reasons.append("PSNR_GAIN_BELOW_THRESHOLD")
    if deltas["ssim_gain"] < 0:
        reasons.append("SSIM_REGRESSION")
    if deltas["lpips_improvement"] < 0:
        reasons.append("LPIPS_REGRESSION")
    if deltas["latency_regression_fraction"] > max_latency_regression:
        reasons.append("LATENCY_REGRESSION")
    if deltas["memory_regression_fraction"] > max_memory_regression:
        reasons.append("MEMORY_REGRESSION")
    accepted = not reasons
    return {
        "status": "RESEARCH_ACCEPTED" if accepted else "REJECTED",
        "track": metrics["track"],
        "benchmark_dataset": dataset,
        "benchmark_split": "test",
        "scenes_evaluated": scenes,
        "candidate_psnr_db": c["psnr_db"],
        "incumbent_psnr_db": b["psnr_db"],
        "production_minimum_psnr_db": PRODUCTION_MINIMUM_PSNR_DB,
        "production_ready_by_psnr": accepted and c["psnr_db"] >= PRODUCTION_MINIMUM_PSNR_DB,
        "reasons": reasons,
        **deltas,
    }


def append_experiment(
    ledger_path: str | Path, *, experiment_id: str, track: str, git_commit: str,
    dataset_fingerprint: str, config: dict[str, Any], metrics: dict[str, Any],
    gate: dict[str, Any],
) -> dict[str, Any]:
    """Append one reproducible experiment to an on-disk JSON Lines ledger."""
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id is required.")
    if track not in TRACKS or not isinstance(git_commit, str) or not git_commit.strip():
        raise ValueError("A valid track and git_commit are required.")
    if not isinstance(dataset_fingerprint, str) or len(dataset_fingerprint) != 64:
        raise ValueError("dataset_fingerprint must be a SHA-256.")
    fingerprint = _sha256(dataset_fingerprint, "dataset_fingerprint")
    if not all(isinstance(item, dict) for item in (config, metrics, gate)):
        raise ValueError("config, metrics, and gate must be JSON objects.")
    record = {
        "schema_version": SCHEMA_VERSION,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "track": track,
        "git_commit": git_commit,
        "dataset_fingerprint": fingerprint,
        "config": config,
        "metrics": metrics,
        "gate": gate,
    }
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded + "\n")
        stream.flush()
    return record


def read_experiment_ledger(ledger_path: str | Path) -> list[dict[str, Any]]:
    """Read the ledger and fail closed on malformed or unsupported records."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt experiment ledger at line {number}.") from exc
            if not isinstance(item, dict) or item.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"Unsupported experiment ledger record at line {number}.")
            records.append(item)
    return records
