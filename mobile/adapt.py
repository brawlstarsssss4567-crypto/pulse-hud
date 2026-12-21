"""Adapt Terra's existing Temporal weights, keeping the transferred Vision fixed."""
from pathlib import Path
import hashlib
import json
import torch
from pulse_v6_temporal_model import PULSEV6TemporalReconstructionNet
from train_astra_temporal import run_training

if __name__ == "__main__":
    candidates = list(Path("source").rglob("terra-temporal-composed.pt"))
    if len(candidates) != 1:
        raise ValueError("Expected exactly one Terra checkpoint")
    checkpoint, = candidates
    model = PULSEV6TemporalReconstructionNet()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.spatial_model.requires_grad_(False)
    output = Path("result/temporal")
    report = run_training(Path("data/temporal"), output, model=model, epochs=5,
                          batch_size=2, patch_size=64, learning_rate=5e-5,
                          gradient_checkpointing=False, seed=616, device_name="cpu",
                          max_train_samples=1088, max_validation_samples=272)
    (output / "origin.json").write_text(json.dumps({
        "parent_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "spatial_frozen": True, "status": "UNSIGNED_RESEARCH", "seed": 616
    }, indent=2))
