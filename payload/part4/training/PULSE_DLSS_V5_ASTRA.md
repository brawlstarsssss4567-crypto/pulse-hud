# PULSE DLSS v5 Astra

## Status and scope

PULSE DLSS v5 Astra is a dedicated spatial/temporal reconstruction research stack with a separate still-image v5 spatial network, adaptive training engine and optional motion-guided temporal branch. The v4 model and training path remain available for checkpoint compatibility. Astra does not claim to be NVIDIA DLSS and does not contain NVIDIA model weights. Its single-frame v5 model preserves the same Android x2 tensor ABI (RGB 64x64 to RGB 128x128), while using its own architecture version 5.

The v5 engine is opt-in in the local CLI:

```bash
python payload/part4/training/train_pulse_sr.py --data ./dataset --output ./artifacts --epochs 40 --dataset-provenance "Audited source and licence details" --astra
```

The repository training workflow now exercises `--astra` and uses a separate v5 cache namespace. No external GPU, paid service, or network-side training service is required by the engine itself.

## What Astra adds

### 1. Three-phase curriculum

`AstraTrainingController` makes an epoch plan deterministically from the requested epoch count:

| Phase | Progress | Degradation policy | Hard replay scale |
|---|---:|---|---:|
| Foundation | First 20% | Exact benchmark bicubic | 0 |
| Refinement | Middle 60% | Mixed only when the run requested `mixed`; otherwise benchmark | Smooth ramp from 0.25 to 0.75 |
| Consolidation | Final 20% | Exact benchmark bicubic | 0.25 |

A run requested with `--degradation-profile benchmark` never leaves benchmark degradation. A run requested with `mixed` uses the benchmark distribution first, mixed degradations in the middle, then returns to the exact benchmark distribution for consolidation. The requested profile remains part of the checkpoint contract, so resume cannot silently switch the experiment.

### 2. Curriculum-controlled hard-example replay

The existing in-memory `ActiveLearningReplaySampler` now accepts a per-epoch replay scale. Its configured replay fraction remains unchanged in checkpoint metadata; Astra supplies only a deterministic scale for the current phase. Full base-epoch coverage is preserved.

### 3. Bounded and disk-backed sampling for large corpora

For a prepared LUCID tile folder above 500,000 samples, the v5 trainer switches from in-memory Active Learning to `BoundedShuffleSampler`. It guarantees one visit per tile and uses O(shuffle-buffer-size) sampler memory instead of a full `randperm` plus per-tile priority arrays. This path is appropriate for LUCID tile folders that do not contain trusted per-tile original-source IDs; it does not invent source-image provenance.

For SQLite indexed source-image corpora, the v5 trainer uses `SQLiteAdaptiveReplaySampler` as described below. The SQLite route retains original-source IDs and licences, so it can prioritize hard source-image groups while preserving bounded RAM. The image-folder reader still holds its path list in memory; use the SQLite index for corpora large enough that path metadata itself becomes material.

### 3. Disk-backed adaptive sampling for large corpora

The former large-corpus path used bounded shuffle only because an in-memory error array for millions of tiles is too large. With `--astra --index-db`, the trainer now uses `SQLiteAdaptiveReplaySampler`:

- The immutable, audited dataset index remains read-only.
- Per-example MSE difficulty scores live in a separate SQLite file named from the index fingerprint.
- The sampler tracks a deterministic, evenly spaced subset capped at 500,000 source-image groups by default.
- Score updates are buffered and flushed in bounded batches.
- The replay candidate pool selects from the hardest 10% of observed source images, capped at 8,192 candidates.
- Every base dataset index is still visited once per epoch; extra hard-example draws are randomly interleaved without materializing a second epoch-sized index list.
- When `patches_per_image` is greater than one, difficulty is tracked by source image and replay selects a fresh virtual crop slot.
- Checkpoints verify the dataset fingerprint, sampler configuration, and that the matching difficulty database is present and at least as current as the checkpoint.

This keeps Python-side difficulty state bounded rather than allocating one score tensor per dataset item. It does **not** make image decoding or SQLite I/O free; measure throughput before increasing replay fraction.

The store is placed beside model artifacts, not inside the dataset directory. Its filename includes the index fingerprint, training sample count and patches-per-image setting, so a changed corpus or training shape gets a separate score store. Keep the matching SQLite database (and any WAL sidecar) with `last_training_state.pt` when resuming.

### 4. Validation-only experiment ranking

`rank_validation_trials` ranks tuning runs by PSNR first, then SSIM, latency, and peak memory. It applies optional latency/memory budgets. It rejects duplicate trial IDs, non-finite/out-of-range measurements, and any row whose split is not `validation`. The final independent `test` benchmark must remain untouched until model promotion.

### 5. Experimental temporal reconstruction branch

`astra_temporal_model.py` adds a separate research model, `PULSEAstraTemporalReconstructionNet`, around the dedicated v5 spatial reconstruction network. It accepts:

- Current and previous low-resolution RGB frames.
- Backward motion vectors in low-resolution pixel units (current pixel to previous-frame sampling location).
- A motion-confidence/visibility map.
- Seven optional scene-guide channels: normalized depth, view-space normal XYZ, and diffuse albedo RGB.

The model warps the previous frame, encodes current/history/motion/scene cues, and predicts a confidence-gated x2 residual. Its temporal output layer is zero-initialized, so it exactly preserves the existing spatial model until trained. Supplying no history returns the original spatial model output exactly.

This is an experimental architecture only. The existing `train_pulse_sr.py --astra` remains the v4-compatible single-frame training path. The temporal network now defaults to the new `PULSEAstraSpatialReconstructionNet` v5 spatial backbone, and the separate `train_astra_temporal.py` trains that backbone together with its temporal branch from an audited sequence dataset. It is not yet connected to a production renderer or mobile ABI and no trained temporal weights are included. Training requires a licensed sequence corpus with aligned current/previous frames, high-resolution targets, backward motion vectors, confidence/occlusion information, and (where used) matching depth/normal/albedo guides. The dedicated trainer checks source rights, file hashes, motion tensor shapes and whole-source train/validation/test separation. It applies synchronized horizontal/vertical flips to both frames, target and guide maps while transforming motion-vector signs correctly. It also supports gradient accumulation and activation checkpointing for low-VRAM training, selects fused/foreach/portable AdamW where supported, and records the effective batch and optimizer implementation in its resume contract. Do not substitute unrelated still photos or mix guide maps from different frames.

### 6. Existing accelerators remain available

Astra preserves the trainer's current supported mechanisms: CUDA AMP with BF16/FP16 selection, channels-last tensors, TF32/cuDNN settings, fused AdamW where supported, pinned-memory loading, worker prefetch, gradient accumulation, optional gradient checkpointing, EMA candidates, and deterministic Pillow bicubic validation. Their actual speed depends on the device, driver, PyTorch build, data storage, and model shape.

## Resume and compatibility

- v4 checkpoints can still be resumed with Astra **disabled**, as before.
- A run started with Astra cannot be resumed with Astra disabled, and vice versa.
- Astra checkpoints record the engine version and phase plan.
- The model's `MODEL_ARCHITECTURE_VERSION` is intentionally unchanged. This is a training-engine version, not a new inference graph or newly trained set of weights.
- An append-only streaming dataset extension gets a new index-fingerprint-specific difficulty store; the previous score store is not mixed into the new index.

## Quality and performance claims

There is no measured 20x quality improvement in this commit. “20x better” is not a well-defined image-quality metric, and PSNR is logarithmic. Astra is designed to improve training-data efficiency, search discipline, and large-corpus memory behavior. A 20x speedup or quality gain may be stated only after a same-device, same-dataset, same-validation and same-inference-path comparison proves it.

Promotion continues to require the existing independent paired benchmark and quality gate. Training loss, replay count, epoch count, and validation score do not substitute for the independent benchmark. No new model weights are produced merely by merging this code; a training run must execute and its checkpoint must be evaluated separately.

## Measuring the 20x target

Use `astra_benchmark.py` after obtaining a v4 and v5 quality report plus their training metrics:

```bash
python payload/part4/training/astra_benchmark.py \
  --v4-quality artifacts/v4/lucid_val_metrics.json \
  --v5-quality artifacts/v5/lucid_val_metrics.json \
  --v4-training artifacts/v4/training_metrics.json \
  --v5-training artifacts/v5/training_metrics.json \
  --output artifacts/astra_v4_v5_comparison.json
```

The comparator rejects reports with different benchmark provenance, ordered image lists, scene counts, inference ABI, or SHA-256 fingerprints of the exact HR/LR file bytes used in the paired evaluation. It reports separately:

- **Quality:** PSNR delta, SSIM delta, and MSE reduction factor. A 20x lower MSE requires a PSNR gain of `10 * log10(20) = 13.0103 dB`.
- **Training throughput:** samples-per-second ratio, only counted as comparable when the actual training and validation content fingerprints, device, PyTorch version, AMP settings, effective batch, worker/prefetch settings and gradient-checkpointing mode match. JSON audit-file formatting differences do not invalidate otherwise identical dataset content.

A 20x throughput result does not mean 20x better image quality, and a 20x MSE reduction does not mean 20x faster training. The JSON report keeps those claims separate.

## v5 ONNX export and Android packaging gate

The shared exporter supports both model families. It reads the architecture name, architecture version and (for v5) the exact architecture configuration from training_metrics.json, then instantiates the matching model before loading best.pt. The v5 path is not routed through the v4 class.

After a v5 run and its paired benchmark, export with the same versioned package workflow:

\`\`\`powershell
python .\payload\part4\training\export_model.py --checkpoint "D:\PULSE\astra-v5-artifacts\best.pt" --metrics "D:\PULSE\astra-v5-artifacts\training_metrics.json" --benchmark-metrics "D:\PULSE\astra-v5-artifacts\lucid_val_metrics.json" --output "D:\PULSE\astra-v5-artifacts\model" --version 1.0.0
\`\`\`

The exporter first verifies the dataset audit digest, licence/source contract, architecture identity, independent benchmark checkpoint hash and common quality gate. It then exports the selected v4/v5 model to ONNX opset 17, runs ONNX checker, compares ONNX Runtime CPU output against PyTorch, and writes the signed-manifest payload. A failed gate does not yield a package eligible for Android signing.

The Android runtime keeps the same input/output tensor shapes, so no renderer/API migration is required for the single-frame spatial model. The manifest records the v5 architecture name/version so the shipped artifact is identifiable. The runtime package still requires the existing owner-pinned signing key and all production quality thresholds; this repository change does not create a trained checkpoint or sign a model.

## Test coverage

The new tests cover deterministic phase boundaries, benchmark-profile invariance, validation-only ranking, bounded hard-example storage, replay interleaving, checkpoint restoration, dataset fingerprint protection, and invalid metric rejection. The repository workflow compiles the training modules and runs the complete training test suite.


## Standalone v5 spatial training

The v5 spatial backbone now has its own trainer; it no longer depends on the v4 trainer to produce spatial weights. It uses the same audited still-image SR dataset and x2 degradation path, with the Astra curriculum, Active Learning, EMA, AMP, gradient accumulation, optional activation checkpointing, and SQLite hard-example replay for indexed large corpora.

Start with an already prepared, audited dataset and a short CPU smoke run:

\`\`\`powershell
python .\payload\part4\training\train_astra_spatial.py --data "D:\PULSE\lucid-dataset" --output "D:\PULSE\astra-v5-artifacts" --epochs 2 --batch-size 1 --gradient-accumulation-steps 2 --num-workers 0 --device cpu --dataset-provenance "Exact reviewed dataset source and CC0 licence provenance."
\`\`\`

For a compatible CUDA PyTorch environment, add --device cuda --amp --amp-dtype auto. On a 4GB GPU, keep batch size small and use gradient accumulation and activation checkpointing. The default v5 model is channels=48, groups=4, blocks-per-group=2, growth-channels=24; these are architecture capacity settings, not evidence of quality gain.

The resulting best.pt is a v5 spatial checkpoint. training_metrics.json records its architecture configuration, dataset audit hash, device, precision, effective batch and measured samples/second. Evaluate on paired held-out HR/LR data with:

\`\`\`powershell
python .\payload\part4\training\evaluate_astra_spatial.py --checkpoint "D:\PULSE\astra-v5-artifacts\best.pt" --hr-dir "D:\PULSE\lucid-dataset\val" --lr-dir "D:\PULSE\lucid-dataset\benchmark\x2" --dataset-provenance "Exact same held-out CC0 benchmark provenance as training metrics." --output "D:\PULSE\astra-v5-artifacts\lucid_val_metrics.json"
\`\`\`

Then compare the v4 and v5 reports with astra_benchmark.py. The comparator expects distinct v4/v5 architecture names but requires identical benchmark provenance, scene list, scale factor and Android inference ABI.
