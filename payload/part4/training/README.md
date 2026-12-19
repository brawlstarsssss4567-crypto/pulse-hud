# PULSE Reconstruction training

This directory contains a reproducible training pipeline for the original PULSE x2 RGB reconstruction model. It does not contain pretrained weights until a real training run has completed. The current network is a compact single-image super-resolution model, not a complete DLSS replacement.

## Data sources and rights

See DATA_SOURCES.md for the reviewed source shortlist and licence notes. The default pipeline uses Phips/lucid-cc0-v2 (CC0-1.0) for training and Phips/lucid-val-512 (CC0-1.0) for paired, held-out evaluation. The downloader reads dataset cards, requires CC0 metadata, pins both datasets to immutable Hub revisions, records downloaded shard hashes, and keeps raw media outside Git.

The LUCID validation card reports source-level separation from its training stages. The audit records this as an upstream dataset-card assertion; it does not pretend to independently reconstruct original-photo IDs. Exact byte-level train/validation overlap and HR/x2 pairing are checked locally.

## Prepare a bounded pilot dataset

    python3 -m venv .venv
    . .venv/bin/activate
    pip install -r requirements.txt
    python prepare_lucid_dataset.py --output /absolute/path/to/pulse-lucid --train-shards 1 --max-train-images 2048

The downloader checks CC0-1.0 on both dataset cards, pins exact revisions, verifies every validation HR image has an exact 2:1 x2 counterpart, excludes and records unpaired extra LR files, and checks exact dimensions, and writes lucid_ingestion.json plus ATTRIBUTION.txt.

For all images in selected training shards, pass --max-train-images 0. To select the full 146-shard LUCID v2 corpus, pass --train-shards 146 --max-train-images 0; this requires roughly 158 GB plus cache and working space. Do not attempt the full corpus on a small CI runner.

## Train PULSE x2

    python train_pulse_sr.py --data /absolute/path/to/pulse-lucid --output artifacts --epochs 40 --batch-size 8 --dataset-provenance "Phips/lucid-cc0-v2 CC0-1.0; Phips/lucid-val-512 CC0-1.0; immutable revisions and source provenance retained."

The trainer generates 64x64 LR inputs from 128x128 HR patches. Training degradation augmentation mixes bicubic, bilinear and area downsampling with mild blur, quantization and noise. Validation remains deterministic bicubic. Image caps are available for pilots; zero means use the complete audited split. Metrics are weighted by pixel/sample count rather than averaging batch averages.

## Independent paired evaluation

    python evaluate_paired_sr.py --checkpoint artifacts/best.pt --hr-dir /absolute/path/to/pulse-lucid/val --lr-dir /absolute/path/to/pulse-lucid/benchmark/x2 --dataset-provenance "Phips/lucid-val-512; CC0-1.0; immutable validation revision recorded in lucid_ingestion.json." --output artifacts/lucid_val_metrics.json

The evaluator requires matching relative filenames and exact x2 dimensions. It reports PULSE and bicubic PSNR and SSIM globally and per image. The signing gate requires at least 1,000,000 training images, 20 epochs, at least 100 held-out images, a PSNR gain of at least 0.05 dB and no SSIM regression. CPU smoke pilots are deliberately ineligible for signing. The current exported network is x2 only; x4 inputs must not be reported as supported.

## Export and sign

    python export_model.py --checkpoint artifacts/best.pt --metrics artifacts/training_metrics.json --benchmark-metrics artifacts/lucid_val_metrics.json --output artifacts/model --version 0.1.0
    python sign_model.py --model-dir artifacts/model --generate-key

Export requires the independent paired benchmark. The model must beat bicubic by at least 0.05 dB on at least 100 held-out images before it can be signed or loaded by Android. A below-baseline model is still reported but cannot be packaged. Export runs ONNX validation and CPU ONNX Runtime parity checks. Keep the private signing key outside the repository and Android assets. The signing key must be retained securely by the project owner; never upload it as a workflow artifact or commit it to Git.

## Model limits and release gate

- Architecture: six residual blocks, bicubic base plus learned detail residual.
- ABI: NCHW RGB float32, 64x64 input, 128x128 output, x2.
- Training data are natural-image tiles. They do not by themselves establish game-specific reconstruction quality.
- This is spatial super-resolution only. It does not implement full DLSS, temporal reconstruction, optical flow, frame generation, Vulkan rendering or ray tracing.
- The ONNX Runtime Java runner can execute a 64x64 tile. It is not automatically connected to arbitrary third-party game renderers.
- Do not claim successful production training until a real checkpoint, dataset audit, independent benchmark metrics, ONNX parity, signed model package and target-device performance/thermal tests all exist.
