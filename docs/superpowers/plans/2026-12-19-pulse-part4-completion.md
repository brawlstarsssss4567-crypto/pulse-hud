# PULSE Part 4 Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Complete PULSE Graphics Lab as a trained, benchmarked and securely deployed x2 reconstruction model plus honest renderer-facing temporal and RTX-like integration.

**Architecture:** Split the work into data/training, Android inference deployment, and renderer integration. Each subsystem has independent tests and a completion gate; no feature is production-ready merely because its UI or shader compiles.

**Tech Stack:** Python 3.10+, PyTorch, Hugging Face Hub, Pillow, ONNX, ONNX Runtime Android, Java, C++17, Vulkan 1.2, Unity C#, Unreal C++.

**Spec:** docs/superpowers/specs/2026-12-19-pulse-part4-design.md

## Global Constraints
- Work only on pulse-black-hole-foundation; preserve Parts 1–3.
- Never merge main, publish releases, or distribute interim APKs.
- Keep datasets, videos, model weights, private keys and large artifacts out of Git.
- No unsupported DLSS/RTX, training, hardware or FPS claims.
- Treat LUCID source separation as upstream metadata until original-photo IDs are independently verified.
- NNAPI, XNNPACK and CPU are fallbacks; NNAPI does not guarantee a dedicated NPU.

## Review Focus
- Changed Hub layouts must fail closed with a clear error.
- TAR path traversal and duplicate sample keys must be rejected.
- Missing/changed licence metadata must block ingestion.
- HR/LR mismatch or wrong scale must be rejected before training.
- A model worse than bicubic must be reported honestly.

---

### Task 1: Licensed data ingestion and audit
**Files:** create prepare_lucid_dataset.py and test_prepare_lucid_dataset.py; modify audit_dataset.py, requirements.txt and README.md.

**Interface:** prepare_lucid_dataset(output, train_shards=1, max_train_images=2048, cache_dir=None) creates train/, val/, benchmark/x2/, lucid_ingestion.json and ATTRIBUTION.txt.

- [x] Add mocked tests for pinned revisions, CC0 metadata, TAR extraction, exact x2 pairs and output safety.
- [x] Implement the downloader and immutable revision manifest.
- [x] Extend the audit to verify manifest/file consistency and record the upstream split-claim limitation.
- [x] Run the complete test suite in CI against the integrated branch (latest completed internal verification: 50491916755).

### Task 2: Training quality and reproducibility
**Files:** modify train_pulse_sr.py and README.md.

- [x] Add pilot caps and configurable data-loader workers.
- [x] Add mild multi-kernel/blur/quantization/noise training degradation; keep validation deterministic.
- [x] Weight validation metrics by pixel count.
- [x] Run a bounded CPU pilot on 128 real audited CC0 LUCID tiles and independently benchmark 136 held-out scenes through the exact Android 64x64 tile ABI. The pilot improved global bicubic PSNR by +0.01585 dB and mean SSIM by +0.000839; p10 scene deltas were −0.00898 dB PSNR and −0.000305 SSIM, with 1/136 scenes below −0.25 dB PSNR.
- [x] Add lower-tail scene-quality guardrails to the benchmark and signing gate; tests verify p10 PSNR/SSIM and the significant-regression share.

- [ ] Run real LUCID training and independent benchmark evaluation on suitable compute.

### Task 3: ONNX and Android deployment
- [ ] Verify export against the real trained checkpoint and independent metrics.
- [ ] Verify owner-held signing key workflow and canonical manifest verification.
- [ ] Run real Android tile inference on target hardware and profile latency, memory and thermal behavior.

### Task 4: Renderer integration and RTX-like features
- [x] Add an experimental neural midpoint-frame model and source-video triplet training pipeline; unit tests cover the linear-blend starting baseline and whole-source-video train/validation isolation. Model remains untrained and not Android-package eligible.
- [ ] Obtain reviewed licensed source videos and run source-isolated neural frame-generation training plus a held-out video benchmark.
- [ ] Add independent ONNX parity/export and an Android model package only after the video quality gate passes.
- [x] Define fail-closed SDK v1.3 input contracts and tests for temporal reconstruction, adjacent-frame interpolation and renderer-owned TLAS ray query (internal verification: 50491916755).
- [ ] Test frame lifetime, synchronization, resource ownership and format conversions.
- [ ] Integrate with an actual Unity/Unreal renderer and supply color/depth/normals/motion/history.
- [ ] Verify temporal reconstruction and frame interpolation quality/latency on target hardware.
- [ ] Verify ray queries only with a real renderer-owned TLAS and Vulkan runtime probes.

### Task 5: Final internal release gate
- [x] Run JS, Python, C++, shader and Android package tests on the integrated branch (50491916755).
- [x] Review the measured CPU pilot quality report and record the missing target-device latency, memory, power and thermal measurements.

- [x] Keep the branch unmerged and do not distribute an APK before the coordinated four-part release is approved (main remains unchanged; internal APK verification only).
