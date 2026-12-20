# PULSE DLSS v5.3 — Unified Architecture

Status: research architecture specification. This document does not claim that v5 has been trained or benchmarked.

## Goal

Unify the strongest reusable ideas from PULSE x2 v1-v4 into one trainable x2 reconstruction model while preserving the mobile RGB ABI (NCHW RGB 64x64 -> RGB 128x128). Do not average incompatible checkpoints or combine weights from different tensor layouts. Reuse compatible architectural principles, initialize a new v5 checkpoint, and train it from scratch or by an explicitly tested warm-start.

## Evidence baseline

The current v4 CPU smoke run used 8,192 training tiles and 2 epochs, and was evaluated on the same 136 LUCID validation scenes as v3:
- v3: 29.10656 dB PSNR, 0.908313 mean SSIM.
- v4: 29.10282 dB PSNR, 0.908226 mean SSIM.
- v4 was slightly below v3 on this run. This is not sufficient evidence to declare either architecture universally better; repeat controlled seeds before promotion.
- The current run is a smoke-scale experiment, not production-scale training. It does not meet the 1,000,000-tile / 20-epoch quality-gate requirement and is far below the 35 dB production target.

## Unified v5 design

1. **Stable reconstruction base** — bicubic x2 baseline plus a bounded learned residual. Keep the residual head zero-initialized so an untrained model exactly reproduces the baseline.
2. **Frequency/detail stem** — RGB plus fixed Sobel X, Sobel Y and Laplacian cues. Preserve the external 3-channel input ABI.
3. **Local feature learning** — residual-dense blocks with local feature fusion, with configurable width/depth and gradient checkpointing.
4. **Multi-receptive-field context** — depthwise dilated branches to capture fine, medium and wider spatial patterns at low parameter cost.
5. **Pyramid context** — half-resolution, quarter-resolution and global pooled context fused with full-resolution local features.
6. **Adaptive feature selection** — identity-initialized channel attention and a learned fusion gate. The gate must be bounded and initialized to neutral behavior.
7. **Adaptive stage fusion** — learn per-location weights over early, middle and deep feature stages instead of assuming every stage contributes equally everywhere.  
8. **Pooled global attention** — four-head self-attention over a compact 8×8 token grid, then upsampled into the feature trunk. This captures non-local structure without full-resolution quadratic attention.  
9. **Spatial + channel recalibration** — identity-initialized masks decide where and in which feature channels to preserve or emphasize information.  
10. **Progressive reconstruction** — PixelShuffle x2 followed by a compact refinement head and bounded residual output.

The v5 implementation should avoid duplicating entire v1-v4 networks in an inference ensemble. A single compact network is preferred for mobile deployment. The v5.3 research candidate now includes adaptive stage selection, pooled global attention and spatial attention in addition to the v5 frequency/detail and pyramid paths. Teacher/ensemble distillation may be tested offline later, but it must not increase the shipped runtime footprint unless quality and latency measurements justify it.

## Training and evaluation protocol

- Keep the independent LUCID scene split and benchmark preprocessing fixed.
- Run at least three controlled seeds for v3, v4 and v5 where compute permits; keep data, tile count, epochs, batch size, degradation profile, optimizer and loss identical.
- Record global PSNR, mean SSIM, per-scene PSNR delta, p10 scene delta, regression fraction, model parameters, ONNX size, CPU/mobile latency and peak memory.
- Keep PSNR-oriented loss as the benchmark baseline. Treat detail/edge loss and mixed degradations as separate ablations, not silently changed defaults.
- Use train-only active learning. Never use validation or test tiles for replay sampling or gradient updates.
- Promote v5 only if it improves the incumbent on the same frozen independent benchmark without unacceptable SSIM, per-scene, latency or memory regressions.
- A 35 dB absolute target and the project's +10 dB-over-bicubic stretch target remain measured goals, not assumed outcomes.

## Track separation and shared control plane

- **DLSS-style SR:** RGB low-resolution input to high-resolution RGB output.
- **RTX Neural:** paired noisy/clean linear-HDR radiance with aligned depth, normal and albedo guides; separate model and dataset audit.
- **Frame Generation:** motion-aware frame synthesis; separate model and temporal benchmark.
- **PULSE AI control plane:** common dataset provenance, experiment ledger, checkpoint metadata, quality gates and device capability routing.

## Compatibility and safety

- Keep the existing mobile input/output tensor contract stable.
- Bump the architecture version to 5 only when the implementation and checkpoint metadata are updated together.
- Reject incompatible v4 checkpoints by default. Any v4 warm-start must use an explicit, tested key mapping and report loaded, skipped and newly initialized tensors.
- Keep v4 checkpoints and artifacts immutable for reproducible comparison.
- Do not claim Android/Vulkan integration, mobile speed, or production quality from an ONNX export or CPU training run alone.

## Definition of done

1. v5.3 model implementation and unit tests pass.
2. Identity initialization and input/output shape tests pass.
3. Export and ONNX Runtime parity pass.
4. Training smoke run completes and writes complete provenance metadata.
5. Same-split independent benchmark compares v3, v4 and v5.
6. Promotion gate makes a reproducible accept/reject decision.
