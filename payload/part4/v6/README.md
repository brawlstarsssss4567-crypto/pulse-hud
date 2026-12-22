# PULSE DLSS V6 Astra — foundation and research tracks

## Implemented foundation
- Modular V6 architecture specification and dependency graph.
- Versioned runtime/frame contracts, model-package schema, TypeScript bridge interfaces and CPU CI checks.
- Safe provider selection, memory/thermal admission, temporal-history reset, training-split and benchmark promotion rules.

## Vision Core — spatial x2
- `pulse_v6_spatial_model.py`: phase-aware polyphase stem, learned relative-position window attention, gated spatial mixer, multi-scale pyramid and dual residual reconstruction head.
- `train_pulse_v6_spatial.py`: audited image input, EMA selection, compatible checkpoint warm-start, exact resume checkpoints, configurable validation cadence and train-only hard-example replay.
- The reconstruction objective remains MSE-primary. A controlled detail-aware research profile adds small gradient and Laplacian terms (weights 0.01 and 0.0015); the replay sampler additionally uses bounded per-sample Sobel-edge and high-frequency errors to prioritize difficult training photos.
- `evaluate_pulse_v6.py`: exact paired x2 PSNR/SSIM evaluation plus per-scene detail diagnostics.
- `compare_pulse_v5_v6.py`: V5/V6 comparison that rejects different ordered image pairs or content fingerprints and reports detail-tier results.

## Current historical-union refinement recipe
The manually dispatched workflow uses a verified V6 challenger checkpoint from run `50647182006` as its warm start, then performs a second 20-epoch CPU training cycle. It rebuilds the historical V3–V6 photo union with 4,096 new CC0-1.0 HC512 source photos, reserves 512 independent HC512 source photos for validation, uses batch size 5 and validates the full holdout every two epochs. The HC512 immutable revision is recorded in the source manifest; `--new-revision` can pin an exact commit when reproducing a prior split.

This is a research training workflow, not a production release. The resulting checkpoint must still pass the strict V6 export evidence contract, same-scene V5 PSNR/SSIM comparison, paired LPIPS comparison and Android package checks. The workflow does not claim that a 35 dB target or a mobile performance target has already been achieved.

## Dataset and audit
Historical source photos are tracked by original source-photo ID and content hashes. The audit rejects source leakage and verifies both train and validation files. The separate `prepare_uhd_iqa_dataset.py` path remains available as an alternative dataset experiment; it is not the active historical-union workflow described above.

## Temporal Core
- Temporal training now requires a strict, compatible pretrained V6 spatial checkpoint.
- The spatial backbone is frozen during temporal warm-up by default and its checkpoint SHA-256, architecture and freeze state are recorded.
- Temporal evaluation remains experimental and separate from the spatial export gate.

## RTX Neural, Motion and 3D reference tracks
These tracks have their own data preparation, training, diagnostics and CPU validation. They are not yet evidence of end-to-end rendering integration or device acceleration. The Android multi-track runtime bridge is wired into the Part 4 installer, but the model tracks still need signed assets and physical-device validation.

## Quality diagnostics and promotion
- Per-scene target-detail score (mean Sobel gradient magnitude), edge reconstruction error and high-frequency reconstruction error are recorded.
- Scenes are split into deterministic, near-equal low/medium/high detail tertiles based on ground-truth HR detail.
- Replay priority combines per-sample MSE with bounded edge and high-frequency errors; this only changes which TRAIN samples are revisited.
- Diagnostic improvements are not proof of perceptual superiority. Promotion still depends on frozen paired quality benchmarks, LPIPS, latency, memory, renderer integration and physical Android checks.
