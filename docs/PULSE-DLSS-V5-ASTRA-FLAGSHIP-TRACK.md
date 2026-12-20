# PULSE DLSS V5 Astra — Flagship Development Track

Status: **ACTIVE RESEARCH / WARM-START EXPERIMENT ENABLED**. This branch is isolated from `main`. No release or production-quality claim is implied.

## Why this track exists

The original V5 Astra spatial network is a distinct architecture, not merely the V5.3 unified model renamed. It combines a fixed-frequency stem, gated residual-dense groups, adaptive receptive-field selection, cross-scale context, PixelShuffle reconstruction and an auxiliary receptive-field diagnostic output.

The first controlled V4-versus-Astra result exposed a real weakness that this branch addresses rather than hiding:

| Metric | V4 incumbent | V5 Astra trained from scratch | Astra minus V4 |
|---|---:|---:|---:|
| Global PSNR | 28.80662 dB | 28.74575 dB | -0.06087 dB |
| Mean SSIM | 0.902848 | 0.902022 | -0.000825 |
| Training throughput | 8.261 samples/s | 8.319 samples/s | +0.7% |

The comparison used the same 136 held-out LUCID scenes, matching image-pair fingerprints and the same mobile x2 tile ABI. Both models saw a 256-tile, 10-epoch CPU training budget. The measured result does **not** justify promoting the scratch-trained Astra over V4 yet. The numbers are the recorded research baseline, not a production benchmark.

## First flagship upgrade: controlled V4-to-Astra warm start

Fresh Astra experiments now start from the best V4 checkpoint when it exists. This is a one-time tensor transfer, not a resume and not an ensemble:

- Source metadata must identify `PULSEReconstructionNet-x2`, architecture version 4, and the same audited train and validation content fingerprints.
- Each copied tensor must have an explicitly approved source/target mapping and an exact shape match.
- Dense-block weights are sampled evenly across the V4 depth to initialize the Astra groups.
- Compatible stem, context, refinement, upsample and output tensors are transferred when shapes match.
- New Astra-only paths are initialized neutrally where possible: group-tail convolutions as identity, group fusion as a mean of identity features, and pointwise context projections as identity.
- Optimizer, scheduler, sampler, EMA and random-number-generator state are never imported from V4.
- The report records both checkpoint hashes, the mapping list, copied parameter coverage, skipped tensors and the fact that validation data was not used for training.

The mapping is deliberately conservative. A warm start is only a hypothesis for better convergence; it is not assumed to improve PSNR. The next independent paired benchmark decides whether it helps.

## Training reliability

The model-training workflow now listens to this branch as well as the integration branch. It no longer cancels an active run for every new commit: the active run is allowed to checkpoint and finish, while GitHub Actions coalesces pending work. This prevents a sequence of small data/code commits from repeatedly terminating an expensive CPU training job.

A resumed Astra run restores its saved warm-start provenance from the checkpoint. It does not apply the V4 warm start a second time.

## Promotion protocol

Astra becomes the new incumbent only after all of the following are true:

1. Same frozen validation scenes, same pair fingerprints, same x2 tile ABI and identical evaluator protocol against the current V4 incumbent.
2. At least three controlled seeds where compute permits; record per-scene PSNR/SSIM deltas, p10, regressions and confidence intervals.
3. No quality gain is accepted by training loss alone. Report global PSNR, mean SSIM, per-scene distribution, parameter count and exported model size.
4. ONNX export parity is verified, then Android runtime latency, memory and thermal behavior are measured on physical devices before deployment.
5. The production quality, signing and compatibility gates pass independently. The 35 dB target remains unmet until the evaluator proves otherwise.

## Separate research tracks

Static-image super-resolution, temporal reconstruction, RTX denoising and frame generation remain distinct model/data tracks. Ordinary images cannot train a paired noisy/clean HDR denoiser; a static-image PSNR result cannot establish temporal stability or frame-generation quality. Those systems may share provenance, telemetry and runtime capability contracts, but their quality claims and datasets remain separate.

## Reproducibility

- Branch: `pulse-v5-astra`
- Baseline Astra checkpoint: Actions run `50624656624`, artifact `pulse-graphics-x2-50624656624`
- Baseline V4 checkpoint SHA-256: `038d756ac502beb6f8f7c0e2fa17e6abd8e60741afb7ec9e3263ec2e94a49956`
- Baseline Astra checkpoint SHA-256: `6693631c2e7f82811230d722ce6c20ceb321c0b2c21ec9012e13cdae197384b0`
- Independent benchmark scene-pair SHA-256: `0fa0eb6ed46d4fdd93f283f5d84bf7524b28a2f95c1fa2807a0c5d8fd5d05a9d`

All new gains must be tied to a new checkpoint hash and a reproducible report. No synthetic metric, estimated dB gain or unverified accelerator result may be represented as a measurement.
