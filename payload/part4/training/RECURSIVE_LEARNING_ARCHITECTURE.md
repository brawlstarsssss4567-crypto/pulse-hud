# PULSE Recursive Learning Architecture v4

Three independent model tracks share one quality-control plane:

- **Vision / SR** — single-image x2 reconstruction.
- **Motion / FrameGen** — motion-compensated intermediate-frame synthesis.
- **RTX Neural** — learned denoising and reconstruction from paired noisy/clean renders.

A chat request cannot guarantee a fixed PSNR gain. A decibel value is measured on a defined benchmark, not assigned per prompt. All reported changes must come from the same frozen, independent test suite.

## Learning cycle

1. **Data Intelligence** — validate license/provenance, content hashes, source groups, and train/validation/test isolation. Never move a source group across splits.
2. **Active Learning** — rank only training samples using reconstruction difficulty, uncertainty, and novelty. Validation/test samples are rejected from this path.
3. **Model Evolution** — train a candidate in one of the three tracks. Keep incumbent checkpoints immutable; candidates never overwrite a production checkpoint.
4. **Quality Lab** — compare candidate and incumbent on the same independent held-out test set. Measure PSNR, SSIM, LPIPS, latency, and peak memory.
5. **Evolution Gate** — reject a candidate for insufficient gain, quality regression, device-performance regression, missing independent coverage, or split leakage.
6. **Experiment Ledger** — append commit, dataset fingerprint, seed/config, metrics, and gate decision as JSONL for reproducibility.

## Promotion rules

A candidate may be marked **RESEARCH_ACCEPTED** only with at least 100 independent test scenes, PSNR gain >= 0.05 dB, no SSIM or LPIPS regression, and latency/peak memory within 5% of the incumbent.

Production readiness by PSNR is separate and requires absolute PSNR >= 35.0 dB. This flag alone does **not** sign or package a model: the existing quality gate still enforces audited training scale, epoch count, validation coverage, provenance, Android ABI, and owner-signing requirements.

## 10 dB stretch target and reporting

The project stretch target is a **measured +10.0 dB over the same bicubic baseline** on the same frozen independent HR/LR benchmark. It is not a guaranteed gain per chat request, training launch, or epoch. PSNR is logarithmic:

- +0.01 dB corresponds to only about a 0.23% reduction in MSE.
- +1.0 dB corresponds to about a 20.6% reduction in MSE.
- +10.0 dB requires candidate MSE to be at most 10% of baseline MSE (a 90% reduction).

The paired SR evaluator writes a `db_gain_analysis` object with the measured gain, target PSNR, MSE ratio, additional reduction still required, and a gain classification. The quality gate and experiment ledger preserve the same analysis. A gain below 0.05 dB remains below the research acceptance threshold; small accepted research improvements are intermediate experiments, **not** completion of the 10 dB target.

Never change the benchmark baseline, split, color range, crop, or image weighting to manufacture a larger delta. The 10 dB target is reached only when the independent, frozen benchmark measures it with the same Android 64x64 tile ABI and the candidate also passes scene-level quality checks. Absolute 35.0 dB production readiness remains a separate requirement.

## Small-footprint operation

The controller uses only Python's standard library. The ledger is local JSONL and can be uploaded as one small CI artifact. It does not download the 158 GB corpus, duplicate image data, start cloud GPUs, or require paid services.

## Current implementation scope

The recursive_learning module provides deterministic train-only active-sample ranking, provenance/split-leakage validation, independent candidate-vs-incumbent evaluation, and experiment records. Trainer integration is staged separately so existing SR v3 and FrameGen v2 runs are not disrupted by the first control-plane commit.


## SR active-learning integration

PULSE x2 now uses a prioritized replay sampler during training. Each epoch first visits every training tile exactly once, preserving full dataset coverage. After a two-epoch warm-up, an additional 10% replay set is sampled with replacement according to an exponential moving average of per-tile training MSE. The replay pool is disabled until real training errors have been observed.

The sampler state (per-tile MSE EMA, observed mask, current epoch, and sampler configuration) is stored in the resumable training checkpoint. It is restored on an unchanged dataset. On an audited append-only dataset extension, per-tile priorities are reset because the sorted tile-to-index mapping may have changed; the model and optimizer resume state remain intact.

The trainer exports replay count, tile coverage, and active-learning state metadata. Every completed SR run also appends a record to `experiment_ledger.jsonl` with the checkpoint SHA-256, dataset audit fingerprint, configuration, and validation score. The ledger marks the result as pending independent benchmark; validation PSNR alone cannot promote a model.


## Motion-track integration

FrameGen uses the same prioritized replay control. Each epoch covers every source-isolated training triplet once, then adds a 10% replay pool weighted by a per-triplet motion-weighted MSE. Replay priorities are updated only from training frames; source-disjoint validation videos remain untouched. The sampler EMA and configuration are stored in the FrameGen resume checkpoint alongside model, optimizer and RNG state, preserving reproducibility when training is resumed.


## RTX Neural denoising track

The third track is a guide-conditioned linear-HDR reconstruction network. Its 10-channel input ABI is noisy RGB radiance + normalized view depth + signed view normals + diffuse albedo; its output is clean RGB radiance at the same 64×64 tile size. The zero-initialized residual head starts from the noisy-input identity baseline, so a candidate must demonstrate validation improvement before replacing it.

The RTX data audit requires paired low-SPP / high-SPP renders from the same scene and aligned G-buffer guides. It checks hashes, exact tile shapes, finite float32 values, rights attestations and source-group isolation across train/validation/test. Ordinary photographs, SR tiles, and unpaired game screenshots are not valid substitutes for path-traced noisy/clean references.

The RTX trainer uses prioritized replay over per-tile training MSE, stores the sampler state in resumable checkpoints, and records validation results in the experiment ledger as PENDING_INDEPENDENT_TEST. It does not open test tiles during training. This prototype is not yet integrated with the Android graphics SDK.


The RTX Neural export stage produces a fixed 64×64, 10-channel to 3-channel ONNX artifact and runs ONNX Runtime CPU parity. Its manifest remains EXPERIMENTAL_ONLY with package eligibility false. ONNX parity verifies graph execution, not visual quality, mobile speed, memory use, or independent test performance.


## RTX optimization profile and evidence hardening

The RTX trainer keeps **PSNR** (pure mean-squared error) as its default objective, preserving the existing baseline and reproducibility. An optional **detail** profile adds a weighted first-order spatial-gradient term to the MSE objective to test edge and radiance-transition preservation. The per-tile MSE signal sent to Active Learning is unchanged, so replay ranking remains based on actual training reconstruction error rather than the auxiliary detail term.

The selected loss profile and gradient weight are written into checkpoints, training metrics, and the experiment ledger. Resume rejects a changed loss configuration instead of silently mixing two optimization objectives in one run. The profile is experimental; it must be compared on the same independent scenes and must not be assumed to improve PSNR or image quality.

The shared Evolution Gate requires a unique, non-empty scene ID for every independent test scene and verifies that the ID count exactly matches the reported scene count. Repeated scene IDs can no longer inflate benchmark coverage.

## NVIDIA/CUDA training execution path

The SR trainer now applies a hardware-gated CUDA execution profile without changing the model ABI or the PSNR objective:

- Keep the 48-channel feature width, which is aligned for FP16 Tensor Core and TF32-friendly convolution dimensions.
- Use channels-last tensors, cuDNN algorithm benchmarking, TF32-enabled FP32 math, pinned host batches, non-blocking host-to-device copies, persistent DataLoader workers and bounded prefetch when CUDA is active.
- Use `torch.autocast` with automatic BF16 selection when the device reports BF16 support, otherwise FP16. FP16 uses GradScaler; BF16 does not. CPU and non-AMP runs remain FP32.
- Prefer fused AdamW on CUDA, fall back to foreach AdamW, then the portable standard implementation.
- Synchronize once at the end of each CUDA training epoch so reported samples/second includes queued GPU work; do not synchronize every iteration.
- Record AMP dtype, optimizer implementation, channels-last, TF32/cuDNN state, worker count, prefetch factor and epoch throughput in training metrics and checkpoints. Resume rejects an AMP mode/dtype change when that configuration was recorded.

These are throughput and memory-efficiency optimizations, not PSNR optimizations. Keep benchmark degradation, image range, loss, source split and independent evaluator fixed when comparing runs. Profile with Nsight Systems/PyTorch Profiler before adding a GPU-resident decoder such as NVIDIA DALI; DALI can reduce CPU image-decode bottlenecks but adds dependency and device-memory cost. TensorRT is an inference engine, not a training accelerator, so it belongs after a checkpoint passes quality validation.
