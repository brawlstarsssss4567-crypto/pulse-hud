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

## Small-footprint operation

The controller uses only Python's standard library. The ledger is local JSONL and can be uploaded as one small CI artifact. It does not download the 158 GB corpus, duplicate image data, start cloud GPUs, or require paid services.

## Current implementation scope

The recursive_learning module provides deterministic train-only active-sample ranking, provenance/split-leakage validation, independent candidate-vs-incumbent evaluation, and experiment records. Trainer integration is staged separately so existing SR v3 and FrameGen v2 runs are not disrupted by the first control-plane commit.
