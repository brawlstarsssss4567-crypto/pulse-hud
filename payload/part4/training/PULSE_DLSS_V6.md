# PULSE DLSS v6 — experimental spatial candidate

V6 is a separately versioned spatial x2 research candidate. V5 Astra remains unchanged as the incumbent reference. V6 is untrained until a real training run creates a checkpoint and a paired benchmark evaluates it. No PSNR, SSIM, FPS, latency or visual-quality gain is claimed by this commit.

## Architecture
- Image-conditioned bounded feature scale and bias from global pooled features.
- Adaptive local and dilated depthwise 3×3 paths with per-image softmax selection.
- Four-scale evidence fusion: native, half, quarter and global context.
- Confidence-gated high-resolution residual over a bicubic skip; zero-initialized detail head exactly preserves bicubic output before training.
- Capacity-retuned research configuration: 40 channels and 8 adaptive blocks (about 170k trainable parameters; still below the 200k model-budget test). The initial 32×6 pilot trailed V5 by 0.051 dB PSNR and 0.000893 mean SSIM on 136 identical scenes, so 40×8 is an explicit follow-up experiment rather than a claimed quality improvement.

The existing Android x2 tensor contract remains NCHW RGB 64×64 to RGB 128×128.

## Residual-head calibration experiment

The first 40×8 CPU run used a zero-initialized confidence head. Its initial confidence was 0.5, so the detail-head gradient was multiplied by only 0.05 (0.1 residual scale × 0.5 confidence), half the v5 residual scale. The paired 136-scene comparison measured v5 at 28.951931 dB / 0.905008 SSIM and v6 at 28.819475 dB / 0.903011 SSIM. V6 was faster to train (15.18 vs 13.21 samples/s) but had lower PSNR and SSIM on the matched test set; it remains experimental.

The next isolated hypothesis keeps the zero detail head and exact bicubic initialization, but uses `detail_residual_scale=0.15` and `confidence_bias_init=1.0`. That makes the initial confidence approximately 0.731 and the effective detail-head scale approximately 0.110, close to the v5 0.1 scale. This is intended to improve early gradient flow, not a measured quality claim. Both values are stored in `architecture_config`, restored by the exporter, and bounded by constructor validation. Older v6 checkpoint configs without those fields retain their legacy 0.1/0.0 settings.

## Training
The V6 CLI reuses the audited Astra data pipeline, curriculum, active-learning sampler, EMA, checkpointing and loss implementation while tagging checkpoint and metrics metadata as architecture version 6.

Example command:
    python payload/part4/training/train_pulse_v6.py --data ./prepared-lucid --output ./artifacts/pulse-dlss-v6 --epochs 40 --batch-size 5 --max-train-images 2048 --max-validation-images 512 --device cpu --dataset-provenance "Pinned dataset revision, licence and split description"

The sample caps mean up to 2,048 training samples and up to 512 validation images. Actual audited counts are recorded; a cap cannot create extra independent scenes. Train/validation must be source-disjoint and the independent test split is not used for tuning. CPU is the default. CUDA/AMP are optional and must be explicitly requested. No paid GPU or external API is required by this path.

## Intake vs training
Images in the Hugging Face and laptop inboxes are provenance-preserving intake only. They are not automatically merged into the audited dataset, are not paired HR/LR examples, and do not count as training.

## Evaluation and V5 comparison
Evaluate V5 and V6 on the exact same frozen HR/LR pairs. The shared evaluator accepts either supported spatial architecture, and compare_pulse_v5_v6.py rejects differences in paired-content SHA-256, provenance, ordered scene list or inference ABI. It reports PSNR, equivalent MSE ratio, SSIM and per-scene deltas.

Example:
    python payload/part4/training/evaluate_astra_spatial.py --checkpoint ./artifacts/pulse-dlss-v6/best.pt --training-metrics ./artifacts/pulse-dlss-v6/training_metrics.json --hr-dir ./benchmark/hr --lr-dir ./benchmark/lr --dataset-provenance "Exact benchmark source and licence" --output ./artifacts/pulse-dlss-v6/independent-benchmark.json
    python payload/part4/training/compare_pulse_v5_v6.py --v5 ./artifacts/v5/independent-benchmark.json --v6 ./artifacts/pulse-dlss-v6/independent-benchmark.json --output ./artifacts/pulse-dlss-v6/v5-v6-comparison.json

## Promotion gates
V6 stays experimental until it has a reproducible training run, audited/licensed source splits, at least 100 independent test scenes, no unacceptable scene/SSIM regressions versus V5, measured mobile latency/memory/thermal/power, and successful ONNX parity plus Android runtime checks. The 35 dB target is a separate absolute gate.

## Start a V6 CPU run from GitHub Actions

Open Actions → PULSE Graphics AI — model training and benchmark → Run workflow. Keep the profile at cpu_smoke and set train_v6 to true. This preserves the V5 reference run, then trains V6 and creates the paired V5/V6 report. Choose the CPU epoch and batch-size inputs conservatively; the CPU smoke profile accepts 1–10 epochs. The run uploads checkpoints, metrics and the comparison as an Actions artifact. No GPU runner or paid compute is used.
