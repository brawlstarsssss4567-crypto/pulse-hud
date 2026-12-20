# PULSE DLSS V6 Astra — Foundation and First Trainable Track

## Implemented foundation
- Modular system specification and machine-readable 17-module dependency graph.
- Versioned runtime/frame contracts, model package schema, TypeScript bridge interfaces and CPU CI checks.
- Safe provider selection, memory/thermal admission, temporal-history reset, training-split and benchmark promotion rules.

## V6 Vision Core — first trainable implementation
- \`pulse_v6_spatial_model.py\`: phase-aware polyphase stem, learned relative-position window attention, gated spatial mixer, multi-scale pyramid and dual residual reconstruction head.
- \`train_pulse_v6_spatial.py\`: audited LUCID data input, train-only hard-example replay, EMA selection, resumable checkpoints and CPU/CUDA-compatible execution.
- \`evaluate_pulse_v6.py\`: exact paired x2 PSNR/SSIM evaluation.
- \`compare_pulse_v5_v6.py\`: V5/V6 comparison that rejects different ordered image pairs or content fingerprints.
- \`test_pulse_v6_training.py\`: model shape, odd-size, gradient, training-smoke and comparator tests.

## Start the first V6 training run
The dedicated GitHub Actions workflow uses free CPU runners, a bounded CC0 dataset sample and the pinned V5 checkpoint reference:
- default five LUCID training shards, up to 256 training tiles and ten epochs;
- all paired held-out validation scenes;
- V5 is re-evaluated on exactly the same HR/LR scene pairs as V6;
- the trained V6 checkpoint, metrics and comparison report are uploaded as one workflow artifact.

No paid GPU runner, full 158 GB LUCID download or user laptop is required.

## Honest scope
The first training run trains **Vision Core / spatial x2 only**. Temporal Core, RTX Neural and Motion Engine remain separate tracks because they require source-isolated videos, aligned depth/motion/normal/albedo buffers, or paired noisy/clean HDR render data. They are not represented as trained by the spatial run. V6 is not ready for deployment until model quality, latency, memory, mobile runtime, renderer integration and device checks pass.
