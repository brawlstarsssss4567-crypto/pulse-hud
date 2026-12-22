# PULSE DLSS V6 Astra — Foundation and First Trainable Track

## Implemented foundation
- Modular system specification and machine-readable 17-module dependency graph.
- Versioned runtime/frame contracts, model package schema, TypeScript bridge interfaces and CPU CI checks.
- Safe provider selection, memory/thermal admission, temporal-history reset, training-split and benchmark promotion rules.

## V6 Vision Core — trainable implementation
- \`pulse_v6_spatial_model.py\`: phase-aware polyphase stem, learned relative-position window attention, gated spatial mixer, multi-scale pyramid and dual residual reconstruction head.
- \`train_pulse_v6_spatial.py\`: audited image input, train-only hard-example replay, EMA selection, warm-start from compatible V6 weights, exact resume checkpoints and configurable validation cadence.
- \`prepare_uhd_iqa_dataset.py\`: fetches 2,048 distinct CC0 UHD-IQA training photos and 512 source-disjoint validation/test photos via HTTP range requests; it excludes the previous 136-scene LUCID holdout.
- \`evaluate_pulse_v6.py\`: exact paired x2 PSNR/SSIM evaluation.
- \`compare_pulse_v5_v6.py\`: V5/V6 comparison that rejects different ordered image pairs or content fingerprints.

## Current large-run recipe
- 40 epochs.
- 2,048 unique source photographs from UHD-IQA's official training split.
- 512 distinct photos from its validation/test splits.
- Batch size 5.
- Full 512-scene EMA validation every two epochs; final epoch always validated.
- Warm-starts from the previous V6 checkpoint, but resets optimizer, schedule and sampler for the new source corpus.
- Re-evaluates the pinned V5 checkpoint on the exact same 512 HR/LR pairs before comparing.

UHD-IQA's images are declared CC0-1.0 by the University of Konstanz. The dataset contains 6,073 authentic 4K photographs with separate train, validation and test partitions. The previous 136-scene holdout is explicitly excluded from the new 512-scene benchmark. See the [official dataset page](https://database.mmsp-kn.de/uhd-iqa-benchmark-database.html).

The data-preparation script uses HTTP byte ranges to read only selected ZIP members. If the hosting server does not support byte ranges or the source IDs cannot be mapped without ambiguity, preparation fails closed rather than downloading the whole 10.7 GB archive or silently reusing scenes.
 
## Honest scope
The 40-epoch run trains **Vision Core / spatial x2 only**. Temporal Core, RTX Neural and Motion Engine remain separate tracks because they require source-isolated videos, aligned depth/motion/normal/albedo buffers, or paired noisy/clean HDR render data. The spatial checkpoint is not ready for deployment until quality, latency, memory, mobile runtime, renderer integration and device checks pass.


## Detail-aware challenger experiment
A controlled research challenger keeps pixel MSE as the primary objective and adds small auxiliary horizontal/vertical gradient and Laplacian losses (weights 0.01 and 0.0015). Hard-example replay remains ranked by per-sample MSE. The run is accepted only from the same independent 512-scene V5/V6 benchmark; these auxiliary losses are an experiment, not a promised quality gain. The 20-epoch workflow's verification checks exactly 20 epoch records, preventing the former stale 40-epoch assertion from invalidating a completed run.


## V6 quality diagnostics and detail-aware replay

- The spatial evaluator records target-detail score (mean Sobel gradient magnitude), edge reconstruction error and high-frequency reconstruction error for each scene.
- Scenes are split into deterministic, near-equal low/medium/high detail tertiles based on ground-truth HR detail.
- The V5/V6 comparison reports paired PSNR and SSIM deltas for each detail tier.
- During training, the replay sampler combines per-sample MSE with bounded Sobel-edge and high-frequency errors. These extra metrics affect only which TRAIN images are revisited; the reconstruction loss remains independently configurable.
- These are diagnostic and sampling signals, not proof of perceptual superiority. Promotion still depends on frozen paired quality benchmarks, latency and mobile-runtime checks.
