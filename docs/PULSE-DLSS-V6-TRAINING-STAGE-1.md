# PULSE DLSS V6 Astra — Training Stage 1

## Why this is a separate model
V6 does not relabel V5 weights. It has a new spatial architecture and architecture version 6:
- **Polyphase feature lifting** exposes the four LR sub-pixel phases before reconstruction.
- **Window self-attention** models local relationships with learned relative-position bias.
- **Gated spatial mixing** combines local depthwise spatial filters and multiplicative channel interactions.
- **Multi-scale pyramid fusion** combines fine, half-, quarter- and global-context features.
- **Dual residual reconstruction** predicts RGB correction and a separate detail correction, modulated by a learned confidence map.
- The external Android x2 RGB tensor ABI is retained for compatibility, but no production mobile renderer is implemented by this training milestone.

## First training recipe
- Data: pinned LUCID CC0-1.0 training tiles, source provenance and immutable ingestion manifest.
- Default CPU budget: five training shards, up to 256 source tiles, ten epochs.
- Validation: LUCID val-512 paired x2 scenes, held out from training.
- Training: AdamW, MSE/PSNR-aligned objective, EMA selection and train-only prioritized hard-example replay after warm-up.
- Checkpoints: \`best.pt\` plus a resumable state containing model, EMA, optimizer, scheduler, sampler and RNG state.
- Benchmark: all paired HR/LR scenes, byte fingerprint, PSNR, SSIM, per-scene regressions and inference time.
- V5 baseline: a pinned V5 Astra checkpoint from the previous ten-epoch CPU run is re-evaluated on the exact same HR/LR files as V6 before comparison.

## Acceptance discipline
- The workflow fails closed if V5 and V6 do not share identical benchmark pair fingerprints and scene ordering.
- A positive PSNR delta is reported as a measured result; no improvement is assumed in advance.
- A benchmark gain on this image dataset does not establish temporal, video, ray-tracing, mobile, game-FPS or production readiness.
- 35 dB remains a separate production target, not a result implied by the architecture.

## Track status
Stage 1 trains only the still-image **Vision Core**. Temporal reconstruction, Frame Generation and RTX Neural denoising require separate aligned sequence/G-buffer datasets and dedicated trainers. No weights for those tracks are claimed.
