# PULSE DLSS V6 Astra — 40-Epoch Expanded-Data Training

## Data
- **Training:** 2,048 distinct source photographs from the official UHD-IQA train split.
- **Validation:** 512 distinct source photographs from the official UHD-IQA validation/test splits.
- **Leakage control:** all 136 source IDs from the earlier LUCID validation benchmark are excluded; the UHD-IQA manifest records every source ID, split, source URL and SHA-256 digest.
- **Licence:** CC0-1.0 according to the University of Konstanz dataset page.
- **Source:** https://database.mmsp-kn.de/uhd-iqa-benchmark-database.html

## Training
- 40 epochs, batch size 5, AdamW, PSNR-aligned MSE objective, EMA and train-only hard-example replay.
- Compatible previous V6 weights are used as a warm start; the optimizer, scheduler, sampler and RNG state start fresh for the new corpus.
- All 512 validation scenes are evaluated through EMA every two epochs, and always at the final epoch.
- Training state is checkpointed every epoch, so the run can be resumed exactly without changing the completed training recipe.

## V5 comparison
The previous V5 checkpoint and new V6 checkpoint are evaluated on the same 512 exact HR/LR pairs. The comparator checks the ordered scene list and byte-level pair fingerprint before reporting PSNR, SSIM, per-scene wins/losses and MSE ratio.

## Claims
A larger dataset and longer schedule do not guarantee superiority. No quality gain, 35 dB target, mobile speedup or production readiness is claimed until the independent benchmark and runtime checks prove it.
