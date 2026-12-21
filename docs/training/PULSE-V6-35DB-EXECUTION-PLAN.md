# PULSE V6 — 35 dB execution record

Date: 2026-12-21

## Evidence before the current fine-tuning cycle

The best fully evaluated V6 spatial checkpoint is the detail-aware challenger from run 50647182006.

- Checkpoint SHA-256: `0dbf58463a50c2d3a3a3666e942d1e7fb83750b51c60a4c8b048eb717a61e2f6`
- Paired evaluation: 512 identical HR/LR x2 scenes
- V6 global PSNR: 27.783314 dB
- V5 global PSNR on the same scenes: 27.041698 dB
- Paired gain over V5: +0.741616 dB
- V6 mean SSIM: 0.894618
- Training data: 6,782 unique source photos; validation: 512 source-disjoint scenes
- Dataset audit reported zero exact train/validation content overlap and zero source-ID overlap.

The training-time best EMA validation PSNR was 27.319990 dB. This differs from the saved-image paired evaluator's 27.783314 dB because they use separate validation/inference paths; the paired evaluator is the comparable x2 benchmark result. The 512-scene set has been used for checkpoint selection and is not an independent final test.

## Training-curve diagnosis

Detail-aware cycle validation values:

| Epoch | EMA validation PSNR (dB) |
|---:|---:|
| 2 | 26.863475 |
| 4 | 27.054082 |
| 6 | 27.155391 |
| 8 | 27.216425 |
| 10 | 27.257106 |
| 12 | 27.284569 |
| 14 | 27.300454 |
| 16 | 27.311543 |
| 18 | 27.316238 |
| 20 | 27.319990 |

The gain between validation epochs 16 and 20 (the last two validation intervals) was approximately 0.00845 dB; the curve is strongly flattening, but not completely flat. Do not repeat this loss recipe by default. A future candidate should test a short low-learning-rate MSE-only fine-tuning cycle and should be accepted only if it improves the independent test set.

## Current execution

- Fine-tuning run: [50733441654](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50733441654)
- Fine-tuning branch: `pulse-v6-detail-aware-challenger`
- The run warm-starts from the checkpoint above on the expanded, source-audited 6,782-photo corpus. Optimizer and schedule are reset because this is a best-weight fine-tune, not an optimizer-state resume.
- Paired and independent evaluation workflow: [50734784244](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50734784244)
- Evaluation branch: `pulse-v6-independent-test`

The evaluation workflow waits for the fine-tuning run, then:
1. Reconstructs the exact training/validation split from the pinned HC512 dataset revision and checks its SHA-256 audit against the training run.
2. Evaluates the previous and new V6 checkpoints on byte-identical validation pairs.
3. Builds a separate 512-scene test set using source IDs excluded from both frozen training and validation manifests.
4. Evaluates V5, previous V6 and new V6 on the independent test pairs.
5. Saves per-image metrics, pair hashes, model hashes and the comparison summary.

## Integrity rules

- Do not change `main` as part of this research cycle.
- Do not treat validation PSNR as final independent-test PSNR.
- Never select a checkpoint based on the independent test result.
- Do not claim 35 dB without a reproducible 35 dB benchmark result.
- All training and evaluation runs use free CPU GitHub Actions; no paid GPU or cloud resources are requested.
