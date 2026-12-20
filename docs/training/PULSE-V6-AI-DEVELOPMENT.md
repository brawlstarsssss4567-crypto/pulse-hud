# PULSE DLSS V6 Astra — AI development track

**Snapshot date:** 2026-12-20  
**Development branch:** `pulse-v6-ai-development`  
**Base:** `pulse-v6-completion` at `96174749ff7c8c5e8383a0d96f74a4aef3706d26`  
**Release status:** BETA — not production-ready

This branch is the dedicated continuation track for V6 model development. It is intentionally separate from `main` and from the four active spatial-training experiment branches.

## Verified baseline

- Integrated completion CI run `50648754944` passed on the base commit. Compilation, native Android manifest/engine tests, V6 contracts, Vision training tests, Temporal/renderer smoke tests, RTX smoke training/evaluation, shared denoiser and Motion tests, and release-gate tests all passed.
- The previous CI failure `50648053164` was an import-name mismatch in the RTX smoke test. The corrected branch passed in `50648754944`.
- Detail-aware quality diagnostics have a successful full-suite run: `50639899995` (67 tests).
- The existing V6 spatial model is trainable and its training/evaluation flow has warm-start, checkpoint, source-split audit, EMA selection and paired V5/V6 comparison support.
- The integrated Temporal, RTX and Motion paths are research adapters/smoke-tested components. CI success does not prove trained quality, real renderer integration, accelerator inference or production readiness.

## Active spatial experiments — do not interrupt

| Experiment | Workflow run | Recipe | Dataset | State at snapshot |
|---|---:|---|---:|---|
| Historical union | [50632653152](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50632653152) | 40 epochs, batch 5 | 4,734 train / 512 held-out | In progress |
| New-data control | [50629517470](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50629517470) | 40 epochs, batch 5 | 2,048 train / 512 held-out | In progress |
| Expanded MSE | [50638720418](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50638720418) | 20 epochs, batch 5 | 6,782 train / 512 held-out | In progress |
| Detail-aware challenger | [50647182006](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50647182006) | 20 epochs, batch 5 | 6,782 train / 512 held-out | In progress |

These runs use free CPU GitHub Actions runners and audited CC0 source-photo datasets. Do not push to their branches: their workflow concurrency settings can cancel in-progress runs. Do not start duplicate training until existing artifacts have been checked.

## Development order

1. **Close the active spatial experiments.** Retrieve all final artifacts; verify complete epoch histories, checkpoint hashes, dataset manifests and zero train/validation source overlap. Compare V5 and every V6 candidate on identical ordered 512-scene pairs. Publish PSNR, SSIM, LPIPS (where available), detail buckets, latency and memory. Select a winner only from measured evidence.
2. **Improve Vision Core from diagnostics.** Change one architectural or loss variable per experiment. Keep an MSE baseline; use the same held-out pairs and seed policy. Reject changes that regress perceptual/detail metrics or exceed the latency/memory budget.
3. **Train Temporal Core on real sequences.** Expand beyond the deterministic renderer smoke test; enforce whole-source train/validation/test splits and test camera cuts, occlusion, disocclusion, history reset and long sequences.
4. **Build the real Neural RTX data path.** Generate paired noisy/clean linear-HDR renders with aligned depth, normals and albedo from a real supported renderer (initially Blender Cycles). Audit source provenance, render settings, guide alignment and split isolation. Synthetic radiance data remains smoke-only.
5. **Train and evaluate Motion Engine.** Use source-isolated sequences and compare motion-region quality, disocclusion artifacts, frame pacing and p95 latency against linear blending.
6. **Connect runtime and Android.** Verify model manifests, stable tensor ABIs, ONNX export, provider identity, memory/thermal fallback and physical-device tests. Do not infer access to third-party game buffers from overlay permission.
7. **Promote only through the release gate.** Require independent benchmark evidence, real renderer integration, physical Android reports, verified model/APK signatures and all four trained tracks.

## Constraints

- No changes to `main`; no merge or release without explicit approval.
- No paid GPU, cloud training or external compute. Use free CPU workflows and lightweight reproducible datasets.
- Never count synthetic smoke metrics as production evidence.
- Never claim V6 is better than V5 until paired independent benchmarks show it.
- Preserve Android compatibility, versioned manifests and stable tensor interfaces.
- Keep all experiments reproducible: immutable data revisions, provenance, SHA-256 hashes, seeds and recorded recipes.

## Immediate next action

Wait for the four active spatial runs to finish, then inspect their artifacts and produce one consolidated, same-scene V5/V6 comparison report. Use that report to choose the first justified Vision Core change.
