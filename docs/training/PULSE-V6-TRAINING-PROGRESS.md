# PULSE DLSS V6 Astra — training progress

Last checked: 2026-12-20T14:08:52.498Z (UTC)

## Primary run: historical union + new images

<https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50632653152>

- Status: **in progress** — training step is active.
- Recipe: 40 epochs, batch size 5, CPU runner, warm-started from the previous V6 spatial checkpoint.
- Data audited before training: **2,686 unique historical source photos** plus **2,048 new HC512 photos** = **4,734 training images**.
- Held-out evaluation: **512 independent scenes**; source-photo overlap with training is zero.
- Historical coverage: V3, V4, V5 Unified, V5 Astra and V6 baseline. V4/V5 Unified and V5 Astra/V6 baseline were deduplicated because they reused earlier selections.
- At this snapshot, 11 of 19 workflow steps had completed; the training step was active. Epoch-by-epoch metrics were not yet available through the completed-run artifact.

The trainer writes `last_training_state.pt` after every completed epoch, updates `best.pt` after validation improvements, and validates every two epochs plus the final epoch. The workflow uploads the checkpoint and metrics artifact at the end of the run.

## New photos found in GitHub

Two new intake batches were found in `pulse-black-hole-foundation`:

| Batch | Image crops | Unique source-photo IDs |
|---|---:|---:|
| 13:18 UTC | 24 | 9 |
| 13:20 UTC | 24 | 10 |
| **Total** | **48** | **19** |

The manifests identify `Phips/lucid-cc0-v2`, revision `b074d1c83ce156ea4cfac762a1090d02c9b52545`, and declare CC0-1.0. All 48 file SHA-256 values are unique, but multiple crops refer to the same original photo. The 19 source IDs are **not included in the currently running dataset snapshot**; they must first be compared with the historical-union manifest and pixel hashes. Only IDs not already present should be added to a subsequent training cycle.

## Control run

A separate 40-epoch new-data-only control is also active:

<https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50629517470>

It is not the historical-union run and should not be confused with the primary model.

## Next acceptance criteria

1. Confirm all 40 epochs completed and inspect the saved checkpoint.
2. Compare V5 and V6 on the same 512 independent image pairs using PSNR and SSIM.
3. Match the 19 inbox IDs against the historical corpus; add only genuinely new source photos to the next data revision.
4. Publish the new checkpoint and measured results before making any claim that V6 is better.
