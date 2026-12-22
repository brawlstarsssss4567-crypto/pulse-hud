# PULSE V6 Special — consolidation audit

Date: 2026-12-22

## Consolidation branch

- Branch: `pulse-v6-special`
- Initial base: `pulse-v6-terra`
- Audited HEAD: `6c8584aadd6aa81c99088e6ce9d1f1da6403112b`
- `main` remains unchanged at `6ba09083331a13610080945a1763499299cae8fe`.
- No force-push or force-merge was used.

## Branches already represented by the Terra base

These branches were behind the Terra base and had no additional commits to import:

- `pulse-dlss-v6-foundation`
- `pulse-v6-completion`
- `pulse-v6-expanded-hc512-4096`
- `pulse-v6-historical-photo-union`

## Formal pull-request merges

- PR #2 `pulse-v6-training-progress` — `53a6897e6ae91789214f24b26574166476fc11a4`
- PR #6 `pulse-v6-ai-development` — `f24894eb43a6d907da6be9d08ffe0c08437ef97b`
- PR #7 `pulse-v6-35db-pursuit` — `dd3cf568d27e04b24e0abf38992ee4b53289425a`

## Conflict PRs reconciled into this branch

GitHub reported conflicts for PR #1, #3, #4 and #5 against the original Terra base. Their relevant changes were reconciled file-by-file into `pulse-v6-special`; the PRs themselves were not force-merged and are not represented as GitHub merge commits.

- PR #1 — quality diagnostics: per-scene detail diagnostics, deterministic detail buckets, detail comparison, replay signals, tests and a dedicated CI workflow.
- PR #3 — detail-aware challenger: bounded edge/Laplacian reconstruction-loss experiment and its tests. The reconstruction objective remains MSE-primary in the separate replay-priority path.
- PR #4 — independent evaluation: independent-test workflow, checkpoint comparison tool, preparation tool, 35 dB execution plan, pinned HC512 revision support and second-cycle challenger warm-start workflow.
- PR #5 — roadmap integration: 3D reference workflows/renderer and audits, motion and track exporters, signed multi-track Android contract/runtime, Java tests, native runtime stubs, installer/Capacitor bridge wiring, source-audit fields, generic export/quality-gate tests and the combined roadmap CI.

A few source-branch hunks were intentionally not copied verbatim because the target already contains a stricter or newer V6 implementation. In particular, PR #5's two-line Android check for the literal sample unit `LUCID_SOURCE_PHOTO` was not applied: the dedicated V6 ONNX exporter and its tests use the canonical `SOURCE_PHOTO` unit, which is enforced by the target's V6-specific contract and export evidence. Copying the stale literal check would reject the current V6 manifest. The source branch's `new_revision` support was already present in the target as `new_revision`/ `--new-revision`.

## Validation recorded

GitHub Actions run [51088494038](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/51088494038), on the audited HEAD above, completed successfully. All 19 main validation steps passed, including:

- Python compilation and V6 architecture/contract tests.
- Spatial/temporal CPU smoke tests, RTX training/evaluation smoke tests and 3D renderer tests.
- Source/quality/export/LPIPS/release-gate tests.
- Java manifest/engine/track contract tests.
- Native Android runtime stub compilation and installer JavaScript syntax check.

The separate quality diagnostics workflow also passed in runs [51086470826](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/51086470826) and [51085655065](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/51085655065).

## Remaining release blockers

CI success proves that the checked source and CPU test paths are coherent; it does not prove a production-trained model or mobile acceleration.

- The second 20-epoch detail-aware training workflow is configured to warm-start from verified run `50647182006`, but was not run as part of this consolidation.
- No new production checkpoint or signed ONNX package was produced by this work.
- The 35 dB / V5-comparison / LPIPS production criteria still require full real held-out benchmark evidence; synthetic smoke metrics do not satisfy them.
- Physical Android device, thermal/memory stability, Vulkan/NNAPI provider behavior and end-to-end renderer-buffer integration remain unverified.

Do not promote this branch to `main` or label PULSE V6 production-ready until those evidence gates are met.
