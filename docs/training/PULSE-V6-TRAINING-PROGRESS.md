# PULSE DLSS V6 Astra — training progress

Last checked: 2026-12-20T16:49:52.050Z (UTC)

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


## Expanded HC512 data experiment

- Branch: `pulse-v6-expanded-hc512-4096`
- Commit: `a9207b4ce685bfd000fa39497bd5b30ae53b7601`
- Workflow: <https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50638720418>
- Latest status: **in progress** — all architecture/data/training tests and V5/V6 checkpoint verification passed; the workflow is now rebuilding the historical union and streaming new HC512 shards.
- Recipe: 20 epochs, batch size 5, free GitHub Actions CPU runner, warm-start from the verified V6 baseline checkpoint.
- Dataset audit: **passed** — 2,686 verified historical source photos + 4,096 new 512×512 HC512 source photos = **6,782 training photos**; 512 independent validation scenes; source-level train/validation overlap 0.
- New source: [Phips/lucid-cc0-v2-hc-512](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc-512), whose dataset card declares CC0-1.0. The whole archive is not added to Git; the workflow streams only enough immutable-revision shards to assemble the requested unique source-photo set.
- Source IDs and decoded-image hashes are checked to avoid historical overlap, exact duplicate images and train/validation leakage.
- Corrected the V5/V6 benchmark report paths in this workflow so the final paired comparison reads the files that the preceding evaluation steps actually produce.

This is a larger-data research experiment, not a claim that V6 is faster or better. It is separate from the primary 40-epoch historical-union run and does not change `main`.


## Detail-aware quality diagnostics development

- Branch: `pulse-v6-quality-diagnostics`
- Commit: `b00b2aea4fb1d7ae5d225c3c2bfa678122a02a74`
- Focused CI run: <https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50639740407> — **success**, 5/5 targeted tests passed and Python compilation passed.
- Full V6 suite CI: <https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50639899995> — **success**, 67 tests passed.
- Added per-scene ground-truth Sobel detail score, edge reconstruction L1, and high-frequency reconstruction L1.
- Added deterministic low/medium/high detail scene tertiles and paired V5/V6 PSNR/SSIM deltas inside each tier.
- Added CPU unit tests and a lightweight CI workflow. Focused diagnostics CI passed 5/5 tests; full V6 CI passed 67/67 tests.
- This branch changes evaluation/diagnostics only. It does not alter V6 checkpoint weights, training runs, the main branch, or production status.


## Detail-aware V6 challenger — latest development

- Branch: `pulse-v6-detail-aware-challenger`
- Commit: `d16d75f38bdb927a8e1e8b5b93cadd62228fc99c`
- Workflow: <https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50647182006>
- Latest checked state: **in progress**; job `156280345552` has started and is installing CPU PyTorch/project dependencies.
- The challenger uses the same V6 baseline warm-start, historical sources, 4,096 new HC512 training photos, 512 independent validation scenes, 20 epochs, batch size 5 and CPU runner as the expanded MSE experiment.
- Training objective: pixel MSE remains primary; additional horizontal/vertical gradient L1 weight = `0.01`, Laplacian L1 weight = `0.0015`. Hard-example replay remains ranked by per-sample MSE.
- New tests check exact MSE behavior when detail weights are zero, finite gradients for the detail-aware loss and rejection of unbounded weights. The full V6 workflow test suite will report their result.
- The expanded 20-epoch workflow had a stale post-training check expecting 40 history rows. The challenger branch fixes this to 20 and verifies the loss profile/weights. The already-running original expanded workflow is not modified, to avoid cancelling it.
- No quality gain is claimed until the candidate completes and is compared against V5 on the exact same independent 512 scene pairs. The challenger should also be compared with the MSE-only V6 run before choosing a winner.

## Current execution snapshot

- Primary historical-union run `50632653152`: still training, 4,734 photos / 512 validation scenes, 40 epochs.
- New-data control `50629517470`: still training, 2,048 photos / 512 validation scenes, 40 epochs.
- Expanded MSE run `50638720418`: still training, 6,782 photos / 512 validation scenes, 20 epochs.
- Detail-aware challenger `50647182006`: setup in progress, same expanded dataset recipe, new loss ablation.



### Challenger update — 16:00 UTC

- Run `50647182006` has passed environment setup, recipe validation, checkpoint verification and the **full V6 architecture/data/training test step**.
- The dataset rebuild step is now active; 9 workflow steps are complete. No epoch count or quality score is available yet because training has not begun.
- The three earlier CPU training runs remain active in their training steps. Their branches were not modified.


## Consolidated V6 completion branch

- Branch: `pulse-v6-completion`
- Commit: `082e10fa3780da579f119ab933e6df5bb5949a54`
- Base: `pulse-v6-roadmap-integration` (includes the reference renderer, temporal/RTX/motion adapters, multi-track pipeline and experimental runtime).
- Integrated the detail-aware spatial trainer from `pulse-v6-detail-aware-challenger`: MSE remains primary; horizontal/vertical gradient and Laplacian terms are bounded auxiliary losses. Replay remains ranked by per-sample MSE.
- Added a strict production release gate: `payload/part4/v6/pulse_v6_release_gate.py` and six focused tests. Missing evidence is a blocker; synthetic fixtures or CPU smoke runs cannot be promoted as production evidence.
- Added `docs/PULSE-V6-RELEASE-CRITERIA.md` defining spatial, temporal, RTX, Motion, renderer, Android, security and packaging exit criteria.
- Validation workflow: <https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50648053164> — **queued** at the last check. This will validate the combined code and run the new release-gate tests.
- No changes to `main`, no merge/release, and no active training branches were modified.

## Current execution snapshot

- `50632653152`: still in spatial training (4,734-photo historical union).
- `50629517470`: still in spatial training (2,048-photo new-data control).
- `50638720418`: still in spatial training (6,782-photo expanded MSE run).
- `50647182006`: historical dataset rebuild after setup/checkpoint verification/full tests.
- `50648053164`: integrated completion CI queued.

The project remains **BETA** until the release gate has real, completed model benchmarks, trained Temporal/RTX/Motion tracks, real renderer evidence and physical Android test reports.


## Roadmap integration update — V6 multi-track work

- Active development branch: [pulse-v6-roadmap-integration](https://github.com/brawlstarsssss4567-crypto/pulse-hud/tree/pulse-v6-roadmap-integration)
- Latest integration commit: \`07ec37ba7e6bd80da25b0ab37cf95b06e65cd1e8\`.
- Last full integration validation: [run 50649022767](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50649022767) — successful. It covered the V6 exporter/quality gate, Java manifest contract, Temporal and RTX CPU smoke paths, four-track CPU dispatcher, and base denoiser/FrameGen tests.
- V4/V5/V6 spatial ONNX parity: [run 50649246949](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50649246949) — successful, three export/ONNX Runtime CPU parity tests.
- Added deterministic CPU reference video generation with source-isolated train/validation/test sequences, depth, normals, albedo, backward flow and confidence masks.
- Added V6 Spatial-backed Temporal training/evaluation entry points and tests for camera/history fallback.
- Added V6-facing Neural RTX and Motion Engine adapters. Synthetic one-epoch checks are smoke tests only: RTX improvement over noisy input was about +0.000071 dB on one tile; the FrameGen experiment regressed substantially against linear blending. Neither track is approved for quality or deployment.
- Added a four-track CPU dispatcher. It runs only CPU plans and rejects a Vulkan/NNAPI plan rather than falsely reporting mobile acceleration.
- V6 Spatial model reconstruction is now supported by the ONNX exporter, strict quality gate and Java manifest contract. The gate still requires >=1,000,000 audited CC0 source photos/tiles, >=20 epochs, >=100 independent benchmark scenes, >=35 dB PSNR, >=0.05 dB improvement and no SSIM regression. The current 4,734/6,782 image experiments therefore remain research-only.
- Added experimental multi-input ONNX exporter/parity tests for Temporal, RTX Denoise and Motion. Latest workflow [run 50649537223](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50649537223) was queued at the last status check; no parity result is claimed yet.
- Current spatial runs: historical 4,734-photo run \`50632653152\` is still training; new-only control \`50629517470\` was evaluating V5 on its identical 512-scene holdout; expanded 6,782-photo run \`50638720418\` is still training. No final artifacts/PSNR/SSIM from those runs were available at the last check.

### Remaining blockers for full completion

1. Finalize all active Spatial runs and measure V5/V6 on identical held-out pairs; diagnose detail buckets before changing Vision Core weights.
2. Expand the procedural reference renderer beyond a small synthetic 2.5D fixture and capture real 3D/game-renderer buffers.
3. Train Temporal, Neural RTX and Motion on diverse, source-isolated real/synthetic corpora; beat their respective baselines on independent test sets.
4. Export/sign every track, build a true Android multi-session native runtime and integrate it with Unity/Unreal or another owned renderer.
5. Run physical Android device tests for provider availability, frame latency, FPS, memory, thermals, camera cuts, occlusions and fallback.
6. Build and verify a release APK only after every release gate passes. No changes were made to \`main\` and no production release is declared.


## First verified V6 spatial win over V5 — 512 independent scenes

- Completed 40-epoch run: [50629517470](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50629517470).
- Artifact: `pulse-v6-uhdiqa-40e-50629517470`, artifact ID `17375484319`.
- Training recipe: 2,048 unique CC0-1.0 HC512 source photos, 512 different held-out source photos, 40 epochs, batch size 5, CPU runner, warm-start from the previous V6 spatial checkpoint.
- Pair fingerprint for both V5 and V6: `ff10a92da8aa80ce17553fd835d563e8bf4abe9c9bb13118003de3883a2607b6`.

| Metric | V5 Astra | V6 | Delta |
|---|---:|---:|---:|
| Global PSNR | 26.301218 dB | **26.976028 dB** | **+0.674810 dB** |
| Mean SSIM | 0.877276 | **0.889468** | **+0.012192** |

V6 scored higher PSNR on 507 of 512 scenes and lower on 5. This is the first measured V6-over-V5 win on an independent 512-scene same-pair benchmark. It is not a production release: V6 is below the 35 dB absolute target; LPIPS, physical Android, latency-vs-V5, peak-memory-vs-V5 and renderer tests remain open. CPU inference averaged about 447 ms per scene in this evaluator, which is not an Android speed measurement.

## LPIPS evaluation added

- Added `payload/part4/v6/evaluate_pulse_v6_lpips.py`, contract tests and optional pinned dependencies.
- LPIPS contract CI: [run 50650359354](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50650359354) — successful.
- Added a manual 6,782-photo LPIPS workflow for the expanded historical union and a separate 2,048/512 workflow for the completed control run.
- The 2,048/512 workflow is now queued: [run 50650725638](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50650725638). It reconstructs the original source split and compares manifest and audit fingerprints before scoring; actual LPIPS values are not available yet.

## Completion branch and CI

- Current branch: `pulse-v6-completion`, commit `4cbe20ceb9bddc6473b6d0a91b16dea6d437ac20`.
- Full completion CI: [run 50650611066](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50650611066) — successful, including Java native manifest tests, Python foundation/Temporal/RTX/Motion smoke checks, ONNX export CPU parity, LPIPS contract tests and release-gate tests.
- The branch remains a research/release candidate. `main` was not changed and no release APK was approved.

## Latest active training status

- `50632653152`: 4,734-photo historical union, still training.
- `50638720418`: 6,782-photo expanded MSE, still training.
- `50647182006`: 6,782-photo detail-aware challenger, still training.
- `50629517470`: completed successfully; first independent 512-scene V6-over-V5 result recorded above.


## Android integrated debug package — verified success

- Workflow: [run 50651556660](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651556660).
- Job `156294047957`: **success**, 41/41 steps completed.
- Build step `Build internal Android debug package`: success.
- Package-content verification: success.
- Artifact: `PULSE-Black-Hole-5-part-internal-debug-1095`, ID `17376741730`, 29,978,715 bytes.
- Includes Parts 1–5 and V6 native manifest/runtime source. The signed V6 model package and pinned owner public key were deliberately skipped because owner-managed signing evidence is not configured; this is a debug integration package, not a production V6 release.

## Paired LPIPS run — current status

- Workflow: [run 50651556691](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651556691).
- Selected completed checkpoint: run `50629517470`, artifact `pulse-v6-uhdiqa-40e-50629517470`.
- Completed: dependencies, V5/V6 artifact retrieval, source-manifest verification, deterministic reconstruction of the original 2,048/512 split, and canonical audit fingerprint verification.
- Current step: **Evaluate paired V5/V6 LPIPS** on the exact same 512 source-photo scenes.
- Fixed incompatible PyPI torchvision wheel by installing `torchvision==0.23.0+cpu` from the official PyTorch CPU index, with `lpips==0.1.4` pinned separately.
- No LPIPS numerical result is available yet.

## Fresh completion CI

- Completion CI: [run 50651556853](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651556853) — success.
- It includes the release gate, Android-native V6 manifest contract, ONNX export/ORT parity test, LPIPS contract tests and the combined research-track smoke checks.

## Roadmap continuation — 2026-12-20 16:45 UTC

### Vision Core detail diagnostics
- Source frozen model: 40-epoch V6 run 50629517470, artifact 17375484319.
- Diagnostic workflow: https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651763446
- Exact 512 held-out CC0 source photos were reconstructed from their pinned Hugging Face revision. All shard hashes, all HR/LR image hashes, unique source IDs and zero train/validation source overlap were verified.
- Current step at last check: paired V5/V6 detail-aware evaluation. No new detail-bucket numbers have been produced yet.
- This diagnostic uses the frozen checkpoint; it does not change model weights or retrain.

### Android multi-track runtime
- Latest full integration CI: https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651930149 — SUCCESS.
- It compiles the Java V6 multi-track session manager against Android/Capacitor/ONNX API stubs, executes the V6 ABI/release contract tests, validates the Capacitor patch syntax and passes the model, Temporal, RTX, Motion and ONNX parity tests.
- This is not an Android Gradle APK build and not a physical-device test.
- The V6 models exported so far are explicitly EXPERIMENTAL_UNSIGNED; the native manager refuses to load them until signed manifests, real independent quality evidence, provider/device validation and renderer integration exist.

### 3D CPU direct-light reference renderer
- Added payload/part4/v6/pulse_v6_reference_renderer_3d.py and test_pulse_v6_reference_renderer_3d.py.
- Renderer commit: 7b330b66c8c96e66feca23b8ac35c09bfc6e3a2b.
- Test commit: d036f46fcb56b36ea1e992116a22a44262a641df.
- It ray-intersects simple 3D spheres and a textured floor, performs stochastic area-light direct lighting, and emits consistent temporal motion/depth/normals/albedo guides, FrameGen sequences, and noisy/clean HDR RTX tiles.
- The renderer is single-bounce direct-light, not a multi-bounce path tracer or production/game renderer.
- The dedicated 3D audit test is connected to the main integration CI and passed in runs 50652540691 and 50653220568. The later cross-track source identity audit also passed in the full 3-track data generation workflow 50652902004.

### Current spatial training runs (latest checked)
- 50632653152: 4,734-image historical union, still in 40-epoch training.
- 50638720418: 6,782-image expanded historical + HC512 dataset, still in 20-epoch training.
- 50629517470: completed successfully; 2,048-image / 512-scene benchmark gave V6 +0.674810 dB PSNR and +0.012192 mean SSIM over V5, with V6 PSNR higher on 507/512 scenes.
- No changes were made to main. No production release is declared.


## Paired V5/V6 LPIPS — completed successfully

- Workflow: [run 50651556691](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651556691) — success.
- Artifact: `pulse-v6-lpips-hc512-2048-50629517470-50651556691`, artifact ID `17376548514`.
- Reconstructed original 2,048/512 source split and verified the source-manifest SHA and canonical dataset audit fingerprint against the completed V6 checkpoint.
- Metric: AlexNet LPIPS 0.1.4, one deterministic 128×128 LR central crop and aligned 256×256 HR crop per source photo. Exact pair fingerprint remains `ff10a92da8aa80ce17553fd835d563e8bf4abe9c9bb13118003de3883a2607b6`.

| Metric | V5 Astra | V6 | Delta |
|---|---:|---:|---:|
| PSNR | 26.301218 dB | **26.976028 dB** | **+0.674810 dB** |
| SSIM | 0.877276 | **0.889468** | **+0.012192** |
| LPIPS | 0.202844 | **0.130321** | **−0.072522** |

V6 has better LPIPS on all 512 crops (512/512), alongside its previously verified PSNR/SSIM gains. This is a research comparison with a documented crop policy, not production release evidence. Absolute PSNR remains below 35 dB.

## Android debug APK — verified package

- Run: [50651556660](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651556660) — success, all 41 steps completed.
- Artifact: `PULSE-Black-Hole-5-part-internal-debug-1095` (ID `17376741730`), 29,978,715 bytes.
- Extracted APK SHA-256: `7f33476df42ca06b7f7926aa014e7a8c3dc0842c77b8cef88bc0cef76a7bf10b`.
- Contains ONNX Runtime native libraries for `arm64-v8a`, `armeabi-v7a`, `x86` and `x86_64`.
- This is an unsigned-model internal debug integration build. It does not contain a signed V6 ONNX model and has not been run on a physical Android device.

## Production blockers remain

The project remains **BETA / NOT PRODUCTION READY**. The first V6 model now outperforms V5 on PSNR, SSIM and the documented LPIPS crop metric, and the Android app compiles with the V6 runtime sources. Still outstanding: reach the 35 dB absolute PSNR floor; finish the 4,734-photo, 6,782-photo and detail-aware challenger runs; compare latency and peak memory; train/evaluate Temporal, Neural RTX and Motion on independent real datasets; integrate real renderer buffers; test on physical Android devices; and sign the model package and release APK with the owner-controlled key.

## Latest continuation — 2026-12-20 17:20 UTC

### V6 spatial benchmark and LPIPS evidence
- The completed 40-epoch/2,048-photo V6 experiment remains the first verified research-quality win over V5 on the exact same 512 held-out CC0 source photos:
  - PSNR: V5 26.301218 dB, V6 26.976028 dB, delta +0.674810 dB.
  - mean SSIM: V5 0.877276, V6 0.889468, delta +0.012192.
  - V6 PSNR higher on 507/512 scenes.
  - CPU runtime about 447.14 ms per scene; not a mobile/GPU measurement.
- LPIPS also completed successfully (run 50651556691, artifact 17376548514): V5 0.202844, V6 0.130321, delta −0.072522; V6 better on all 512 deterministic central crops. This is a crop-based AlexNet LPIPS result, not a full-frame perceptual evaluation.
- Detail-aware diagnosis of the exact 512 scenes: low +0.6147 dB, medium +0.6840 dB, high +0.6837 dB. Only 5 scenes regressed in PSNR and 8 in SSIM; worst PSNR case scene_0248 at −0.5879 dB.
- Detail-aware hard-example replay now changes only train-image sampling priority: MSE + 0.05 × Sobel-edge-L1 + 0.05 × high-frequency-L1. The optimized reconstruction loss remains MSE. Tests confirm zero replay weights preserve the old MSE order, and only training batches are used.

### 3D data and first multi-track experiment
- 3D data generation run 50652902004, artifact 17376563888 (pulse-v6-3d-reference-50652902004), 52.5 MB. It contains 24 source scenes (8 per split), 432 frame PNGs, 408 temporal samples and 24 noisy/clean HDR RTX tiles. Cross-track source IDs match, and there is zero train/validation/test source leakage.
- First 2-epoch CPU research training run 50653611213, artifact 17376948669 (pulse-v6-3d-track-training-50653611213):
  - Temporal: 35.009614 dB vs spatial fallback 35.009587 dB, gain only +0.000027 dB; temporal history is not yet helping meaningfully.
  - Neural RTX: 41.564602 dB vs noisy 41.564045 dB, gain +0.000557 dB; no meaningful denoising improvement yet.
  - Motion: 30.846214 dB vs linear blend 30.537239 dB, gain +0.308975 dB; motion-region gain +0.342130 dB; mean SSIM gain +0.006058; no test triplets regressed in this tiny synthetic test.
  - These are small synthetic single-bounce direct-light CPU research signals, not production quality.
- The weak Temporal result exposed that the first 3-track run used a random small Spatial backbone. The current workflow now requires the frozen pretrained V6 Spatial best.pt from run 50629517470, strict state-dict matching, SHA-256 recording, and a frozen Spatial warm-up phase. The new warm-started Temporal run is 50654345679 and is in the Temporal training step after both artifacts and the source-isolated dataset audit succeeded.
- The full integration CI for the new Temporal warm-start test completed successfully in run 50654349589.

### Spatial runs still in progress at last check
- 50632653152: 4,734 unique photos (2,686 historical + 2,048 new), 40 epochs, CPU — still training.
- 50638720418: 6,782 unique photos (2,686 historical + 4,096 new HC512), 20 epochs, CPU — still training.
- No final artifacts for these two runs were available at the last status check.

### Android and release state
- Android debug APK is buildable (run 50651556660, artifact 17376741730, SHA-256 7f33476df42ca06b7f7926aa014e7a8c3dc0842c77b8cef88bc0cef76a7bf10b) and includes ONNX Runtime native ABIs arm64-v8a, armeabi-v7a, x86 and x86_64.
- This remains an internal unsigned-model debug APK. No signed V6 model is bundled and no physical Android device run has been completed.
- The native V6 multi-track manager compiles against API stubs and its Java tensor/release contracts pass. This is not a full Android SDK/device validation.
- main remains unchanged; no production release has been created.
