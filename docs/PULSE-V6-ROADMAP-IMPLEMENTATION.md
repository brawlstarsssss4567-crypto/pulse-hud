# PULSE DLSS V6 Astra — roadmap implementation and exit gates

Updated: 2026-12-20

This document is the acceptance checklist for the user's eight-stage completion plan. A stage is not complete because a class, shader, adapter or UI label exists. Completion requires the evidence listed below. No release or merge to main is implied by this branch.

## Current implementation snapshot

| Stage | Current engineering state | Exit evidence still required |
|---|---|---|
| 1. V6 spatial training and honest benchmark | The completed 40-epoch/2,048-photo V6 experiment beat V5 on the exact same 512 held-out scenes: 26.9760 vs 26.3012 dB PSNR (+0.6748 dB) and mean SSIM 0.88947 vs 0.87728 (+0.01219); V6 had higher PSNR on 507/512 scenes. Two further CPU experiments (4,734 and 6,782 training photos) remain in progress. | Complete those runs, compare their frozen models against the same source-isolated benchmark, then reach the separately enforced million-source-photo production gate. The 2,048-photo result is a research-scale improvement, not release readiness. |
| 2. Vision Core improvement | The frozen 512-scene detail audit completed: V6 gains over V5 are +0.6147 dB low-detail, +0.6840 dB medium-detail and +0.6837 dB high-detail. Only 5/512 scenes regressed in PSNR and 8/512 in SSIM; the worst PSNR case is scene_0248 at −0.5879 dB. A new train-only replay priority combines MSE + 0.05×Sobel edge error + 0.05×high-frequency error while leaving the optimized pixel-MSE objective unchanged. | Validate that the replay ranking is train-only, run the detail-aware candidate on a fresh independent 512-scene benchmark and show that the five local regressions improve without erasing any of the three global detail-bucket gains. No test images are added to training. |
| 3. Reference Renderer and video data | This branch now contains both the original deterministic 2.5D procedural renderer and a 3D CPU direct-light renderer. The 3D renderer ray-intersects moving/static spheres and a textured floor, performs stochastic area-light sampling, and emits source-isolated Temporal pairs, FrameGen sequences, and noisy/clean HDR RTX tiles with aligned depth/normals/albedo/motion metadata. Its audit test passed in CI run 50652540691. | Generate a substantially larger variety of 3D meshes/materials/camera/light layouts; validate vector flow against exact per-pixel reprojection (the current moving-sphere flow is approximate); add a real game/3D renderer capture path. The current CPU renderer is single-bounce direct-light, not multi-bounce path tracing and not a production game renderer. |
| 4. Temporal Core | This branch adds a V6 temporal adapter using PULSEV6SpatialNet as its spatial backbone and the existing audited Astra history-warping core. It adds a V6-specific trainer and independent test evaluator. | Run a meaningful multi-epoch sequence corpus experiment; evaluate on held-out source sequences; test camera cuts, occlusions, motion-confidence failures and long sequences. The one-epoch CPU test is only a smoke test. |
| 5. Neural RTX Core | Existing guide-conditioned HDR denoiser, 10-channel ABI, Blender Cycles paired-render generator, dataset auditor and trainer are reused as the research RTX track. | Produce a substantial rights-audited real Blender Cycles paired noisy/clean render dataset; train; evaluate on source-disjoint test scenes; export/sign; test in an integrated Vulkan renderer. The synthetic fixture only verifies the pipeline and cannot count as production training data. A procedural RGB dataset is not a substitute. |
| 6. Motion Engine | Existing motion-compensated FrameGen v2 and source-isolated triplet trainer are reused. The new reference renderer now creates testable frame sequences and a whole-source train/val/test split. A CPU PyTorch runtime executes all four tracks in a single controlled flow after manifest/capability planning. | Train on diverse licensed sequences; demonstrate improvements over linear blend on independent moving regions; quantify latency, disocclusion artefacts and frame-pacing cost. Current one-epoch fixture metrics show a substantial regression against linear blending, so the candidate must not be accepted. |
| 7. Adaptive runtime and Android integration | V6 is now recognized by the Python ONNX exporter, strict quality gate, Java signed-manifest contract and existing Android runner. The CPU PyTorch dispatcher executes all four research tracks after capability planning. | V6 Spatial ONNX parity is verified, and this branch adds multi-input ONNX export/parity paths for Temporal/RTX/Motion; connect each exported model to native Android dispatch; define buffer/fence/synchronization ABI; test NNAPI/XNNPACK/CPU on physical phones, and Vulkan only where actually supported; verify real memory/thermal fallback. No device claim before hardware testing. |
| 8. Renderer integration, tests and release | Unity/Unreal adapter and shader prototypes exist; CPU CI can validate contracts and small model/data smoke flows. | Integrate a sample renderer that supplies real color/depth/normals/albedo/motion/history buffers; run physical Android device lab; validate APK, signatures, stability, latency, memory, thermals and game compatibility. No APK/release is declared complete. |

## Newly added V6 work on this branch

- pulse_v6_temporal_model.py: V6 spatial backbone injected into the existing temporal reconstruction core.
- train_pulse_v6_temporal.py and evaluate_pulse_v6_temporal.py: V6-specific training and independent test entry points.
- pulse_v6_reference_renderer.py: reproducible synthetic 2.5D scenes and source-isolated sequences; no downloaded media or paid compute.
- pulse_v6_reference_renderer_3d.py: CPU 3D sphere/floor ray renderer with stochastic single-bounce direct light. It emits three aligned outputs: Temporal motion/G-buffer samples, Motion Engine frame sequences, and 10-channel Neural RTX noisy/clean linear-radiance tiles.
- test_pulse_v6_reference_renderer_3d.py: validates all three dataset audits, train/validation/test source isolation, frame triplets, non-identical noisy/clean HDR supervision and flow/guide tensor shapes.
- pulse_v6_pipeline.py: capability-gated orchestration plan for RTX denoising, spatial SR, temporal SR and frame generation. It reports skipped tracks and safe fallback reasons.
- pulse_v6_runtime.py: an experimental CPU PyTorch dispatcher that runs available V6 tracks after manifest and capability checks; it refuses a non-CPU plan rather than falsely reporting mobile acceleration.
- pulse_v6_runtime.py: an experimental CPU PyTorch dispatcher that executes the available track modules after manifest and capability checks; it refuses non-CPU plans rather than pretending to perform mobile accelerator inference.
- pulse_v6_rtx_model.py and pulse_v6_motion_model.py: V6-facing adapters retaining the audited Neural Denoiser and FrameGen model ABIs.
- pulse_v6_rtx_reference_dataset.py and evaluate_pulse_v6_neural_rtx.py: a deterministic CC0 synthetic smoke dataset and test-only evaluator.
- The V6 spatial exporter reconstructs `PULSEV6SpatialNet-x2` from recorded architecture metadata. `export_pulse_v6_tracks.py` exports Temporal (5 inputs), RTX Denoise (10-channel input) and Motion (two endpoint frames) with graph checks, input manifests, SHA-256 and ONNX Runtime parity. V6 production packaging requires CC0-only source-photo train/validation sets, an immutable source-split fingerprint, at least 1,000,000 unique source photos and tiles, 20 epochs, 100 independent benchmark scenes, at least 35 dB PSNR, at least +0.05 dB gain, and no SSIM regression. The current several-thousand-photo experiments intentionally fail the production scale gate.
- CI tests include renderer audits, one-epoch CPU V6 Temporal train/test smoke, one-epoch V6 Neural RTX train/test smoke on synthetic pairs, history-confidence fallback, four-track capability planning, a full four-model CPU inference smoke, and model ABI tests. The Python runtime explicitly rejects accelerator plans rather than reporting false Vulkan/NNAPI execution.

## Important scope boundaries

1. A 2D/2.5D synthetic renderer is useful for deterministic tests, but it does not validate physically correct ray tracing or a real game's motion vectors.
2. The inherited temporal and denoising/frame-generation models are research components. Their architecture/test presence is not proof of trained quality. Tiny one-epoch Temporal/RTX smoke data are only pipeline checks; measured RTX improvement over noisy input is effectively zero, and FrameGen remains worse than linear blending.
3. Android Overlay permission does not provide arbitrary third-party game render buffers. Real temporal, RTX and frame-generation paths need an integration with an owned or explicitly supported renderer.
4. CPU CI tests validate correctness and reproducibility, not target-device FPS, thermal behavior, GPU acceleration or production performance.
5. The expanded V6 workflow was configured for 20 epochs but had a 40-epoch history assertion. This branch corrects that check to 20; the already-running job is not modified.
6. Passing the CPU integration CI does not mean Android device validation is finished. This branch has Java manifest-contract checks, not a full Android SDK build, an installed APK or a physical-device lab.

## Completion rule

The project remains in development until all eight stages have their required evidence. If a candidate fails PSNR/SSIM/detail, motion-region quality, latency, memory, renderer or device checks, it is not promoted merely to reach a release milestone.

## New 3D reference data pipeline — CI verified

- Renderer: `payload/part4/v6/pulse_v6_reference_renderer_3d.py`.
- Audit tests: `payload/part4/v6/test_pulse_v6_reference_renderer_3d.py`.
- Renderer commit: `7b330b66c8c96e66feca23b8ac35c09bfc6e3a2b`.
- Test commit: `d036f46fcb56b36ea1e992116a22a44262a641df`.
- CI run: [50652540691](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50652540691) — success, all 27 workflow steps completed.
- The smoke fixture produced 51 Temporal samples, 18 FrameGen frames in each split, 1 RTX tile in each split, and verified zero source-group leakage.
- The renderer uses simple ray/sphere intersections, a textured floor and stochastic area-light samples for single-bounce direct illumination. It is not a multi-bounce path tracer; its flow for the moving sphere is approximate and must be validated against exact reprojection before training for high-fidelity motion.
- The cross-track 3D dataset audit passed in CI run [50652849570](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50652849570): same source IDs across Temporal/FrameGen/RTX, whole-source train/validation/test isolation, audited frame triplets and non-identical noisy/clean HDR pairs.
- A larger dataset-generation workflow and meaningful multi-epoch track training are still required. The smoke fixture does not establish model quality.

## Detail-aware replay and scalable 3D corpus generation

- Frozen V5/V6 detail report artifact: [run 50651763446](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651763446). The 512 exact HR/LR test pairs and pinned CC0 source shards were SHA-256 verified before the benchmark.
- The V6 trainer now uses the per-sample replay priority `MSE + 0.05 × Sobel-edge-L1 + 0.05 × high-frequency-L1`. The main reconstruction loss remains MSE. All replay scores are computed from training batches only; no validation or test image can enter the sampler.
- `test_pulse_v6_replay_priority.py` checks that detail errors raise replay priority, zero coefficients reproduce the original MSE order, and malformed/non-finite metrics are rejected.
- `.github/workflows/pulse-v6-3d-reference-data.yml` generates a starter 3D reference dataset on free CPU and publishes the data as a 30-day GitHub Artifact. Default generation uses 8 whole source scenes per split; manual dispatch can increase frames, resolution, source groups and direct-light sample counts.
- The generator is single-bounce direct-light and synthetic. Even a larger generated corpus remains research data until a varied 3D asset/material/camera dataset and real renderer captures are available.


## Consolidated completion branch

- Integration branch: pulse-v6-completion.
- Combines the renderer, temporal, RTX, motion and runtime research tracks with the detail-aware spatial trainer.
- The detail-aware challenger keeps MSE as the primary objective and adds bounded gradient/Laplacian auxiliary losses; it remains an experiment until the independent spatial comparison chooses a winner.
- A strict machine-readable release gate is added. It blocks promotion when any model track, independent benchmark, renderer integration, physical Android coverage, security or release packaging evidence is absent.
- The production exit contract is recorded in docs/PULSE-V6-RELEASE-CRITERIA.md.
- This branch does not merge to main, and does not cancel the in-progress training branches.


## Native Android V6 model contract update

- The native manifest whitelist includes the exact V6 architecture identifier and version 6.
- V6 now has a dedicated signed-manifest training contract for audited source-photo datasets, replacing the V4/V5-only million-tile assumption while retaining strict split, SHA-256 and licence checks.
- V6 mobile package promotion requires 512 validation and benchmark scenes, 20 training epochs, 35 dB PSNR, +0.05 dB paired gain, non-regressing SSIM and non-regressing LPIPS.
- V4/V5 manifest validation rules remain unchanged.
- Host-side Java policy tests are added to CI; a real Android device test is still required before promotion.
