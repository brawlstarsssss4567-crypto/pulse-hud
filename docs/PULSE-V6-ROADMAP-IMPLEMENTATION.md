# PULSE DLSS V6 Astra — roadmap implementation and exit gates

Updated: 2026-12-20

This document is the acceptance checklist for the user's eight-stage completion plan. A stage is not complete because a class, shader, adapter or UI label exists. Completion requires the evidence listed below. No release or merge to main is implied by this branch.

## Current implementation snapshot

| Stage | Current engineering state | Exit evidence still required |
|---|---|---|
| 1. V6 spatial training and honest benchmark | Three CPU GitHub Actions experiments are in progress on isolated branches. Each rebuilds/audits its own source corpus. | All runs must finish; inspect artifacts; compare V5 and V6 on byte-identical independent scenes; publish PSNR/SSIM and detail-bucket diagnostics. |
| 2. Vision Core improvement | V6 x2 network is trainable. Detail diagnostics measure edge and high-frequency errors and split scenes into detail tertiles. | Use actual completed-run diagnostics to justify architecture/loss changes; re-train and show non-regressing independent quality. No improvement is presumed. |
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
- A larger dataset-generation workflow and meaningful multi-epoch track training are still required. The smoke fixture does not establish model quality.
