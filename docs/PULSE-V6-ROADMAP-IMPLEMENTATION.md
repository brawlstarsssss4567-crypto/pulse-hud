# PULSE DLSS V6 Astra — roadmap implementation and exit gates

Updated: 2026-12-20

This document is the acceptance checklist for the user's eight-stage completion plan. A stage is not complete because a class, shader, adapter or UI label exists. Completion requires the evidence listed below. No release or merge to main is implied by this branch.

## Current implementation snapshot

| Stage | Current engineering state | Exit evidence still required |
|---|---|---|
| 1. V6 spatial training and honest benchmark | Three CPU GitHub Actions experiments are in progress on isolated branches. Each rebuilds/audits its own source corpus. | All runs must finish; inspect artifacts; compare V5 and V6 on byte-identical independent scenes; publish PSNR/SSIM and detail-bucket diagnostics. |
| 2. Vision Core improvement | V6 x2 network is trainable. Detail diagnostics measure edge and high-frequency errors and split scenes into detail tertiles. | Use actual completed-run diagnostics to justify architecture/loss changes; re-train and show non-regressing independent quality. No improvement is presumed. |
| 3. Reference Renderer and video data | This branch adds a deterministic CPU 2.5D reference renderer. It emits source-isolated temporal sequences, backward-flow/confidence/guide tensors and FrameGen-ready train/val/test frame folders. | Generate larger scene families; validate motion vectors against renderer ground truth; add a real game/3D renderer capture path. Synthetic output is only pipeline data, not photorealistic or path-traced evidence. |
| 4. Temporal Core | This branch adds a V6 temporal adapter using PULSEV6SpatialNet as its spatial backbone and the existing audited Astra history-warping core. It adds a V6-specific trainer and independent test evaluator. | Run a meaningful multi-epoch sequence corpus experiment; evaluate on held-out source sequences; test camera cuts, occlusions, motion-confidence failures and long sequences. The one-epoch CPU test is only a smoke test. |
| 5. Neural RTX Core | Existing guide-conditioned HDR denoiser, 10-channel ABI, Blender Cycles paired-render generator, dataset auditor and trainer are reused as the research RTX track. | Produce a substantial rights-audited real Blender Cycles paired noisy/clean render dataset; train; evaluate on source-disjoint test scenes; export/sign; test in an integrated Vulkan renderer. The synthetic fixture only verifies the pipeline and cannot count as production training data. A procedural RGB dataset is not a substitute. |
| 6. Motion Engine | Existing motion-compensated FrameGen v2 and source-isolated triplet trainer are reused. The new reference renderer now creates testable frame sequences and a whole-source train/val/test split. A CPU PyTorch runtime executes all four tracks in a single controlled flow after manifest/capability planning. | Train on diverse licensed sequences; demonstrate improvements over linear blend on independent moving regions; quantify latency, disocclusion artefacts and frame-pacing cost. Current one-epoch fixture metrics show a substantial regression against linear blending, so the candidate must not be accepted. |
| 7. Adaptive runtime and Android integration | Versioned V6 contracts, provider selection, memory/thermal checks, history reset and this branch's multi-track planning layer are present. Android has an ONNX spatial runner with NNAPI/XNNPACK/CPU probing and capability gates. | Connect every track's exported model to native dispatch; define buffer/fence/synchronization ABI; test Vulkan/NNAPI provider behavior on physical devices; verify memory/thermal fallback. The planner is not itself an inference runtime. |
| 8. Renderer integration, tests and release | Unity/Unreal adapter and shader prototypes exist; CPU CI can validate contracts and small model/data smoke flows. | Integrate a sample renderer that supplies real color/depth/normals/albedo/motion/history buffers; run physical Android device lab; validate APK, signatures, stability, latency, memory, thermals and game compatibility. No APK/release is declared complete. |

## Newly added V6 work on this branch

- pulse_v6_temporal_model.py: V6 spatial backbone injected into the existing temporal reconstruction core.
- train_pulse_v6_temporal.py and evaluate_pulse_v6_temporal.py: V6-specific training and independent test entry points.
- pulse_v6_reference_renderer.py: reproducible synthetic scenes and source-isolated sequences; no downloaded media, paid compute or large assets.
- pulse_v6_pipeline.py: capability-gated orchestration plan for RTX denoising, spatial SR, temporal SR and frame generation. It reports skipped tracks and safe fallback reasons.
- pulse_v6_runtime.py: an experimental CPU PyTorch dispatcher that executes the available track modules after manifest and capability checks; it refuses non-CPU plans rather than pretending to perform mobile accelerator inference.
- pulse_v6_rtx_model.py and pulse_v6_motion_model.py: V6-facing adapters retaining the audited Neural Denoiser and FrameGen model ABIs.
- pulse_v6_rtx_reference_dataset.py and evaluate_pulse_v6_neural_rtx.py: a deterministic CC0 synthetic smoke dataset and test-only evaluator.
- CI tests include renderer audits, one-epoch CPU V6 Temporal train/test smoke, one-epoch V6 Neural RTX train/test smoke on synthetic pairs, history-confidence fallback, four-track capability planning, a full four-model CPU inference smoke, and model ABI tests. The Python runtime explicitly rejects accelerator plans rather than reporting false Vulkan/NNAPI execution.

## Important scope boundaries

1. A 2D/2.5D synthetic renderer is useful for deterministic tests, but it does not validate physically correct ray tracing or a real game's motion vectors.
2. The inherited temporal and denoising/frame-generation models are research components. Their architecture/test presence is not proof of trained quality.
3. Android Overlay permission does not provide arbitrary third-party game render buffers. Real temporal, RTX and frame-generation paths need an integration with an owned or explicitly supported renderer.
4. CPU CI tests validate correctness and reproducibility, not target-device FPS, thermal behavior, GPU acceleration or production performance.
5. The existing expanded V6 workflow was configured for 20 epochs but had a 40-epoch history assertion. This branch corrects that check to 20; the already-running job is not modified.

## Completion rule

The project remains in development until all eight stages have their required evidence. If a candidate fails PSNR/SSIM/detail, motion-region quality, latency, memory, renderer or device checks, it is not promoted merely to reach a release milestone.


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
