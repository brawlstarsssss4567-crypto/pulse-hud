# PULSE DLSS V6 Astra — execution report

**Snapshot:** 2026-12-20  
**Branch:** `pulse-v6-ai-development`  
**Release state:** BETA — production gate remains blocked.

## Completed, directly verified Vision Core result

GitHub Actions run [50629517470](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50629517470) completed successfully and published artifact `pulse-v6-uhdiqa-40e-50629517470`.

Checkpoint and training audit:
- Architecture: V6 spatial x2, channels 48, depth 4, heads 4, window size 8.
- Training: 40/40 epochs, CPU PyTorch 2.8, 2,048 CC0 source photos.
- Held-out evaluation: 512 distinct source photos; zero source-ID or exact-content overlap with training.
- Previous V6 training source IDs excluded: 106.
- Checkpoint: `v6-spatial/best.pt`.
- Verified SHA-256: `ff32f81d57fbe81224a818885c120ec318da52519adb5c76287ec184b02e8156`.
- The same digest is recorded by the training metrics and paired evaluation report.

V5/V6 paired benchmark, same ordered 512 image pairs:
- Pair-set fingerprint: `ff10a92da8aa80ce17553fd835d563e8bf4abe9c9bb13118003de3883a2607b6`.
- V5 PSNR: **26.3012 dB**; V6 PSNR: **26.9760 dB**; delta: **+0.6748 dB**.
- V5 mean SSIM: **0.87728**; V6 mean SSIM: **0.88947**; delta: **+0.01219**.
- V6 had better per-scene PSNR on 507/512 pairs; 5 pairs were worse. Global PSNR and SSIM both improved.
- V6 average spatial inference on the CI CPU runner: **447.14 ms per scene**. This is a CPU research measurement, not an Android latency result.

**Selection decision:** this 40-epoch control is the leading verified V6 Vision Core candidate available at this snapshot. It is not the final winner: three parallel spatial experiments have not yet published completed artifacts, and the candidate is still below the production absolute PSNR threshold of 35 dB. LPIPS and mobile p95 latency/memory evidence are not present in this artifact.

## Other spatial experiments still open

| Experiment | Actions run | Planned recipe | Last checked state |
|---|---:|---|---|
| Historical union | [50632653152](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50632653152) | 40 epochs; 4,734 train / 512 holdout | In progress |
| Expanded MSE | [50638720418](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50638720418) | 20 epochs; 6,782 train / 512 holdout | In progress |
| Detail-aware challenger | [50647182006](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50647182006) | 20 epochs; 6,782 train / 512 holdout | In progress |

Do not push to these experiment branches or cancel their jobs. The integrated quality-diagnostics suite already passed 67 tests, including edge/high-frequency metrics and detail-tertile comparisons. The detail-aware loss challenger is still experimental until its completed paired comparison is available.

## Implemented V6 research infrastructure on this branch

- `generate_v6_cycles_dataset.py`: reproducible procedural Blender Cycles scene generation; noisy/clean linear HDR renders with position-derived depth, view-space normals and diffuse-albedo guides; source-isolated train/validation/test manifests. Default corpus plan: 140/30/100 separate scenes. Original generated scene files are removed after export; deterministic seeds and provenance remain in the manifest.
- `prepare_v6_temporal_video_dataset.py`: licensed source-video ingestion, immutable video hashes, whole-source splits, FFmpeg frame extraction, backward optical flow and confidence maps; outputs are compatible with the existing V6 Temporal and FrameGen dataset loaders.
- `temporal_open_movies_sources.json`: five licensed Blender Open Movie sources assigned by whole video to train/validation/test. The Glass Half entry has been corrected to CC BY 4.0 to match its current Wikimedia Commons file record. This is a starter cohort only; it is not the 100+ independent sequence release corpus.
- `train_pulse_v6_temporal.py`: can initialize the V6 Temporal spatial backbone from a compatible Vision Core checkpoint; the warm-start digest is recorded.
- `benchmark_pulse_v6_models.py`: checkpoint-backed p50/p95 CPU probe for Spatial, Temporal, RTX and Motion cores; explicitly marks the result as CPU-only and not Android performance.
- CPU contract tests for the video/flow dataset, Cycles split planning, Temporal warm-start and latency reporting.
- `.github/workflows/pulse-v6-ai-research.yml`: free CPU research workflow that downloads the verified Vision checkpoint, prepares source-isolated real video data, trains/evaluates Temporal and Motion, generates/audits path-traced Cycles HDR data, trains/evaluates Neural RTX, and benchmarks all four checkpoint-backed cores. The RTX guide check was corrected to validate the manifest's exact `guide_order`.

## Research pipeline execution

- Initial run [50650957337](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50650957337) started on the first workflow revision and remains separate from the corrected version.
- Run [50651151449](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651151449) was cancelled by the CI queue before starting a job.
- Corrected run [50651278818](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651278818) is queued against the fixed RTX guide-order assertion and corrected Glass Half license metadata.
- These jobs are free CPU research experiments. Their completion and their uploaded artifacts must be checked before claiming Temporal, RTX, Motion or the four-core benchmark is complete.

## Remaining release blockers

1. Final same-pair comparison across all four spatial experiments; select one candidate using PSNR, SSIM, detail buckets, LPIPS, latency and memory.
2. Raise Vision Core absolute quality to the release target and verify small-detail restoration on independent high-detail scenes.
3. Scale Temporal/Motion training beyond the five-source starter set to at least 100 independent sequences, then evaluate camera cuts, occlusions, disocclusions, motion-region quality and pacing.
4. Scale real Blender Cycles Neural RTX training/evaluation to at least 100 source-disjoint test scenes and verify guide alignment, HDR quality and LPIPS/SSIM.
5. Native four-track runtime is still an experimental CPU dispatcher plus capability planner; it refuses to claim Vulkan/NNAPI execution. Native mobile dispatch and real renderer buffers are not yet proven.
6. Physical Android tests on entry, mid-range and flagship devices remain required for provider identity, performance, memory, thermals and crash-free sessions.
7. Production model/package signatures, release APK verification and rollback evidence remain required.

The release gate deliberately treats missing evidence as a blocker. No merge to `main`, Beta exit or release is implied by this report.
