# PULSE V6 Terra — unified multi-track research update

**Version:** 6.1.0 Terra Alpha  
**Branch:** \`pulse-v6-terra\`  
**Status:** experimental research integration; not a production or Android release.

Terra combines the strongest compatible parts of the V6 model family as a set of specialist tracks under one capability-gated controller. It does not average unrelated parameters or pretend that every track solves the same problem.

## Terra composition

| Track | Role | Current evidence | Terra treatment |
|---|---|---|---|
| Vision Core / Spatial SR | Single-frame x2 reconstruction | 27.7833 dB PSNR, 0.89462 SSIM on 512 validation pairs; +0.7416 dB against V5 on the same pairs | Primary spatial backbone and mandatory fallback |
| Temporal Core | Reconstruct with compatible previous-frame history | 35.2468 dB on 272 synthetic test frame-pairs; +0.01875 dB over its spatial fallback; zero sample regressions | Optional history-aware adapter; rebase its embedded Vision Core and re-test |
| Neural RTX Core | Guide-conditioned HDR radiance denoising | 41.03586 dB versus 41.03465 dB noisy input; +0.00121 dB on 16 synthetic test tiles | Keep as an optional research expert, but hold by default behind a quality gate |
| Motion Engine | Synthesize an intermediate frame from two endpoints | 30.1385 dB versus 29.8857 dB linear blend; +0.2528 dB on 256 synthetic test triplets; positive lower-decile gain | Optional frame-generation expert for motion-qualified inputs |

### Evidence boundaries

The spatial result is a real-photo validation result on the CC0 HC512 historical-union benchmark. Its 512 scenes participated in checkpoint selection, so it is not the final sealed independent-test result.

The Temporal, RTX and Motion results came from a small synthetic CPU reference renderer with 16 source groups in each of train, validation and test. That renderer creates deterministic 3D direct-light scenes; it is not a production multi-bounce path tracer or a representative game-render distribution.

The three specialist test scores must not be ranked against the spatial photo benchmark or against one another. Each track has a different task, tensor ABI and dataset. The 35 dB production target applies to the spatial reconstruction benchmark under a fixed, independently held-out protocol; it is not satisfied by the Temporal or RTX synthetic scores.

A separate LPIPS control run measured 0.13032 for the earlier 40-epoch V6 control checkpoint versus 0.20284 for V5 on 512 scenes. That evidence belongs to checkpoint SHA \`ff32f81d...\`, not the current 27.7833 dB detail-aware candidate \`0dbf5846...\`.

## Weight composition rules

1. Vision Core is the shared spatial backbone.
2. Temporal Core embeds a Vision model under the \`spatial_model.\` namespace. The actual saved checkpoints were inspected: all 114 spatial tensor names and shapes match strictly. Terra's composer replaces only that namespace and preserves every temporal-adapter tensor.
3. The Temporal adapter was originally trained from the earlier V6 control backbone. A composed checkpoint is therefore a new candidate and must repeat the untouched temporal test before it can replace the original.
4. Neural RTX uses a separate 10-channel HDR/G-buffer input ABI. Before its output can feed Vision, Terra needs a validated radiance/color-space adapter and paired HDR-to-SR training data.
5. Motion Engine uses a two-endpoint-frame ABI and produces an intermediate frame plus motion/visibility. It remains a separate specialist after current-frame reconstruction.
6. No parameter averaging, partial tensor loading, or silent ABI conversion is allowed.

## Runtime selection

The Terra coordinator uses the existing V6 capability contracts and chooses only tracks whose input requirements are present.

- Spatial runs as the mandatory single-frame fallback.
- Temporal runs only with compatible history, depth and motion; camera cuts invalidate history.
- Motion runs only with a valid endpoint pair, bidirectional motion and depth.
- RTX needs noisy radiance, depth, view normals and albedo. Its current measured gain is below the 0.05 dB research gate, so it is held by default and requires explicit experimental opt-in.
- Production profile currently blocks every candidate because no track yet has at least 100 real-world independent source groups plus device-level quality/performance evidence.

The current PyTorch runtime executes the selected tracks as separate experts. It does not yet chain HDR denoised radiance into Vision or establish Android Vulkan/NNAPI execution. The Terra alpha coordinator is a safe selection layer, not a claim that those missing adapters already exist.

## Research plan

### Terra Phase A — composition and parity
- Strictly transfer the current best Vision checkpoint into the Temporal model's spatial namespace.
- Preserve the temporal head and compare the old and composed models on the same 272 held-out synthetic frame-pairs.
- Export Temporal, RTX and Motion to ONNX and require CPU parity.
- Keep all artifacts unsigned and experimental.

### Terra Phase B — specialist quality
- Increase temporal training from 16 source groups per split to a much broader licensed sequence set.
- Replace synthetic-only RTX training with more diverse paired noisy/clean HDR renders and aligned G-buffers. Do not enable RTX by default until the denoiser beats its noisy baseline by a meaningful margin.
- Evaluate Motion on diverse independent moving-region sequences, including disocclusion, camera cuts and fast motion.

### Terra Phase C — real renderer and adaptive chain
- Define and test the linear-HDR-to-Vision color adapter.
- Connect owned-renderer G-buffers and motion data through the versioned contracts.
- Add memory/thermal-aware selection and safe fallback behavior.
- Validate latency, peak memory, battery and thermal stability on Android devices.

### Terra Phase D — promotion
Promotion requires same-scene incumbent/candidate comparisons on a sealed independent test set, non-regressing SSIM and LPIPS, acceptable latency and memory, at least 100 independent real-world source groups for each promoted track, ONNX parity, and supported-device measurements. A CPU CI result alone cannot approve Android deployment.

## Active spatial research

The expanded-base fine-tuning run \`50733441654\` is tracked separately on \`pulse-v6-detail-aware-challenger\`. It must finish and pass paired evaluation before its checkpoint can replace the spatial checkpoint recorded in \`terra-manifest.json\`.

## Source artifacts

- Vision detail-aware candidate: run \`50647182006\`, artifact \`17387803845\`.
- Three specialist tracks: run \`50663645889\`, artifact \`17381416633\`.
- Synthetic 3D reference dataset: run \`50655055711\`, artifact \`17377469106\`.
- Earlier LPIPS control: run \`50651556691\`, artifact \`17376548514\`.

All model weights remain in immutable workflow artifacts rather than being committed as binary files in the source repository.
