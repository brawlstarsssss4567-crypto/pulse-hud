# PULSE V6 Terra — execution report

**Version:** 6.1.0 Terra Alpha  
**Branch:** \`pulse-v6-terra\`  
**Integration run:** [50736173815](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50736173815)  
**Evidence artifact:** \`pulse-v6-terra-multitrack-50736173815\` (artifact ID \`17410576579\`, 11,086,498 bytes)  
**Status:** experimental, unsigned, not approved for Android deployment.

## Verified composition

The first Terra integration workflow completed successfully:

- All source modules compiled.
- 22 Terra, composition, exporter and renderer tests passed.
- Frozen Vision, Temporal, Neural RTX, Motion and 3D reference artifacts downloaded successfully.
- The 3D reference dataset audit passed, including source-group isolation and cross-track source-ID consistency.
- Vision and Temporal checkpoints were composed with strict tensor-key, shape and dtype checks.
- The composed Temporal model was evaluated on the original untouched 272-pair test split.
- Temporal, Neural RTX and Motion exported to ONNX and passed CPUExecutionProvider parity.
- The experimental Terra bundle and evidence manifests were uploaded.

### Vision-to-Temporal transfer

The composer replaced only the \`spatial_model.*\` namespace:

| Check | Result |
|---|---:|
| Spatial tensors transferred | 114 |
| Temporal adapter tensors preserved | 28 |
| Exact key match | Passed |
| Exact shape match | Passed |
| Parameter averaging | Not used |
| Composed checkpoint SHA-256 | \`7e18b7a5b3044b80f5c85e6741c2e572cbbeb2d0e43858132cd10db56bdf72b7\` |

This is a new research checkpoint. The temporal adapter had originally been trained on an older spatial backbone. It has not yet been fine-tuned on the newly transferred Vision weights.

### Same-test-set Temporal comparison

Both Temporal checkpoints were evaluated against the same immutable dataset fingerprint:

\`ae158173cc77c7eeb3f28596bc183acd54c7b30d895cfd9d6f638f6a14daee22\`

| Metric | Original Temporal | Terra composed Temporal |
|---|---:|---:|
| Test PSNR | 35.246752 dB | 35.330775 dB |
| Spatial fallback PSNR | 35.228001 dB | 35.322389 dB |
| Temporal gain over own spatial fallback | +0.018752 dB | +0.008386 dB |
| Test pairs | 272 | 272 |
| Sample regression fraction | 0% | 0% |

The composed checkpoint improved total Temporal PSNR by **+0.084022 dB** versus the original Temporal checkpoint on identical test pairs. Its extra temporal gain over the new Vision fallback is only **+0.008386 dB**, below the Terra research acceptance threshold of +0.01 dB. It is therefore recorded as an experimental candidate, not auto-promoted.

The test corpus contains only 16 independent synthetic source groups, rendered by the CC0 CPU direct-light renderer. It is not representative evidence for production game footage.

## ONNX CPU parity

All three exported specialists passed ONNX validation and comparison against their PyTorch reference outputs on CPUExecutionProvider.

| Track | ONNX bytes | Maximum absolute error | Tolerance |
|---|---:|---:|---:|
| Temporal SR | 2,716,953 | 0.0000005960 | 0.0005 |
| Neural RTX denoiser | 2,570,859 | 0.0000000596 | 0.0005 |
| Motion frame generation | 535,864 | 0.0000032187 | 0.0005 |

This proves CPU export parity for the sampled static ABIs only. It does not prove NNAPI, Vulkan, GPU, Android device or real-time performance.

## Specialist selection policy

- **Vision Core:** mandatory spatial fallback. Current detail-aware validation result: 27.783314 dB PSNR and 0.894618 mean SSIM on 512 paired real-photo validation scenes. It beat V5 by +0.741616 dB on those same scenes. This is validation evidence, not an independent final test.
- **Temporal Core:** optional when compatible history, depth and motion are present. Camera cuts invalidate history.
- **Neural RTX Core:** default-held. Its synthetic test gain over the noisy input is only +0.001210 dB, below the 0.05 dB research gate. It requires explicit experimental opt-in.
- **Motion Engine:** optional frame-generation expert when endpoint frames, bidirectional motion and depth are available. Its current synthetic test gain over linear blending is +0.252799 dB.

The four track scores measure different tasks and datasets; do not rank them by raw PSNR across tasks.

## Runtime integration

The Terra policy adapter \`pulse_v6_terra_runtime.py\` now sits above the existing V6 capability-gated Torch runtime. It selects research experts using the Terra input/evidence policy, then delegates to V6 runtime checks for signed manifests, runtime-confirmed providers, memory admission, thermal limits and input contracts.

A follow-up workflow on the latest Terra commit (\`79367822beda3af0cee70c0510aa29c20b236993\`) is validating this added adapter and its tests. The initial end-to-end composition and ONNX export result is the successful run 50736173815 linked above.

The current runtime is still an expert-selection and execution scaffold. The four outputs are not yet a production chained image-processing graph: a validated linear-HDR-to-Vision color adapter is still needed before denoised RTX radiance can feed the spatial SR track.

## Release boundary

Terra remains \`EXPERIMENTAL_UNSIGNED_NOT_FOR_ANDROID_RELEASE\`.

Missing production evidence includes:
- broad real-world independent data for Temporal, RTX and Motion;
- Temporal adapter fine-tuning on the transferred Vision backbone;
- a material Neural RTX gain over the noisy baseline;
- verified HDR-to-Vision color conversion and full end-to-end track chaining;
- Android NNAPI/Vulkan execution, device latency, peak memory, battery and thermal measurements;
- model signing and release-gate approval.

The 35 dB target remains a spatial SR target on a fixed, sealed, real-world independent benchmark. The synthetic Temporal test above does not satisfy it.

## Integrity

- The source repository \`main\` branch was not changed.
- All Terra source changes remain on \`pulse-v6-terra\`.
- Checkpoints remain in immutable GitHub Actions artifacts rather than being committed as binary files.
- All Terra training and validation workflows use free CPU GitHub Actions; no paid GPU or cloud resources were requested.
