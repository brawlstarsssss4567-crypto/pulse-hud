# PULSE DLSS V6 Astra — production completion and exit criteria

Updated: 2026-12-20

## Current decision

**Release state: BETA / NOT PRODUCTION READY.**

The project has a trainable V6 spatial x2 model and an experimental four-track foundation. The presence of model classes, ONNX export paths, synthetic fixtures, CPU CI or a user interface does not by itself mean the models are trained, mobile-accelerated, renderer-integrated or production-ready.

This document is the release contract. A release must not be labelled complete until every gate below has machine-readable evidence.

## Workstreams and exit evidence

| Workstream | Required implementation | Release evidence |
|---|---|---|
| Vision Core | Final V6 spatial x2 checkpoint, stable ABI and tiled inference | At least 512 independent paired scenes; same-pair V5 comparison; PSNR >= 35 dB; PSNR delta >= +0.05 dB; no SSIM or LPIPS regression; p95 latency and peak memory no more than 5% worse than baseline |
| Reference Renderer | Deterministic reference path plus integration with a real supported renderer | Real color, depth, normals, albedo and bidirectional motion buffers; synchronization/fence tests; reproducible capture provenance |
| Temporal Core | Trained sequence-aware SR with history confidence and reset logic | At least 100 independent held-out sequences; camera cuts, occlusions and disocclusions tested; motion-region quality non-regression; ghosting no worse than baseline |
| Neural RTX Core | Trained HDR guide-conditioned denoiser | At least 100 source-disjoint scenes; audited paired noisy/clean HDR data; required guides (radiance, depth, normals, albedo); PSNR/SSIM/LPIPS non-regression |
| Motion Engine | Trained frame interpolation / frame generation | At least 100 independent sequences; motion-region quality above linear blend; disocclusion tests; p95 latency within frame budget; stable frame pacing |
| Adaptive Runtime | Real inference dispatch and memory/thermal admission | All four trained tracks loaded by verified model packages; provider measured at runtime; safe fallback; bounded memory and thermal tests |
| Android Integration | Kotlin/JNI/ONNX or supported native path | Physical-device reports in entry, mid and flagship classes; all-track inference; provider identity; thermal stability; memory budget; crash-free session evidence |
| Renderer Integration | Tested Unity/Unreal/custom adapter | Real render buffers, synchronization and end-to-end four-track execution; no assumption that overlay permission exposes arbitrary third-party game buffers |
| Security and Packaging | Manifest, digests, signatures, release APK | Every model digest/signature verified; APK signature verified; release (not debug) build; rollback/fallback path tested |

## Release gate behavior

pulse_v6_release_gate.py evaluates a JSON evidence bundle and returns either production_ready or beta_blocked with explicit blockers. Missing fields are blockers, not inferred successes. The gate intentionally requires independent benchmarks and physical Android evidence; CPU smoke tests are necessary but insufficient.

Run the unit tests:

    PYTHONPATH=payload/part4/v6:payload/part4/training python -m unittest -v payload/part4/v6/test_pulse_v6_release_gate.py

## Current external blockers

- The four active CPU training experiments have not yet produced completed artifacts and final benchmark reports.
- Temporal, RTX and Motion models have research trainers/adapters and synthetic smoke coverage; substantial source-isolated training datasets and meaningful independent evaluations remain outstanding.
- Physical Android devices and a real supported renderer have not been tested in this work session. No mobile FPS, thermal, memory or Vulkan/NNAPI acceleration claim is made.
- A production-signed APK and verified model packages have not been approved.

## Operating rules

- Keep main untouched until the release gate passes and the owner explicitly approves promotion.
- Do not cancel active training runs by pushing to their branches.
- Keep CPU/GitHub Actions use free; do not start paid GPU services.
- Never reuse validation/test scenes in training or hard-example replay.
- Do not call synthetic renderer or CPU smoke metrics production benchmarks.
- Do not claim V6 outperforms V5 until paired independent reports prove it.


## Android V6 manifest support

The native ONNX Runtime package verifier now recognizes the V6 spatial architecture identifier and a V6-specific, source-photo training contract. It requires a verified source split, an audited dataset SHA-256, approved licences for train and validation, at least 1,000 training source photos, at least 512 independent validation scenes and at least 20 epochs. Its V6 quality gate additionally requires at least 512 independent benchmark scenes, PSNR >= 35 dB, PSNR gain >= 0.05 dB, no SSIM regression and no LPIPS regression.

V4/V5 keep their legacy manifest requirements. The V6 path is not a waiver: it is a separate contract that matches the actual V6 source-photo dataset format. Java host tests verify the manifest contract and graphics policy. They do not replace physical Android, ONNX provider, thermal, memory or renderer testing.


## V6 ONNX Android package path

The V6-specific exporter is \`payload/part4/v6/export_pulse_v6_onnx.py\`. It exports the fixed 64×64 RGB input / 128×128 RGB output ABI as \`lr_rgb\` → \`sr_rgb\`, checks the ONNX graph, and requires ONNX Runtime CPU parity error <= 1e-4. It does not sign packages. Before writing a manifest it requires:

- matching checkpoint and training-metrics hashes;
- the exact canonical dataset-audit fingerprint and raw historical-union source-manifest hash;
- CC0-1.0 provenance for historical, new HC512 and validation photos;
- 6,782 audited unique training source photos, 512 independent validation scenes and completed epoch budget;
- the exact same 512 paired HR/LR scenes for V5, V6 and LPIPS evidence;
- V6 PSNR >=35 dB, at least +0.05 dB over bicubic and at least +0.05 dB over V5; SSIM and LPIPS must not regress against V5.

The exporter test performs a small CPU ONNX round-trip as a contract test. It is not a production-device benchmark. The exported manifest remains unsigned until the owner-controlled signing key and pinned public-key digest are available.


## Paired V5/V6 LPIPS evaluation

- Evaluator: \`payload/part4/v6/evaluate_pulse_v6_lpips.py\`.
- Optional dependencies are pinned separately in \`payload/part4/v6/requirements-lpips.txt\`; normal spatial training and general CI do not install them.
- The manual workflow \`.github/workflows/pulse-v6-lpips-evaluation.yml\` accepts a completed 6,782-photo V6 artifact, reconstructs the source split with the pinned recipe, compares the raw source manifest SHA and canonical audit fingerprint against the selected run, then evaluates both checkpoints.
- One deterministic center crop of 128×128 LR / 256×256 HR is measured per source photo. Both V5 and V6 receive the same crop; the report records the full original HR/LR pair fingerprint, ordered scene names, checkpoint SHA-256 values, metric package/network and crop policy.
- LPIPS is a separate metric. The report must use the same 512 scenes and checkpoint hashes as the PSNR/SSIM comparison. A missing LPIPS report blocks V6 Android manifest export.
- The LPIPS CI contract tests do not download pretrained metric weights. The manual evaluation workflow downloads/uses the optional AlexNet LPIPS weights on a free CPU runner.


## First completed V6 versus V5 spatial result (research-only)

The completed 40-epoch V6 source-isolated HC512 control run \`50629517470\` was evaluated against the pinned V5 Astra checkpoint on the same 512 paired scenes (pair fingerprint \`ff10a92da8aa80ce17553fd835d563e8bf4abe9c9bb13118003de3883a2607b6\`):

- V5: 26.301218 dB PSNR, 0.877276 SSIM.
- V6: 26.976028 dB PSNR, 0.889468 SSIM.
- Paired delta: **+0.674810 dB PSNR**, **+0.012192 SSIM**.
- V6 scored higher PSNR on 507 of the 512 scenes.

This is a verified research-quality improvement on the stated HC512 2048/512 split, not production release approval: V6 absolute PSNR remains below 35 dB, and LPIPS, latency/memory comparison and physical Android testing remain outstanding. Run: https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50629517470

The exact split can be reconstructed and evaluated for LPIPS by manually dispatching \`.github/workflows/pulse-v6-lpips-hc512-2048.yml\` after the workflow artifact is available. The process verifies the raw source-manifest hash and canonical dataset-audit hash before computing LPIPS on the same 512 pairs.


## Additional completed V6 evidence — HC512 control run

Run: https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50629517470

The completed 40-epoch V6 spatial control model was evaluated on the same 512 independent HC512 scenes as the pinned V5 Astra checkpoint:
- V5 PSNR 26.301218 dB / SSIM 0.877276.
- V6 PSNR 26.976028 dB / SSIM 0.889468.
- Paired improvement: +0.674810 dB PSNR and +0.012192 SSIM.

The completed paired LPIPS evaluation is run 50651556691:
- V5 AlexNet-LPIPS mean 0.202844.
- V6 AlexNet-LPIPS mean 0.130321.
- Difference −0.072522; V6 had lower LPIPS on all 512 deterministic center crops (128×128 LR / 256×256 HR).
- The LPIPS run verifies the same full-scene pair fingerprint and exact V5/V6 checkpoint SHA-256 values as the PSNR/SSIM comparison.

These results demonstrate a research-quality improvement for this specific 2,048/512 HC512 split. They do not meet the absolute 35 dB PSNR production floor, and the documented LPIPS score is a central-crop metric rather than a full-frame perceptual evaluation.

## Internal Android debug build

Run: https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50651556660 — successful.
Artifact: \`PULSE-Black-Hole-5-part-internal-debug-1095\`, ID \`17376741730\`, about 30 MB. Contains ONNX Runtime libraries for arm64-v8a, armeabi-v7a, x86 and x86_64 and the integrated V6 runtime source. It is a debug build and does not include a signed V6 model package; physical device inference, thermal/memory measurement and owner-controlled signing remain release blockers.
