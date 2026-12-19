# Pulse: Black Hole — Implementation Status

Updated: 2026-12-19

## Phase 0 — Source audit

The selected CI migration baseline is **Astra 3.2**, Capacitor 6 / WebView with Java Android native services. The repository stores source as split archive payloads and native/performance deltas; the CI workflow reconstructs the exact application source before tests and Android build.

Audited existing functionality includes the Astra first-run consent center, five permission/consent groups (telemetry, sensors, overlay, app recognition/usage access, and notifications), native telemetry bridge, foreground overlay service, performance profiles and Android ADPF integration. The existing permission system is preserved; no competing permission center was added.

## Part 1 — Black Hole Core telemetry and Device Profile

- Added `www/js/core/capability-registry.js`: validated metric records with stable ID, value, unit, source, sample timestamp, status and optional note.
- Added `www/js/device/telemetry-contract.js`: shared telemetry contract for Android/WebView sources.
- Updated `www/js/device/telemetry.js` to normalize current device readings into registry metrics and respect existing consent state.
- Updated the availability UI to show REAL / ESTIMATED / EXPERIMENTAL / UNAVAILABLE states and explain metric provenance.
- Added `www/js/device/device-profile.js` and native `getDeviceProfile` bridge method.
- Device Profile reports manufacturer/brand/model, product/hardware descriptors, Android release/API/security patch, supported ABIs, CPU core count, total memory, physical display dimensions/density/refresh rate, OpenGL ES version and PackageManager-declared Vulkan feature level/version where available.
- Profile data is gated by existing telemetry consent and excludes serial numbers, IMEI and unique hardware identifiers.
- Vulkan declarations are device capability metadata, not a full native GPU enumeration, performance benchmark, or guarantee that arbitrary graphics operations are supported.

Part 1 passed 24/24 tests and a successful GitHub Actions Android debug build with packaged asset and native-class verification.

## Part 2 — Device Bridge and Black Hole Overlay <implemented; internal CI passed; physical-device validation pending>

- Added `www/js/core/device-bridge.js` as a narrow, typed Android bridge with an explicit allow-list. Arbitrary native method names, shell commands and unrestricted privileged dispatch are rejected.
- Added native `getDeviceBridgeState`, `getOverlayState` and `executeDeviceAction` APIs.
- The capability snapshot reports overlay, Usage Access, notification service, ADPF hints, thermal status, Device Profile, GPU load and external-game FPS with explicit availability, source and reason fields.
- GPU load and external-game FPS are explicitly unsupported unless a real integration supplies them.
- Overlay startup requires the existing in-app consent, the Android `SYSTEM_ALERT_WINDOW` permission, notification consent and notification readiness.
- Runtime state is derived from the foreground service and actual `WindowManager` attachment, not only persisted preferences.
- Startup is idempotent; concurrent start requests are rejected while starting, and a new start is rejected during shutdown.
- Revoked permission/consent takes precedence over stale running/error state; the service stops fail-closed.
- Foreground notification includes an explicit Stop action. Overlay options validate and clamp opacity/scale and accept only known anchors.
- Existing Astra consent UI is preserved; duplicate overlay control handlers were removed.

Local checks for Part 2:

- `npm test`: **48 passed, 0 failed**.
- `node --check` passed for all JavaScript files under `www/js/`.
- HTML smoke check: **109 unique IDs, no duplicates**.
- Java source brace-balance check passed for `PulseTelemetryPlugin.java` and `PulseOverlayService.java`.
- Clean patch dry-run against the exact Core v3 CI source completed without conflicts.
- Internal GitHub Actions run `50351414551` passed end to end: source restoration, Part 1 and Part 2 patch application, all 48 regression tests, JavaScript syntax, Gradle Android debug build and packaged asset/DEX verification. The workflow does not upload or publish the APK.
- Physical-device validation is still pending.

## Part 3 — PULSE Gaming Engine <implemented; internal CI passed; physical-device validation pending>

- Added `PulseGamingEngine` with six allow-listed modes: BLACK HOLE MAX, COMPETITIVE, BALANCED, BATTERY SAVER, THERMAL SHIELD and AI ADAPTIVE.
- Added `PulseUsageEventState` to reduce Android UsageEvents lifecycle signals. The profile engine bootstraps recent history, then polls incrementally with overlap and a bounded cache so a long-running foreground app is not lost merely because its resume event is older than one minute.
- Game recognition requires the existing Usage Access consent, Android Usage Access permission and enabled automation. The detector fails closed when any requirement is missing.
- Game-session timing is separate from generic foreground-app state and starts only when a game is identified by Android's application category or an explicit/supported package rule.
- Thermal Guard uses public Android thermal status/headroom, battery temperature when available and Power Save state. It reduces PULSE HUD sampling/update work under thermal or battery pressure.
- Mode changes are validated against a native allow-list and persisted through `setGamingMode`. The UI explains that modes affect PULSE profiles/HUD cadence; they do not overclock or control another game's threads.
- External-game FPS and GPU load remain unavailable unless a real renderer/device integration provides them.

Internal verification:
- `npm test`: **57 passed, 0 failed**.
- Java policy and UsageEvents state reducer tests passed.
- `node --check` passed for all JavaScript files.
- GitHub Actions run `50369840854` passed: source restoration, Parts 1–3 application, Java tests, 57 regression tests, JavaScript syntax, Gradle Android debug build and packaged native/asset verification.
- The APK was built only in the CI runner for verification; it was not uploaded or released.
- Physical-device lifecycle, game recognition, thermal behavior and Samsung One UI validation remain pending.
## Part 4 — PULSE Graphics Lab <integrated Android runtime; internal CI passed; renderer integration and physical-device validation pending>

- Added native `PulseGraphicsEngine` policy and `PulseGraphicsAndroidCapabilities` capability snapshot.
- Added native bridge methods `getGraphicsCapabilities`, `getGraphicsState`, `setGraphicsMode`, `getGraphicsModelState`, `loadGraphicsModel` and `unloadGraphicsModel`. The app's Graphics Lab exposes model load/unload controls; loading runs off the UI thread, verifies the signed package and reports the actual NNAPI/XNNPACK/CPU provider. The model session can be released explicitly to free memory.
- Added ONNX Runtime Android 1.18.0, selected to preserve the app's Android API 22 baseline. Runtime capability discovery enumerates the providers exposed by the binary. NNAPI is attempted first when present, then XNNPACK and CPU. NNAPI is an Android accelerator delegate, not a guarantee of dedicated NPU/GPU execution; its platform support begins at Android API 27.
- Added a fixed x2 neural reconstruction session ABI: normalized NCHW RGB FP32 64x64 input to 128x128 output. Package loading validates model ID/version/ABI/shapes, P-256 ECDSA signature, SHA-256 digest and bounded size before creating the ONNX session. Thermal Guard runs before model staging on Android 10+ and blocks at SEVERE/CRITICAL; RAM Guard checks Android low-memory state and available RAM against twice the model size plus a 128 MiB safety reserve.
- Added an original compact PULSE x2 PyTorch network, data-pair preparation, train/validation loop with PSNR measurement, ONNX export/checker/runtime parity test, manifest generation and external-key signing utility.
- **Training data:** the project now prepares the pinned CC0 natural-image datasets `Phips/lucid-cc0-v2` and `Phips/lucid-val-512`. The training corpus contains about 1.17 million 256×256 LUCID tiles across 146 shards; the held-out set contains 136 paired scenes. This is a natural-image dataset, not a game-frame dataset, and the upstream split-separation claim is recorded as dataset-card provenance rather than independently reconstructed photo IDs.
- **CPU smoke training:** latest repeated pilot run **50491189948** trained on 128 unique audited LUCID tiles for 1 epoch and independently evaluated all 136 held-out scenes using the exact Android inference ABI (one 64×64 input tile per call, 128×128 output). Global PULSE PSNR was 27.94696 dB versus 27.93111 dB bicubic (**+0.01585 dB**); mean SSIM was 0.880777 versus 0.879938 (**+0.000839**). The 10th-percentile per-scene PSNR gain was **−0.00898 dB**, the 10th-percentile SSIM delta was **−0.000305**, and only 1/136 scenes lost more than 0.25 dB PSNR. ONNX CPU parity maximum absolute error was approximately 2.4×10⁻⁷. These are smoke-pilot measurements, not production results.
- **Quality gate:** the smoke run ended with **`INSUFFICIENT_TRAINING_SCALE`**, not a scene-quality failure. The new scene-aware checks passed: p10 PSNR gain ≥−0.50 dB, p10 SSIM delta ≥−0.02, and no more than 25% of scenes may lose over 0.25 dB PSNR. Production signing still requires at least 1,000,000 unique audited `LUCID_TILE` samples, 20 completed epochs, at least 100 unique held-out scenes, global PSNR gain ≥0.05 dB and no mean SSIM regression. This run's shortfall was the deliberate CPU smoke profile (128 tiles, 1 epoch); signing was skipped. No approved model package is committed or bundled in the Android app.
- **Full GPU path:** the reusable `full_gpu` workflow now prepares all 146 shards, uses deterministic 128×128 crops, CUDA AMP, resumable checkpoints, audit-hash checks and the strict quality gate. Signing uses an owner-held P-256 secret and a public-key SHA-256 fingerprint pinned into the Android loader. A manual run on this branch automatically invokes the internal Android verification build only after all quality/signature gates pass. A full GPU run has not yet been performed: it requires an available NVIDIA GPU runner and the repository's owner-managed Actions secret/variables.
- **Experimental neural Frame Generation training:** added a separate PULSEFrameInterpolationNet which predicts the middle frame from two adjacent RGB frames, plus a source-video triplet dataset and training loop. Its baseline is linear frame blending with a zero-initialized learned residual head. The video extractor requires explicitly reviewed source licences/training rights and keeps entire source videos in a single train or validation split. Unit tests cover model shape/baseline and source-group isolation. This is training infrastructure only: no user-licensed video corpus has been supplied or trained, no held-out video quality gate or ONNX/Android export exists, and the model is explicitly marked not eligible for Android packaging.
- **No game-performance claim:** the current spatial x2 model uses natural-image training data and is not a complete DLSS replacement. The neural frame-interpolation model is an untrained experimental prototype; it does not yet prove temporal quality or FPS gains in third-party games.
- Added spatial and temporal reconstruction, denoising, frame interpolation, screen-space AO/reflection shader prototypes, plus Vulkan 1.2 hardware ray-query shader for direct-light visibility against a renderer-owned TLAS.
- **PULSE Graphics SDK v1.3 contracts:** added `TemporalReconstructionPacket` for low-resolution current color plus output-resolution history/depth/motion planes; `FrameInterpolationPacket` for two timestamp-ordered color/depth frames and bidirectional motion; and `RayQueryPacket` for a non-null renderer-owned TLAS, depth/normals, finite camera matrices and bounded light/ray settings. Validators reject missing handles, unsupported formats, mismatched extents and invalid frame/time ordering before dispatch.
- **Readiness gates:** Android and C++ policy now agree that temporal reconstruction requires history, frame interpolation requires an adjacent frame pair with bidirectional motion/depth and frame pacing (not a separate temporal-history texture), and hardware ray query requires both Vulkan device features and an actual scene TLAS. These are fail-closed SDK contracts; they do not create the missing native render graph or TLAS builder.
- Unity/Unreal examples are integration boundaries, not complete engine plugins. There is no live native Vulkan render graph, TLAS construction, game frame/depth/motion-vector feed or arbitrary third-party game injection. The app does not claim these graphics effects are active in an unrelated game.
- Latest completed end-to-end internal Android verification: run **50491916755** — success. It applied Parts 1–4, ran Java/JS/Python/C++ tests, validated all Vulkan compute shaders and SPIR-V, built the Android Debug APK, and verified packaged assets and DEX symbols. The APK remained internal; no APK artifact was published or uploaded.

## Part 5 — What's New and PULSE AI Lab <integrated; internal CI and Android package verification passed>

- The animated ten-slide What's New presentation is applied after Part 4, supports first-run display, replay, skip/close, keyboard navigation and reduced-motion preferences.
- A dedicated PULSE AI Lab tab reads the actual Android graphics capability and ONNX Runtime bridge, shows available NNAPI/XNNPACK/CPU providers, model package state and loaded inference provider, and exposes the existing signed-model load/unload lifecycle.
- The training action is deliberately disabled: the current Android bridge provides ONNX inference, not model training. The tab reports training backend unavailable and does not invent epochs, progress, GPU temperature or memory telemetry.
- Integrated internal verification run `50503663796` passed: Part 5 installer tests, full regression suite, JavaScript syntax, Android debug build and packaged asset verification. The run did not publish an APK artifact; the follow-up workflow adds a short-lived internal test artifact for physical-device validation.
- Full on-device training still requires a native training backend, validated GPU compute path, dataset ingestion, thermal/memory guards, checkpoint/resume and independent model-quality gate.

## Not yet verified

- Full-scale PULSE x2 GPU training on the complete audited LUCID corpus, the independent quality gate, owner-key signing and a model-bearing internal APK.
- Loading the approved signed PULSE x2 model on a physical Android device and measuring image quality, tile latency, memory use, thermal behavior, power and sustained inference.
- Physical-device verification of overlay attachment, permission revocation, foreground notification Stop action and layout persistence.
- Overlay permission, foreground-service lifecycle, notification Stop action and drag/position persistence on a physical Android device, including Samsung One UI.
- Long-running overlay battery/thermal behavior across supported OEM devices.
- Final Kotlin / Jetpack Compose shell; Astra WebView remains a temporary migration shell.
- Graphics research capability is not advertised as universal game support.

## Next implementation gates

1. Run physical-device validation for Parts 1–3 and graphics capability discovery, including overlay lifecycle, permissions, Usage Access, Samsung One UI, thermal behavior and memory limits.
2. Configure an available NVIDIA GPU runner and owner-managed P-256 signing secret/fingerprint; train on the full pinned CC0 LUCID corpus, pass the unique-tile/20-epoch/PSNR/SSIM gate, export ONNX and sign the model package. A game-frame dataset would be a separate later requirement for game-specific quality claims.
3. Connect an owned/compatible renderer (Unity, Unreal or native) to real GPU render targets and frame/depth/motion inputs; implement and probe the Vulkan backend/TLAS before enabling the ray-query path.
4. Perform image-quality, latency, FPS, power and thermal measurements on target hardware. Publish the coordinated five-part update only after all five parts pass physical-device and final regression gates. Part 5 is now integrated into the internal build path; public release remains blocked by the open device, model-quality and renderer gates.

## Part 4 — second stage: Neural Runtime and Hardware Ray Query

- Runtime and signed-model lifecycle are connected through the Android plugin and Graphics Lab. Model load/unload methods are included in the DEX and are verified by the internal package checks.
- ONNX Runtime Android 1.18.0 preserves the app's Android API 22 baseline. Native capability reporting exposes NNAPI, XNNPACK and CPU according to the actual runtime binary; NNAPI is not reported as a guaranteed dedicated NPU.
- The data/training/export pipeline is exercised end to end on CPU smoke data. Run **50491189948** repeated the 128-tile/1-epoch pilot: global PSNR gain +0.01585 dB, mean SSIM gain +0.000839, p10 per-scene PSNR gain −0.00898 dB, p10 SSIM delta −0.000305, and 1/136 scenes below −0.25 dB PSNR. ONNX parity maximum error was ~2.4×10⁻⁷. Scene-level guardrails passed, but the model remains unsigned because the smoke profile is far below the required training scale/epoch count and global PSNR threshold.
- The full GPU workflow requires a configured NVIDIA runner, an owner-managed P-256 signing secret and its pinned public-key fingerprint. It will refuse to sign unless unique audited tile counts, training epochs, validation coverage, PSNR and SSIM gates all pass.
- The hardware ray-query shader compiles and validates as SPIR-V for Vulkan 1.2. Native physical-device feature probing, acceleration-structure/TLAS construction and live renderer dispatch remain open.
- Latest completed internal Android verification: run **50491916755** — success. Vulkan/SPIR-V validation, Python syntax and dataset tests, C++ contract/runtime tests, JavaScript regression tests, Android debug build and APK/DEX checks passed. The APK remained internal and was not uploaded or released.
- Post-audit hardening on 2026-12-19: corrected ray-query shadow intensity so unoccluded pixels remain fully lit; added extent/finite-value guards and safe fallback output to the HDR lighting composite; made spatial upscale write a deterministic fallback on extent mismatch; added C++ model-manifest input-tensor memory validation; pinned the owner-trusted PULSE x2 public-key fingerprint in Android; and made the independent benchmark use the exact Android tile ABI.
- No physical-device inference test, full-scale trained model, game-renderer integration or FPS improvement is claimed.
