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
- **Training status:** no licensed game-frame dataset, trained checkpoint, ONNX weights or signed model package is present in the repository. The training pipeline exists, but the model has not yet been trained; the native loader correctly disables loading when weights are absent. No image-quality gain or FPS uplift is claimed.
- Added spatial and temporal reconstruction, denoising, frame interpolation, screen-space AO/reflection shader prototypes, plus Vulkan 1.2 hardware ray-query shader for direct-light visibility against a renderer-owned TLAS.
- Unity/Unreal examples are integration boundaries, not complete engine plugins. There is no live native Vulkan render graph, TLAS construction, game frame/depth/motion-vector feed or arbitrary third-party game injection. The app does not claim these graphics effects are active in an unrelated game.
- Android CI run **50478572777** passed end-to-end on this branch: all 70 JS tests, JavaScript syntax, Python training-script syntax, C++ runtime contract, all Vulkan compute shaders and SPIR-V validation, Android Gradle `BUILD SUCCESSFUL`, APK integrity and DEX checks for all PULSE native classes/methods, including model load/unload and thermal/memory guard state strings. The APK remained an internal CI build; no artifact was published or uploaded.

## Not yet verified

- Physical-device verification of overlay attachment, permission revocation, foreground notification Stop action and layout persistence.
- Overlay permission, foreground-service lifecycle, notification Stop action and drag/position persistence on a physical Android device, including Samsung One UI.
- Long-running overlay battery/thermal behavior across supported OEM devices.
- Final Kotlin / Jetpack Compose shell; Astra WebView remains a temporary migration shell.
- Graphics research capability is not advertised as universal game support.

## Next implementation gates

1. Run physical-device validation for Parts 1–3 and graphics capability discovery, including overlay lifecycle, permissions, Usage Access, Samsung One UI, thermal behavior and memory limits.
2. Supply a lawful training dataset consisting of owned/licensed game frames and textures; execute training, record measured validation metrics, export ONNX and sign the model package with a private key kept outside the repository.
3. Connect an owned/compatible renderer (Unity, Unreal or native) to real GPU render targets and frame/depth/motion inputs; implement and probe the Vulkan backend/TLAS before enabling the ray-query path.
4. Perform image-quality, latency, FPS, power and thermal measurements on target hardware. Publish the coordinated four-part update only after all four parts pass physical-device and final regression gates. Part 5 remains separate.

## Part 4 — second stage: Neural Runtime and Hardware Ray Query

- Runtime and signed model lifecycle are connected through the Android plugin and Graphics Lab. Model load/unload methods are included in the DEX and were verified in the final internal CI run.
- ONNX Runtime Android 1.18.0 keeps API 22 compatibility. Native capability reporting exposes NNAPI, XNNPACK and CPU according to the actual runtime binary. NNAPI support is OS/device dependent and is not reported as guaranteed NPU dispatch.
- The PULSE reconstruction training/export/signing workflow is implemented, but actual training awaits owned/licensed image data. No model weights are bundled, so model load controls remain disabled until a signed package is supplied.
- The hardware ray-query shader compiles and validates as SPIR-V for Vulkan 1.2. Native physical-device feature probing, acceleration-structure/TLAS construction and live renderer dispatch are still open.
- Final CI: run **50478572777** — success. It reports 70/70 JavaScript tests, C++ contract tests, Python/JS syntax checks, Vulkan/SPIR-V validation, Android debug build and all APK/Dex package checks successful.
- Post-audit hardening on 2026-12-19: corrected ray-query shadow intensity so unoccluded pixels remain fully lit; added extent/finite-value guards and safe fallback output to the HDR lighting composite; made spatial upscale write a deterministic fallback on extent mismatch; added C++ model-manifest validation that the declared tensor budget can hold the input tensor for INT8/FP16/FP32. Regression tests cover each change.
- Latest end-to-end internal verification: GitHub Actions run **50478572777** — success. Vulkan/SPIR-V validation, Python syntax and dataset tests, C++ contract/runtime tests, JavaScript regression tests, Android debug build, and APK/DEX checks all passed. The APK remained internal and was not uploaded or released.
- No physical-device test, trained-model quality measurement, renderer integration or FPS improvement is claimed.
