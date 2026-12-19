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
## Part 4 — PULSE Graphics Lab <implemented in branch; internal CI passed; production renderer integration and physical-device validation pending>

- Added native `PulseGraphicsEngine` policy and `PulseGraphicsAndroidCapabilities` public capability snapshot.
- Added native bridge methods `getGraphicsCapabilities`, `getGraphicsState` and `setGraphicsMode`. Settings are persisted as user preferences and explicitly report that a renderer is not connected.
- Added `PULSE Graphics SDK v1` contract in C++ and JavaScript with frame/ABI/format/dimension/input validation.
- Added original GLSL compute prototypes for spatial reconstruction, temporal reconstruction, denoising, frame interpolation, screen-space AO and approximate screen-space reflections.
- Added Unity and Unreal integration boundary examples and a Graphics Lab UI entry point connected to the existing game session panel.
- Added Java/C++/JavaScript tests and shader compilation checks to the internal Android verification workflow. CI passed in run `50381759479`: 63/63 npm tests, Java policy/session tests, C++ SDK contract tests, all six GLSL kernels compiled, Android Gradle `BUILD SUCCESSFUL`, and packaged JS assets/native DEX classes verified. No APK was uploaded.
- Not yet included: trained neural model weights/inference runtime, production Vulkan render graph/dispatch backend, hardware ray-tracing acceleration-structure implementation, complete shadow/reflection quality pipeline or measured game performance uplift.

## Not yet verified

- Physical-device verification of overlay attachment, permission revocation, foreground notification Stop action and layout persistence.
- Overlay permission, foreground-service lifecycle, notification Stop action and drag/position persistence on a physical Android device, including Samsung One UI.
- Long-running overlay battery/thermal behavior across supported OEM devices.
- Final Kotlin / Jetpack Compose shell; Astra WebView remains a temporary migration shell.
- Graphics research capability is not advertised as universal game support.

## Next implementation gates

1. Validate permissions, overlay lifecycle, stop notification, recovery and Device Bridge state on physical devices.
2. Implement Part 3 Gaming Engine with real game-session detection, profile selection, thermal protection and measurable supported optimizations.
4. Finish Part 4 validation: GLSL compilation, C++/Java/JS contracts, integrated Android package and renderer/device capability verification.: original reconstruction/upscaling, renderer-integrated frame generation research, RTX-style graphics research, Vulkan backends and SDK samples for owned/compatible renderers.
5. Publish the coordinated four-part update only after all four parts pass their respective gates and the final integrated build is validated. The optional cosmic Part 5 is separate and is not included in this release.


## Part 4 — second stage: Neural Runtime and Hardware Ray Query <in progress>

- Added `pulse-graphics-runtime.js` and `runtime/pulse_runtime.h`: model manifest validation, ABI/dimension/precision/size checks, SHA-256 metadata, external signature-verification gate, capability-based NPU/GPU/CPU provider selection, severe/critical thermal blocking and a bounded resource budget with safety reserve.
- Added a dedicated C++ runtime-contract test and CI compilation of all compute shaders against Vulkan 1.2.
- Added `hardware_ray_query.comp`, which uses `GL_EXT_ray_query` and a renderer-owned TLAS to produce direct-light visibility. It requires a Vulkan 1.2-compatible ray-query device, acceleration-structure support, buffer device address and a live renderer integration.
- The ONNX Runtime Android provider adapter and native P-256 ECDSA/SHA-256 model-package verifier are connected, but no trained weights exist yet and the application render graph does not dispatch model inference. Hardware ray query remains a shader rather than a connected native Vulkan backend or full path tracer.
- CI for this new stage is pending. No device performance, FPS uplift, power or thermal results are claimed.


### Part 4 — ONNX Runtime and model-loading integration (2026-12-19)

- Added ONNX Runtime Android as an application dependency; the selected 1.18.0 AAR preserves the existing Android API 22 baseline (official Android AAR build defaults to minSdk 21).
- Native capability reporting now enumerates the providers exposed by the real runtime binary: NNAPI, XNNPACK and CPU. NNAPI is Android's unified accelerator delegate; it does not guarantee dedicated NPU/GPU execution for every node.
- Added a native x2 reconstruction session API for normalized 64x64 RGB tiles, bounded model package staging, ECDSA-signed manifest verification, SHA-256 model digest checks and fixed input/output tensor shapes.
- The model loader rejects unsigned, malformed, oversized or digest-mismatched packages. NNAPI is tried first when present, then XNNPACK, then CPU fallback.
- The repository still has no trained model weights or signed model package. A reproducible PyTorch training, ONNX export/parity-check and external-key signing pipeline has now been added. The runtime adapter is connected, but neural reconstruction is not active until a licensed dataset is used to train and validate weights.
