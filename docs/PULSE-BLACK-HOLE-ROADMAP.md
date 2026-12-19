# Pulse: Black Hole — Four-part Coordinated Update Roadmap

Status: Parts 1–3 are implemented; Part 4 first-stage reconstruction/lighting is implemented and its second-stage runtime/ray-query work is now in progress. Part 4 passed run `50381759479` (63/63 npm tests, Java/C++ contracts, six GLSL compiles, Android Gradle build and APK DEX/assets verification). Physical-device and production renderer gates remain open. No interim release or APK distribution.

## Part 1 — Core, telemetry and Device Profile <implemented; CI passed>

- Preserve the audited Astra consent center.
- Add a shared capability registry and typed telemetry provenance.
- Normalize native Android and WebView readings for HUD, Gaming Engine, Analytics and AI.
- Clearly label REAL / ESTIMATED / EXPERIMENTAL / UNAVAILABLE.
- Add privacy-safe Device Profile using public Android APIs; do not collect unique device identifiers.

Exit gate: 24 tests pass, Android debug APK compiles and packaged Core/Device Profile assets and native methods are verified. This gate has passed in CI.

## Part 2 — Device Bridge and Black Hole Overlay <implemented; internal CI passed; physical-device validation pending>

- Add a strict native action allow-list and normalized capability snapshot.
- Expose the actual overlay foreground-service and WindowManager attachment state.
- Enforce existing user consent, Android overlay permission and notification readiness.
- Prevent duplicate start requests and starts while stopping.
- Stop safely on permission/consent revocation.
- Add an explicit Stop action to the foreground-service notification.
- Persist user-controlled overlay layout options and enforce safe bounds.
- Run 48 regression tests, JavaScript syntax checks, Android Gradle build and packaged native/asset verification in CI. All passed.

Exit gate: physical-device checks confirm overlay start, stop, permission revocation, notification action, lifecycle recovery and layout persistence. Internal CI/package verification has passed.

## Part 3 — PULSE Gaming Engine <implemented; internal CI passed; physical-device validation pending>

- Recognize foreground games using Android Usage Access only after the user grants both in-app consent and the Android permission.
- Keep a durable foreground event state across incremental polls; fail closed when consent, permission or automation is disabled.
- Provide BLACK HOLE MAX, COMPETITIVE, BALANCED, BATTERY SAVER, THERMAL SHIELD and AI ADAPTIVE policies.
- Track an explicitly identified game session separately from generic app foreground time.
- Use public Android thermal/power signals to reduce PULSE HUD workload when the device is hot or power saving is active.
- Keep external-game FPS and GPU load unavailable unless a supported real integration provides them. Do not claim CPU/GPU overclocking or control of another app's threads.
- CI verification: 57/57 regression tests, Java Gaming Engine and UsageEvents reducer tests, JavaScript syntax, Android debug Gradle build and packaged native/asset verification passed in run `50369840854`. The internal APK was not uploaded.

Physical-device gate remains open:
- Verify game recognition and session continuity on target devices, including Samsung One UI.
- Exercise Usage Access/consent revocation, long-running sessions, thermal transitions and recovery.
- Collect repeatable before/after measurements only where supported real telemetry exists. No external-game FPS uplift is claimed.
## Part 4 — PULSE Graphics Lab: original DLSS-style and RTX-style research

- Create an original PULSE image reconstruction/upscaling pipeline and model interface; do not copy NVIDIA proprietary code or brand assets.
- Build an owned test renderer first, with known color/depth/motion inputs and repeatable quality/latency measurements.
- Research temporal/spatial reconstruction, denoising, artifact mitigation and optional AI-based detail enhancement.
- Prototype frame interpolation only with measured motion/latency behavior; distinguish displayed frame pacing from game simulation FPS.
- Build PULSE RTX-style renderer features (screen-space effects and Vulkan ray-tracing paths only on compatible devices/renderers), including shadows, reflections, ambient occlusion and lighting research.
- Implement Vulkan capability detection and GPU backend selection with safe fallbacks.
- Provide versioned PULSE Graphics SDK and Unity/Unreal integration samples. Arbitrary third-party games are not promised to support injection or external-frame reconstruction without renderer integration and the necessary buffers.

Exit gate: original algorithms, owned renderer, compatible integration samples, supported-device matrix, objective image-quality/latency/thermal measurements and honest experimental labels.

### Part 4 implementation status

Implemented and internally CI-verified in the coordinated branch:
- Native graphics policy and Android capability bridge.
- Versioned JavaScript/C++ frame contracts with strict format, dimension, ABI and input validation.
- Frame interpolation requires forward and reverse motion vectors, depth, adjacent frames and frame pacing.
- Screen-space reflections require depth and view normals; hardware ray tracing requires runtime ray-query and acceleration-structure support.
- Original GLSL prototypes for spatial reconstruction, temporal reprojection, denoising, motion-vector frame interpolation, screen-space AO and approximate SSR.
- Graphics Lab UI and persisted preference bridge.
- Unity and Unreal integration boundary samples.
- CI run `50381759479`: 63/63 npm tests, Java Gaming/Graphics policy tests, C++ SDK contract tests, all six GLSL kernels compiled, Android Gradle build succeeded, and packaged JS assets/native DEX classes verified. No APK artifact was uploaded.

Still required before Part 4 can be called production-complete:
- Validate shader output and frame pacing inside an owned test renderer.
- Implement/verify the actual Vulkan native backend, runtime extension probing, resource lifetime and synchronization.
- Add trained model weights and a real inference backend before calling any path neural.
- Complete hardware ray-query/acceleration-structure and higher-quality shadow/reflection pipelines.
- Measure image quality, latency, thermal impact and power.
- Verify on the Samsung Galaxy S24 FE and at least one lower-tier Android device. The native app does not inject into unrelated games.

## Planned Part 5 — PULSE Cosmic Experience (separate update)

The user wants a cinematic launch and onboarding experience themed around the PULSE Black Hole identity:
- A short black-hole-inspired launch animation with an accretion disk, gravitational lensing and a transition into the app's core interface.
- On first entry after the coordinated update, a skippable feature-introduction video that presents the four update parts and ends with a black-hole reveal.
- Replay from What's New / Settings, captions, localized copy, reduced-motion alternative, offline-safe poster/animation fallback and no blocking dependency on streaming media.
- Respect Android startup time, battery, reduced-motion accessibility and lower-end device constraints. Do not start implementation in Part 4; keep this as a separately scoped Part 5.

## Final integrated release gate

The four parts are one coordinated update. Keep all work on `pulse-black-hole-foundation`. Do not merge to `main`, tag, announce or distribute an update or APK until all four parts have passed tests, CI packaging, physical-device validation and final regression checks together.


### Part 4 — second stage started (2026-12-19)

- Added a versioned neural-runtime contract for signed model manifests, precision and tensor limits, NPU/GPU/CPU provider selection, thermal blocking and GPU-memory safety reserves.
- Added a Vulkan ray-query compute shader for direct-light visibility/contact shadows. Unlike the first-stage screen-space shadow approximation, this shader traces against a renderer-owned top-level acceleration structure.
- Extended CI to compile shaders against Vulkan 1.2 and run dedicated C++ runtime-contract tests, in addition to the existing SDK and Android checks.
- Android ONNX Runtime integration is now wired through NNAPI/XNNPACK/CPU providers with a signed model loader; weights are still absent. Native Vulkan physical-device probing, TLAS construction and live render-graph dispatch remain open. Renderer integration is not active in the WebView shell.
- The second-stage work is not complete until runtime integration, shader validation on representative GPUs, objective performance/thermal measurements and physical-device tests pass.


### Part 4 — Android inference runtime increment (2026-12-19)

- Added the ONNX Runtime Android dependency and native runtime provider enumeration.
- Real provider order: NNAPI, XNNPACK, CPU. NNAPI is a unified Android accelerator delegate, not a guarantee of NPU use; graph partitions may run on CPU.
- Added a fixed x2 neural reconstruction session interface and ECDSA/SHA-256 signed model package loader.
- Model weights are not yet present. The PyTorch training, ONNX export/parity-check and external-key signing pipeline has been added; a licensed dataset and actual training run remain required. No trained model quality or FPS benefit is claimed.


### Verified runtime integration status (2026-12-19)

- ONNX Runtime Android 1.18.0 is packaged in the Android debug APK; this version preserves the app's API 22 baseline.
- The native plugin exposes model-state, load and unload actions; the Graphics Lab uses those actions and reports the actual provider returned by ONNX Runtime.
- Model loading verifies the external ECDSA signature, manifest ABI, model size and SHA-256 digest before creating the session. No model weights are currently available, so no training or quality gain is claimed.
- Final internal CI run 50450168753 passed: 69 JavaScript tests, C++ contracts, Python syntax, Vulkan/SPIR-V validation, Android Gradle build and APK/DEX checks.
- Physical-device tests, licensed-data training and a live renderer/TLAS integration remain release gates.


### Thermal and memory safety gate (2026-12-19)

- The model loader checks Android thermal status before copying/staging the model package. On Android 10+ it refuses a load at SEVERE or CRITICAL thermal status.
- Before allocating the ONNX session it checks ActivityManager low-memory state and available RAM. It reserves twice the model file size plus 128 MiB for runtime/tensor overhead.
- The Graphics Lab reports a user-readable reason when Thermal Guard or the RAM budget blocks a load.
- CI run 50450676093 passed with 70/70 JS tests, Android debug build, Vulkan/SPIR-V checks and DEX verification.
