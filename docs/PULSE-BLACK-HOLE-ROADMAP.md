# Pulse: Black Hole — Four-part Coordinated Update Roadmap

Status: Astra 3.2 source audit completed; Parts 1–3 implemented and internally CI-verified. Physical-device gates for Parts 2 and 3 remain open. No interim release or APK distribution.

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

## Final integrated release gate

The four parts are one coordinated update. Keep all work on `pulse-black-hole-foundation`. Do not merge to `main`, tag, announce or distribute an update or APK until all four parts have passed tests, CI packaging, physical-device validation and final regression checks together.
