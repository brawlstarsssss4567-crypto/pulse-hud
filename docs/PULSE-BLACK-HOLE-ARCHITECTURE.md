# Pulse: Black Hole — Architecture Baseline

Status: product scope and target architecture approved; Astra 3.2 migration baseline audited; Core telemetry and Device Profile implemented; Device Bridge and Overlay implemented locally as Part 2.

## Product decisions

- Product: Pulse: Black Hole, a universal Android platform.
- Scope: platform-scale; all product areas are in scope.
- Extension ecosystem: hybrid first-party and verified third-party modules, with a constrained SDK and PULSE STORE.
- AI: hybrid local/cloud, automatic only within user-approved policies; cloud transfer remains user-controlled.
- Security: maximum protection, least privilege, explicit consent, audit trail, emergency stop and rollback where supported.
- Release target: production quality; four major update parts are integrated and validated before a single coordinated release.

## Architectural layers

1. **Experience** — Kotlin/Jetpack Compose target UI: Dashboard, Game Center, Device Center, AI Center, Graphics Lab, Analytics, Security, Overlay Studio and settings.
2. **Ecosystem** — module catalog/store, developer kit, module manifests, signatures, permission review, compatibility checks and isolated execution.
3. **Intelligence** — AI orchestrator, specialist agents, policy engine, analytics and automation.
4. **Engines** — performance, telemetry, graphics integration, overlay, diagnostics, benchmarking and resource management.
5. **Black Hole Core** — Android lifecycle, permission manager, device bridge, event bus, data manager, module manager, security manager and diagnostics.

Upper layers communicate with lower layers only through versioned, typed contracts. UI code must not directly invoke privileged device operations.

## Audited migration baseline

Astra 3.2 is a Capacitor 6 / WebView application with Java Android services. It already contains first-run consent UI, permission groups for telemetry, sensors, overlay, app recognition/usage access and notifications, as well as native telemetry and overlay components. These audited components are retained during migration; no duplicate consent manager is introduced.

The Core telemetry slice adds a shared capability registry and provenance-aware metric contract. Device Profile adds privacy-safe Android hardware/OS metadata. Device Bridge provides an allow-listed, capability-aware native action API. Black Hole Overlay uses a foreground service and reports runtime health only after confirming the service and attached WindowManager view. Astra WebView remains a temporary migration shell; Kotlin/Jetpack Compose remains the target application UI.

## Technology target

- Android application and platform services: Kotlin.
- UI: Jetpack Compose with shared design tokens and adaptive navigation.
- Local persistence: Room/SQLite; sensitive secrets protected by Android Keystore.
- Graphics SDK and native algorithms: C++ with Vulkan where supported; GLSL/SPIR-V as appropriate.
- Interop: narrow JNI boundary, versioned Kotlin interfaces and explicit capability discovery.
- Tests: unit, integration, UI, device, performance, security and release verification.

## Core contracts

- Capability Registry: reports supported, unsupported, restricted and experimental capabilities per device/API/driver.
- Permission Manager: tracks existing user consent and Android runtime/special permission state, including revocation and rationale.
- Device Profile: normalized privacy-safe device metadata, excluding serial numbers, IMEI and unique hardware identifiers.
- Device Bridge: allow-listed actions only, with normalized capability, permission, error and runtime-state responses.
- Overlay Runtime: service-running and WindowManager-attached states are distinct; persisted configuration is not proof of a live overlay.
- Event Bus: typed, versioned events with bounded queues and lifecycle-aware consumers.
- Policy Engine: validates every AI or automation action against user consent, Android permissions and safety policy.
- Action Engine: executes approved actions and verifies their result.
- Telemetry: every metric carries value, unit, timestamp, source and availability/confidence status.
- Module Manager: verifies package signature, manifest, API compatibility, permissions and resource limits before activation.

## PULSE Graphics SDK v1

The Graphics Lab has a versioned frame descriptor and feature-policy boundary. Renderer integrations must provide color, depth, normals, motion-vector and history resources with explicit formats, frame timing and synchronization. Frame interpolation requires forward and reverse motion vectors, both adjacent frames and frame pacing; screen-space reflections require view normals and depth; hardware ray tracing requires runtime ray-query and acceleration-structure support. The shader suite contains original compute prototypes for spatial Catmull-Rom reconstruction, temporal reprojection, depth-aware bilateral denoising, bidirectional motion-vector interpolation, screen-space AO and approximate SSR. It does not yet include trained model weights or a production neural inference runtime.

Android PackageManager/Vulkan declarations are only discovery hints. Native Vulkan integration must enumerate physical-device extensions, queue families, formats, limits and synchronization support before dispatch. The app persists user intent but leaves rendererIntegrated false until a compatible renderer registers. These contracts and six GLSL kernels passed internal CI run `50381759479`, alongside 63/63 npm tests, Java/C++ tests, Android Gradle and packaged DEX/assets verification. This CI result does not replace physical-device or image-quality testing.

## Graphics reality constraints

- PULSE DLSS-style reconstruction, frame generation and true ray tracing require game-engine/renderer integration and compatible hardware, drivers and data buffers.
- Capture processing is experimental post-processing; it does not grant access to another app's private render buffers, motion vectors, depth, geometry or materials.
- Generated frames can improve displayed smoothness but do not increase the game's simulation rate and can add latency.
- Android applications cannot generally force CPU/GPU clocks, bypass OEM thermal controls or guarantee a fixed FPS gain.
- GPU memory on many Android devices is shared with system RAM; the app must use reported limits and avoid claiming dedicated VRAM where none exists.
- Every metric must be labelled real, estimated, unavailable or experimental. Never substitute simulated values for device telemetry.

## Migration strategy

The audited Astra 3.2 baseline is a migration bridge, not the target architecture. Preserve verified native behavior while moving stable contracts and screens into Kotlin / Jetpack Compose in independently testable slices. Do not perform a single high-risk rewrite before the native shell and CI are stable.

## Definition of done

A module is not complete because its screen or toggle exists. It must have:
1. a typed contract and capability declaration;
2. permission and failure-state handling;
3. observable real behavior or an explicit unsupported state;
4. unit and integration tests;
5. device validation on representative Android/GPU combinations;
6. lifecycle, battery, thermal and security review;
7. documentation and compatibility metadata.
