# Pulse: Black Hole — Architecture Baseline

Status: approved architecture baseline; Astra 3.1 source audit completed; first Core vertical slice implemented and awaiting branch CI / device verification.

## Product decisions

- Product: Pulse: Black Hole, a universal Android platform.
- Scope: platform-scale; all product areas are in scope.
- Extension ecosystem: hybrid first-party and verified third-party modules, with a constrained SDK and PULSE STORE.
- AI: hybrid local/cloud, automatic only within user-approved policies; cloud transfer remains user-controlled.
- Security: maximum protection, least privilege, explicit consent, audit trail, emergency stop and rollback where supported.
- Release target: production quality; implementation is phased and each capability must be verified before it is advertised as available.

## Architectural layers

1. **Experience** — Jetpack Compose application, Dashboard, Game Center, Device Center, AI Center, Graphics Lab, Analytics, Security, Overlay Studio and settings.
2. **Ecosystem** — module catalog/store, developer kit, module manifests, signatures, permission review, compatibility checks and isolated execution.
3. **Intelligence** — AI orchestrator, specialist agents, policy engine, analytics and automation.
4. **Engines** — performance, telemetry, graphics integration, overlay, diagnostics, benchmarking and resource management.
5. **Black Hole Core** — Android lifecycle, permission manager, device bridge, event bus, data manager, module manager, security manager and diagnostics.

Upper layers communicate with lower layers only through versioned, typed contracts. UI code must not directly invoke privileged device operations.

## Technology baseline

- Android application and platform services: Kotlin.
- UI: Jetpack Compose with a shared design system.
- Local persistence: Room/SQLite; sensitive secrets protected by Android Keystore.
- Graphics SDK and native algorithms: C++ with Vulkan where supported; GLSL/SPIR-V as appropriate.
- Interop: narrow JNI boundary, versioned Kotlin interfaces and explicit capability discovery.
- Tests: unit, integration, UI, device, performance, security and release verification.

The final Gradle, Android Gradle Plugin, Kotlin, Compose and NDK versions must be selected together after the source/build environment audit; do not guess versions independently.

## Core contracts

- Capability Registry: reports supported, unsupported, restricted and experimental capabilities per device/API/driver.
- Permission Manager: tracks runtime and special permissions, consent, revocation and rationale.
- Device Bridge: exposes only supported Android/OEM interfaces and records provenance of every metric.
- Event Bus: typed, versioned events with bounded queues and lifecycle-aware consumers.
- Policy Engine: validates every AI or automation action against user consent, Android permissions and safety policy.
- Action Engine: executes approved actions and verifies their result.
- Telemetry: every metric carries value, unit, timestamp, source and availability/confidence status.
- Module Manager: verifies package signature, manifest, API compatibility, permissions and resource limits before activation.

## Graphics reality constraints

- DLSS-like reconstruction, frame generation and true ray tracing require game-engine/renderer integration and compatible hardware, drivers and data buffers.
- Capture processing is experimental post-processing; it does not grant access to another app's private render buffers, motion vectors, depth, geometry or materials.
- Generated frames can improve displayed smoothness but do not increase the game's simulation rate and can add latency.
- Android applications cannot generally force CPU/GPU clocks, bypass OEM thermal controls or guarantee a fixed FPS gain.
- GPU memory on many Android devices is shared with system RAM; the app must use reported limits and avoid claiming dedicated VRAM where none exists.
- Every metric must be labelled real, estimated, unavailable or experimental. Never substitute simulated values for device telemetry.

## Migration strategy

The audited Astra 3.1 baseline is a Capacitor 6 / WebView app with Java native services. It is a migration bridge, not the target architecture. The first Core slice adds consent-aware access control and provenance-aware telemetry while preserving the UI. The target platform is a modular Kotlin / Jetpack Compose Android application; legacy web UI remains only behind a controlled boundary until each screen is migrated and verified.

## Definition of done

A module is not complete because its screen or toggle exists. It must have:
1. a typed contract and capability declaration;
2. permission and failure-state handling;
3. observable real behavior or an explicit unsupported state;
4. unit and integration tests;
5. device validation on representative Android/GPU combinations;
6. lifecycle, battery, thermal and security review;
7. documentation and compatibility metadata.
