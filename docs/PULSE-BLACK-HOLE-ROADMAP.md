# Pulse: Black Hole — Implementation Roadmap

Status: product decisions and target architecture approved; Astra 3.2 source audit completed; Core telemetry and Device Profile slices implemented locally.

## Phase 0 — Baseline and source audit <complete>

- Reconstruct and inspect the split legacy source package and native/performance patches.
- Confirm CI build baseline: Astra 3.2, Capacitor 6, Java Android bridge and Node test runner.
- Inventory existing permission center, telemetry, overlay service, performance profiles and ADPF integration.
- Identify migration boundaries and remove assumptions about simulated metrics.
- Keep `main` untouched; implementation remains in `pulse-black-hole-foundation`.

Exit gate: exact CI baseline audited; core source tests reproducible; architecture and migration boundaries documented. Local criteria are met.

## Phase 1 — Core contracts and native foundation <in progress>

- Add the capability registry and common telemetry schema with source, sample time and confidence/status.
- Preserve and reuse the audited Astra consent center; keep user consent distinct from Android OS grants.
- Route device metrics to the same typed contract for HUD, Game Engine, Analytics and AI.
- Add a privacy-safe Device Profile using Android APIs: model/OS/API/ABIs, CPU core count, memory, display metrics, OpenGL ES and declared Vulkan features.
- Do not collect serial numbers, IMEI or unique hardware identifiers.
- Establish Kotlin/Compose application shell and migration boundary around the legacy UI.
- Add Room/SQLite and Android Keystore where required by native modules.
- Keep CI for source tests and debug APK build.

First delivered slices: shared capability registry, telemetry normalization, provenance labels in the availability UI, consent-aware telemetry mapping, privacy-safe Device Profile and regression tests (24/24 currently passing locally).

Exit gate: branch CI passes, debug APK installs/launches, and no fabricated device metrics appear.

## Phase 2 — Permissions, device bridge and overlay

- Complete device capability discovery for Android SDK, special permissions, Shizuku/ADB and optional Root.
- Harden native overlay service lifecycle, foreground-service requirements, safe stop and recovery.
- Add device profile compatibility matrix and permission matrix.
- Validate telemetry provenance, freshness and platform availability.

Exit gate: overlay and supported telemetry verified on physical devices; denied/revoked permissions fail safely.

## Phase 3 — Gaming and performance

- Game library and session lifecycle.
- Performance profiles based only on supported Android controls.
- Thermal guard, battery-aware sampling and benchmark harness.
- AI recommendations initially advisory; automation actions pass through the policy engine.

Exit gate: measurable before/after tests; no unsupported CPU/GPU overclock claims.

## Phase 4 — Graphics SDK and research modules

- Versioned PULSE Graphics SDK and engine integration samples.
- Vulkan capability detection and GPU-specific backend selection.
- Independently testable research prototypes: spatial/temporal reconstruction, optical-flow experiments, denoising and frame interpolation.
- Capture-mode feasibility tests with latency, quality and battery measurements.
- Ray tracing only on compatible devices and integrated renderers.

Exit gate: supported device matrix, objective quality/latency/performance data, and explicit experimental labels.

## Phase 5 — AI, automation and analytics

- Local/cloud AI routing with separate user consent.
- Specialist agents behind a single orchestrator and policy engine.
- Workflow engine, audit log, emergency stop and rollback where supported.
- Session history, reports and privacy controls.

Exit gate: deterministic policy tests, consent tests, bounded background work and user-visible action history.

## Phase 6 — Ecosystem and store

- Signed module manifests, API versioning and permission declarations.
- Sandboxed/declarative extension runtime with resource limits.
- Local official catalog first; online store and developer portal later.
- Never load arbitrary third-party native code into the app process.

Exit gate: signature, permission, compatibility, isolation and update tests.

## Phase 7 — Production hardening

- Device/OEM compatibility matrix and long-duration stability testing.
- Security review, privacy/export/delete tests, accessibility and localization.
- Battery/thermal regression tests, crash diagnostics and release signing.
- Release candidate, staged rollout and rollback procedure.

Exit gate: all production release criteria pass; unsupported capabilities remain clearly unavailable.
