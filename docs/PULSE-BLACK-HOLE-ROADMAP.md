# Pulse: Black Hole — Implementation Roadmap

Status: plan established; implementation gates depend on completing the legacy source extraction/audit and establishing a reproducible Android build.

## Phase 0 — Baseline and source audit
- Reassemble and extract the split source archive stored under `payload/`.
- Inventory app code, native Android code, assets, dependencies, permissions, build scripts and tests.
- Reproduce the latest Astra 3.2 build and record current test/build status.
- Identify reusable overlay, permission onboarding, native bridge and telemetry components.
- Record security, lifecycle, fake-metric and Android compatibility risks.
- Preserve the current `main` branch; develop on an isolated branch.

Exit gate: reproducible build and a source inventory with verified reusable components.

## Phase 1 — Native foundation
- Establish Kotlin/Compose Android application structure.
- Add app lifecycle, navigation, design tokens and baseline screens.
- Implement Core Runtime, typed result/error model, capability registry and structured logging.
- Add Room persistence and Android Keystore integration.
- Add CI for formatting, static analysis, unit tests and debug APK build.

Exit gate: app installs and launches; core tests pass; no simulated device metrics.

## Phase 2 — Permissions, device bridge and overlay
- Permission onboarding with grant/deny/revoke flows and resume handling.
- Capability discovery for Android SDK, special permissions, Shizuku/ADB and optional Root.
- Native overlay service with explicit consent, foreground-service requirements and safe stop/recovery.
- Telemetry with source, freshness and availability metadata.
- Device profile and permission matrix.

Exit gate: overlay and supported telemetry verified on physical devices; denied permissions fail safely.

## Phase 3 — Gaming and performance
- Game library and session lifecycle.
- Performance profiles based only on supported Android controls.
- Thermal guard, battery-aware sampling and benchmark harness.
- AI recommendations initially advisory; automation actions pass through the policy engine.

Exit gate: measurable before/after tests; no unsupported CPU/GPU overclock claims.

## Phase 4 — Graphics SDK and research modules
- Versioned PULSE Graphics SDK and engine integration samples.
- Vulkan capability detection and GPU-specific backend selection.
- Implement independently testable research prototypes: spatial/temporal reconstruction, optical-flow experiments, denoising and frame interpolation.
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

## Immediate next action
Complete Phase 0. The Git repository currently stores the legacy project as split base64 archive parts plus patch payloads and build scripts; the application source is not checked in as an expanded tree. The archive must be reassembled and audited before safe code migration can begin.
