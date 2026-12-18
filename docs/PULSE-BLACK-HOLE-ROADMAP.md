# Pulse: Black Hole — Implementation Roadmap

Status: product scope and platform architecture approved; Phase 0 source audit completed for Astra 3.1; first Core vertical slice implemented locally and being checked through branch CI.

## Phase 0 — Baseline and source audit <complete>
- Reassemble and inspect the legacy source package and native patches.
- Inventory application code, Android services, assets, dependencies, permissions, build scripts and tests.
- Confirm the selected migration baseline: Astra 3.1, Capacitor 6, Java Android bridge and Node test runner.
- Identify reusable permission onboarding, overlay, telemetry and performance profile behavior.
- Record UI/WebView migration needs, lifecycle, fake-metric and Android compatibility risks.
- Preserve `main`; perform product changes on `pulse-black-hole-foundation`.

Exit gate: source archive inspected, baseline tests reproducible, architecture and migration boundaries documented. Local checks currently satisfy this gate; CI APK compilation is still pending.

## Phase 1 — Native foundation <in progress>
- Establish Kotlin/Compose Android application structure and migration boundary around the existing UI.
- Implement the Core Runtime, typed result/error model, capability registry and structured logging.
- Implement permission/consent model, secure persistence and native device bridge contracts.
- Add Room/SQLite and Android Keystore where required by the first native modules.
- Add CI for formatting, static analysis, unit tests and debug APK build.
- Keep existing screens functional while migrating in independently testable slices.

First delivered slice: first-run access center, separate user consent and OS grants, native enforcement for overlay/Usage Stats/notifications, settings-return refresh, and telemetry provenance contracts. CI and device gates remain open.

Exit gate: app installs and launches; core tests pass; permissions fail closed; no simulated device metrics.

## Phase 2 — Permissions, device bridge and overlay
- Complete device capability discovery for Android SDK, special permissions, Shizuku/ADB and optional Root.
- Harden native overlay service lifecycle, foreground-service requirements, safe stop and recovery.
- Add device profile and permission matrix.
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
