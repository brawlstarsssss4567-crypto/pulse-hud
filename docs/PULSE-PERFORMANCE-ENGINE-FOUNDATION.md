# PULSE Performance Engine — Foundation v1

Status: architecture baseline approved; implementation not yet claimed by this document.
Branch: pulse-black-hole-foundation
Scope: Android device-side performance observation and safe adaptive policies. This work does not include AI V6 model development or RTX/DLSS renderer development.

## Goals

1. Build one reliable source of truth for device capability, telemetry, thermal/power state and performance sessions.
2. Separate observation from policy and policy from execution.
3. Prefer public Android APIs and user-visible, reversible actions.
4. Never claim control of CPU/GPU clocks, another app's threads, or third-party game FPS without a supported OEM/renderer integration.
5. Keep monitoring lightweight, lifecycle-aware and privacy-preserving.
6. Make every recommendation explainable and every action auditable.

## Architecture

- **Telemetry Collector**: samples supported Android signals using source-specific adapters.
- **Metric Registry**: validates typed metrics and records source, unit, timestamp, status and confidence.
- **Capability Registry**: describes support by device, API level, permission and provider.
- **Session Manager**: groups samples into bounded performance sessions.
- **Baseline Engine**: computes robust idle, interactive and game-session baselines.
- **Policy Engine**: evaluates thermal, battery, memory, foreground workload and user profile.
- **Action Executor**: applies only allow-listed, reversible PULSE-owned actions.
- **Analytics Store**: persists compact aggregates and selected traces with retention limits.
- **Diagnostics**: reports missing permission, unsupported provider, stale sample and collection failure separately.

## Canonical metric envelope

Every metric must carry:
- `id`: stable namespaced identifier;
- `value`: finite numeric or explicitly typed value;
- `unit`: canonical unit;
- `timestampElapsedRealtimeNs`: monotonic timestamp for ordering;
- `wallClockTimeMs`: optional display timestamp;
- `source`: exact Android API/provider/derived algorithm;
- `status`: REAL, ESTIMATED, EXPERIMENTAL or UNAVAILABLE;
- `confidence`: optional 0..1 only where meaningful;
- `sampleWindowMs`: measurement window;
- `reason`: required for unavailable/estimated/experimental states;
- `schemaVersion`: contract version.

No silent fallback to simulated data. Missing values are unavailable, not zero.

## Initial signal catalogue

| Signal | Preferred source | Constraints |
|---|---|---|
| Battery level/status | BatteryManager / sticky battery intent | Real, OS-reported |
| Battery temperature | Battery intent | Real, sensor resolution varies |
| Thermal status | PowerManager thermal status | API 29+; coarse OS state |
| Thermal headroom | PowerManager thermal headroom | API 30+; estimate, device-dependent |
| RAM available/low-memory | ActivityManager.MemoryInfo | System-wide snapshot, not per-app GPU memory |
| Process memory | Debug/ActivityManager where permitted | App-scoped; sampling cost bounded |
| CPU core count/ABI | Device Profile | Capability metadata, not CPU load |
| CPU frequency/load | No universal public Android API | UNAVAILABLE unless an approved source exists |
| GPU load/frequency/temperature | No universal public Android API | UNAVAILABLE unless vendor/renderer integration exists |
| Refresh rate | Display APIs | Display mode, not game FPS |
| App foreground/session | UsageStats/UsageEvents | Explicit Usage Access consent required |
| PULSE render-loop FPS | PULSE-owned frame loop | Not external-game FPS |
| Network state | ConnectivityManager | State/type, not arbitrary traffic inspection |

## Sampling policy

- Foreground dashboard: adaptive 1–2 second UI refresh; collector may use a slower cadence.
- Overlay: default 1 second for low-cost signals; reduce to 2–5 seconds under thermal/battery pressure.
- Background: no continuous high-rate polling. Use lifecycle-aware work and event-driven OS callbacks.
- High-cost or restricted metrics are opt-in and disabled by default.
- Each collector declares minimum interval, permission, API level, estimated cost and supported devices.
- Coalesce requests from UI, overlay and benchmark so one physical sample serves multiple subscribers.
- Use bounded ring buffers; no unbounded per-frame history.

## Performance profiles

Profiles are policy presets, not privileged hardware controls:
- BLACK HOLE MAX: higher PULSE sampling/visual fidelity within safe limits.
- COMPETITIVE: low UI/overlay overhead and stable cadence.
- BALANCED: default cost/visibility balance.
- BATTERY SAVER: slower polling, reduced animations and fewer background tasks.
- THERMAL SHIELD: lower collection/render workload, pause optional experiments.
- AI ADAPTIVE: policy-selected preset, only within explicit user-approved constraints.

## Safety invariants

- Android thermal protection always takes precedence.
- Do not wake the device or hold a wake lock solely for decorative telemetry.
- Do not request Accessibility, root, VPN or broad usage permissions for basic monitoring.
- Permission revocation immediately disables the corresponding collector/action.
- Every action has preconditions, timeout, rollback/disable path and an audit event.
- No automatic clearing of user data, killing other apps, changing hidden settings or modifying system clocks.
- Avoid persistent notifications unless a foreground service is genuinely required by the active feature.

## Implementation sequence

1. Freeze telemetry envelope and capability semantics.
2. Inventory existing Astra/Part 1 collectors and map them to this contract; do not duplicate them.
3. Add unit tests for validation, monotonic ordering, stale detection and unavailable reasons.
4. Add a shared collector coordinator with lifecycle and interval budgets.
5. Add session recording and bounded in-memory ring buffer.
6. Add robust baseline calculations (median, MAD, percentiles) with minimum sample counts.
7. Add explainable policy evaluation and dry-run mode.
8. Add allow-listed action executor for PULSE-owned workload only.
9. Add device tests and battery/thermal overhead benchmarks.
10. Integrate with UI only after contract and regression tests pass.

## Acceptance gates

- 100% metric records validate or fail with a typed reason.
- No metric is marked REAL without a real OS/provider source.
- Stale data is visibly flagged and never silently reused as current.
- Collector requests are coalesced and bounded.
- Policy decisions are deterministic for the same input snapshot and policy version.
- Every action has a traceable decision and outcome.
- Test suite covers API/permission absence, revocation, lifecycle stop/restart, thermal transitions and malformed samples.
- Physical-device tests on Samsung Galaxy S24 FE and a lower-tier Android device.
- No material battery/thermal regression against a no-monitoring baseline.

## Explicit non-goals

This foundation does not promise fixed FPS, overclocking, universal CPU/GPU telemetry, RAM cleaning, external-game frame capture, root access or vendor-private interfaces.
