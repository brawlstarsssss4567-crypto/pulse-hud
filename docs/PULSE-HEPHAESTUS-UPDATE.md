# Pulse: Hephaestus — Core Runtime Update

Status: first runtime slice implemented on `pulse-black-hole-foundation`; CI verification pending.
Scope: Performance Engine telemetry foundation. This update does not replace Parts 1–5 and does not claim a finished Android dashboard or a production performance optimizer.

## Hephaestus goals

1. Establish a single versioned metric record shared by dashboard, overlay, sessions and analytics.
2. Coalesce telemetry requests so multiple consumers do not independently poll the same source.
3. Enforce foreground lifecycle, per-source sampling budgets and adaptive backoff.
4. Keep metric history bounded and ordered by Android monotonic time.
5. Turn source failures into explicit UNAVAILABLE records rather than zeros or simulated values.

## First implemented slice

### Metric envelope v1

`PulseMetricEnvelope` is immutable and carries metric ID, nullable value, unit, elapsed-realtime nanoseconds, source, status, optional confidence, sample window, reason and schema version. It rejects non-finite numeric values, invalid confidence, unsupported status values and malformed metric IDs.

- REAL requires an actual value.
- ESTIMATED and EXPERIMENTAL require a reason.
- UNAVAILABLE requires a null value and a reason.
- Staleness uses monotonic time; a timestamp in the future fails closed.

### Shared telemetry coordinator

`PulseTelemetryCoordinator` is a pull-driven coordinator with no private thread or hidden background service. The owning Android lifecycle is expected to call `tick()` only while PULSE is active.

- Collectors register once by stable metric ID with a bounded 1–60 second interval.
- Repeated requests inside the interval reuse the already recorded state; they do not call the source again.
- NORMAL, MODERATE and HIGH pressure multiply intervals by 1×, 2× and 4×.
- The ring buffer is bounded (default 256 records, maximum 4096).
- Collector exceptions and malformed/non-monotonic samples become UNAVAILABLE diagnostic records; exception messages are not copied into telemetry.
- The coordinator rejects backward monotonic-clock movement and stops sampling when the foreground lifecycle is inactive.

This first slice supplies the scheduling and contract primitives. It does not yet include Android battery/thermal/memory adapters, lifecycle/plugin wiring, persistent session storage, policy actions or a user-facing analytics screen.

## Validation

The internal Java test covers metric validation, staleness, foreground gating, request coalescing, thermal-pressure backoff, bounded history, lifecycle stop and typed failure behavior. The five-part workflow compiles and runs it alongside existing Core and Graphics contract tests.

## Next implementation gates

1. Inventory the existing Part 1 Android telemetry sources and map each source to Metric Envelope v1.
2. Add public-API adapters for battery, thermal status/headroom, system memory and display mode; do not infer CPU/GPU utilization or game FPS.
3. Connect the coordinator to the existing native plugin and overlay lifecycle without adding a second permission manager.
4. Add session snapshots and bounded persistence with retention controls.
5. Add robust baselines and deterministic, explainable policy evaluation.
6. Measure monitoring overhead and validate lifecycle/permission revocation on physical Samsung and lower-tier devices.

## Explicit non-goals

No root, clock forcing, third-party game process control, unrestricted background polling, wake locks for decorative telemetry, fabricated GPU metrics or guaranteed FPS gains. AI V6 and RTX/DLSS remain separately developed workstreams and integrate only through reviewed contracts.


## Android public-API adapters — Hephaestus slice 2

The existing native telemetry plugin exposes `getHephaestusSnapshot`, backed by `PulseAndroidTelemetryRuntime`. The runtime registers:
- battery percentage and battery temperature from the sticky `ACTION_BATTERY_CHANGED` broadcast;
- Android thermal status (API 29+) and 10-second thermal headroom (API 30+, marked ESTIMATED);
- system available memory and low-memory state from `ActivityManager.MemoryInfo`;
- display refresh rate and CPU core count as device metadata.

CPU utilization, GPU utilization, GPU temperature and external-game FPS are explicitly UNAVAILABLE until an approved vendor/provider or renderer integration exists. Reads are demand-driven: the coordinator is active only during the explicit snapshot call and is immediately deactivated afterwards. No additional permission, wake lock, polling thread or foreground service is introduced.

A static integration regression test is installed into the restored app's `tests/` directory, and the internal DEX check requires the Android adapter class. Android compilation and workflow verification are pending for this commit. No physical-device result is claimed.


## Hephaestus Android telemetry and live panel (2026-12-21)

The app's existing native telemetry plugin exposes `getHephaestusSnapshot`. `PulseAndroidTelemetryRuntime` samples:
- battery percentage and battery temperature using Android's sticky battery broadcast;
- OS thermal status from `PowerManager.getCurrentThermalStatus` (API 29+);
- the 10-second thermal envelope forecast using `PowerManager.getThermalHeadroom` (API 30+), explicitly marked ESTIMATED and queried no more often than every 10 seconds;
- available system RAM and low-memory state using `ActivityManager.MemoryInfo`;
- display refresh rate and the number of processors available to the app runtime.

The existing automation/profile area now contains a compact Hephaestus live telemetry panel. It polls only while the WebView document is visible and stops its timer when the document becomes hidden. Data rows display source status; unsupported CPU utilization, GPU utilization, GPU temperature and external-game FPS are not fabricated and remain UNAVAILABLE.

The panel, native plugin method and Android adapter are integrated by the Part 3 installer. CI is expected to validate Java/Android compilation, JavaScript syntax, generated UI tests and DEX class presence. Physical Samsung One UI validation remains outstanding.
