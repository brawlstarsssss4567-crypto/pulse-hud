# Pulse: Black Hole Core — Capability Registry and Telemetry Provenance

> Implementation plan for the first new Core vertical slice. Product scope and target architecture are governed by `docs/PULSE-BLACK-HOLE-ARCHITECTURE.md` and `docs/PULSE-BLACK-HOLE-ROADMAP.md`.

**Goal:** Reuse the audited Astra 3.2 permission center and add one typed capability/telemetry contract that can serve the HUD, Gaming Engine, Analytics and AI without invented metrics.

**Architecture:** `CapabilityRegistry` validates and stores typed metric records. `telemetry-contract` normalizes native Android/WebView snapshots, preserving source and sample timestamps. Existing consent state gates protected readings. The availability UI displays real, estimated, experimental and unavailable statuses with provenance. This slice does not introduce a second permission manager or onboarding screen.

**Tech stack:** Existing Capacitor 6 / Java native bridge / vanilla ES modules / Node test runner. This is a staged migration slice, not yet the final Kotlin + Jetpack Compose application shell.

## Global constraints

- Work only on `pulse-black-hole-foundation`; never modify `main`.
- Preserve the existing Astra 3.2 consent center and native permission behavior.
- Do not infer external-game FPS from the WebView frame loop.
- Never fabricate CPU/GPU metrics or temperature values.
- An unavailable metric must carry `value: null`; a real metric requires a source and valid sample timestamp.
- Preserve existing UI and native behavior unless the change is covered by tests.

## Review focus

- Metric records must validate IDs, units, finite values, sample timestamps and status.
- Consent-disabled sensor readings must not be surfaced as live metrics.
- Unsupported GPU and external-game metrics must remain unavailable until a genuine integration provides them.
- Estimates and experimental readings must never be shown as real.
- Existing Astra screens, consent flows and overlay behavior must remain intact.

## Implementation tasks

### Task 1 — Capability registry

1. Add tests for invalid real values, unavailable/null values, duplicate IDs and immutable snapshots.
2. Add `CapabilityRegistry` and validated typed records.
3. Run regression tests.

### Task 2 — Telemetry contract

1. Add normalized metric schemas with source, unit, sample time, status and note.
2. Convert current device snapshots into normalized records while respecting existing consent state.
3. Keep GPU load, CPU/GPU temperatures and external game FPS unavailable without supported sources.
4. Run unit and syntax checks.

### Task 3 — Availability UI

1. Display REAL / ESTIMATED / EXPERIMENTAL / UNAVAILABLE states.
2. Expose metric source/note in the details/hover text.
3. Explicitly label the WebView frame loop as application FPS, not external-game FPS.
4. Keep original screens and access controls.

### Task 4 — Reproducible branch build

1. Package changes as a patch against the exact Astra 3.2 baseline assembled by CI.
2. Apply patch with zero fuzz/conflicts.
3. Run `npm test`, then build Android debug APK in CI.
4. Device validation remains a separate release gate.
