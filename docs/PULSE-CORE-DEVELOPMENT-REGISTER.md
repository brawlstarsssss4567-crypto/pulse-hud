# PULSE: Black Hole — Core Development Register

Updated: 2026-12-21
Working branch: `pulse-black-hole-foundation`
Release policy: no merge to `main`, public release or APK distribution before coordinated release gates pass.

## Purpose of this register

This is the central index for the non-AI and non-RTX/DLSS platform work. AI V6 and RTX/DLSS remain independent workstreams; their results are integrated only through reviewed, versioned interfaces.

## Workstream status

| Workstream | Baseline | Next gate | State |
|---|---|---|---|
| Black Hole Core / telemetry | Part 1 capability and provenance contracts | audit collectors against Performance contract | implemented baseline |
| Device Bridge | Part 2 allow-listed native bridge | device permission/revocation tests | CI verified; device pending |
| Overlay | foreground service + WindowManager state | attach/stop/revoke/recovery on hardware | CI verified; device pending |
| Gaming Engine | six profiles, UsageEvents, Thermal Guard | Samsung and lower-tier lifecycle tests | CI verified; device pending |
| Performance Engine | ADPF/profile baseline exists | Android source adapters + lifecycle/plugin wiring | Hephaestus coordinator, Android adapters and live panel implemented; CI/device validation pending |
| Analytics | metric contracts exist | session store and statistics pipeline | foundation defined |
| Benchmark | historical test scripts and CI checks | repeatable Android benchmark harness | foundation defined |
| Automation | game recognition/profile switching | deterministic policy and audit trail | partial |
| Security | consent and allow-list baseline | module threat model, audit and rollback | partial |
| Store / SDK | graphics SDK contracts; module concept | signed module manifest and permission model | planned |
| Interface Core | Astra migration shell | Kotlin/Compose migration slices | in migration |
| AI V6 | separate workstream | consume stable telemetry contract | external workstream |
| RTX/DLSS | separate workstream | consume renderer/benchmark contracts | external workstream |

## Verified facts versus open claims

- Part 1–5 code is present on the working branch according to the implementation status document.
- Existing internal CI results are not physical-device validation.
- A successful Android debug build is not a release.
- External-game FPS and GPU load are unavailable without a real integration.
- Performance profiles do not overclock the device or control another app's threads.
- AI and graphics training data uploads do not by themselves prove model training or quality improvement.
- This register is a planning and audit index; a workstream becomes implemented only when code, tests and integration evidence exist.

## Coordination rules

1. Keep all coordinated changes on `pulse-black-hole-foundation`.
2. Make small, reviewable commits and avoid overwriting unrelated work.
3. Every feature must declare API level, permission, source, lifecycle, cost and unsupported states.
4. CI must restore the exact source baseline and test all applicable patches.
5. Physical-device tests must record device/OS/build/commit and reproducible steps.
6. Report REAL, ESTIMATED, EXPERIMENTAL and UNAVAILABLE honestly.
7. Never start paid GPU/cloud compute; use free CPU workflows and user-started free sessions only when explicitly available.
8. Preserve limited laptop storage: prefer metadata, compact logs, bounded caches and cleanup manifests over duplicating datasets or build artifacts.
9. Do not merge to main or publish until the coordinated release gate is signed off.

## Immediate execution queue

- [ ] Inventory Part 1 telemetry collectors and map every metric to the canonical Performance envelope.
- [ ] Identify duplicate sampling paths across Dashboard, Overlay and Gaming Engine.
- [ ] Implement collector coordinator and bounded session ring buffer.
- [ ] Add baseline/statistics calculator and deterministic policy evaluator.
- [ ] Add benchmark protocol and JSON session schema validation.
- [ ] Add lifecycle, permission-revocation, thermal and low-memory tests.
- [ ] Run internal CI and inspect artifacts.
- [ ] Perform physical-device validation on Samsung Galaxy S24 FE and a lower-tier device.

## Change log

- 2026-12-21: established Performance Engine and Analytics/Benchmark foundation documents and central workstream register.


## Pulse: Hephaestus — first runtime slice (2026-12-21)

- Added immutable `PulseMetricEnvelope` v1 with strict REAL / ESTIMATED / EXPERIMENTAL / UNAVAILABLE validation and monotonic staleness checks.
- Added pull-driven `PulseTelemetryCoordinator`: single registration per metric, foreground gating, request coalescing, 1×/2×/4× pressure backoff and bounded ring history.
- Added Java regression coverage and wired the new classes/tests into the coordinated five-part internal build workflow.
- This is a tested-code candidate pending the current GitHub Actions run. Android adapters, existing-source mapping, native plugin wiring, persistent sessions and physical-device validation remain open.


- **Hephaestus Android adapters:** added a native snapshot API for battery, thermal status/headroom, system memory, display refresh rate and CPU core metadata. CPU/GPU utilization, GPU temperature and third-party FPS remain explicitly unavailable. Android compile/DEX validation is pending; dashboard presentation and physical-device verification remain open.


- **Hephaestus UI integration:** native snapshot API is now called by a visible-only telemetry panel. It renders supported Android measurements, pauses polling when the page is hidden, and clearly reports unavailable CPU/GPU metrics instead of synthesizing them. CI and physical-device validation are the next gates.
