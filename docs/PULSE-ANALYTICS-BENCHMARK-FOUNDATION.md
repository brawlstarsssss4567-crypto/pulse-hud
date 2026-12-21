# PULSE Analytics & Benchmark — Foundation v1

Status: architecture and methodology baseline; production benchmark implementation not yet claimed.
Branch: pulse-black-hole-foundation

## Purpose

Provide repeatable, auditable measurements for PULSE itself and supported device signals. Analytics must distinguish measured device behavior from estimates and app-internal metrics.

## Three measurement domains

1. **Device telemetry** — Android-reported battery, thermal, memory, display and supported process signals.
2. **PULSE runtime** — app startup, screen transition, JS/native bridge latency, overlay attach latency, collector cost, dropped samples and PULSE frame pacing.
3. **Renderer integration** — only inside an owned renderer or an explicitly integrated game engine; GPU timings, render resolution, frame pacing, image quality and energy where available.

These domains must not be mixed into one FPS or performance score.

## Benchmark suites

### A. Startup & responsiveness
- Cold start: process absent, launch to first usable frame.
- Warm start: process retained, launch to first usable frame.
- Screen transition: input/action to stable first frame.
- Native bridge round-trip: request to response, with percentile distribution.
- Overlay: request to service start and actual WindowManager attachment, measured separately.

### B. Monitoring overhead
- Idle baseline with monitoring disabled.
- Dashboard active.
- Overlay active.
- Gaming session active.
- Stress/thermal constrained mode.
Record CPU time only when a reliable process-scoped source exists; otherwise report unavailable. Also record sample rate, dropped samples, memory delta, wakeups where supported, battery/thermal state and duration.

### C. Stability and lifecycle
- 30-minute and 2-hour soak tests.
- Screen off/on and app background/foreground.
- Permission grant/revoke.
- Service stop/restart and process recreation.
- Thermal status transitions.
- Low-memory callbacks and pressure.

### D. Supported renderer benchmark
- Fixed scene, camera path, render settings and device state.
- Warm-up frames excluded.
- At least 3 independent runs; report median and p90/p95.
- Capture frame-time distribution, not just average FPS.
- Record resolution, refresh rate, thermal state, battery state and renderer/backend.
- Image-quality metrics require paired reference images and exact alignment; report PSNR/SSIM plus visual artifact review.
- Frame interpolation must report generated-frame cadence separately from simulation FPS and include latency.

## Statistical rules

- Store raw bounded samples where privacy and storage policy permit; retain aggregate summaries by default.
- Report median, p90, p95, min/max, sample count and confidence/limitations.
- Never compare runs with materially different thermal state, power mode, display refresh rate or scene configuration without flagging the confounder.
- Do not cherry-pick the best run. Report all valid runs and explain exclusions.
- A performance improvement requires a predeclared metric, baseline, minimum sample count and repeatable positive change.
- A score without methodology, device context and source provenance is not a benchmark.

## Session record schema

Required fields:
- `schemaVersion`, `sessionId`, `suiteId`, `startedAt`, `endedAt`;
- `deviceProfileHash` (privacy-safe, non-unique profile only);
- `appVersion`, `gitCommit`, `branch`, `buildType`;
- `testConfig`, `environment`, `permissionSnapshot`;
- `metrics[]` with metric envelope and sample count;
- `summary` with median/p90/p95 and explicit units;
- `validity`: PASS, FAIL, INCONCLUSIVE;
- `limitations[]`, `events[]`, `artifactHashes[]`.

Do not include IMEI, serial number, account identifiers, raw package usage history or unrelated app content.

## Result states

- PASS: all preconditions met and thresholds satisfied.
- FAIL: valid run, threshold violated or regression detected.
- INCONCLUSIVE: insufficient samples, confounded environment or unsupported telemetry.
- INVALID: malformed data, wrong build/scene, missing provenance or test protocol violation.

## First benchmark gates

1. Establish no-monitoring baseline on each device.
2. Measure collector-only overhead.
3. Measure dashboard and overlay incremental overhead.
4. Validate thermal/battery adaptive sampling.
5. Measure startup, bridge and overlay attach latency.
6. Run lifecycle/soak tests.
7. Publish reproducible JSON result and human-readable summary.
8. Only then add a composite score, and only if its weighting is justified and transparent.

## Release criteria

- Tests run on at least two Android performance tiers.
- Every result links to exact commit and build.
- Benchmark harness validates units, sample counts and environment.
- No synthetic or estimated metric enters a REAL score.
- Performance claims include device, OS, profile, workload and repeated-run statistics.
- Baseline and candidate artifacts are retained and hash-verifiable.
