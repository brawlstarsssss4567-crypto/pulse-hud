# Pulse: Black Hole — Part 2: Device Bridge and Resilient Overlay

**Goal:** Add a strict, permission-aware native Device Bridge and make Black Hole Overlay report verified runtime state without disrupting the audited Astra 3.2 consent flow or Part 1 telemetry contracts.

## Architecture

- `DeviceBridge` provides a narrow allow-list: overlay start, overlay stop, overlay options and approved performance profile selection.
- `PulseTelemetryPlugin` exposes one normalized capability snapshot, one overlay runtime snapshot and one allow-listed action dispatcher.
- `PulseOverlayService` is the source of truth for process-local service/window state. Preferences alone never prove that the HUD is running.
- UI renders capability state and the actual overlay runtime state. Permission/consent blockers take priority over stale runtime errors.
- Existing consent centre is retained; no competing permission flow is added.

## Acceptance checks

1. **Start:** with in-app overlay consent, Android overlay permission, notification consent and notification readiness, a start request moves through STARTING and only becomes RUNNING after the foreground service and the WindowManager view are confirmed attached.
2. **Blocked start:** with any required permission or consent missing, the request fails closed and the UI shows the exact blocker.
3. **Duplicate start:** while already RUNNING or STARTING, another start request does not create a second service/window.
4. **Stop:** stop requests transition to STOPPING, reject a new start until shutdown completes, and become STOPPED only after service/window state is actually cleared.
5. **Revocation:** permission or consent revocation immediately prevents a healthy-running state and causes the native service to stop.
6. **Notification action:** the persistent notification's Stop action uses the same safe shutdown path as the in-app control.
7. **Invalid input:** unknown actions, profiles and overlay anchors are rejected; opacity and scale are clamped to safe bounds.
8. **Capability truth:** GPU load and external-game FPS remain unsupported unless an actual source/integration provides them.

## Test and build gates

- `npm test`: currently 48 passing tests.
- `node --check` for every JavaScript file under `www/js/`.
- HTML ID smoke test: no duplicate IDs.
- Java source structural check.
- GitHub Actions reconstructs Astra 3.2, applies Part 1 then Part 2 patches, runs all tests and builds an internal Android debug package.
- CI verifies Part 1 and Part 2 assets and native DEX methods. No APK artifact is uploaded or published.
- Physical-device validation is still required for Samsung One UI, Android notification permission behavior, overlay revocation, notification Stop action and layout persistence.

## Safety and scope limits

- No arbitrary command or shell bridge; no implicit Root use.
- No unrestricted CPU/GPU clocks, fake GPU temperature, or external game FPS.
- Android/OEM firmware remains authoritative for thermal and clock controls.
- This part does not publish an update or merge to `main`; it is one component of the coordinated four-part update.
