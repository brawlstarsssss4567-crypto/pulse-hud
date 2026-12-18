# Pulse: Black Hole Core — Permission Center and Telemetry Contracts

> Implementation plan for the first native Core vertical slice. Product scope and architecture are governed by `docs/PULSE-BLACK-HOLE-ARCHITECTURE.md` and `docs/PULSE-BLACK-HOLE-ROADMAP.md`.

**Goal:** Add a first-run access center, explicit per-capability consent, Android-side enforcement, permission refresh after returning from Settings, and typed telemetry provenance without breaking the existing Astra UI.

**Architecture:** The UI talks to `PermissionCenterController` and `PermissionManager`; the manager persists user consent and calls the native `PulseTelemetry` bridge. The Android plugin independently checks consent and OS grants before privileged actions. The `CapabilityRegistry` normalizes measurements into `real`, `estimated`, `unavailable`, or `experimental` records. Existing UI controls remain the front end; duplicate overlay controls are removed.

**Tech stack:** Existing Capacitor 6 / Java native plugin / vanilla ES modules / Node test runner. This is a staged migration slice, not yet the final Kotlin + Jetpack Compose application shell.

## Global constraints

- Work only on `pulse-black-hole-foundation`; never modify `main`.
- Never request an Android permission without the user's explicit in-app consent and a direct user action.
- App consent and Android OS permission are separate states.
- Revoking consent must disable the dependent feature.
- Recheck special permissions when the app returns from Android Settings.
- Never fabricate CPU/GPU metrics or imply that WebView FPS represents an external game's FPS.
- Preserve existing UI and native behavior unless the change is covered by tests.

## Review focus

- A denied or unsupported permission must fail closed.
- An in-app consent toggle must never silently open Android Settings.
- A Settings return must update the visible status without requiring an app restart.
- The service must not start or continue after overlay consent is revoked.
- Unavailable metrics must have `value: null`; real metrics must include source and sample timestamp.

## Implementation tasks

### Task 1 — Core contracts and permission state

1. Add failing tests for telemetry provenance and permission-center behavior. **RED:** tests fail while the contracts are absent.
2. Add `CapabilityRegistry`, `PermissionManager`, and `PermissionCenterController`. **GREEN:** consent and OS grant state are independent; permission requests are blocked until consent.
3. Run `npm test` and verify all prior tests remain green.

### Task 2 — User-facing onboarding and access center

1. Add first-run modal with separate Pulse consent and Android permission actions for overlay, Usage Stats, and notifications.
2. Add a persistent access-center entry in the Device page.
3. Remove duplicate dynamically injected overlay controls; keep one overlay control surface.
4. Refresh state on `focus`, `pageshow`, and `visibilitychange`.
5. Guard gaming automation and overlay launch on the shared permission state.

### Task 3 — Native permission enforcement

1. Add native access snapshot and consent persistence.
2. Require overlay consent and overlay OS permission before service start.
3. Require Usage Stats consent before opening Usage Access settings or enabling app-detection automation.
4. Request Android 13+ notification permission only after consent.
5. Stop overlay and disable automation on consent revocation.

### Task 4 — Provenance-aware telemetry

1. Normalize device measurements into shared metric records.
2. Keep GPU load, CPU/GPU temperatures, and external game FPS unavailable unless an actual supported source provides them.
3. Verify status, source, value and timestamp in unit tests.

### Task 5 — Reproducible branch build

1. Package the implementation as a patch against the archive-backed repository layout.
2. Apply it after the base archive and Astra 3.1 delta are restored in GitHub Actions.
3. Run the existing test suite and build the Android debug APK in CI.
4. Verify the branch commit and workflow result; physical-device verification remains a separate release gate.
