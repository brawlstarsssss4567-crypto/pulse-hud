# Pulse: Black Hole — Implementation Status

Updated: 2026-12-18

## Source audit — completed for the selected Astra 3.1 baseline

The selected source archive is `PULSE-HUD-Astra-3.1-source.zip`. It is a Capacitor 6 / WebView app with Java native services, not yet the final Kotlin / Jetpack Compose project. The source includes an Android telemetry bridge, foreground overlay service, performance profiles and a Node test suite. Reusable behavior is being migrated behind explicit contracts; the legacy application is not being treated as the final architecture.

The initial source test baseline passed 12 tests. The first Black Hole Core implementation adds tests for permission onboarding, consent separation, settings-return refresh and telemetry provenance.

## Implemented — first Black Hole Core vertical slice

- `CapabilityRegistry`: validates typed measurements and stores source, sample time, unit and `real`, `estimated`, `unavailable` or `experimental` status.
- `PermissionManager`: stores user consent separately from Android OS grants; privileged permission requests require prior explicit Pulse consent.
- `PermissionCenterController`: common view model for first-run onboarding and later access management.
- First-run access center for overlay, Usage Stats and notifications, plus a persistent entry in Device settings.
- Native Android consent persistence and enforcement in the `PulseTelemetry` plugin.
- Android 13+ notification runtime request through the Capacitor permission callback flow.
- Permission-state refresh after returning from Android Settings (`focus`, `pageshow`, `visibilitychange`).
- Overlay service guard and consent revocation handling.
- Shared provenance-aware telemetry records; unavailable external game FPS and unsupported CPU/GPU measurements remain null.
- Duplicate dynamic overlay controls removed; existing overlay controls remain the single entry point.

## Verified locally

- `npm test`: **31 passed, 0 failed**.
- `node --check` passed for the new core/device modules and edited runtime modules.
- HTML/CSS smoke check: **119 unique IDs, no duplicates**, access-center markup and styling present.
- Patch archive integrity verified with `unzip -t`.

## Not yet verified

- Android APK compilation has not yet been executed in this local environment because Android SDK and installed Node dependencies are unavailable.
- Native Java changes require the branch GitHub Actions build to pass.
- Permission, service and overlay behavior must be verified on a physical Android device, including Samsung One UI.
- The Kotlin / Jetpack Compose application shell has not yet been migrated; Astra WebView remains the temporary UI shell.

## Next implementation gates

1. Run the branch CI build and inspect the resulting APK.
2. Verify onboarding, permission denial/revocation, overlay lifecycle and foreground-service recovery on a physical Android device.
3. Establish the Kotlin / Jetpack Compose shell and move current screens behind a controlled migration boundary.
4. Add Device Profile and further telemetry contracts before expanding gaming automation.
