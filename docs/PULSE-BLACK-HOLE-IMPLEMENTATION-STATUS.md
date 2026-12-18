# Pulse: Black Hole — Implementation Status

Updated: 2026-12-18

## Phase 0 — Source audit

The selected CI migration baseline is **Astra 3.2**, Capacitor 6 / WebView with Java Android native services. The repository stores source as split archive payloads and native/performance deltas; the CI workflow reconstructs the exact application source before tests and Android build.

Audited existing functionality includes the Astra first-run consent center, five permission/consent groups (telemetry, sensors, overlay, app recognition/usage access, and notifications), native telemetry bridge, foreground overlay service, performance profiles and Android ADPF integration. The existing permission system is preserved; no competing permission manager/onboarding flow was added.

## Implemented — Black Hole Core telemetry and Device Profile slices

- Added `www/js/core/capability-registry.js`: validated metric records with stable ID, value, unit, source, sample timestamp, status and optional note.
- Added `www/js/device/telemetry-contract.js`: shared telemetry contract for Android/WebView sources.
- Updated `www/js/device/telemetry.js` to normalize current device readings into registry metrics and respect existing consent state.
- Updated availability UI in `www/js/app.js` and `www/index.html` to show REAL / ESTIMATED / EXPERIMENTAL / UNAVAILABLE states and explain metric provenance.
- Added `www/js/device/device-profile.js` and native `getDeviceProfile` bridge method.
- Device Profile reports manufacturer/brand/model, product/hardware descriptors, Android release/API/security patch, supported ABIs, CPU core count, total memory, physical display dimensions/density/refresh rate, OpenGL ES version and PackageManager-declared Vulkan feature level/version where available.
- Profile data is gated by the existing telemetry consent and normalized into an immutable typed model. Serial number, IMEI and unique hardware identifiers are not collected.
- Vulkan declarations are device capability metadata, not a full native GPU enumeration, performance benchmark, or guarantee that arbitrary graphics operations are supported.
- External game FPS is not inferred from WebView frame timing. Unsupported GPU and CPU/GPU temperature readings remain unavailable rather than receiving fabricated values.

## Verified locally

- `npm test`: **24 passed, 0 failed**.
- `node --check` passed for `app.js`, `telemetry.js`, `telemetry-contract.js`, `device-profile.js` and `capability-registry.js`.
- Core v3 patch applies to a clean copy of the exact assembled CI baseline with zero fuzz/conflicts.
- GitHub Actions v2 previously built and verified a debug APK; v3 CI is configured to check Device Profile assets and native bridge method. The v3 CI / APK result is pending.

## Not yet verified

- Corrected v3 GitHub Actions run must pass.
- Device Profile and permission lifecycle need physical-device verification, including Samsung One UI.
- The final Kotlin / Jetpack Compose app shell has not yet been migrated; Astra WebView remains a temporary migration shell.
- No graphics research capability is advertised as universal game support.

## Next implementation gates

1. Commit v3 source patch and verify the updated GitHub Actions run, test suite and Android debug build.
2. Validate permissions, overlay lifecycle and Device Profile on a physical Android device.
3. Add a Kotlin / Jetpack Compose application shell and migrate screens behind stable contracts.
4. Expand hardware capability discovery and Gaming Engine integration before automatic game optimization.
5. Only then deepen graphics research, AI/automation, analytics and the signed module ecosystem.
