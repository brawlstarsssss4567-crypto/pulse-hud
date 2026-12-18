# Pulse: Black Hole

Pulse: Black Hole is being developed as a full Android platform for device intelligence, game performance, the native HUD, graphics research, AI, automation, analytics and a safe extension ecosystem.

## Four-part coordinated update — not a public release

All four parts are being developed and validated as one coordinated update. The work remains on `pulse-black-hole-foundation`; it will not be merged into `main`, tagged, announced or distributed until all four parts are complete. CI APK builds are for internal verification only and are not published as interim downloads.

1. **Core, telemetry and Device Profile** — implemented and verified by a successful internal Android build.
2. **Device Bridge and Black Hole Overlay** — internal CI passed: all tests, Android debug compilation and packaged native/API verification are green. Physical-device validation remains.
3. **Gaming Engine** — game-session lifecycle, device-aware profiles, thermal guard, performance diagnostics and actions supported by Android/OEM interfaces.
4. **PULSE Graphics Lab** — original PULSE DLSS-style image reconstruction and PULSE RTX-style rendering research, plus a versioned renderer SDK and integration samples for supported game engines.

## Source and migration architecture

The audited starting point is Astra 3.2 (Capacitor 6 + Java Android bridge). This is a migration shell, not the target architecture. The platform target remains Kotlin + Jetpack Compose, with C++/Vulkan for compatible native graphics modules.

The native source of truth is in `native/android/`. The web UI and bridge live under `www/`; automated regression tests are in `tests/`. GitHub Actions reconstructs the audited baseline, applies the versioned Core and update patches, runs the test suite, builds a debug APK and verifies its native bridge classes and app assets. No workflow artifact is published or uploaded during the four-part update.

## Part 1 — Core, telemetry and Device Profile

- Existing Astra consent and permission center preserved.
- Shared capability registry and telemetry provenance contract.
- Availability labels REAL / ESTIMATED / EXPERIMENTAL / UNAVAILABLE.
- Privacy-safe Device Profile using public Android APIs; no IMEI, serial numbers or unique hardware identifiers.
- Unsupported GPU load and external-game FPS remain unavailable.

## Part 2 — Device Bridge and Black Hole Overlay

- `DeviceBridge` exposes only the allow-listed operations `overlay.start`, `overlay.stop`, `overlay.options` and `profile.set`. There is no arbitrary method dispatch, shell execution or implicit Root access.
- `getDeviceBridgeState` and `getOverlayState` expose separate in-app consent, Android permission, service and real window-attachment state.
- Overlay start requires overlay consent, `SYSTEM_ALERT_WINDOW`, notification consent and Android notification readiness.
- A start is only reported as RUNNING after the foreground service and the attached `WindowManager` view are confirmed.
- Duplicate start requests are prevented while a service is starting; a new start is rejected while a previous stop is pending.
- On permission revocation, the service stops and the UI reports a blocked state rather than a healthy HUD.
- The foreground notification includes a direct Stop action. Drag position, size and opacity remain user-controlled and persist locally.

## Local checks

Node.js 18+:

```bash
npm install
npm test
npm run serve
```

Android debug verification additionally requires JDK 17, Android SDK Platform 34 and Build Tools 34.0.0:

```bash
npm run android:debug
```

The internal build version is `3.3.0-dev.2`. The release version is intentionally reserved until all four parts of this update are finished. The coordinated build passed CI for Parts 1 and 2. Physical-device validation on Samsung One UI and other supported Android versions is still required.

## Platform and graphics constraints

Device metrics are marked real, estimated, experimental or unavailable. No fake external-game FPS, GPU temperature or overclock controls are exposed. Android and OEM firmware retain control of CPU/GPU clocks and thermal limits. PULSE DLSS/RTX research will use an owned test renderer and supported Unity/Unreal integrations; it cannot be injected universally into unrelated third-party games without renderer integration and the required frame/depth/motion data.
