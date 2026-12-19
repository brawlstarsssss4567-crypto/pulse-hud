# PULSE Part 5 — What's New presentation

A first-run, animated onboarding presentation for PULSE: BLACK HOLE.

## Contents
- `pulse-whats-new.js` — slide content, first-run display, replay trigger, keyboard navigation, skip/close and completion persistence.
- `pulse-whats-new.css` — responsive visual system, subtle orbital/nebula motion, slide transitions and reduced-motion support.
- `pulse-black-hole-refresh.css` — refreshed application-wide Black Hole visual system for dashboard cards, navigation, controls, AI Lab and Graphics Lab.
- `apply-part5.mjs` — copies assets into the Android WebView app's `www/` folder and adds stylesheet/script references to `www/index.html`.
- `tests/part5.test.mjs` — installer integration and idempotence tests.

## Apply to the app source
From the application project root, run:

```sh
node payload/part5/apply-part5.mjs .
```

The installer expects the app's built web root at `www/index.html`. Run it after the web app files are available and before packaging/syncing the Android app.

## UX behavior
- Automatically opens on first launch.
- Remembers completion in local storage.
- The floating **Что нового** control opens the tour again.
- Supports Next, Back, Skip, close, Escape and arrow-key navigation.
- Adapts to mobile screens and `prefers-reduced-motion`.

## Accuracy of feature claims
DLSS and RTX slides describe PULSE's own research/prototype work, not NVIDIA DLSS or universal RTX support. The deck explicitly states that model weights are not active and that live ray-query rendering still needs a compatible renderer integration. It does not promise FPS gains.
