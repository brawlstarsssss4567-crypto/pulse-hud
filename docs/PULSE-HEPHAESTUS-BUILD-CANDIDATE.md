# PULSE: Hephaestus — Android build candidate

Build candidate: latest branch state after the Hephaestus UI installer template syntax correction.

The internal verification workflow must:
1. apply the Part 3 installer;
2. run JavaScript syntax checks and the generated Hephaestus telemetry/UI regression tests;
3. compile the Android debug APK;
4. verify required native bridge and Hephaestus DEX symbols;
5. upload the APK only if all required checks pass.

This marker exists to make the current branch snapshot eligible for the repository's docs-triggered verification workflow. It is not evidence that the build has passed.
