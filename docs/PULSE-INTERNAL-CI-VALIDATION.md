# PULSE coordinated update CI

This branch is an internal verification line. The workflow at
`.github/workflows/build-apk.yml` reconstructs the audited Astra baseline,
applies Parts 1–4, validates Vulkan/SPIR-V, training syntax and C++/JavaScript
contracts, then builds a debug APK only inside the CI runner and verifies
packaged assets/DEX. It does not publish an artifact. Physical-device checks
remain a separate release gate.

Latest validation scope: verify the ONNX Runtime dependency is installed after
Capacitor creates and syncs the Android project.
