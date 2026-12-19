# PULSE coordinated update CI

This file is part of the internal verification branch. The workflow at
`.github/workflows/build-apk.yml` reconstructs the audited Astra baseline,
applies Parts 1–4, validates Vulkan/SPIR-V and C++/JavaScript contracts, then
builds an internal Android debug package and verifies packaged assets/DEX.
It deliberately does not upload or publish the APK. Physical-device validation
remains a separate release gate.

CI rerun trigger: verify the current coordinated Part 4 runtime integration.
