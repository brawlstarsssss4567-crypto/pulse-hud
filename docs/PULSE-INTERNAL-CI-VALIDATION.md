# PULSE coordinated update CI

Internal branch-only verification for Parts 1–4. CI reconstructs the audited
Astra baseline, applies the update patches, compiles all Vulkan/SPIR-V shaders,
runs C++/JavaScript/model-pipeline checks, builds an internal Android debug APK
and checks packaged assets and DEX. No APK is uploaded or published.
Physical-device tests remain a release gate.

Current verification includes real NNAPI/XNNPACK fallback selection and
correct source-path resolution for the restored-app test workspace.
