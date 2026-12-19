# PULSE coordinated update CI

Internal branch-only verification for Parts 1–4. CI reconstructs the audited
Astra baseline, applies the update patches, compiles all Vulkan/SPIR-V shaders,
runs C++/JavaScript/model-pipeline checks, builds an internal Android debug APK
and checks packaged assets and DEX. No APK is uploaded or published.
Physical-device tests remain a release gate.

Current integration uses ONNX Runtime Android 1.18.0 to retain the application's
Android API 22 compatibility while checking native NNAPI/XNNPACK/CPU providers.
