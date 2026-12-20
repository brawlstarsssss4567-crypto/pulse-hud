# ADR: Native Vulkan capability and compute smoke test

- **Status:** accepted for the foundation branch
- **Date:** 2026-12-20
- **Decision:** add an optional JNI Vulkan probe and a deterministic build-time-compiled compute-shader smoke test. Build with the Android NDK and load the system Vulkan loader dynamically.
- **Scope:** loader/instance discovery, physical-device and compute-queue discovery, RT extension/feature reporting, logical-device creation, storage-buffer allocation, compute pipeline creation, dispatch, synchronization, fence wait and CPU readback parity.
- **Shader contract:** the NDK `glslc` compiler converts a minimal Vulkan 1.0 GLSL vector-add kernel to SPIR-V during the native build. CMake validates and embeds the module into the shared library so app startup does not need a shader compiler or external asset.
- **Compatibility:** preserve the app's Android API 22 baseline. Vulkan is attempted only when the system loader exists; non-Vulkan devices keep the ordinary runtime and rendering fallback.
- **Why dynamic loading:** the app can package one native library without forcing an older Android loader to resolve `libvulkan.so` at process startup. This prevents a graphics feature probe from becoming an application launch dependency.
- **Why a tiny integer kernel:** it exercises the compute pipeline and synchronization path while allowing bit-exact CPU readback validation without image datasets, model weights, paid GPU services or user frame capture.
- **Evidence boundary:** `VULKAN_COMPUTE_SHADER` is reported only after all 256 results match the CPU reference. This does not prove image compute, tensor operators, DLSS/RTX inference, presentation, performance, memory bandwidth, power or thermal behavior.
- **Resource safety:** the bridge runs off the UI thread, uses a one-second fence ceiling, flushes/invalidates non-coherent host-visible memory and quarantines the native context after an in-flight timeout/device error rather than freeing possibly referenced resources.
- **Next decision gate:** run the smoke test on real Android GPU families, record host submit-to-fence duration and memory facts with provenance, then implement an image-based compute pass with format/tiling and CPU parity tests before renderer-owned resource integration.
