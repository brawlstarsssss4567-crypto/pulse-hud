# ADR: Native Vulkan capability probe

- **Status:** accepted for the foundation branch
- **Date:** 2026-12-20
- **Decision:** add an optional JNI Vulkan capability probe, built with the Android NDK and loaded through a dynamic system-library lookup.
- **Scope:** Vulkan loader availability, instance creation, physical-device enumeration, compute-capable queue-family discovery, a logical-device plus empty-command-buffer/fence submission smoke test, and separate RT extension/feature reporting.
- **Compatibility:** preserve the app's Android API 22 baseline. Vulkan is attempted only when the system loader exists; non-Vulkan devices keep the ordinary runtime and ONNX/CPU paths.
- **Why dynamic loading:** the app can package one native library without forcing an older Android loader to resolve `libvulkan.so` at process startup. This prevents a graphics feature probe from becoming an application launch dependency.
- **Evidence boundary:** a queue family with `VK_QUEUE_COMPUTE_BIT` is capability discovery only. It is not proof of device creation, command submission, shader dispatch, memory correctness, end-to-end rendering or inference performance.
- **Ray-tracing boundary:** extension presence and feature-bit support are distinct states. A device is not reported as RT-ready solely because the extension names exist.
- **Next decision gate:** implement a tiny compute-shader dispatch with validation layers, buffer/image barriers, resource-lifetime checks and CPU readback parity. Only after that should PULSE attempt renderer-owned resource integration.
