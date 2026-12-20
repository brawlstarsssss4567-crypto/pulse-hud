# PULSE Android Vulkan Capability and Compute Probe

**Status:** native device/queue discovery plus a deterministic compute-shader smoke test. This is not a renderer, a neural inference backend or a DLSS/RTX implementation.

## Build and shader lifecycle

The Android NDK ships `glslc` under `shader-tools/`. CMake compiles `pulse_vector_add.comp` for Vulkan 1.0, checks the generated SPIR-V magic/word alignment, and converts it into a generated C++ header. The SPIR-V module is embedded into `libpulse_vulkan_probe.so`; the app has no runtime shader compiler, external shader asset or network dependency.

The JNI library dynamically opens `libvulkan.so` instead of linking against it. This keeps the shared library loadable on the project's legacy Android API 22 baseline. On devices without the Vulkan loader, the bridge returns a typed unavailable/not-run state and leaves the normal app renderer unaffected.

## What the probe does

When the loader exists, the probe:
1. resolves the Vulkan loader entry points it needs;
2. creates an instance using no higher version than the loader reports;
3. enumerates physical devices and selects one with a compute-capable queue family;
4. records the selected physical device's API version and independently checks RT extensions and feature bits;
5. creates a logical device and a host-visible storage buffer;
6. writes two deterministic 256-element input arrays, flushes host writes when memory is not coherent, and binds the buffer to a compute descriptor;
7. creates a compute pipeline from the embedded SPIR-V shader and dispatches four workgroups of 64 invocations;
8. records a compute-to-host buffer barrier, submits the command buffer, and waits up to one second for a fence;
9. invalidates non-coherent mapped memory when required and compares all 256 GPU output elements with the CPU reference formula.

For element `i`, the shader computes `(A[i] * 3) + (B[i] * 5) + i`. The output is accepted only when every element matches the CPU reference exactly.

The test deliberately uses a tiny unsigned-integer workload. It validates shader-module/pipeline creation, descriptor binding, storage-buffer access, command dispatch, synchronization, fence completion and CPU readback. It does **not** request a surface, create a swapchain, process images, build acceleration structures, run ONNX inference or alter another application's renderer.

## Report states

The top-level Vulkan `probeStatus` reports the strongest device/queue operation completed:
- `not_run`, `unsupported`, `loader_available`, `instance_created`, `physical_device_queried`, `compute_queue_verified`, or `command_submitted`.
- `command_submitted` means a queue submission completed its fence. It is not alone proof of a correct shader result.

The nested `computeShader` object records:
- `not_run`: no compute test was attempted;
- `unsupported`: a required entry point or host-visible storage-buffer memory type was unavailable;
- `pipeline_ready`: the shader module, descriptor layout and compute pipeline were created;
- `dispatch_completed`: the dispatch completed and its fence signaled;
- `readback_verified`: all 256 output values matched the CPU reference exactly;
- `readback_mismatch` or `failed`: the test did not pass.

The provider report uses `VULKAN_COMPUTE_SHADER` only when the exact CPU readback comparison succeeds. This remains a compute capability smoke test, not a model inference session or renderer integration result.

Ray-tracing state is independent:
- `unavailable`: the selected compute device does not expose the required RT extension set;
- `extensions_present`: the required extension names are present; feature bits were not yet verified;
- `features_verified`: required Vulkan 1.2 feature bits were queried and all were true;
- `not_probed`: there was no suitable physical device or the native probe did not run.

A positive RT feature report is not evidence that an acceleration structure has been built or that a ray-query shader has run.

## RGBA8 image-compute candidate

A second build-time shader, `pulse_image_transform.comp`, defines the next image-oriented smoke task: 16×16 `VK_FORMAT_R8G8B8A8_UNORM`, 8×8 local workgroups, invert RGB and preserve alpha. The independent CPU reference handles explicit row stride and validates every output byte.

The capability probe queries `optimalTilingFeatures` for storage-image, transfer-source and transfer-destination bits on the selected physical device. A future optimal-tiling image runner must require all three before allocating the storage images. The shader is compiled to SPIR-V and a dedicated generated header is checked by CI, but no Vulkan image has been allocated or dispatched in this version. See [the image compute contract](../../../docs/foundation/PULSE-IMAGE-COMPUTE-CONTRACT.md).

## Safety, synchronization and resource lifetime

- The bridge runs on a dedicated worker thread; shader compilation happens at build time.
- The fence wait is bounded to one second.
- If a fence wait times out or returns a device error after successful submission, the native probe quarantines the device/instance/loader context rather than destroying resources that may still be in use. The typed reason is reported and the small probe context is left for process teardown.
- Host-visible coherent memory is preferred. For host-visible non-coherent memory, the probe flushes writes before dispatch and invalidates reads after the fence.
- The probe allocates one small storage buffer for three 256-element arrays. It collects no GPU serials, frame pixels, game content or unique device identifiers.

## Build locally

The generated Part 4 installer copies this directory into `android/app/src/main/cpp` and enables it through Gradle `externalNativeBuild`.

For a standalone NDK compile:

```bash
cmake -S payload/part4/vulkan -B build-vulkan \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-22 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --parallel
```

CI builds `arm64-v8a`, `armeabi-v7a` and `x86_64`, verifies the generated SPIR-V module/header and compiles the Java capability bridge against Android API 34. These are compile and contract checks; they do not execute the shader on a physical Android GPU.

## What remains unproven

No physical-device dispatch/readback, GPU timestamp query, memory bandwidth, power draw, thermal impact, image-format support, multi-frame scheduling, model inference or renderer integration has yet been measured. Those are separate gates in the compute-runtime roadmap.
