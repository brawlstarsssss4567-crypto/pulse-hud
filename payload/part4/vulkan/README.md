# PULSE Android Vulkan Capability Probe

**Status:** native device/queue capability discovery; not a renderer and not a compute-shader execution backend.

## What it does

The JNI library is built from `pulse_vulkan_probe.cpp` with the Android NDK and loaded by `PulseGraphicsVulkanProbe`. It dynamically opens `libvulkan.so` instead of linking against it. This keeps the shared library loadable on the project's legacy Android API 22 baseline; Vulkan loader probing returns `unsupported` on devices where that system library is absent.

When the loader exists, the probe:
1. resolves the Vulkan loader entry points it needs;
2. creates a Vulkan instance using no higher version than the loader reports;
3. enumerates physical devices;
4. inspects each device's queue families and selects one device that has a queue with `VK_QUEUE_COMPUTE_BIT`;
5. records the API version of that same selected physical device;
6. inspects Ray Query, acceleration-structure, deferred-host-operations and buffer-device-address extension support on that selected device;
7. on Vulkan 1.2+ devices, queries the corresponding feature structures and marks `features_verified` only when all required feature bits are true.

The probe does not request a surface, create a swapchain, build an acceleration structure, dispatch a compute shader, run ONNX inference or alter another application's renderer. The empty command buffer intentionally contains no work; its fence only proves that a logical device and queue accepted and completed one minimal submission.

## Report states

- `not_run`: the JNI library could not be loaded or the native probe was not invoked.
- `unsupported`: Vulkan loader or physical device is unavailable, or instance creation is not supported.
- `loader_available`: loader found, but instance creation did not succeed.
- `instance_created`: instance exists, but physical-device query entry points or enumeration did not complete.
- `physical_device_queried`: physical devices were enumerated; no compute-capable queue family was found.
- `compute_queue_verified`: one selected physical device exposed a compute-capable queue family, but logical-device submission was unavailable or failed.
- `command_submitted`: logical device and queue were created, an empty primary command buffer was submitted, and its fence signaled within the one-second limit. This still does not prove a shader can execute.

Ray-tracing state is independent:
- `unavailable`: the selected compute device does not expose the required RT extension set.
- `extensions_present`: the required extension names are present; feature bits were not yet verified.
- `features_verified`: required Vulkan 1.2 feature bits were queried and all were true.
- `not_probed`: there was no suitable physical device or the native probe did not run.

A positive RT feature report is not evidence that an acceleration structure has been built or that a ray-query shader has run.

If the one-second fence wait times out or returns a device error after successful submission, the native probe quarantines the Vulkan device/instance/loader context rather than destroying resources that may still be in use. The typed reason records this state; the small probe context is left for process teardown.

## Build locally

The Android Gradle project receives this directory as `app/src/main/cpp` from the generated `scripts/install-native.mjs` installer. The app enables this target through Gradle `externalNativeBuild`. The bridge runs the probe on a dedicated worker thread so device discovery and fence waiting do not block the Android UI thread.

For a standalone NDK compile:

```bash
cmake -S payload/part4/vulkan -B build-vulkan \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-22 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --parallel
```

The CI matrix compiles arm64-v8a, armeabi-v7a and x86_64 against the Android API 22 baseline. Device-level Vulkan behavior still requires physical-device testing. Android makes `libvulkan` available from API 24 onward; API 22 and 23 retain the app's non-Vulkan fallback.

## Safety and privacy

The probe collects only API version, physical-device count, queue-family availability, extension/feature booleans and typed failure reasons. It does not record GPU serials, frame pixels, game content or unique device identifiers. Its only submitted workload is an empty command buffer used to verify queue submission and fence completion; it does not dispatch a shader or run inference.
