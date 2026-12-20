# PULSE Image Compute Contract — RGBA8 Storage-Image Smoke Test

**Contract version:** 0.1  
**Status:** shader, CPU oracle and Vulkan image dispatch/readback implementation are present; physical-device validation is pending.

## 1. Purpose

This contract freezes and specifies the first image-oriented Vulkan compute task: shader semantics, CPU oracle, row-stride rules, image allocations, synchronization, readback and the per-device capability gate. The native probe now implements the task. It deliberately remains separate from DLSS reconstruction, RTX denoising and the production renderer.

## 2. Image format and dimensions

- Vulkan format: `VK_FORMAT_R8G8B8A8_UNORM`
- Extent: 16 × 16 pixels
- Channels: RGBA, 8 bits per channel, UNORM
- Tight row stride: 16 × 4 = 64 bytes
- Tight buffer size: 64 × 16 = 1,024 bytes
- CPU reference also accepts larger row strides and validates the padding independently of active pixel bytes.

The initial Vulkan path is intended to use optimal tiling and these usage roles:
- input image: storage image + transfer destination;
- output image: storage image + transfer source.

The native probe queries support on the selected physical device. Only when all required optimal-tiling features are present does it create the images and execute the shader. Unsupported or partial paths remain explicit and fail closed.

## 3. Shader semantics

Source: `payload/part4/vulkan/pulse_image_transform.comp`  
Shader ID: `PULSE_IMAGE_TRANSFORM_COMPUTE_SHADER_V1`

Local workgroup size: 8 × 8 × 1. For a 16 × 16 image, the implementation dispatches 2 × 2 × 1 workgroups.

For each pixel, independently:
- `R_out = 255 - R_in`
- `G_out = 255 - G_in`
- `B_out = 255 - B_in`
- `A_out = A_in`

The GLSL implementation uses `imageLoad` and `imageStore` with `rgba8` storage images. Work items outside the input extent return without accessing either image.

The CPU reference lives in `pulse_image_reference.cpp`; it creates deterministic RGBA input pixels, supports explicit row stride and compares all output channels byte-for-byte. The standalone test also corrupts a known output channel and checks that the first mismatch coordinate/channel is reported correctly.

## 4. Per-device format capability gate

Before any future image allocation or dispatch, the runtime queries `vkGetPhysicalDeviceFormatProperties` for `VK_FORMAT_R8G8B8A8_UNORM` on the selected physical device. For the planned optimal-tiling path, the following bits must all be present in `optimalTilingFeatures`:
- `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT`
- `VK_FORMAT_FEATURE_TRANSFER_SRC_BIT`
- `VK_FORMAT_FEATURE_TRANSFER_DST_BIT`

The status is:
- `not_probed`: no compute-capable physical device was selected, or Vulkan was not invoked;
- `unsupported`: a physical device was selected but the query entry point is unavailable, or none of the required format features are present;
- `partial_support`: the query succeeded and one or two of the three required features are present;
- `supported`: all three required format features are present.

Only `supported` may unlock the future optimal-tiling storage-image task. Partial support is diagnostic only; it must not be silently treated as a supported path. A separate linear-tiling fallback would require its own image-creation and row-pitch contract and is not included here.

Vulkan exposes format features via `VkFormatProperties`; `linearTilingFeatures` and `optimalTilingFeatures` describe different image tilings. The storage-image feature bit indicates whether an image view may be used as a storage image. See the [Khronos format specification](https://docs.vulkan.org/spec/latest/chapters/formats.html) and [VkFormatProperties reference](https://docs.vulkan.org/refpages/latest/refpages/source/VkFormatProperties.html).

## 5. Implemented synchronization and readback sequence

The Vulkan image runner records this sequence in a single command buffer:
1. allocate input/output images only after format support is confirmed;
2. allocate host-visible staging buffers with explicit row stride and buffer size;
3. upload input pixels and transition input image from `UNDEFINED` to `TRANSFER_DST_OPTIMAL`;
4. copy staging buffer to input image, then transition input image to `GENERAL` for shader read;
5. transition output image to `GENERAL` for shader write;
6. bind the storage-image descriptors and dispatch 2 × 2 × 1 workgroups;
7. record compute-write to transfer-read visibility and transition output image to `TRANSFER_SRC_OPTIMAL`;
8. copy output image to readback staging buffer;
9. record transfer-write to host-read visibility and submit with a bounded fence;
10. after fence completion, invalidate non-coherent mapped readback memory and compare every active RGBA byte to the CPU oracle.

The exact access masks, pipeline stages, image subresource ranges and old/new layouts must be covered by tests. No image object is destroyed while an in-flight command may still reference it; timeout/error handling follows the existing context-quarantine policy.

## 6. Build, reporting and verification

CMake compiles the image GLSL source to SPIR-V using the Android NDK `glslc`, validates the SPIR-V magic/length and generates a dedicated SPIR-V C++ header. The JNI probe embeds that header, creates the storage-image pipeline, dispatches the kernel, reads the result back and runs the byte-for-byte CPU comparison. The runtime capability report exposes status, reason, dispatch/readback flags, validated pixel count, allocation sizes, host/CPU durations and GPU timestamp evidence.

CI independently compiles and runs `pulse_image_reference_test.cpp` with a host C++ compiler, compiles the JNI image runner and shader for `arm64-v8a`, `armeabi-v7a` and `x86_64`, compiles the Android Java report bridge and validates the report invariants. This verifies build integration and CPU reference behavior, but it does not prove that the image kernel has executed on a physical Android GPU.

### GPU timestamp query contract

The native image runner optionally creates a two-entry VK_QUERY_TYPE_TIMESTAMP query pool when the selected queue reports nonzero timestampValidBits, the physical device reports a positive timestamp period, and all required query entry points are available. The selected queue family's timestampValidBits is the direct support gate; timestampComputeAndGraphics is a broader device-wide guarantee, not a prerequisite when per-queue valid bits are already nonzero. It resets the pool and records the first vkCmdWriteTimestamp at VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT near the start of the command buffer and the second at VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT after image readback barriers. This brackets the complete GPU smoke-task command sequence (image upload, barriers, shader dispatch and readback), not shader execution in isolation. After the fence signals, it reads 64-bit results and computes the modulo delta using the queue family's valid-bit mask. The delta is multiplied by timestampPeriod to obtain nanoseconds, preserving fractional nanoseconds in the report.

The query is strictly optional: unsupported timestamp capabilities, missing entry points or query-pool failures do not block the image compute/readback path. The report distinguishes not_available, unsupported, pending, measured, below_resolution and failed; a positive gpuTimestampDurationNs is permitted only for a valid measurement. timestampValidBits, timestampPeriodNs and a diagnostic reason are included in the report. The query duration is a GPU timestamp interval around this tiny test dispatch, not application frame time, model-inference latency or a representative DLSS/RTX performance result.

The existing hostSubmitToFenceDurationNs remains a CPU wall-clock measurement that includes submission and waiting. It must not be relabeled as GPU execution time. CI checks the query wiring and compiles the native code, but only physical-device execution can validate timestamp behavior and numerical results for a particular driver/GPU.

## 7. Explicit non-goals

This is not:
- a super-resolution or reconstruction algorithm;
- neural denoising or radiance processing;
- color-space conversion, HDR handling or tone mapping;
- a texture sampler, renderer integration or frame pipeline;
- a performance, bandwidth, power or thermal benchmark.

The next gate is physical-device validation on representative Android GPU families: verify real storage-image allocation and shader dispatch, byte-for-byte readback, timestamp-query availability and measured GPU duration, failure/fallback behavior, then sustained memory, power and thermal impact. The 16×16 transform is only a hardware/runtime smoke task. Only after those checks should PULSE begin image-oriented reconstruction/denoising kernels.
