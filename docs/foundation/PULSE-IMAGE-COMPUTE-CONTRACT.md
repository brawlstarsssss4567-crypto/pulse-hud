# PULSE Image Compute Contract — RGBA8 Storage-Image Smoke Test

**Contract version:** 0.1  
**Status:** shader and CPU-reference contract; no Vulkan image dispatch is implemented yet.

## 1. Purpose

This contract freezes the first image-oriented compute task before connecting Vulkan image resources. It specifies the shader semantics, CPU oracle, row-stride rules and per-device capability gate. The work deliberately remains separate from DLSS reconstruction, RTX denoising and the production renderer.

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

The current native probe only queries support. It does not create these images or execute the shader.

## 3. Shader semantics

Source: `payload/part4/vulkan/pulse_image_transform.comp`  
Shader ID: `PULSE_IMAGE_TRANSFORM_COMPUTE_SHADER_V1`

Local workgroup size: 8 × 8 × 1. For a 16 × 16 image, the planned dispatch is 2 × 2 × 1 workgroups.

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

## 5. Planned synchronization and readback sequence

The later Vulkan image runner must implement and test this sequence:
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

## 6. Build and CPU verification

CMake compiles the image GLSL source to SPIR-V using the Android NDK `glslc`, validates the SPIR-V magic/length and generates a dedicated SPIR-V C++ header. The generated header is a build artifact for the next runtime stage; this contract does not yet link or dispatch the image kernel from the Vulkan compute runtime.

CI independently compiles and runs `pulse_image_reference_test.cpp` with a host C++ compiler, and the Android ABI matrix compiles the image shader for `arm64-v8a`, `armeabi-v7a` and `x86_64`. These checks validate CPU semantics and shader compilation only; they do not prove that the image kernel has executed on a physical Android GPU.

## 7. Explicit non-goals

This is not:
- a super-resolution or reconstruction algorithm;
- neural denoising or radiance processing;
- color-space conversion, HDR handling or tone mapping;
- a texture sampler, renderer integration or frame pipeline;
- a performance, bandwidth, power or thermal benchmark.

The next gate is a separate Vulkan image execution module that consumes the queried capability result and runs this exact kernel with staging, layout transitions, barriers, fence wait and CPU byte-for-byte readback. Only after that succeeds on representative physical devices should PULSE begin image-oriented reconstruction/denoising kernels.
