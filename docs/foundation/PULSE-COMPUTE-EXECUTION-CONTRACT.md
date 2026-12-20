# PULSE Compute Execution and Readback Contract

**Contract version:** 0.1  
**Status:** foundation smoke-test contract; not the production image/tensor inference ABI.

The native implementation is split into three independently testable responsibilities: `pulse_vulkan_probe.cpp` (JNI and physical-device discovery), `pulse_vulkan_compute.cpp` (Vulkan task execution) and `pulse_compute_reference.cpp` (portable CPU oracle).

## 1. Purpose

This contract defines the smallest end-to-end operation that can prove the PULSE Android Vulkan path executes a compute shader and returns correct data to the CPU. It deliberately avoids image formats, model weights, renderer resources and external-game capture. The kernel is a deterministic integer vector-add variant, selected because its output is bit-exact and can be verified without a model or image dataset.

A passing result is evidence of this specific compute path only. It is not evidence that DLSS-style super-resolution, RTX-style denoising, frame generation or an integrated renderer is ready.

## 2. Shader identity and workload

- **Shader ID:** `PULSE_VECTOR_ADD_COMPUTE_SHADER_V1`
- **Source:** `payload/part4/vulkan/pulse_vector_add.comp`
- **Compilation:** Android NDK `glslc`, target environment Vulkan 1.0.
- **Execution model:** one storage buffer with three contiguous `uint32` arrays; one push-constant block.
- **Local workgroup size:** 64 × 1 × 1.
- **Dispatch:** 4 × 1 × 1 workgroups.
- **Element count:** 256.

For each index `i`:
- `A[i] = i + 7`
- `B[i] = 3*i + 11`
- GPU output: `O[i] = 3*A[i] + 5*B[i] + i`
- CPU reference uses the same integer expression and compares every element exactly.

The CPU reference is a test oracle for this kernel, not a general CPU inference provider.

## 3. Buffer layout and descriptor contract

The storage buffer contains 768 unsigned 32-bit values:

| Region | Element offset | Element count | Access |
|---|---:|---:|---|
| A input | 0 | 256 | shader read |
| B input | 256 | 256 | shader read |
| O output | 512 | 256 | shader write, then host read |

The descriptor set has one storage-buffer binding at set 0, binding 0. The push constants contain four `uint32` values: element count, A offset, B offset and output offset. No dynamic descriptor indexing, subgroup operation, atomic operation or optional device feature is required.

The runtime currently requests host-visible memory for the small smoke buffer. It prefers host-coherent memory; when memory is host-visible but non-coherent, it flushes host writes before dispatch and invalidates host reads after the fence. A device without a compatible host-visible storage-buffer memory type reports a typed unsupported state rather than attempting an unverified memory path.

## 4. Synchronization and lifetime rules

The command buffer records:
1. a host-write to compute-shader read/write buffer barrier;
2. pipeline and descriptor binding plus push constants;
3. `vkCmdDispatch(4, 1, 1)`;
4. a compute-shader write to host-read buffer barrier.

The command buffer is submitted with a fence. The probe waits no longer than one second. After a successful fence signal, non-coherent memory is invalidated before the CPU reads the output.

If submission succeeds but fence waiting times out or returns a device error, the runtime quarantines the device/instance/loader context and leaves potentially in-flight objects alive until process teardown. It does not free buffers, command pools or the device while a driver may still reference them.

The probe runs on a dedicated Android worker thread and caches its result for the process lifetime. It is diagnostic work, not a per-frame runtime path.

## 5. Evidence states

The native JSON contains a nested `computeShader` object:
- `not_run`: the compute test was not attempted;
- `unsupported`: a required entry point or memory type is unavailable;
- `pipeline_ready`: the shader module, descriptor layout and compute pipeline were created;
- `dispatch_completed`: queue submission completed and its fence signaled;
- `readback_verified`: all 256 output elements matched the CPU reference;
- `readback_mismatch`: output differed from the reference;
- `failed`: an operation failed or exceeded its bounded wait.

The runtime capability report carries:
- `computeShaderStatus`
- `computeDispatchCompleted`
- `computeReadbackVerified`
- `computeElementsValidated`
- `computeReason`
- `computeBufferBytes`: logical storage-buffer size allocated by the smoke test (3,072 bytes when buffer creation succeeds);
- `hostSubmitToFenceDurationNs`: host-observed duration from the `vkQueueSubmit` call through fence wait completion/return; it is not a GPU timestamp;
- `cpuReferenceValidationDurationNs`: CPU time spent checking the 256 returned values against the deterministic reference.

The report selects provider source `VULKAN_COMPUTE_SHADER` only when `computeReadbackVerified` is true and all 256 elements were checked. It never sets `sessionSmokeTested` for this entry because no neural model session ran.

## 6. Build and CI contract

CMake locates `glslc` from the Android NDK `shader-tools` directory, compiles the GLSL source to SPIR-V, checks the SPIR-V magic and word alignment, and converts the binary into a generated C++ header. The module is embedded in `libpulse_vulkan_probe.so`; it is not loaded from a mutable external path at runtime.

CI must:
- compile the JNI library for `arm64-v8a`, `armeabi-v7a` and `x86_64`;
- verify the SPIR-V file and generated header exist;
- verify SPIR-V magic and a four-byte-aligned module length;
- verify the JNI entry point and shader identity are present in the shared library;
- compile the Android Java capability bridge;
- validate schema examples, installer wiring and negative evidence claims.

These are build/contract checks. They do not execute the shader on a physical Android GPU. The two timing values are populated only by an on-device probe; neither is a pure GPU kernel duration.

## 7. Explicit non-goals and next gates

This contract does not establish:
- image storage format, tiling, texture sampling or render-target compatibility;
- FP16/FP32 image quality, numerical error bounds or tensor layout;
- neural-network operators or model execution;
- multi-frame history, temporal synchronization or frame pacing;
- GPU timestamp accuracy, steady-state throughput or memory bandwidth;
- power draw, thermal sustainability or compatibility across physical devices;
- renderer, Unity or Unreal integration.

The next gates are physical-device execution on representative Android GPU families, trustworthy host submit-to-fence timing, memory/thermal provenance, then a small storage-image compute pass with image-format validation and CPU readback parity. Production reconstruction/denoising work must use separate versioned task/model contracts after these image semantics are frozen.
