# PULSE Foundation Migration Plan: SDK v1 to the Next Contract Generation

**Status:** migration strategy only. No binary ABI is changed by this document.

## 1. Current SDK v1 baseline

The current renderer-facing SDK is in payload/part4/pulse-graphics-sdk/v1/.

Its C++ header declares ABI version 1 and SDK version 1.3. It already contains ImagePlane and FramePacket, TemporalReconstructionPacket, FrameInterpolationPacket, RayQueryPacket, RendererCapabilities and validation helpers.

The v1 README defines several important semantics: color/radiance are linear HDR for shader paths, depth is positive linear view-space distance where specified, normals are signed view-space values, and motion vectors are normalized UV displacement with declared direction.

The v1 runtime header declares model metadata and backend selection for NNAPI, XNNPACK and CPU. The SDK README describes an ONNX Runtime Android adapter with those providers. This must not be confused with a production Vulkan neural-inference backend: GPU compute shaders and neural-model execution are separate paths in the current repository.

## 2. Compatibility rule

SDK v1 is frozen for existing consumers. Do not silently add fields to v1 structs, reinterpret a field, change an enum value or reuse an ABI number for new semantics.

The new JSON schemas in schemas/foundation/ are design-time machine-readable contracts. They do not replace the current C++ ABI and do not claim that a v2 SDK exists.

## 3. Migration sequence

1. **Schema validation.** Add a validator and fixtures for the frame envelope, model manifest, dataset manifest, experiment record and quality report. CI must reject malformed or ambiguous metadata.
2. **C++ semantic mapping.** Define explicit mapping from v1 FramePacket and its task-specific packets into the new semantic envelope. Unsupported metadata remains unavailable; it must not be fabricated.
3. **Versioned native contract.** Introduce a new major ABI only after the mapping, resource ownership and synchronization tests are stable. Keep v1 entry points available through a compatibility adapter.
4. **Model-package migration.** Add new manifests to research packages first. Production packages require an owner-pinned signature and a valid independent quality report.
5. **Provider parity.** Keep NNAPI/XNNPACK/CPU behavior available while evaluating Vulkan and any vendor-specific backend behind the same provider interface. A backend is promoted only after operator coverage, parity and physical-device latency/thermal tests pass.
6. **Renderer migration.** Port the reference Vulkan renderer first, then Unity and Unreal integration samples. Confirm depth, motion, jitter, color space and pass ordering independently for each engine.
7. **Deprecation decision.** Deprecate v1 only when all supported consumers have a tested adapter or migration path. No deadline is assumed in advance.

## 4. Existing training pipeline mapping

The existing PULSE x2 workflow already has dataset preparation, source auditing, training, an independent paired benchmark, an experiment ledger, an ONNX export and CPU parity checks. Keep that pipeline operational while the shared schemas are introduced.

Existing SR-specific quality thresholds remain SR-specific. Do not apply a PSNR target to HDR denoising or frame synthesis without defining an appropriate metric and dataset for that task. The future quality-report schema can carry different task-specific metrics without pretending that one number evaluates all three systems.

## 5. Migration exit criteria

The foundation is ready to support implementation work only when every example validates against its schema, malformed fixtures fail clearly, schema and ABI versions are distinct, v1 mapping has unit tests, no v1 consumer breaks, capability reporting is based on runtime probes, benchmark hashes are recorded, and production model load rejects unsigned, corrupted or incompatible artifacts.
