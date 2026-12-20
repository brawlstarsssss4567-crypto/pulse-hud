# PULSE Runtime Capability Report

**Status:** normative data contract; this report is evidence about one runtime probe, not a feature-support marketing list.

## Purpose

PULSE must distinguish four separate facts: an API/feature is declared by Android, a runtime object can be created, a provider can execute a smoke-test session, and the complete renderer path has passed end-to-end validation. One level never implies the next.

## Required reporting rules

- A provider listed by ONNX Runtime is only **detected**. It is not proof that a model can execute on that provider. Set `sessionSmokeTested` only after a real session has completed a deterministic smoke test.
- NNAPI is an execution delegate. Its presence does not prove that inference ran on an NPU. Mark `npu_verified` only with device-specific evidence; otherwise use `delegate_only`, `not_claimed` or `unknown`.
- Android PackageManager Vulkan feature declarations are not a Vulkan physical-device query. Use `featureDeclaration` only for the declaration and advance `probeStatus` only after the corresponding runtime operation succeeds.
- Vulkan capability evidence must separate physical-device/queue discovery, command submission, compute dispatch and CPU readback parity. The `VULKAN_COMPUTE_SHADER` provider source is allowed only after the deterministic compute shader has completed and all reference outputs match. A renderer is end-to-end validated only after the real render/inference/present path passes on a physical device.
- Ray-query and acceleration-structure support must be recorded independently. An API version alone does not establish either feature. When status is `not_probed`, false feature flags mean **not verified**, not proof that the hardware lacks the feature.
- GPU utilization, temperature and memory values must include source and measurement time. When the OS/OEM does not expose a trustworthy value, report `unavailable` or `driver_managed`; never synthesize a number.
- A measured value must not be emitted with a non-measured status. Conversely, a measured status without a value, provenance source and timestamp is invalid.
- Uploading frame pixels requires recorded user consent. The fixture defaults to no upload, no device identifiers and no retention.

## Promotion boundaries

| Report state | What PULSE may claim |
|---|---|
| API declaration only | Declared by the platform; runtime not verified |
| Runtime probe succeeded | That specific runtime operation was observed |
| Provider session smoke test | That provider executed the smoke test, not a full renderer |
| End-to-end validated | The named integrated path passed on the recorded physical device and build |

A report is incomplete evidence, not a release approval. Performance and quality claims still require the independent benchmark and device-test reports.

The Android bridge exposes the report through `getGraphicsCapabilityReport`; the allow-listed JavaScript facade exposes it as `PulseGraphicsNative.getCapabilityReport()`. The report records physical-device count, the selected compute-capable device's API version, queue and command-submission evidence, plus a nested compute-shader status, dispatch-completed flag, readback-verification flag, validated element count, logical buffer size, host submit-to-fence duration, CPU reference-check duration and typed reason. The submit-to-fence metric is host-observed and is not a GPU timestamp. The provider source is `VULKAN_COMPUTE_SHADER` only when all 256 deterministic outputs match the CPU reference; it remains `sessionSmokeTested: false` because this is not a model inference session. The report also contains `imageComputeFormat` with the queried `VK_FORMAT_R8G8B8A8_UNORM` status and separate storage-image, transfer-source and transfer-destination feature booleans. A supported status requires all three features in `optimalTilingFeatures`. A report produced by the illustrative fixture is not a measurement from a real phone.

## Fixture

`examples/foundation/runtime-capability-report.example.json` is deliberately marked `exampleOnly`. Its values illustrate schema shape and are not measurements from a real phone.
