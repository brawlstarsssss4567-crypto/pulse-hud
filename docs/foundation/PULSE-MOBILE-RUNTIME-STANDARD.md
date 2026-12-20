# PULSE Mobile Runtime and Integration Standard

**Status:** normative target architecture; the foundation branch contains a JNI Vulkan loader/device/queue probe and a deterministic vector-add compute-shader smoke test with CPU readback parity. Physical-device execution, renderer integration and sustained performance/thermal validation remain pending.

## 1. Runtime priorities

The runtime must make a useful graphics pass without destabilizing the host game. Correctness, latency, memory safety and thermal sustainability outrank aggressive feature activation.

A renderer must explicitly integrate the PULSE SDK and provide the required frame data. The platform does not assume it can intercept or modify every unrelated Android game.

## 2. Proposed runtime modules

### Kotlin platform layer
Owns lifecycle, permissions, device profile, capability reporting, user-facing controls, diagnostics and safe service management. It does not own per-pixel GPU algorithms.

### Native graphics core
A C++ library owns the stable frame contract, resource lifetime, model dispatch, synchronization, history management and provider selection. It exposes a narrow JNI boundary to the Kotlin layer.

### Graphics providers
Providers implement the same contract:
- Vulkan compute provider as the primary high-performance cross-vendor Android path where the device supports the required features;
- optional vendor-specific provider when an official SDK is available for that exact device family and its terms permit integration;
- CPU reference provider for deterministic tests, correctness and safe fallback;
- additional accelerators only after end-to-end integration and measurement.

The existence of a GPU, NPU or advertised AI feature is not sufficient proof that a given model can run on it efficiently.

### Model package loader
Validates package signature, manifest, input/output ABI, architecture compatibility, dimensions, precision and required provider capabilities before loading weights. It refuses incompatible or corrupted packages and never guesses a tensor mapping.

### Scheduler and thermal governor
Selects quality/performance mode using measured device capability, current frame budget, memory availability and Android thermal/power signals. It must reduce PULSE's own work before creating runaway pressure on the host.

## 3. Vulkan and synchronization

Vulkan is the primary low-level Android graphics API direction for the renderer-facing compute path. The implementation must:
- query the runtime API version and actual device features;
- compile and validate SPIR-V for the declared target;
- use explicit semaphores, fences and barriers for GPU/CPU dependencies;
- avoid assumptions about implicit blocking in acquire/present calls;
- validate resource layouts, ownership and queue-family transitions;
- use validation layers during development and CI where supported;
- preserve a tested fallback for devices that fail capability or driver checks.

Never infer a feature from the Android API level alone. Query the actual physical device and driver and test the exact operation.

## 3.1 Native Vulkan capability probe

The Part 4 Android bridge includes an optional JNI probe built with Android NDK r27c. See [the Vulkan compute implementation notes](../../payload/part4/vulkan/README.md), [the compute execution contract](PULSE-COMPUTE-EXECUTION-CONTRACT.md) and [ADR-0001](ADR-0001-NATIVE-VULKAN-PROBE.md). It dynamically loads the system Vulkan loader so the library can still be packaged on the legacy Android API 22 baseline without a hard link to `libvulkan.so`. On API 24+ devices where the loader is present, it creates a Vulkan instance, enumerates physical devices and selects one with a compute-capable queue.

The native build compiles a minimal GLSL vector-add kernel with the NDK's `glslc`, validates the SPIR-V module and embeds it into the shared library. JNI capability discovery, Vulkan compute execution and the portable CPU reference are separate C++ modules with explicit result contracts. When invoked on a compatible device, the probe creates a storage buffer and compute pipeline, dispatches four 64-thread workgroups, synchronizes host/GPU access, waits on a fence and compares all 256 output elements against the CPU reference. The report marks `computeReadbackVerified` only after every element matches exactly. It also records the logical buffer size, host-observed submit-to-fence duration and CPU parity-check duration; these are not hardware GPU timestamp queries.

A separate image-compute candidate now defines a 16×16 `VK_FORMAT_R8G8B8A8_UNORM` storage-image transform (invert RGB, preserve alpha), with an independent row-stride-aware CPU reference. The JNI probe queries the selected device's `optimalTilingFeatures` for storage-image, transfer-source and transfer-destination support. The report distinguishes `not_probed`, `unsupported`, `partial_support` and `supported`; only the last state is eligible for a future optimal-tiling image runner. The shader is compiled to SPIR-V and a dedicated generated header in CI, but it is not yet dispatched by the runtime.

Ray-query evidence is intentionally stricter:
- extension names for ray query, acceleration structures, deferred host operations and buffer device address are checked independently;
- Vulkan 1.2 feature structures are queried only on devices that report Vulkan 1.2+;
- `features_verified` is emitted only when buffer device address, acceleration structures and ray query feature bits all report true;
- extension presence alone remains `extensions_present`.

This smoke test proves only that one small integer compute shader can execute and pass CPU readback on the tested device. Its submit-to-fence duration includes host/driver overhead and is not pure GPU kernel time. It is not proof of image processing, tensor operators, DLSS/RTX inference, rendering, presentation, performance, power or thermal behavior. CI currently compiles the JNI library and shader for three Android ABIs and compiles the Java bridge; physical-device execution remains a separate release gate. Older devices or failed loaders keep a typed unavailable/not-run state; the host renderer remains unaffected.

## 4. Provider capability matrix

At runtime, gather only supported public facts:
- GPU vendor/device/driver identifiers when the API exposes them;
- Vulkan API version and relevant feature flags;
- compute queue and shader capabilities;
- available memory budget where reliably exposed;
- supported tensor precision and operators for the chosen provider;
- extension availability;
- model package compatibility.

Do not invent GPU utilization, GPU temperature, external-game FPS or clocks when Android/OEM interfaces do not provide trustworthy values. Expose data provenance in the UI and telemetry.

## 5. Runtime frame budget

The scheduler needs a configurable budget per pass and a global PULSE overhead budget. All modes must define:
- maximum allowed inference latency;
- maximum transient and persistent memory;
- history-buffer count and reset behavior;
- target frame pacing;
- thermal fallback thresholds;
- behavior when an inference misses its deadline.

If inference misses the deadline, the host must present the best available real frame or an approved fallback. Never stall presentation waiting for a late neural result unless the renderer explicitly opts into that trade-off.

Record inference time separately from synchronization wait and full critical-path time. Kernel time alone is not an end-to-end speed result.

## 6. Precision and model formats

Use a reference precision for correctness, then benchmark alternatives:
- FP32 reference path for tests and numerical comparison;
- FP16 where supported and quality parity is demonstrated;
- INT8 or other quantized modes only with calibration data and per-task quality gates;
- operator fusion and layout changes only when output parity and real-device speed are measured.

ONNX can serve as an interchange/export and parity artifact, but it does not guarantee that the final device runtime will use an efficient provider or support every operator. Runtime packaging must identify the actual optimized execution path.

## 7. Android performance and thermal policy

Use public Android signals where available. Integrate Android's frame-pacing and performance guidance at the renderer boundary where the host engine permits it. Observe thermal status and power-saving state. Under pressure:
1. stop optional background training/diagnostics;
2. reduce PULSE HUD refresh and sampling frequency;
3. reduce neural quality or scale according to a documented profile;
4. lower history and cache pressure where safe;
5. disable optional passes;
6. fall back to the host renderer's native path if the deadline remains unsafe.

Do not claim overclocking or direct CPU/GPU frequency control. Android and OEM firmware retain control of clocks and thermal limits.

## 8. Device coverage

Build a physical-device matrix rather than targeting one flagship only:
- Qualcomm Adreno classes, including multiple generations;
- ARM Mali/Immortalis classes;
- Samsung Xclipse/Exynos devices where available;
- entry and midrange devices with constrained memory and bandwidth;
- devices with different Vulkan versions, drivers and refresh rates.

A GPU family is not "supported" after a successful emulator build. Support requires physical-device correctness, sustained performance, thermal and memory evidence for the declared feature tier.

The minimum supported tier, optional accelerated tiers and unsupported path must be declared per release.

## 9. Integration targets

Provide reference integrations for:
- a minimal owned Vulkan renderer;
- Unity through a documented render-pass/plugin boundary;
- Unreal through a documented render graph/RHI boundary.

Each integration must document resource lifetime, barriers, descriptor bindings, history resources, depth/motion conventions, pass ordering, post-processing interactions and presentation behavior.

Test the actual integration path, not only a standalone neural network call.

## 10. Failure safety and observability

Every runtime operation must expose typed states such as:
- unsupported_device;
- unsupported_driver;
- missing_required_input;
- invalid_frame_contract;
- incompatible_model;
- package_signature_invalid;
- memory_budget_exceeded;
- inference_timeout;
- provider_initialization_failed;
- thermal_fallback;
- history_reset.

A status of RUNNING is permitted only after the provider and required resources are actually initialized. A rejected or fallback path must be visible to the user and recorded without exposing personal data.

## 11. Security and supply chain

- Sign production model manifests with an owner-controlled key.
- Pin public-key fingerprints in the app.
- Verify signatures and hashes before model load.
- Keep private signing material outside the repository and chat.
- Store no arbitrary remote-code execution capability in model packages.
- Treat datasets, checkpoints and model artifacts as untrusted until audited.
- Keep training secrets out of logs and artifacts.
- Maintain dependency and build provenance.
- Ensure fallback works offline and does not require sending user frames to a server.

## 12. Physical-device release gate

A runtime integration is not complete until:
1. contract and provider tests pass;
2. package verification and rejection tests pass;
3. at least one physical device per declared hardware tier is tested;
4. end-to-end latency and memory are measured;
5. long-session thermal behavior is measured;
6. dropped frames and missed deadlines are measured;
7. the safe fallback path is verified;
8. renderer integration is tested in the host engine;
9. privacy and permission behavior is reviewed;
10. benchmark evidence is archived with device and build identifiers.
