# PULSE Next-Generation Foundation

**Status:** architecture and engineering foundation; not a product release, not a model version, and not an implementation of a future numbered version.  
**Branch:** pulse-nextgen-foundation  
**Base:** pulse-v5-unified at 17d74fa7c5a349599b66b2ca79a87fb5aa2cc198  
**Scope:** research architecture, contracts, data governance, evaluation, mobile runtime and release discipline.

## 1. Why this foundation exists

The purpose of this work is to remove the architectural uncertainty that would otherwise make the next major PULSE graphics generation a sequence of disconnected experiments. This foundation defines the systems, interfaces, datasets, measurements and release rules that future implementations must satisfy.

This branch deliberately does not:
- create a new numbered PULSE version;
- replace, rename or invalidate v5.3;
- change trained weights or declare any model better;
- claim universal integration into arbitrary third-party Android games;
- start paid GPU jobs, download a giant dataset or publish an APK.

The future implementation may be called a final version only after the architecture is frozen and all release gates are satisfied. The version label must follow evidence, not precede it.

## 2. Engineering objective

PULSE should become a mobile-first neural graphics platform that can be compared honestly with leading reconstruction and neural-rendering systems on image quality, temporal stability, responsiveness, power, thermal sustainability, compatibility and developer integration.

The goal is not to maximize a single PSNR number at any cost. A useful system must preserve thin geometry and texture, avoid ghosting and flicker, behave correctly around disocclusions and particles, remain inside a realistic mobile frame budget, and degrade safely when required inputs or hardware are unavailable.

Success is a measured multi-objective result:
1. visual quality against a frozen, independent reference set;
2. temporal stability in motion, not only attractive still frames;
3. latency and frame pacing under sustained device load;
4. peak memory and memory bandwidth;
5. power use and thermal behavior over long sessions;
6. coverage across real device/GPU classes;
7. deterministic fallback and observable failure states;
8. a reproducible training and model-release chain.

## 3. What the current repository already gives us

The foundation builds on existing work rather than pretending it is greenfield:
- PULSE Graphics SDK v1 has a versioned frame contract and tests.
- The Android bridge reports capabilities without claiming unsupported GPU data.
- The graphics lab contains spatial reconstruction, temporal reprojection/depth rejection, depth-aware denoising, frame interpolation and screen-space effect prototypes.
- Training code already includes dataset preparation and auditing, resumable training, independent evaluation, ONNX export/parity, experiment recording and quality gates.
- DLSS-style super-resolution, RTX-style neural denoising and frame generation already have separate training/evaluation areas.

Important measured context at the foundation branch point:
- v3 was measured at 29.10656 dB PSNR and 0.908313 mean SSIM on the frozen 136-scene LUCID validation set.
- v4 was measured at 29.10282 dB and 0.908226 on that same set; it was slightly below v3 in that run.
- Those are smoke-scale CPU results, not evidence of production readiness.
- v5.3 is a research candidate. Its current CPU run is separate; until its benchmark artifacts are available, no v5.3 quality claim is permitted.

The existing v5.3 workflow run at the moment this branch was created is run 50610719254. Unit tests and dataset preparation completed successfully; CPU training was still in progress. See the run: https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50610719254

## 4. The central architectural decision: separate task models, shared platform

PULSE must not become one monolithic network that tries to solve every graphics problem with incompatible inputs and objectives.

### 4.1 Reconstruction track

Input: low-resolution rendered color, plus temporal and geometric guidance when the renderer can provide it.  
Output: reconstructed full-resolution color.

This track owns spatial and temporal super-resolution, anti-aliasing, detail reconstruction, history validation and optional learned sharpening. A spatial RGB-only model may remain a compatibility baseline, but the platform's high-quality path should be temporal when motion, depth and jitter are available.

### 4.2 Neural radiance denoising track

Input: noisy linear-HDR radiance plus explicitly defined guides such as depth, normals, albedo, motion and sample-count/confidence information where available.  
Output: denoised radiance, with exposure and color-space handling performed under a documented contract.

This track must not be trained or evaluated as if it were ordinary sRGB photo enhancement. The target is a physically meaningful reference render, including low-light, indirect-light, glossy, shadow and difficult motion cases.

### 4.3 Frame synthesis track

Input: consecutive rendered frames and correctly defined motion/depth/history information.  
Output: one or more explicitly time-stamped intermediate frames, only where the presentation pipeline can pace and display them safely.

Frame synthesis is not a substitute for real input responsiveness. The pipeline must report generated-frame ratio, real-frame rate, input-to-photon latency where measurable, pacing, and artifact rate. A larger displayed FPS number alone is not a quality result.

### 4.4 Shared platform services

The tracks share:
- capability discovery;
- renderer and frame contracts;
- tensor and color-space conventions;
- dataset provenance and split registry;
- experiment tracking;
- benchmark harnesses;
- model manifests and signing;
- runtime scheduling, telemetry and thermal control;
- integration SDK and sample renderers.

The shared platform must not force the models to share a loss function, data distribution or checkpoint format.

## 5. Reference architecture

The target design has six separable layers.

1. **Renderer integration layer.** Unity, Unreal and owned test renderers provide color, depth, motion, jitter and other supported buffers with documented semantics.
2. **Graphics contract layer.** Validates frame identity, dimensions, format, color space, timestamps, motion conventions, history continuity and optional inputs before inference.
3. **Runtime and scheduler.** Selects a compatible provider, allocates bounded resources, dispatches model passes, synchronizes GPU work and enforces a frame-time budget.
4. **Model layer.** Independent SR, neural denoising and frame-synthesis packages with versioned ABIs and explicit input requirements.
5. **Quality and telemetry layer.** Measures latency, quality, memory, power, thermal state, provider selection, fallback and failure causes.
6. **Research and release layer.** Manages licensed datasets, immutable experiments, checkpoints, model evaluation, export, signatures and promotion gates.

No layer may silently fabricate missing information. Every capability must be reported as supported, estimated, experimental or unavailable, with provenance.

## 6. Mobile-first execution strategy

Vulkan compute is the primary low-level graphics integration direction for compatible Android devices, while provider implementations remain replaceable. Android's own developer documentation identifies Vulkan as its primary low-level graphics API and documents compute, profiling and explicit synchronization requirements.

The runtime should expose a provider interface rather than assuming every device has the same accelerator:
- Vulkan GPU compute backend where required features and drivers pass validation;
- vendor-specific acceleration backends only when the device and SDK explicitly support them;
- CPU reference backend for correctness, CI and low-rate fallback, not as a promise of real-time performance;
- optional accelerator/NPU path only after model-operator coverage, precision and end-to-end performance have been measured.

A backend is selected by verified capabilities and measured performance, not merely by chipset marketing names. Backend failure must fall back to a safe rendering path without freezing the game or leaving a stale overlay.

## 7. Competitive capability map

The current frontier makes several requirements unavoidable:
- modern super-resolution is temporal and consumes motion and history, rather than relying only on one still image;
- neural denoising and reconstruction are increasingly based on broader scene context and transformer-style or other global-context mechanisms;
- frame generation is a separate temporal/presentation problem, not simply another upscaling head;
- mobile products are beginning to expose SR and frame generation as GPU compute paths on specific supported chip families.

Reference reading:
- NVIDIA DLSS technology overview: https://www.nvidia.com/en-eu/geforce/technologies/dlss/
- NVIDIA DLSS 4.5 technical overview: https://developer.nvidia.com/blog/nvidia-dlss-4-5-delivers-super-resolution-upgrades-and-new-dynamic-multi-frame-generation/
- Qualcomm Adreno Neural Fusion SDK announcement (22 September 2026): https://www.qualcomm.com/developer/blog/2026/09/introducing-adreno-neural-fusion-sdk-for-snapdragon-mobile-platforms
- Android Vulkan graphics guidance: https://developer.android.com/games/develop/vulkan/overview
- Android Vulkan profiling and advanced tools: https://developer.android.com/games/develop/vulkan/tools-and-advanced-features
- AMD FidelityFX SDK documentation: https://gpuopen.com/manuals/fsr_sdk/

These products are references for publicly described capabilities and integration principles. PULSE must implement its own models and code, respect licenses and SDK terms, and must not claim parity based on feature names alone.

## 8. Required foundation documents

- Model, frame and renderer contracts: docs/foundation/PULSE-MODEL-AND-FRAME-CONTRACTS.md
- Dataset and training governance: docs/foundation/PULSE-DATASET-AND-TRAINING-GOVERNANCE.md
- Quality and benchmark standard: docs/foundation/PULSE-QUALITY-AND-BENCHMARK-STANDARD.md
- Mobile runtime and integration standard: docs/foundation/PULSE-MOBILE-RUNTIME-STANDARD.md
- Runtime capability report and evidence levels: docs/foundation/PULSE-RUNTIME-CAPABILITY-REPORT.md
- Native Vulkan probe decision: docs/foundation/ADR-0001-NATIVE-VULKAN-PROBE.md
- Vulkan JNI probe source and build notes: payload/part4/vulkan/README.md
- Compute dispatch/readback task contract: docs/foundation/PULSE-COMPUTE-EXECUTION-CONTRACT.md
- RGBA8 image compute task and format gate: docs/foundation/PULSE-IMAGE-COMPUTE-CONTRACT.md
- Portable CPU reference implementation: payload/part4/vulkan/pulse_compute_reference.cpp
- Vulkan compute execution module: payload/part4/vulkan/pulse_vulkan_compute.cpp

These documents are normative design requirements for future work. Any intentional deviation must be recorded as an architecture decision with rationale, trade-offs and a migration plan.

## 9. Ordered foundation roadmap

### Phase A — freeze shared semantics
- Define the frame ABI, color and motion conventions.
- Add contract fixtures and negative tests.
- Define model package manifest and compatibility rules.
- Exit: a renderer and a fake/reference provider can exchange frames with identical interpretation.

### Phase B — freeze evidence and experiment rules
- Define immutable dataset manifests and scene-level splits.
- Lock baseline evaluators, metrics and aggregation.
- Add paired-seed and paired-scene experiment records.
- Exit: a result can be reproduced and independently checked from its manifest.

### Phase C — build high-value datasets
- Build separate SR, HDR denoising and frame-synthesis corpora.
- Combine licensed real captures with controlled synthetic renderer captures.
- Add difficult-content strata and leakage audits.
- Exit: every sample has provenance, task-specific metadata and split membership.

### Phase D — establish reference runtimes
- Keep a CPU reference path for correctness.
- Implement Vulkan compute prototypes behind the same runtime interface.
- Measure real device latency, memory, power and thermal behavior.
- Emit a machine-readable runtime capability report that distinguishes API declarations, runtime probes, provider smoke tests and end-to-end renderer validation.
- **Foundation step now implemented:** the Android JNI probe dynamically loads the system Vulkan loader, discovers a compute-capable physical device, creates a storage-buffer compute pipeline from NDK-compiled SPIR-V, dispatches a deterministic 256-element vector-add shader, waits for a fence and validates every output against the CPU reference. It also checks `VK_FORMAT_R8G8B8A8_UNORM` format features and, when all required optimal-tiling features are present, allocates a 16×16 input/output storage-image pair, uploads deterministic RGBA pixels, dispatches the image-transform shader, reads the result back and validates all 256 pixels byte-for-byte against the CPU oracle. The image runner optionally brackets the complete GPU image-task command sequence (upload, barriers, dispatch and readback) with TOP_OF_PIPE/BOTTOM_OF_PIPE Vulkan timestamp queries, applies the queue family's timestamp-valid-bit mask and converts device ticks using `timestampPeriod`; unsupported queries do not block compute. This is end-to-end GPU task time, not shader-only time. The machine-readable report exposes vector/image smoke-test evidence, image allocations and typed GPU timestamp state. Host submit-to-fence and CPU validation durations remain CPU-side measurements. Ray-query extension availability and Vulkan 1.2 feature flags are reported separately.
- **Current proof boundary:** CI compiles the JNI library and both shaders for `arm64-v8a`, `armeabi-v7a` and `x86_64`, compiles the Android Java bridge against API 34, runs independent CPU vector/image-reference tests and validates the report/installer contracts including timestamp-state invariants. No physical Android device has yet executed either shader or a timestamp query, so native runtime success and GPU timing remain unverified. Neither smoke kernel is DLSS/RTX inference or renderer integration; physical-device execution, representative workload benchmarks, memory bandwidth, power and thermal validation remain pending.
- Exit: provider parity and performance are measured on at least one device per supported GPU family, with capability provenance recorded for every tested device.

### Phase E — research model families
- Compare compact CNN/residual, recurrent temporal, attention/transformer and hybrid variants.
- Compare teacher-student distillation and quantization as separate ablations.
- Do not combine independent tracks simply to share parameters.
- Exit: chosen candidates win against strong baselines under the frozen multi-objective protocol.

### Phase F — production readiness
- Verify model signatures, manifests, compatibility checks and rollback.
- Run long-duration physical-device validation.
- Validate Unity/Unreal integration samples.
- Exit: all release gates in the quality and runtime standards pass.

## 10. Decision policy

The following decisions are fixed by this foundation:
- no numbered future release is being implemented here;
- the three graphics tasks remain separately trained and measured;
- temporal data is a first-class design requirement;
- dataset provenance and independent evaluation are mandatory;
- platform-level capability reporting must be truthful;
- physical-device performance is mandatory before real-time claims;
- paid compute is not required for architectural design and CPU validation;
- model and APK release remain blocked until all gates pass.

The following remain open and must be selected by measured prototypes:
- exact neural architectures and parameter budgets;
- whether recurrent state, transformer blocks or hybrid temporal modules offer the best quality/latency trade-off;
- model precision and quantization policy per GPU family;
- exact inference provider per device cohort;
- target scale factors and quality/performance presets;
- sustainable frame budget by device tier.

No open decision should be closed by intuition alone. Each needs a written experiment, a baseline and an acceptance rule.
