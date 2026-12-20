# PULSE DLSS V6 Astra — Foundation Architecture

Status: **FOUNDATION SPECIFIED / CONTRACT SCAFFOLD IMPLEMENTED**. This branch is an isolated architecture foundation. It is not a trained V6 model, a production renderer, or a release.

## 1. Mission and invariants

V6 is a modular, device-adaptive graphics reconstruction system with four independently testable model tracks and one shared orchestration/training control plane:

1. **Vision Core** — spatial super-resolution and reconstruction.
2. **Temporal Core** — temporally stable reconstruction using explicitly supplied history, depth and motion.
3. **Neural RTX Core** — guide-conditioned denoising and radiance reconstruction from paired noisy/clean render data.
4. **Motion Engine** — motion-compensated frame interpolation with bidirectional motion and frame pacing.
5. **Adaptive Intelligence** — capability-aware dispatch, memory/thermal policy, fallbacks and telemetry.
6. **Recursive Training** — provenance-aware data, resumable training, independent evaluation and immutable experiment evidence.

Non-negotiable invariants:
- Never fabricate device metrics, capabilities, benchmark results, model weights or quality gains.
- Never route to an accelerator unless its runtime capability is positively detected.
- Never use validation or test samples for training, active-learning priorities, tuning or checkpoint selection.
- Never promote a model solely because training loss improved.
- Never reuse temporal history across a camera cut, sequence change, resolution/format change or invalid time gap.
- Never claim arbitrary third-party game injection. Renderer integration must provide the required frame resources.
- Every execution path must expose its provenance and status: REAL, ESTIMATED, EXPERIMENTAL, FALLBACK or UNAVAILABLE.
- Existing Android permissions, thermal controls and user consent remain authoritative. V6 cannot bypass OEM restrictions.
- CPU-only CI and local development remain possible; paid compute is not required by the foundation.

## 2. System topology

```text
Game / Owned Test Renderer
        |
        v
Versioned Frame Input Contract
(color, depth, normals, albedo, motion, timestamps, history)
        |
        v
V6 Adaptive Orchestrator <---- Capability Registry / Thermal / Memory
        |
        +---- Vision Core (spatial x2/xN)
        |
        +---- Temporal Core (reprojection + history + reconstruction)
        |
        +---- Neural RTX Core (guided denoise / radiance reconstruction)
        |
        +---- Motion Engine (bidirectional interpolation + pacing)
        |
        v
Output Validation / Artifact & Latency Telemetry
        |
        v
Owned Renderer Integration (Vulkan / Unity / Unreal / Android runtime)

Recursive Training Control Plane
  Data audit -> train-only active learning -> resumable trainers
  -> export + parity -> independent benchmark -> evolution gate
  -> signed model package -> runtime compatibility gate
```

The orchestration layer selects a validated path; model tracks do not call Android APIs or privileged device operations directly. The mobile app owns permissions, lifecycle, capability reporting and resource leases. Native graphics code receives bounded, versioned inputs through a narrow ABI.

## 3. Module contracts

### 3.1 Vision Core
- Accepts linear or explicitly tagged display-referred color input; transfer function and range are never implicit.
- Owns spatial feature extraction, multi-scale context, reconstruction head and artifact-control head.
- Supports a deterministic non-neural fallback (bicubic/Catmull-Rom) when no signed compatible model is available.
- Emits the output dimensions, output format, scale, model version, selected backend and fallback reason.
- V5 spatial weights may be imported only through a manifest-declared adapter after tensor names, shapes, normalization and numerical parity are verified. No automatic compatibility is assumed.

### 3.2 Temporal Core
- Consumes current color, previous reconstructed history, depth and motion vectors with explicit direction, coordinate space, units and resolution.
- Uses confidence/occlusion masks to reject invalid reprojection; history is invalidated on cuts, discontinuities and resource changes.
- Has a spatial-only fallback when temporal inputs are absent or rejected. It must not silently treat guessed motion as real motion.
- Records history age, rejection reason and temporal contribution for diagnostics.

### 3.3 Neural RTX Core
- Uses a fixed, versioned guide contract: noisy RGB radiance, normalized view depth, signed view normals and diffuse albedo; the initial reference ABI is 10 input channels to 3 output channels at a declared tile size.
- Training requires paired low-SPP/noisy and high-SPP/clean outputs from the same scene plus aligned guide buffers. Ordinary photographs and unrelated screenshots are not valid RTX denoising pairs.
- Separates neural denoising from hardware ray-query features. Ray tracing is optional and available only if a renderer supplies valid acceleration structures and the device reports the required extensions.
- Preserves HDR range and metadata; clamping or tone mapping must be explicit.

### 3.4 Motion Engine
- Requires current and future frames, forward and backward motion, a declared vector convention, valid timestamps and a frame-pacing contract.
- Confidence, disocclusion and scene-cut masks are first-class inputs.
- Generated frames are presentation frames; they do not increase game simulation/update rate and may add latency.
- Falls back to native frame pacing when the bidirectional data contract is incomplete.

### 3.5 Adaptive Intelligence
- Consumes a capability snapshot from runtime discovery, never guessed device names or marketing labels.
- Chooses only among model-supported and runtime-confirmed providers (Vulkan, NNAPI, XNNPACK, CPU).
- Enforces input-size, estimated working-set, user policy and thermal constraints before dispatch.
- Reports the chosen provider and any degradation/fallback. A provider name alone does not prove that every graph partition executes on that accelerator (especially NNAPI).
- Critical thermal or memory conditions reject unsafe work instead of forcing clocks or bypassing Android/OEM policies.

### 3.6 Recursive Training
- Dataset manifest records source/license/attribution, content hashes, color/range metadata and scene/source-group identity.
- Train/validation/test splits are source-disjoint. Active learning ranks training examples only.
- Resume is allowed only when recipe, seed, dataset content and split fingerprints remain compatible; epoch budget may increase without resetting optimizer/sampler state.
- Every candidate is evaluated against the incumbent on the same frozen independent test content and protocol.
- Research acceptance and production readiness are separate gates. The foundation policy requires >=100 unique test scenes and >=0.05 dB PSNR gain, with no SSIM/LPIPS regression and <=5% latency/memory regression. Production additionally requires absolute >=35.0 dB under the frozen protocol plus the packaging/signing/device gates.

## 4. Frame and tensor ABI

The authoritative contract is `payload/part4/v6/contracts.py`. The initial SDK ABI uses:
- Explicit width/height, pixel format, color space and timestamp.
- Explicit sequence identifier and camera-cut marker.
- Explicit presence flags for depth, view normals, albedo, noisy radiance, forward/backward motion, future frame and history.
- Declared units and coordinate conventions for depth and motion in the native SDK layer.
- Bounded tensor dimensions, overflow-safe byte calculations and a per-request working-set limit.

Required inputs:
| Track | Required inputs |
|---|---|
| Spatial SR | Color |
| Temporal SR | Color + depth + forward motion + compatible history |
| RTX denoising | Noisy radiance + depth + view normals + albedo |
| Frame generation | Current/future color + forward/backward motion + depth + timestamps |

The current Python contract scaffold validates the semantic presence of these resources. A native ABI must additionally validate actual buffer handles, strides, formats, synchronization fences and lifetime before dispatch.

## 5. Runtime and platform strategy

- Android control plane: Kotlin interfaces and lifecycle-aware capability/permission services.
- Android UI: Jetpack Compose migration target; the existing WebView bridge remains a transition boundary.
- Native graphics: C++ ABI, Vulkan compute when supported, explicit resource ownership and synchronization.
- Neural inference: ONNX Runtime with truthful provider discovery; NNAPI, XNNPACK and CPU are candidates, not promises of NPU/GPU execution.
- Training/research: existing PyTorch Python tooling, deterministic CPU smoke tests, optional user-owned accelerator execution only when explicitly available.
- Engine integrations: Unity and Unreal adapters register renderer-owned buffers. No arbitrary process injection.

The V6 foundation does not download the full corpus, start paid GPU machines, or require the user's laptop. Device validation remains a later, explicit gate.

## 6. Model package and supply chain

Every deployable model must have:
- Unique model id, semantic version, track and exact input/output ABI version.
- ONNX/other declared format, SHA-256 digest, byte size, supported providers and minimum Android/API level.
- Signed manifest and successful signature verification against a trusted public key.
- Training dataset provenance and immutable benchmark protocol identifiers.
- Export parity report and independent quality report.
- Explicit state: EXPERIMENTAL, RESEARCH_ACCEPTED, DEVICE_VALIDATED or PRODUCTION_APPROVED.

A valid hash does not prove authenticity; signature verification is mandatory. A valid signature does not prove image quality. Model loading is rejected until package, ABI, runtime and policy checks all pass.

## 7. Quality and release gates

1. **Data gate** — licenses, attribution, hashes, source-group isolation and no split leakage.
2. **Trainer gate** — reproducible seed/config, checkpoint/resume integrity, finite loss/weights.
3. **Export gate** — deterministic export and framework-vs-runtime tensor parity within a declared tolerance.
4. **Research gate** — >=100 unique independent test scenes; >=0.05 dB PSNR improvement; no SSIM/LPIPS regression; <=5% latency and peak-memory regression against the incumbent.
5. **Production gate** — absolute >=35.0 dB on the frozen benchmark, package signature, ABI/runtime compatibility, supported-device matrix, thermal/power/latency tests and physical-device validation.
6. **Release gate** — no regression in existing PULSE app, permissions, overlay, telemetry or gaming modules; coordinated owner approval.

Every report stores commit, model SHA, dataset content SHA, protocol ID, scene IDs, seed, configuration, backend, device class, metric definitions and gate decision. PSNR values from different protocols are not compared.

## 8. Migration and compatibility

V6 is additive. V4/V5 trainers, checkpoints and app flows are not rewritten in this foundation change.
- Add a V6 adapter around each incumbent track.
- Inspect tensor names/shapes, normalization, color range and spatial scale before considering weight import.
- If an exact mapping exists, run layer-level and end-to-end parity. Otherwise initialize V6 independently or use a separately measured distillation experiment.
- Keep V5 as an immutable incumbent until a V6 candidate passes the same frozen benchmark and release gates.
- Version every ABI. Breaking changes require a new contract version and explicit adapter.

## 9. Current implementation boundary

This foundation commit adds architecture documentation, typed Python runtime/training/quality contracts, a JSON model-manifest schema, TypeScript bridge interfaces and a CPU-only CI contract suite. It does **not** add trained V6 weights, a new neural network topology, real Vulkan dispatch, an Android runtime implementation, or measured PSNR/FPS improvements. Those require separate implementation and evidence-backed milestones.

## 10. Definition of done for the foundation

- All six modules and their dependencies are specified.
- Track-specific input requirements are machine-validated.
- Runtime planning rejects unsigned, incompatible, oversized, unsupported or thermally unsafe work.
- Temporal history reuse is deterministic and invalidated on discontinuity.
- Resume compatibility and train/validation/test split isolation are checked.
- Candidate promotion uses identical independent test evidence and separate research/production gates.
- JSON schema, example package manifest and native bridge types are versioned.
- CPU CI runs all contract tests without proprietary SDKs, paid compute or large model downloads.
