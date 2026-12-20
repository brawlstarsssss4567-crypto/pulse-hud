# PULSE Model, Frame and Renderer Contracts

**Status:** normative foundation specification; contracts are proposed for implementation and are not yet a new SDK release.

## 1. Contract goals

The same model must not interpret a motion vector, depth value, color channel or timestamp differently depending on which engine or GPU backend supplied it. The contract is more important than a particular network architecture: it lets research models evolve without breaking the renderer, mobile runtime or benchmark harness.

Every input is either required and validated, optional with an explicit availability flag, derived by a documented preprocessing step, or unavailable. Missing semantic input must never be silently represented by an arbitrary zero-filled tensor unless the model manifest explicitly declares that convention.

## 2. Frame envelope

Every submitted frame should carry:

| Field | Meaning |
|---|---|
| contract_version | Major/minor version of the frame ABI |
| frame_id | Monotonic identifier within one stream |
| stream_id | Identifier for the renderer/session stream; not a device identifier |
| capture_timestamp_ns | Monotonic capture timestamp |
| present_timestamp_ns | Intended presentation timestamp when available |
| width, height | Validated render dimensions |
| input_format | Explicit pixel/tensor format |
| color_space | Primaries and white-point convention |
| transfer_function | Linear, sRGB, PQ, HLG or another explicitly supported transfer |
| alpha_mode | Opaque, straight or premultiplied |
| exposure | Exposure scale and units when relevant |
| jitter | Current subpixel projection offset and its coordinate convention |
| camera_state_id | Optional stable identifier for camera continuity |
| history_valid | Whether temporal history may be reused |
| capability_mask | Which optional planes are present and trustworthy |

The frame contract must define integer overflow limits, maximum dimensions, stride, alignment, buffer ownership and lifetime. GPU resources must not be reused until the synchronization primitive that protects them has completed.

## 3. Geometric guide conventions

### Motion vectors
- Define whether vectors represent current-to-previous or previous-to-current displacement.
- Define pixel, normalized-screen or clip-space units.
- Define whether vectors include camera motion and static geometry.
- Define jitter treatment explicitly.
- Define invalid-vector signaling and maximum accepted magnitude.
- Include test fixtures for a translated rigid object, a camera pan and a static background.

Motion vectors that omit static-scene camera motion cannot silently be treated as full-scene vectors. Temporal models must reject or explicitly downgrade their path when vector semantics are unknown.

### Depth
- Record linear view depth or device depth, never an unspecified value.
- Record near/far plane and reverse-Z convention.
- Define units and normalization.
- Mark sky, infinity and invalid pixels.
- Add fixtures for near/far objects, reverse-Z, transparent surfaces and disocclusion.

### Normals and material guides
- Record coordinate space: world, view or tangent.
- Record handedness, axis convention, normalization and encoding.
- Define whether albedo is linear and whether specular/diffuse components are separated.
- Do not use an unspecified packed-normal format as a training truth.

### Confidence, sample count and masks
- Define whether confidence is per pixel or per sample.
- Document sample-count meaning and any stochastic variance estimate.
- Define reactive masks for particles, transparency, animation, emissives and other content for which history is unreliable.
- A missing mask must be distinguishable from a valid all-zero mask.

## 4. Task-specific model interfaces

### 4.1 Super-resolution / reconstruction

Minimum spatial compatibility input:
- color buffer;
- input and output dimensions;
- source/destination color and transfer conventions.

Preferred temporal input:
- current color;
- depth;
- full-scene motion vectors;
- jitter offset and jitter sequence identity;
- previous reconstructed output/history;
- history validity and reset reason;
- reactive or disocclusion mask when available.

Output:
- reconstructed color at declared output dimensions;
- optional confidence or artifact diagnostics only if defined by the manifest.

The ABI must preserve correct handling for camera cuts, resolution changes, FOV changes, dropped frames, stream restarts, invalid motion and large disocclusions.

### 4.2 Neural radiance denoising

Input:
- noisy radiance in linear HDR;
- depth and normals with explicit coordinate spaces;
- albedo/material guides when available;
- motion vectors and history validity for temporal variants;
- sample count or noise/confidence guides where available.

Output:
- denoised linear-HDR radiance;
- declared exposure and gamut;
- optional variance/confidence estimate if validated.

The denoiser must not bake display tone mapping into its target. It must preserve energy and highlight structure within the defined tolerance. Tests must include low sample counts, fireflies, glossy reflections, indirect lighting, thin geometry, animated lights and camera motion.

### 4.3 Frame synthesis

Input:
- two ordered real frames;
- timestamps and intended interpolation timestamp;
- forward/backward motion or another declared motion representation;
- depth and disocclusion metadata;
- history and presentation state.

Output:
- synthesized image and exact intended timestamp;
- validity/confidence mask if provided by the model;
- diagnostics for regions where the frame should not be presented.

The system must expose the real-frame cadence separately from generated-frame cadence. It must never label generated frames as additional input samples.

## 5. Model manifest

Every exportable model package must include a machine-readable manifest with at least:
- model_id and immutable model_version;
- task and architecture_revision;
- input_contract_version and output_contract_version;
- supported dimensions and scaling factors;
- input tensor names, shapes, layouts, types and semantic descriptions;
- output tensor names, shapes, layouts and semantic descriptions;
- color-space and guide conventions;
- precision and quantization metadata;
- framework and exporter versions;
- checkpoint and export hashes;
- training experiment ID and dataset manifest hash;
- training code commit;
- evaluator version and independent benchmark ID;
- measured quality, latency and memory results with test hardware named;
- required provider capabilities;
- known limitations and fallback behavior;
- signature algorithm, key identifier and signature.

A package without provenance, compatibility metadata or a verifiable integrity signature is not production-loadable.

## 6. Compatibility and evolution

- Major contract changes require a new major contract version.
- Additive optional fields may be minor-version changes only when older readers safely ignore them.
- No field may change meaning while keeping its name and version.
- Model checkpoints are architecture-specific; never load mismatched tensors by shape coincidence.
- Warm-start mappings must declare every loaded, skipped and newly initialized parameter and be covered by tests.
- A model must declare its minimum runtime and provider capabilities.
- Runtime rejection must return a typed reason, not a generic inference failure.

Compatibility tests must include a known-good fixture, malformed dimensions, invalid strides, NaNs/infinities, stale history, wrong color-space metadata, missing required guides, unsupported precision and corrupted model package.

## 7. Renderer integration boundary

The platform is designed for engines and renderers that explicitly integrate the SDK. It is not a promise to inject into arbitrary third-party games. The host renderer owns resource allocation, render graph dependencies, barriers, descriptors, queue ownership and presentation. PULSE owns contract validation, model dispatch, history bookkeeping that belongs to the feature, model metadata and diagnostics.

Unity and Unreal integrations should expose equivalent semantic inputs even if their internal resource APIs differ. The reference integration must document where the pass runs relative to tone mapping, UI, particles, anti-aliasing and post-processing.

## 8. Contract acceptance checklist

A contract implementation is ready for model research only after:
1. all semantics above are documented in code-level API references;
2. renderer fixtures pass on CPU and GPU paths;
3. temporal reset/disocclusion fixtures pass;
4. invalid and missing inputs fail closed;
5. model manifests validate against a schema;
6. exported packages reject incompatible contracts;
7. GPU lifetime and synchronization tests pass under validation layers;
8. no benchmark can run without recording the exact contract version.
