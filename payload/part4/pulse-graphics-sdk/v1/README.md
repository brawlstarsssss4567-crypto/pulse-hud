# PULSE Graphics SDK — v1.3 contract preview

This directory contains original renderer-facing API contracts and Vulkan compute research kernels. It is not a drop-in injector for unrelated games, and it does not claim that the Android application already owns a production neural renderer.

## Inputs and ownership
An integrating renderer supplies GPU-native handles for current linear HDR color, optional positive linear view-space depth, signed view-space normals, motion vectors in both directions for frame interpolation, projection data and previous/next frame history. It also supplies render scale, frame timing, synchronization metadata and explicit resource formats.

The SDK validates ABI version, dimensions, format declarations, frame identifiers and required input combinations. The integrator remains responsible for resource lifetime, Vulkan synchronization, image layout transitions, queue ownership, descriptor allocation and output presentation.

Hardware ray query uses `RayQueryPacket`: a non-null renderer-owned TLAS handle, matching output-resolution linear-depth and signed view-normal planes, finite inverse camera matrices, a valid light direction/range, and bounded bias/intersection/intensity settings. It is rejected before dispatch when the TLAS, a required plane, or finite camera/light parameters are missing.

Temporal reconstruction uses `TemporalReconstructionPacket`: the current color may be rendered below output resolution, while history color, motion vectors, current linear depth and history linear depth must all match the requested output extent. The validator rejects invalid dimensions, formats and missing native handles before dispatch.

Frame interpolation uses the explicit `FrameInterpolationPacket`: two distinct, timestamp-ordered frame IDs; two same-extent color planes; two positive linear-depth planes; and forward/backward normalized-UV motion vectors. The validator rejects missing handles, wrong formats, dimension mismatches and invalid frame ordering before dispatch. Frame interpolation consumes this adjacent frame pair directly; a separate temporal-history texture is required by temporal reconstruction, not by this interpolation pass.

## Current original prototypes
| Pipeline | Current implementation |
|---|---|
| PULSE Reconstruction — spatial | Catmull-Rom compute reconstruction with anti-ringing clamp |
| PULSE Reconstruction — temporal | motion/depth reprojection, relative depth rejection, YCoCg clipping and confidence weighting |
| PULSE Reconstruction — detail | bounded contrast-adaptive sharpening |
| Denoising | depth-aware bilateral compute prototype |
| Denoising — guided à-trous | depth-, signed-normal- and albedo-aware 5×5 compute prototype; intended for ping-pong passes at increasing step sizes |
| Frame interpolation | bidirectional motion-vector interpolation prototype; not a trained neural model |
| PULSE Lighting — AO | bounded view-space hemisphere AO approximation |
| PULSE Lighting — indirect | local screen-space diffuse radiance gather |
| PULSE Lighting — contact shadows | directional short-range screen-space shadow mask |
| PULSE Lighting — composite | bounded indirect contribution to linear HDR color |
| Reflections | approximate screen-space ray-march prototype requiring view normals |
| Hardware ray tracing | Vulkan ray-query contact-shadow kernel; requires a renderer-owned TLAS and runtime extension/feature probes |
| Neural model inference | ONNX Runtime Android NNAPI/XNNPACK/CPU adapter, signed model loader and fixed x2 tensor ABI; no trained weights or active renderer dispatch is included |

No proprietary NVIDIA code, model weights, binary blobs, trademarks or assets are copied. DLSS-style and RTX-style describe product goals only; PULSE is an independent implementation.

## Guided à-trous denoising prototype

`shaders/denoise_atrous.comp` is a separate edge-aware spatial denoising pass for noisy linear-HDR lighting. It requires same-extent noisy color, positive linear view depth, signed view-space normals and diffuse albedo. The 5×5 binomial kernel is weighted by depth similarity, normal agreement and albedo similarity; invalid guide samples are skipped and invalid center guides preserve the center color.

Dispatch it as a ping-pong sequence with `stepSize` values such as 1, 2 and 4. Each pass reads the previous pass output and writes to a distinct output image; never bind the same image simultaneously as sampled input and storage output. Tune depthSigma, normalPower and albedoSigma to the renderer's depth units and guide formats.

This is a spatial compute prototype, not a trained neural denoiser. It is not dispatched by the Android app until a renderer supplies the four guide resources and Vulkan synchronization/resource bindings. The original depth-only `denoise.comp` remains available as the simpler fallback.

## Capability truth
PackageManager Vulkan feature declarations and WebView WebGL/WebGPU availability are advisory. A renderer must probe the selected physical device, queue families, formats, descriptor limits, synchronization features and runtime extensions before using a pipeline. Ray query and acceleration structures must be probed natively. A Vulkan declaration does not prove that the required ray-query extensions are available.

The app's graphics settings persist user intent only. rendererIntegrated remains false until an owned or licensed compatible renderer is connected. The application never reports these algorithms as active in an arbitrary third-party game.

## Frame generation limits
Interpolation requires forward and backward motion vectors plus depth from adjacent rendered frames. It creates an intermediate presentation candidate; it does not increase game simulation/update rate. Incorrect or incomplete vectors can create disocclusion holes, ghosting and latency. It must be disabled when inputs, pacing budget or thermal headroom are insufficient.

## Unity / Unreal
The integration directories are versioned boundary examples. A real engine plugin must bind its render graph to supplied GPU handles and use exact backend/format/synchronization requirements. Importing the sample alone does not turn on upscaling or ray tracing.


## Second-stage runtime and ray-query contracts

- The Android ONNX Runtime adapter enumerates NNAPI, XNNPACK and CPU and exposes a fixed x2 tile session. The native loader verifies a P-256 ECDSA-signed manifest, SHA-256 model digest, size and fixed tensor ABI before inference.
- Android inference is wired to ONNX Runtime's actual NNAPI, XNNPACK and CPU execution providers. NNAPI is Android's unified interface to CPU, GPU and neural accelerators, not a guarantee of dedicated NPU dispatch; unsupported nodes may use CPU fallback.
- Severe/critical thermal states block neural dispatch. The resource budget preserves a configurable safety reserve and rejects allocations that would exceed it.
- The hardware ray-query shader is a Vulkan ray-query compute kernel for direct-light visibility. It requires a renderer-built top-level acceleration structure, valid view-space depth/normals, Vulkan ray-query and acceleration-structure support, buffer device address and build support. It is not a full path tracer or complete GI implementation.
- ONNX Runtime Android 1.18.0 is selected to preserve the app's Android API 22 baseline. Native provider enumeration and the signed model loader are connected. No trained PULSE model weights are currently bundled. The loader refuses inference until an ONNX model, signed manifest and matching public key are present.


## Verified Android integration status

- ONNX Runtime Android 1.18.0 is connected through the native Android plugin. This version was selected to preserve the app's minimum Android API 22.
- Graphics Lab provides explicit load/unload controls for a signed model package. The app verifies the P-256 ECDSA manifest signature, SHA-256 model digest, size limits and x2 tensor ABI before opening an inference session.
- The fixed inference interface is RGB FP32 NCHW 64x64 to 128x128. Renderer-owned code can access the loaded native session; per-frame tile inference is intentionally not proxied through JavaScript.
- \`LoadedModel.runX2TileInto(input, output)\` accepts caller-owned output storage and reuses a serialized direct input buffer; use it in allocation-sensitive native render loops. \`runX2Tile\` remains a convenience method that allocates its result array.
- Model loading performs the signed manifest's conservative RAM preflight before staging the ONNX file. On Android 10+, if thermal status cannot be queried, loading fails closed instead of silently bypassing Thermal Guard.
- No trained PULSE model package is bundled yet. The included PyTorch training/export/signing pipeline requires an owned/licensed dataset and a real training run.
- The Vulkan ray-query shader is compiled and SPIR-V-validated by CI, but there is no native Vulkan render-graph/TLAS dispatch in the app shell.


## Thermal and memory safety

- On Android 10+, thermal status is checked before model staging; SEVERE/CRITICAL blocks loading.
- Before opening the ONNX session, Android low-memory state and available RAM are checked. The loader reserves twice the model file size plus 128 MiB of headroom.
- Graphics Lab surfaces thermal and memory block reasons so a failed load is not misreported as an inference-provider failure.
