# PULSE Graphics SDK — v1.0 contract preview

This directory contains an original renderer-facing API contract and compute-shader research prototypes. It is not a drop-in injector for unrelated games, and it does not claim that the Android application already owns a production neural renderer.

## Inputs and ownership

An integrating renderer supplies GPU-native handles for the current color target, optional linear-depth and normal targets, motion-vector targets in both directions for frame interpolation, and previous/next frame history. It also supplies camera/projection conventions, render scale, frame timing, synchronization metadata and explicit resource formats.

The SDK validates ABI version, dimensions, format declarations, frame identifiers and required input combinations. The integrator remains responsible for resource lifetime, Vulkan synchronization, image layout transitions, queue ownership, descriptor allocation and output presentation.

## Current original prototypes

| Pipeline | Current implementation |
|---|---|
| Spatial reconstruction | Catmull-Rom compute-shader prototype |
| Temporal reconstruction | Motion/depth reprojection with depth rejection and neighborhood clamp |
| Denoising | Depth-aware bilateral compute prototype |
| Frame interpolation | Bidirectional motion-vector interpolation prototype; not a trained neural model |
| Screen-space AO | Linear-depth screen-space prototype |
| Reflections | Approximate screen-space ray-march prototype requiring view normals |
| Shadows | Future renderer pass; not represented as a completed feature |
| Hardware ray tracing | Runtime ray-query and acceleration-structure probes required |
| Neural model inference | Model/runtime adapter contract only; model weights and production inference backend are not included yet |

No proprietary NVIDIA code, model weights, binary blobs, trademarks or assets are copied. DLSS-style and RTX-style describe product goals only; this SDK is independent work.

## Capability truth

PackageManager Vulkan feature declarations and a WebView's WebGL/WebGPU availability are advisory. A renderer must probe the selected physical device, queue families, required formats, descriptor limits, synchronization features and runtime extensions before using a pipeline. Ray query and acceleration-structure support must be probed natively at runtime. A Vulkan declaration does not prove that VK_KHR_ray_query or the required acceleration-structure extensions are available.

The app's graphics settings persist user intent only. rendererIntegrated remains false until an owned or licensed compatible renderer is connected. The application therefore never reports these algorithms as active in an arbitrary third-party game.

## Frame generation limits

The interpolation shader requires forward and backward motion vectors plus depth from adjacent rendered frames. It creates an intermediate presentation candidate; it does not increase game simulation/update rate. Incorrect or incomplete vectors can create disocclusion holes, ghosting and latency. It must be disabled when motion inputs, pacing budget or thermal headroom are insufficient.

## Unity / Unreal

The integration directories are versioned boundary examples. A real engine plugin must bind its render graph to supplied GPU handles and use the exact backend/format/synchronization requirements of the device. Importing the sample alone does not turn on upscaling or ray tracing.
