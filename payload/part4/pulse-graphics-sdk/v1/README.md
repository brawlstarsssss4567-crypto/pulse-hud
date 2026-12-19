# PULSE Graphics SDK — v1.1 contract preview

This directory contains original renderer-facing API contracts and Vulkan compute research kernels. It is not a drop-in injector for unrelated games, and it does not claim that the Android application already owns a production neural renderer.

## Inputs and ownership
An integrating renderer supplies GPU-native handles for current linear HDR color, optional positive linear view-space depth, signed view-space normals, motion vectors in both directions for frame interpolation, projection data and previous/next frame history. It also supplies render scale, frame timing, synchronization metadata and explicit resource formats.

The SDK validates ABI version, dimensions, format declarations, frame identifiers and required input combinations. The integrator remains responsible for resource lifetime, Vulkan synchronization, image layout transitions, queue ownership, descriptor allocation and output presentation.

## Current original prototypes
| Pipeline | Current implementation |
|---|---|
| PULSE Reconstruction — spatial | Catmull-Rom compute reconstruction with anti-ringing clamp |
| PULSE Reconstruction — temporal | motion/depth reprojection, relative depth rejection, YCoCg clipping and confidence weighting |
| PULSE Reconstruction — detail | bounded contrast-adaptive sharpening |
| Denoising | depth-aware bilateral compute prototype |
| Frame interpolation | bidirectional motion-vector interpolation prototype; not a trained neural model |
| PULSE Lighting — AO | bounded view-space hemisphere AO approximation |
| PULSE Lighting — indirect | local screen-space diffuse radiance gather |
| PULSE Lighting — contact shadows | directional short-range screen-space shadow mask |
| PULSE Lighting — composite | bounded indirect contribution to linear HDR color |
| Reflections | approximate screen-space ray-march prototype requiring view normals |
| Hardware ray tracing | separate future stage; requires runtime ray-query and acceleration-structure probes |
| Neural model inference | model/runtime adapter contract only; no trained weights or production inference backend are included |

No proprietary NVIDIA code, model weights, binary blobs, trademarks or assets are copied. DLSS-style and RTX-style describe product goals only; PULSE is an independent implementation.

## Capability truth
PackageManager Vulkan feature declarations and WebView WebGL/WebGPU availability are advisory. A renderer must probe the selected physical device, queue families, formats, descriptor limits, synchronization features and runtime extensions before using a pipeline. Ray query and acceleration structures must be probed natively. A Vulkan declaration does not prove that the required ray-query extensions are available.

The app's graphics settings persist user intent only. rendererIntegrated remains false until an owned or licensed compatible renderer is connected. The application never reports these algorithms as active in an arbitrary third-party game.

## Frame generation limits
Interpolation requires forward and backward motion vectors plus depth from adjacent rendered frames. It creates an intermediate presentation candidate; it does not increase game simulation/update rate. Incorrect or incomplete vectors can create disocclusion holes, ghosting and latency. It must be disabled when inputs, pacing budget or thermal headroom are insufficient.

## Unity / Unreal
The integration directories are versioned boundary examples. A real engine plugin must bind its render graph to supplied GPU handles and use exact backend/format/synchronization requirements. Importing the sample alone does not turn on upscaling or ray tracing.
