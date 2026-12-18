# Shader input and synchronization contract

All compute prototypes use GLSL 4.50 syntax for a Vulkan-style renderer. They are research kernels, not yet wired to an Android production render loop.

- Dispatch dimensions must cover the output extent; shaders guard out-of-range invocations.
- Color/depth/normal/motion image dimensions and formats must match the validated frame descriptor.
- Temporal reconstruction requires depth, motion vectors and history; frame interpolation requires forward and backward motion vectors, depth, both adjacent frames and a frame-pacing path.
- Depth conventions must be explicit. The included denoising/AO/SSR prototypes expect positive linear view-space distance.
- Motion-vector conventions must be explicit and consistent with comments in each shader.
- Screen-space reflections require view-space normals and depth; they are approximate and have missing information outside the current view.
- The host renderer owns descriptor sets, barriers, layouts, queue synchronization, resource lifetime and presentation.
- Hardware ray tracing must be enabled only after native runtime probes for ray query, acceleration structures and the required Vulkan device features.
