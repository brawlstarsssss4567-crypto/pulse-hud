# Shader input and synchronization contract

All compute prototypes use GLSL 4.50 syntax for a Vulkan-style renderer. They are research kernels, not yet wired to an Android production render loop.

- Dispatch dimensions must cover the output extent; shaders guard out-of-range invocations.
- Color/depth/motion image dimensions and formats must match the validated frame descriptor.
- Temporal reconstruction and interpolation require motion vectors, depth, history and a consistent frame ID/timestamp sequence.
- Depth conventions must be explicit. The included denoising/AO/SSR prototypes expect positive linear view-space distance.
- Motion-vector conventions must be explicit and consistent with comments in each shader.
- The host renderer owns descriptor sets, barriers, layouts, queue synchronization, resource lifetime and presentation.
- Screen-space reflections are approximate and have missing information outside the current view; they are not equivalent to ray tracing.
- Hardware ray tracing must be enabled only after a native runtime extension/feature probe and a separate acceleration-structure implementation.
