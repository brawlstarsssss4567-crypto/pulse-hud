# PULSE Graphics shader contracts

Most compute passes use GLSL 4.50 for a Vulkan-style renderer. The hardware ray-query pass uses GLSL 4.60 with \`GL_EXT_ray_query\`. They are renderer-facing research kernels, not yet wired to an Android production render loop.

## Shared conventions
- The renderer owns GPU allocation, barriers, layouts, queue ownership, resource lifetime, descriptors and presentation.
- Dispatch dimensions cover the output extent; each shader guards out-of-range invocations.
- Color/radiance inputs are linear-light RGBA; HDR paths use RGBA16F unless documented otherwise.
- Linear depth is positive view-space distance, equivalent to `-viewPosition.z` for a right-handed camera looking down -Z.
- Normals are signed, normalized view-space XYZ values in floating-point textures, not UNORM-encoded values.
- Projection and inverse-projection matrices must match renderer clip-space and UV orientation, including Vulkan Y orientation.
- Motion vectors are normalized UV displacement from current frame to previous frame; temporal reprojection subtracts the vector from current UV.
- Matrix/settings blocks are std140 UBOs where declared.
- Every pass must validate that the bound image extents and sampled texture extents match its declared dispatch dimensions before sampling.
- Invalid/non-finite motion vectors or depth values must invalidate history samples; they must never be treated as valid zero displacement/depth.

## PULSE Reconstruction — DLSS-like goal, first stage
| Pass | Inputs | Purpose |
|---|---|---|
| `spatial_upscale.comp` | low-resolution linear color | Catmull-Rom reconstruction with anti-ringing clamp |
| `temporal_reconstruct.comp` | low-resolution current color, output-resolution history color/depth and motion | output-extent validation, relative depth rejection, 3x3 YCoCg mean/variance clipping, motion/depth/color confidence |
| `contrast_adaptive_sharpen.comp` | reconstructed color | bounded edge/detail enhancement |

Reset history after camera cuts, resize, render-scale changes or broken frame continuity. The v2 pass falls back to current color when history-plane extents mismatch, ignores non-finite neighborhood samples, and reduces history weight with motion, luminance disagreement and depth error. Use conservative history weights during fast motion and disocclusion. These compute filters are not a trained neural network and must not be presented as NVIDIA DLSS.

## PULSE Lighting — RTX-like goal, first stage
| Pass | Inputs | Purpose |
|---|---|---|
| `screen_space_ao.comp` | depth, signed view normals, projection + inverse projection | bounded hemisphere AO approximation |
| `screen_space_indirect.comp` | linear HDR color, depth, normals, projection data | local diffuse radiance gather |
| `screen_space_contact_shadows.comp` | depth, normals, projection data, view-space light direction | short-range directional contact-shadow mask |
| `screen_space_lighting_composite.comp` | scene color, indirect radiance, AO | adds a bounded diffuse bounce |

Screen-space effects cannot see off-screen geometry, hidden surfaces or full scene acceleration structures. Contact-shadow output is intended for the renderer's direct-light term; do not multiply the already shaded final scene by that mask. Indirect lighting is an approximation, not complete global illumination. None of these passes is hardware ray tracing.


Frame interpolation uses three fixed-point inverse-warp iterations at each endpoint and checks forward/backward motion agreement in output pixels. When flow is inconsistent, depth disagrees, or an endpoint is invalid, it selects a valid source frame (preferring the nearer surface at depth discontinuities) instead of blending unrelated surfaces. This reduces, but cannot eliminate, occlusion holes and ghosting. The pass is motion-compensated interpolation, not a learned frame-generation model; it also requires renderer-provided frame pacing and two adjacent frames.

## Mobile performance
- Clamp sample counts and radii on the host; begin with low counts on mobile GPUs.
- Prefer half-resolution AO/GI with depth-aware upsampling, then benchmark against full-resolution.
- Skip optional passes when thermal headroom, GPU budget or required inputs are insufficient.
- PackageManager Vulkan declarations and WebView WebGPU support do not prove a selected Vulkan queue, format or feature is usable.

## PULSE Hardware Ray Query — second stage

| Pass | Inputs | Purpose |
|---|---|---|
| `hardware_ray_query.comp` | renderer-owned TLAS, linear depth, signed view normals, inverse view/projection, light direction | Vulkan ray-query direct-light visibility/contact-shadow mask |

This is the first actual ray-query shader, not a screen-space approximation. It requires a TLAS built from the current scene and a device/driver exposing Vulkan 1.2-or-newer support, ray query, acceleration structures, acceleration-structure build support and buffer-device-address. PULSE's capability gate now requires each of these independently rather than inferring ray tracing from a generic Vulkan declaration. The renderer must apply the output to its direct-light term. It is not a complete path tracer, reflection solution or global-illumination system.

## Invalid-input behavior
- Spatial upscale rejects mismatched push-constant and resource extents before any `texelFetch`.
- Spatial upscale ignores non-finite source texels and falls back to a finite center sample if a neighborhood contains no usable data.
- Frame interpolation rejects mismatched input extents, validates both motion vectors and positive finite depth, and falls back to the available source frame when one reprojection is invalid.
- The host must still validate Vulkan image layouts, access masks, queue-family ownership and fences/semaphores before dispatch; shader-side checks cannot repair invalid synchronization.
