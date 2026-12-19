# PULSE Black Hole — Part 4 completion design

## Goal
Deliver a truthful, testable PULSE Graphics Lab: a trained and independently evaluated x2 neural reconstruction model, a signed Android inference package, and renderer-facing graphics features that activate only when the host renderer supplies the required data.

## Architecture
1. Data and SISR training: pin CC0 datasets to immutable revisions; prepare source and paired validation splits; audit rights, hashes, exact duplicates and image dimensions; train PULSE x2 with reproducible degradations; compare against bicubic on a held-out benchmark.
2. Model deployment: export ONNX, verify graph and CPU parity, sign a manifest with an owner-held P-256 key, load it in Android ONNX Runtime, and report provider selection and resource/thermal status truthfully.
3. Renderer integration: define a stable frame packet and Unity/Unreal adapters for color, depth, normals, motion vectors, history and synchronization. Spatial SR may run with color only; temporal reconstruction and frame interpolation require valid motion/depth/history; ray queries require a renderer-owned acceleration structure and compatible Vulkan features.

## Non-goals
- No universal injection into arbitrary third-party Android games.
- No CPU/GPU overclocking or bypass of OEM thermal policy.
- No claim that NNAPI means a dedicated NPU; NNAPI can dispatch to CPU/GPU/accelerator implementations.
- No fake weights, metrics, GPU memory values, FPS gains or ray-tracing availability.
- No model weights, raw media, private keys or interim APKs committed to Git or published.

## Completion gates
- Dataset downloader works against actual Hub repositories, records immutable revisions and passes licence/pairing/audit tests.
- A real training run produces best.pt, complete history and an audit report.
- Independent LUCID val-512 report includes PULSE and bicubic PSNR with per-image values.
- ONNX export and CPU parity pass; a project-owner signing key signs the manifest.
- Android loads the signed model, performs real tile inference, and reports provider fallback, memory budget and thermal blocking correctly.
- Unity/Unreal integration is tested in an actual host renderer; frame pacing and image quality are measured on target devices.
- RTX-like features remain experimental until a renderer creates the TLAS and provides compatible Vulkan probes plus depth/normal inputs.

## External prerequisites
- A GPU-capable training environment for full-corpus training; ordinary GitHub-hosted runners are suitable only for small CPU pilots.
- A securely retained project signing key.
- A host renderer/game project that can provide render targets and motion/depth data for end-to-end temporal and ray-query validation.
