# V6 Migration Plan and Acceptance Gates

## Phase 0 — Foundation (this branch)
- Publish the architecture, model package schema, frame/track contracts and native bridge types.
- Add CPU-only contract tests and schema parsing to CI.
- Preserve V5 and existing PULSE runtime unchanged.
- Exit: all V6 contract tests pass and branch remains isolated.

## Phase 1 — Owned reference renderer
- Build a deterministic offline renderer/test harness with known color, depth, normal, albedo and motion buffers.
- Add fixed scenes and capture their exact byte fingerprints.
- Implement CPU reference paths before optimized Vulkan paths.
- Exit: each input contract can be produced and validated; frame timestamps, motion-vector direction, color range and units are covered by tests.

## Phase 2 — V6 Vision Core
- Evaluate multiple candidate backbones (multi-scale residual, dense/multi-branch, lightweight attention only where measurements justify it).
- Keep output reconstruction residual-based with stable identity initialization.
- Run ablations, not architecture-size contests.
- Exit: candidate beats V5 incumbent on identical independent scenes, meets quality and resource gates.

## Phase 3 — V6 Temporal Core
- Implement reprojection, occlusion/confidence rejection, history lifecycle, camera-cut detection and temporal anti-ghosting.
- Test static, translating, disoccluding, scene-cut and fast-motion sequences.
- Exit: no material ghosting/instability regression and benchmark improvement over spatial-only candidate.

## Phase 4 — V6 Neural RTX Core
- Create paired low-SPP/high-SPP renders from identical scenes and aligned G-buffers.
- Implement guide-conditioned denoising and HDR-preserving output.
- Keep ray-query lighting as an independent optional renderer feature.
- Exit: clean/noisy data audit, independent scene evaluation, ONNX parity and supported-device runtime checks.

## Phase 5 — V6 Motion Engine
- Add bidirectional motion, disocclusion masks, frame pacing and latency instrumentation.
- Evaluate interpolation quality separately from simulation FPS and rendered FPS.
- Exit: improved perceived frame cadence without unacceptable latency/visual artifacts on the owned renderer.

## Phase 6 — Adaptive Orchestrator
- Add Kotlin capability/permission snapshots and C++/Vulkan resource scheduling.
- Add NNAPI/XNNPACK/CPU dispatch with provider telemetry and safe fallback.
- Integrate Android thermal and memory policy; do not force clocks or bypass OEM controls.
- Exit: device matrix, lifecycle, battery, thermal and memory behavior validated.

## Phase 7 — Recursive Training and package pipeline
- Unify data audit, train-only active learning, checkpoint/resume, export parity, frozen benchmark and signed release manifests.
- Keep model candidates immutable; promotion is an explicit gate decision.
- Exit: reproducible end-to-end candidate artifact with complete provenance and owner signing.

## Compatibility rules
- V5 checkpoints are immutable. Never overwrite them with V6 outputs.
- Weight import is permitted only after exact tensor/normalization compatibility and parity tests. If shapes or semantics differ, use independent initialization or a distinct, measured distillation path.
- Breaking tensor/renderer changes increment the ABI version.
- No third-party game integration is claimed without a renderer SDK integration that supplies the data buffers.

## Current honest status
Phase 0 is the only phase implemented by the initial foundation scaffold. The later phases are architecture and acceptance criteria, not completed features. No V6 weights, training run, PSNR, FPS or mobile-device result is claimed.
