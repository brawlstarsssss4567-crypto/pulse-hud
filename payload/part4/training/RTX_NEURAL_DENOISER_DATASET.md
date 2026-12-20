# PULSE RTX Neural Denoiser — dataset production protocol

## Capture contract

Use render_blender_rt_denoise.py inside Blender on legally cleared, independently authored scenes. Capture paired low-spp noisy and high-spp path-traced reference radiance plus linear depth, signed view-space normals and diffuse albedo. Every scene must have explicit source URL, attribution, licence, commercial-use permission and ML-training permission. The capture script writes 64x64 NPZ tiles and per-tile hashes into rt_denoise_manifest.json.

Do not use the same scene, source group, scene variant or near-duplicate camera sequence across train, validation and test. Keep every camera/lighting/material variant derived from one original scene group in the same split. Use a scene-level held-out test set; a random tile split is invalid because adjacent tiles leak content.

## Capture matrix

Build diversity across the following independent dimensions and record the actual settings in the source metadata:

- Geometry: hard edges, thin structures, foliage, hair-like detail, repeated patterns, glossy and translucent objects.
- Lighting: direct/indirect balance, small bright emitters, HDRI, high dynamic range, soft and hard shadows.
- Materials: diffuse, metallic, rough, glossy, glass-like and emissive materials.
- Camera: near/far depth, shallow/deep focus only if the capture contract supports it, varied field of view and camera motion.
- Noise: multiple low-spp settings and fixed reproducible seeds; high-spp references must use a materially higher sample count.
- Motion and occlusion: static and moving objects, disocclusion, changing visibility and moving light sources for future temporal denoising extensions.

Keep noisy/reference render settings and color-management transforms identical except for sample count and seed. Store radiance in linear RGB float32. Never train on tone-mapped display RGB. Do not mix denoised noisy inputs with clean path-traced references.

## Audit and training

Run the existing strict auditor before training:

```powershell
python .\payload\part4\training\audit_rt_denoise_dataset.py --data "D:\PULSE\rtx-denoise-data" --output "D:\PULSE\rtx-denoise-audit.json"
```

Train only after the manifest contains non-empty train, validation and test splits and the audit reports no duplicate tiles or source-group leakage:

```powershell
python .\payload\part4\training\train_pulse_neural_denoiser.py --data "D:\PULSE\rtx-denoise-data" --output "D:\PULSE\rtx-denoise-artifacts" --epochs 20 --batch-size 1 --num-workers 0 --device auto
```

Evaluate the frozen checkpoint on the independent test scenes:

```powershell
python .\payload\part4\training\evaluate_rt_denoiser.py --data "D:\PULSE\rtx-denoise-data" --checkpoint "D:\PULSE\rtx-denoise-artifacts\best.pt" --output "D:\PULSE\rtx-denoise-artifacts\independent_test.json" --device auto
```

## Completion gate

The shared graphics-data readiness gate requires at least 1,000,000 audited RTX train tiles and 100 independent test scenes. Dataset readiness is not model readiness: model completion additionally requires 20 or more epochs, independent HDR quality metrics, no unacceptable regression in difficult scenes, export/parity validation, signed manifest validation, and memory/latency tests on target Android devices.

## Current limitations

- The existing neural_denoiser.py is a research model with a 10-channel 64x64 ABI and guide-conditioned multi-scale U-Net. It is not NVIDIA RTX hardware support and does not create ray-traced inputs.
- The training loader currently materializes the manifest tile path list. This is workable for bounded pilots but is not yet a fully constant-memory multi-million-tile index.
- No production-trained RTX checkpoint or audited million-tile RTX corpus is claimed by this document.
- Temporal motion vectors and scene guides are separate requirements; the Astra temporal video builder estimates optical flow but does not produce renderer G-buffers.

