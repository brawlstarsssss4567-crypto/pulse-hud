# PULSE Reconstruction training

This directory contains a reproducible training pipeline for the original PULSE x2 RGB reconstruction model. It does not contain pretrained weights. The current network is a compact single-image super-resolution model, not a complete DLSS replacement.

## Data sources and rights

See DATA_SOURCES.md for the reviewed source shortlist, licence notes, and recommended roles. The preferred large-scale SISR candidate is LUCID CC0, subject to source-level split and provenance checks. Blender Open Movies are CC BY 3.0 and require attribution. Preserve source manifests, hashes, dataset cards and notices with every run.

Keep raw media outside the repository. Do not use any source unless its licence and provenance permit model training and the intended distribution of derived weights.

## Prepare video frames

Install ffmpeg separately and download the two open movies named in open_movie_sources.example.json. Verify filenames and credit entries against the original project pages. The sample uses Big Buck Bunny for training and holds the entire Sintel source out for validation. It excludes Tears of Steel from the pilot because the production notes call out actors' portrait and privacy rights.

Run a bounded pilot first:

    python prepare_video_frames.py \
      --videos /absolute/path/to/open-movies \
      --source-manifest open_movie_sources.example.json \
      --output /absolute/path/to/pulse-video-dataset \
      --validation-source sintel \
      --fps 0.5 \
      --max-frames 120

The tool rejects unknown/unregistered sources, ambiguous duplicate filenames, duplicate source-video content, unconfirmed commercial/training permissions and an existing output directory. It extracts frames into train/source-id and val/source-id folders, and writes dataset_sources.json plus ATTRIBUTION.txt. Whole films remain in one split to prevent adjacent-frame leakage.

Video-derived frames are still-frame SISR samples for the current model. They do not train optical flow, temporal reconstruction, motion vectors or frame generation.

## Train

    python3 -m venv .venv
    . .venv/bin/activate
    pip install -r requirements.txt
    python train_pulse_sr.py \
      --data /absolute/path/to/pulse-video-dataset \
      --output artifacts \
      --epochs 40 \
      --batch-size 8 \
      --dataset-provenance "Blender Open Movies CC BY 3.0; source manifest and attribution retained; training rights reviewed."

The trainer generates paired 64x64 LR inputs from 128x128 HR patches. It writes the best checkpoint and validation history. PSNR is a measured value for that dataset/checkpoint, not a universal quality claim.

## Export and sign

    python export_model.py --checkpoint artifacts/best.pt --metrics artifacts/training_metrics.json --output ../models --version 1.0.0
    python sign_model.py --model-dir ../models --generate-key

Keep the private signing key outside the repository and Android assets. Export runs ONNX validation and CPU ONNX Runtime parity checks; sign the manifest before packaging.

## Model limits and release gate

- Architecture: six residual blocks, bicubic base plus learned detail residual.
- ABI: NCHW RGB float32, 64x64 input, 128x128 output, x2.
- Current degradation is synthetic bicubic with small noise; it does not yet model game-specific TAA, motion blur, sharpening, compression or renderer jitter.
- This is spatial super-resolution only. It does not implement full DLSS, temporal reconstruction, optical flow, frame generation, Vulkan rendering or ray tracing.
- Do not claim successful training until an actual checkpoint, source audit, validation metrics, ONNX parity and a signed model package exist and have been tested on target Android devices.