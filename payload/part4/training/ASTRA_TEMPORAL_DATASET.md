# PULSE DLSS v5 Astra temporal dataset

This dataset format trains the PULSEAstraTemporalReconstructionNet v5 research branch, including its new single-frame Astra spatial backbone and temporal residual. It is not the still-image LUCID SR dataset and must not be mixed into it.

## Required layout

Keep original video files and their licence records outside the app package. Extract frame pairs and place aligned assets under a dedicated dataset root:

```text
astra-temporal/
  astra_temporal_manifest.json
  train/clip-alpha/{previous_0001.png,current_0001.png,motion_0001.npz}
  validation/clip-beta/{previous_0001.png,current_0001.png,motion_0001.npz}
  test/clip-gamma/{previous_0001.png,current_0001.png,motion_0001.npz}
```

Every original source video belongs to exactly one split. Test videos must be independent sources and are not read by the trainer for gradient updates or checkpoint selection.

## Manifest schema

The root JSON object has schema_version 1, non-empty dataset_provenance, a split_policy containing "whole-source", and a sources array. Every source entry includes:

- id: unique lowercase source ID (letters, digits, underscores and hyphens).
- split: train, validation or test.
- source_sha256: SHA-256 of the original source video, not an extracted frame.
- title, source_url, license, license_url and attribution.
- training_allowed: true and commercial_use_allowed: true as explicit rights attestations.
- samples: one or more aligned frame-pair records.

Each sample contains a unique id, relative paths previous_hr, current_hr and motion_npz, plus a sha256 object containing hashes for all three files. Paths must remain inside the dataset root. Previous/current images must have identical even dimensions. High-resolution images must be large enough for a 2x crop (default 128x128 HR for a 64x64 LR patch).

Example (replace every example value with real audited data and hashes):

```json
{
  "schema_version": 1,
  "dataset_provenance": "Reviewed source URLs, CC licences and attribution for every source video.",
  "split_policy": "whole-source-video; no source video crosses train/validation/test",
  "sources": [
    {
      "id": "clip-alpha",
      "split": "train",
      "source_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "title": "Licensed training clip",
      "source_url": "https://example.org/source-video",
      "license": "CC BY 4.0",
      "license_url": "https://creativecommons.org/licenses/by/4.0/",
      "attribution": "Required creator attribution",
      "training_allowed": true,
      "commercial_use_allowed": true,
      "samples": [
        {
          "id": "clip-alpha-frame-0001",
          "previous_hr": "train/clip-alpha/previous_0001.png",
          "current_hr": "train/clip-alpha/current_0001.png",
          "motion_npz": "train/clip-alpha/motion_0001.npz",
          "sha256": {
            "previous_hr": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "current_hr": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            "motion_npz": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
          }
        }
      ]
    }
  ]
}
```

The real manifest must include non-empty train, validation and test sources. The auditor rejects duplicate source IDs, repeated source-video hashes, source-group leakage, asset hashes crossing splits, unsupported tensor shapes, invalid confidence ranges, missing rights attestations and hash mismatches.

## Motion and G-buffer archive

Each NPZ archive uses numpy.savez_compressed and contains:

- backward_flow: float32 [2,H,W]. Channel 0 is horizontal X displacement; channel 1 is vertical Y displacement. Values are in low-resolution pixels. At a current-frame pixel (x,y), the vector points to the sampling location in the previous frame. This is backward flow, not forward flow.
- motion_confidence: float32 [1,H,W] (or [H,W]) in [0,1]; zero means the warped history is unreliable/occluded.
- scene_guides: optional float32 [7,H,W], ordered as normalized depth, view-space normal X/Y/Z, and diffuse albedo R/G/B. When omitted, the trainer supplies zeros.

H and W are exactly half the paired HR frame height and width. Flow, confidence and guides must be spatially aligned with the downsampled frames. Do not scale flow vectors into HR pixel units. The model clips flow to its configured maximum displacement before warping.

## Train and test

Install the repository's existing CPU/CUDA PyTorch training requirements; no cloud GPU is involved. Start with a small local trial:

```powershell
python .\payload\part4\training\train_astra_temporal.py --data "D:\PULSE\astra-temporal" --output "D:\PULSE\astra-temporal-artifacts" --epochs 20 --batch-size 1 --patch-size 64 --num-workers 0 --device auto
```

For a compatible CUDA PyTorch installation, add --amp --amp-dtype auto. The trainer writes best.pt, last_training_state.pt, temporal_dataset_audit.json and training_metrics.json. Keep the checkpoint and its dataset unchanged when resuming.

After training, evaluate the frozen model on the independent test split:

```powershell
python .\payload\part4\training\evaluate_astra_temporal.py --data "D:\PULSE\astra-temporal" --checkpoint "D:\PULSE\astra-temporal-artifacts\best.pt" --output "D:\PULSE\astra-temporal-artifacts\independent_test.json" --batch-size 1 --patch-size 64 --device auto
```

The evaluator compares temporal reconstruction with the same model's spatial-only output and reports global PSNR, lower-tail per-sample gain and regression fraction. Do not use the test report to tune hyperparameters; reserve new unseen source videos if the architecture is changed in response to test results.

No sample motion archive or trained temporal checkpoint is bundled with this code. Until a real, rights-cleared sequence dataset is supplied and the independent report is reviewed, the temporal model remains a research pipeline rather than a production DLSS feature.

## Automated video ingestion

The new prepare_astra_temporal_video.py utility builds the manifest and aligned frame/motion files from one explicitly cleared source video. Install opencv-python-headless in the same Python environment as the training dependencies. Example for the Blender Foundation Big Buck Bunny source (verify the current licence notice and retain its attribution before use):

```powershell
python .\payload\part4\training\prepare_astra_temporal_video.py `
  --video "D:\PULSE\sources\bbb.mp4" `
  --output "D:\PULSE\astra-temporal" `
  --source-id bbb_train_01 --split train `
  --source-url "https://peach.blender.org/" `
  --title "Big Buck Bunny" `
  --license "CC BY 3.0" `
  --license-url "https://creativecommons.org/licenses/by/3.0/" `
  --attribution "(c) copyright 2008, Blender Foundation / www.bigbuckbunny.org" `
  --training-allowed --commercial-use-allowed `
  --frame-stride 2 --max-pairs 0
```

Run the command separately for each source video and assign each original video to exactly one split. Use different source videos for validation and test; do not make a random frame-level split. The builder stores original-resolution decoded frames, creates x2 bicubic LR-space backward optical flow using Farneback, and derives a conservative forward/backward consistency confidence mask. It hashes every asset and the original video and appends the source to the manifest without replacing earlier sources.

Important limitations:
- Farneback flow is an estimated motion field, not renderer ground-truth motion vectors. It is suitable for a first temporal research baseline, not a final production motion-vector training corpus.
- The builder does not create depth, normals or albedo. The model receives zero scene guides unless a separate renderer/G-buffer capture pipeline supplies aligned guides.
- Optical flow quality must be measured on representative motion, disocclusion, fast camera movement and thin geometry before training.
- A source with a changing resolution, odd dimensions or frames smaller than 128x128 is rejected.
- The generated dataset is marked PREPARED_NOT_YET_AUDITED. Run the temporal auditor through the training entry point before training.

### Data readiness gate

The new audit_temporal_rtx_readiness.py utility audits both temporal and RTX manifests and fails closed unless the default production data thresholds are met: 1,000,000 temporal training pairs, 1,000,000 RTX training tiles, 100 independent temporal test source videos and 100 independent RTX test scenes, with no split leakage or duplicate RTX tiles.

```powershell
python .\payload\part4\training\audit_temporal_rtx_readiness.py `
  --temporal-data "D:\PULSE\astra-temporal" `
  --rtx-data "D:\PULSE\rtx-denoise-data" `
  --output "D:\PULSE\graphics-data-readiness.json"
```

A failing report is expected until the required licensed source corpus is actually captured and audited. Do not mark the dataset complete from the number of frames downloaded alone.
