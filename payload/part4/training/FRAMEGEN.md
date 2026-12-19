# PULSE Frame Generation — training and evaluation

PULSE Frame Generation is an experimental neural midpoint-frame reconstruction system. It is separate from PULSE x2 spatial super-resolution and from the RTX denoiser. The current model predicts the middle RGB frame from two endpoint RGB frames; it is not an NVIDIA DLSS Frame Generation implementation and it does not prove a game FPS increase.

## Model v2

`PULSEFrameInterpolationNet` predicts two target-to-endpoint flow fields and visibility logits. The endpoint frames are backward-warped, visibility-weighted, blended and corrected by a learned residual. The zero-initialized motion heads preserve the linear-blend baseline at initialization. The training loss includes a motion-weighted image loss and a flow-smoothness term.

The required validation promotion gate compares against linear interpolation and requires all of the following:

- at least +0.05 dB PSNR versus linear blending;
- no mean SSIM regression;
- the 10th-percentile per-triplet gain is not below −0.50 dB;
- no more than 25% of validation triplets regress by more than 0.25 dB;
- enough actual motion pixels, with at least +0.05 dB PSNR gain in the motion region;
- the 10th-percentile motion-region gain is not below −0.50 dB.

When a candidate fails, the checkpoint selection remains at the linear-blend baseline. A completed training job is not the same as a quality pass.

## Strict source-video split

The dataset manifest records exact source URLs, licenses, attribution, source-file SHA-256, timestamps and the split assigned to each whole source video. Frames from one source video must never cross split boundaries.

The current CPU smoke profile uses three different short films:

| Split | Source | Purpose |
|---|---|---|
| Train | Big Buck Bunny | Model weight updates |
| Validation | Sintel | Epoch/checkpoint selection |
| Independent test | Caminandes 3: Llamigos | One-time evaluation of a frozen checkpoint |

The third source is licensed under CC BY 3.0 and requires attribution to Blender Foundation. The workflow records the license URL and attribution, verifies source-group separation, and checks for exact/pixel-identical leakage across all three splits. The third source is not used for gradient updates or checkpoint selection.

Run `prepare_video_frames.py --test-source caminandes-3-llamigos` to reserve a source exclusively for the final test. The dataset audit rejects overlapping source IDs and image content across train, validation and test. At least 16 extracted frames are required in each populated split.

## Independent evaluation

After training, `evaluate_pulse_framegen.py` loads a frozen checkpoint and reads frames only from `test/`. It verifies that the audit manifest contains at least one independent test source, emits source/license/attribution metadata and checkpoint SHA-256, and compares the candidate against the linear-blend baseline.

The report is explicitly marked `INDEPENDENT_SOURCE_DISJOINT_TEST` and `EVALUATION_ONLY_NO_PACKAGE_PROMOTION`. It does not update the selected checkpoint, sign a model, export a production package, or enable Android inference. A failed independent test remains a failed result even when validation was promising.

## Current evidence

The earlier five-epoch CPU pilot using Big Buck Bunny training and Sintel validation did not beat linear blending: approximately −0.058 dB PSNR versus baseline. Its checkpoint therefore retained `BASELINE_RETAINED_NO_VALIDATED_MODEL_GAIN`. That earlier result was validation evidence, not an independent test.

The new three-source CPU smoke workflow is run **50546000761**. It downloads the CC BY sources, extracts 15 fps source-disjoint clips, trains only on Big Buck Bunny, selects on Sintel, and tests the frozen checkpoint on Caminandes. Until that run finishes and its independent-test JSON is reviewed, no Frame Generation quality improvement is claimed.

## Run locally

Install `requirements.txt` and FFmpeg, then prepare a source manifest with reviewed rights and source IDs:

```bash
python prepare_video_frames.py \
  --videos ./video_sources \
  --output ./artifacts/framegen-data \
  --source-manifest ./video_sources/sources.json \
  --validation-source sintel \
  --test-source caminandes-3-llamigos \
  --fps 15 \
  --max-frames 160
```

Audit and train:

```bash
python audit_dataset.py \
  --data ./artifacts/framegen-data \
  --provenance "Source URLs, CC BY terms, attribution and rights reviewed."
python train_pulse_framegen.py \
  --data ./artifacts/framegen-data \
  --output ./artifacts/framegen \
  --epochs 40 \
  --batch-size 8 \
  --device auto \
  --dataset-provenance "Record the exact reviewed sources and their licenses."
```

Evaluate the selected frozen model on the independent test source:

```bash
python evaluate_pulse_framegen.py \
  --data ./artifacts/framegen-data \
  --checkpoint ./artifacts/framegen/best.pt \
  --output ./artifacts/framegen/independent_test.json \
  --device auto \
  --dataset-provenance "Record the exact reviewed sources and their licenses."
```

Use the independent-test report as evidence, not as a reason to tune on the test split. If the test result drives architecture changes, reserve a new independent source for the next evaluation.
