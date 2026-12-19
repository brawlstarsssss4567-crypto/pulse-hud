# PULSE Reconstruction training

This directory contains a reproducible training pipeline for the original PULSE x2 RGB reconstruction model. It does not contain pretrained weights.

## Dataset and rights

Use images or game frames that you own or are licensed to use for model training and distribution. The pipeline does not download data. Keep the dataset outside the repository:

    dataset/
      train/
        scene-001.png
      val/
        scene-101.png

Each source image must be at least 128x128 pixels. The loader extracts 128x128 HR patches, generates paired 64x64 LR inputs with bicubic filtering, and applies small noise and flips/rotations during training.

Do not use third-party game captures or textures unless the relevant licence permits model training and redistribution of derived weights.

Before training, the pipeline audits both splits: it verifies image readability and minimum dimensions, rejects byte-identical images shared by train and validation, and writes `artifacts/dataset_audit.json` with split counts and reproducibility digests. The audit does not establish copyright ownership; the provenance statement remains the operator's responsibility.

## Train

From this directory, create a Python environment and install requirements:

    python3 -m venv .venv
    . .venv/bin/activate
    pip install -r requirements.txt

Then train with an explicit data provenance statement:

    python train_pulse_sr.py \
      --data /absolute/path/to/dataset \
      --output artifacts \
      --epochs 40 \
      --batch-size 8 \
      --dataset-provenance "Owned PULSE test scenes, created in-house; rights cleared for model training and app distribution."

The script selects CUDA, Apple MPS or CPU when device=auto is used. It writes the best checkpoint and validation history to artifacts/. The reported validation PSNR is a measured value for that dataset and checkpoint, not a universal quality claim.

## Export and verify

    python export_model.py \
      --checkpoint artifacts/best.pt \
      --metrics artifacts/training_metrics.json \
      --output ../models \
      --version 1.0.0

Export runs ONNX checker and a CPU ONNX Runtime parity check against the PyTorch checkpoint. It writes the fixed Android ABI manifest alongside model.onnx.

## Sign

The private key must stay outside the repository and outside Android assets. A P-256 signing key can be created once:

    python sign_model.py --model-dir ../models --generate-key

The default private key path is under the home configuration directory. Back it up securely. Do not commit or share the private PEM. The command writes only the public DER key and base64 manifest signature to the model package.

For subsequent model versions use the same private key:

    python sign_model.py --model-dir ../models

The Part 4 apply script copies payload/part4/models/ into Android assets as pulse-models/. The native loader verifies the signature, model digest, size and fixed tensor ABI before opening an ONNX Runtime session.

## Model limits

- Architecture: six residual blocks, bicubic base plus learned detail residual.
- ABI: NCHW RGB float32, 64x64 input, 128x128 output, x2 scale.
- This is spatial super-resolution only. It does not use temporal history, motion vectors or depth.
- It does not implement full DLSS, optical flow, frame generation, Vulkan rendering or ray tracing.
- Do not claim successful training until a checkpoint, metrics, ONNX parity and a signed model package have been produced and tested on target Android devices.
