# PULSE laptop-inbox

This directory is reserved exclusively for image batches explicitly selected from a laptop in PULSE Laptop Trainer.

The uploader creates one unique batch folder per successful publication:

    <batch-id>/
      images/
      pulse_laptop_manifest.json
      ATTRIBUTION.txt

Do not commit API keys, model weights, APKs, credentials or validation/test images here. The current intake creates train-only image batches for the Vision / Super Resolution track. Images are checked for decodability, dimensions, size and duplicate SHA-256 content before a batch is published.

This is a storage/intake area, not an automatic model-training runner. Verify image rights and keep independent validation/test data separate.