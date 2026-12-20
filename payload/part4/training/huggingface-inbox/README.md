# PULSE Hugging Face Training Inbox

Continuous, user-started imports from Hugging Face are committed here in separate batch directories:

    <batch-id>/
      images/
      pulse_laptop_manifest.json
      ATTRIBUTION.txt

Each manifest records the dataset ID, immutable Hub revision, declared license, source TAR shard, member path, dimensions, image size and SHA-256.

Only datasets whose card declares `cc0-1.0` are accepted by the browser intake and GitHub publisher. Verify dataset rights and terms before training. This inbox contains prepared/validated source images; it does not contain trained model weights or metrics.
