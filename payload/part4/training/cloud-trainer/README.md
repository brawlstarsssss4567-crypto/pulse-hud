# PULSE Cloud Trainer — laptop and Hugging Face intake

The public page provides two independent ways to build a PULSE DLSS v5 Astra image batch:

1. **Hugging Face auto-intake** — enter a dataset ID, connect to the Hub, and automatically pull a bounded sample from supported WebDataset TAR shards.
2. **Laptop upload** — select individual images or a folder from the desktop browser.

Both routes add images to one review queue. Publication is a separate, explicit action and creates one atomic Git commit.

## Hugging Face requirements

- Dataset ID format: `owner/dataset-name`.
- Repository must contain WebDataset shards named like `shard-00000.tar`.
- Supported image members: PNG, JPG/JPEG, WEBP and BMP.
- Dataset metadata must declare `cc0-1.0` for the automatic training-repository transfer to be enabled.
- A Hugging Face read token is optional for public datasets and required only for gated/private access.
- The loader pins the dataset to the immutable revision SHA returned by the Hub and records dataset ID, revision, license, shard and member path in each manifest entry.
- One import is bounded to 8, 16, 24 or 32 images; it does not crawl the full dataset.

The existing Hugging Face Hub JavaScript SDK reads TAR slices through its ranged-download support. The browser does not save archive files to the laptop disk. The imported image bytes remain in the current tab's memory until the user publishes or closes the page.

## Laptop upload requirements

- PNG, JPG/JPEG, WEBP and BMP only.
- 128×128 minimum; 16,384 px maximum edge.
- 8 MiB maximum per image.
- 32 images and 48 MiB maximum per batch.
- Duplicate image bytes are skipped by SHA-256.
- No localStorage or IndexedDB dataset cache.
- One atomic Git commit per batch.

## Dedicated storage

All approved batches are written to:

    payload/part4/training/laptop-inbox/<batch-id>/

Each batch contains images, `pulse_laptop_manifest.json` and `ATTRIBUTION.txt`. The manifest preserves per-image source provenance. The uploader never publishes a GitHub token, model weights, APKs or browser credentials.

## Security and licensing

The desktop check is a browser-level filter, not hardware attestation. A technically capable user can spoof a user agent; strict device identity would require an authenticated backend or a per-device credential. This static uploader only accepts explicitly selected files or an explicit Hugging Face dataset ID from the current desktop browser.

For Hugging Face intake the UI and publisher both enforce the dataset-card license identifier `cc0-1.0`. The uploader records provenance but cannot certify ownership or the completeness of third-party license metadata. Check dataset terms and rights before using images in model training or redistribution.

## Training boundary

This site prepares and delivers training data. It does not execute PyTorch training, alter model weights or claim PSNR/SSIM improvements. Actual training must run in the separate Python workflow, with independent validation and test data.
