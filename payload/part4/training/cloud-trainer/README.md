# PULSE Cloud Trainer — continuous Hugging Face and laptop intake

The public page provides two ways to build a PULSE DLSS v5 Astra image batch.

## One-click continuous Hugging Face pipeline

1. Enter a Hugging Face dataset ID in `owner/dataset-name` format.
2. Enter an HF read token only when the dataset is gated or private.
3. Enter a GitHub Fine-grained token in the GitHub card with repository Contents: Read and write permission.
4. Choose the number of images in each commit (8, 16, 24 or 32).
5. Press **Start automatic collection and upload** once.

The page connects to the Hub, pins the immutable dataset revision, samples supported WebDataset TAR shards, validates and hashes images, removes duplicate hashes within the browser session, and automatically publishes each prepared batch as a separate atomic Git commit. It then continues to the next batch without another click. Use **Stop** to end the loop; a GitHub commit already in progress is allowed to finish safely.

The loop runs only while this browser tab remains open and active. It stops when the selected dataset's available TAR shards are exhausted, on a persistent network/GitHub error, or when the user presses Stop. Tokens stay in tab memory and are not written to localStorage or IndexedDB.

## Hugging Face requirements

- Dataset ID format: `owner/dataset-name`.
- Repository must contain WebDataset shards named like `shard-00000.tar`.
- Supported image members: PNG, JPG/JPEG, WEBP and BMP.
- Dataset metadata must declare `cc0-1.0` for automatic publication to the training repository.
- HF token is optional for public datasets and required only for gated/private access.
- The loader pins the dataset to the immutable revision SHA returned by the Hub and records dataset ID, revision, license, shard and member path in each manifest entry.
- Each commit is bounded to 8, 16, 24 or 32 images; it does not crawl or mirror the entire dataset to laptop disk.

The Hugging Face Hub JavaScript SDK uses its lazy ranged-file support when TAR slices are read. Only the needed TAR windows and selected image members are read into memory; the browser does not save whole archives to the laptop disk.

## Laptop upload

The laptop mode remains available separately: select individual images or an entire folder from the desktop browser, review the queue and publish it manually.

- PNG, JPG/JPEG, WEBP and BMP only.
- 128×128 minimum; 16,384 px maximum edge.
- 8 MiB maximum per image.
- 32 images and 48 MiB maximum per batch.
- Duplicate image bytes are skipped by SHA-256.
- One atomic Git commit per batch.

## Dedicated storage

Hugging Face batches are stored under:

    payload/part4/training/huggingface-inbox/<batch-id>/

Laptop-selected batches are stored under:

    payload/part4/training/laptop-inbox/<batch-id>/

Each batch contains images, `pulse_laptop_manifest.json` and `ATTRIBUTION.txt`. The manifest preserves per-image source provenance. The uploader never publishes a GitHub token, model weights, APKs or browser credentials.

## Processing and training boundary

The browser performs intake processing: decode validation, resolution and size checks, SHA-256 hashing, duplicate filtering, source provenance and manifest generation. It does **not** create LR/HR training pairs, train neural weights, run PyTorch, or claim PSNR/SSIM improvements. Actual model training remains a separate Python workflow with independent validation and test data.

## Security and licensing

The desktop check is a browser-level filter, not hardware attestation. A technically capable user can spoof a user agent; strict device identity would require an authenticated backend or a per-device credential. The static uploader only accepts explicitly selected files or an explicit Hugging Face dataset ID from the current desktop browser.

For Hugging Face intake both the UI and publisher enforce the dataset-card license identifier `cc0-1.0`. The uploader records provenance but cannot certify ownership or the completeness of third-party license metadata. Check dataset terms and rights before using images in model training or redistribution.
