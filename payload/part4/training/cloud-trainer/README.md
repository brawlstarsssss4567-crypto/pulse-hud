# PULSE Laptop Trainer — local data intake

The public page for this directory is a laptop-only, browser-side uploader for PULSE DLSS v5 Astra training images.

## User flow
1. Open PULSE Laptop Trainer on a Windows, macOS or Linux laptop using a desktop browser.
2. Select images or a dataset folder from the laptop. The application does not scan the disk and does not connect to Hugging Face.
3. The browser validates image format, dimensions, file size and SHA-256 hash. Duplicate content is skipped automatically.
4. Enter a GitHub Fine-grained token with Contents: Read and write for this repository.
5. Press publish. The uploader creates image blobs, a Git tree and one commit, then updates the branch. If a concurrent commit moves the branch, it refreshes the base and retries safely.

## Dedicated storage
All user-selected laptop data goes exclusively to:

    payload/part4/training/laptop-inbox/<batch-id>/

Each batch contains images/, pulse_laptop_manifest.json and ATTRIBUTION.txt. The manifest records file hashes, dimensions, sizes and source metadata. The uploader never publishes a GitHub token, model weights, APKs or browser credentials.

## Limits
- PNG, JPG/JPEG, WEBP and BMP only.
- 128×128 minimum; 16,384 px maximum edge.
- 8 MiB maximum per image.
- 32 images and 48 MiB maximum per batch.
- Duplicate image bytes are skipped by SHA-256.
- The browser reads one image at a time for Git blob creation; there is no localStorage or IndexedDB dataset cache.
- One atomic Git commit per batch. A failed batch does not leave a partially updated branch.

The desktop check is a browser-level filter, not hardware attestation. A technically capable user can spoof a user agent; strict device identity would require an authenticated backend or a per-device credential. This static uploader only accepts files explicitly selected from the current desktop browser.

## Training boundary
This site prepares and delivers training data. It does not execute PyTorch training, alter model weights or claim PSNR/SSIM improvements. Actual training must run in the separate Python workflow, with independent validation and test data.

## Legacy modules
pulse-cloud-trainer-v2.mjs, the Hugging Face TAR loader and the previous browser publisher remain for reproducibility and previous experiments. They are no longer used by the public page's default workflow.