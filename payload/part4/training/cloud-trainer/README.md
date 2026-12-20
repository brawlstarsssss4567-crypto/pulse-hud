# PULSE Cloud Trainer — adaptive image intake for PULSE DLSS research

The public page provides two ways to collect image data for PULSE DLSS research: continuous Hugging Face intake and explicit local-file upload. It adapts batch limits to the device (desktop: 32 images / 48 MiB; compact or mobile browser: 8 images / 16 MiB).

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

The Hugging Face Hub JavaScript SDK returns a lazy Blob. PULSE reads bounded TAR windows and only materializes selected image members; up to three independent shards are scanned concurrently on desktop and one in compact/mobile mode. Whole archives are not saved to device storage.

## Local image upload

The local-file mode supports individual images on desktop and mobile browsers. Desktop browsers can also select a whole folder. Validation uses a bounded worker pool and renders the queue once per batch; mobile/compact devices use one validation worker to protect memory. Images are uploaded to GitHub with at most four concurrent blob requests on desktop and two in compact/mobile mode, followed by one atomic commit.

- PNG, JPG/JPEG, WEBP and BMP only.
- 128×128 minimum; 16,384 px maximum edge.
- 8 MiB maximum per image.
- Desktop: 32 images and 48 MiB maximum per batch.
- Mobile/compact browser: 8 images and 16 MiB maximum per batch.
- Maximum 40 megapixels per decoded image to protect browser memory.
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

## Transfer and browser performance

- Local image validation uses a bounded worker pool (three workers on desktop, one on compact/mobile devices).
- The queue is rendered once after a batch is inspected instead of rebuilding all thumbnails after every image. Thumbnails use lazy loading and asynchronous decoding.
- GitHub image blobs upload with a maximum of four concurrent requests on desktop and two on compact/mobile devices; manifest order remains stable and all files still land in one atomic Git commit.
- Compact/mobile mode limits Hugging Face commits to eight images and scans one TAR shard at a time; it does not block the rest of the site.
- Hugging Face intake scans up to three TAR shards in parallel while respecting the selected image count and 12 MiB intake batch cap.
- The page preconnects to the Hub, GitHub API and CDN to reduce connection setup delay. Tokens remain in tab memory.


## Control Center 2.0 dashboard

The Cloud Trainer page includes a system overview with on-demand GitHub and Hugging Face API diagnostics, adaptive browser/network status, publication counters, a last-commit link and a bounded activity log. API diagnostics are read-only: they verify that the repository branch and dataset metadata can be read; they do not create test commits or prove write permission. Actual GitHub write access is confirmed only when a real batch is published.

Publication counters are stored locally in the current browser under a dedicated dashboard key. Only aggregate counts, byte totals, a commit SHA, a safe GitHub tree URL and a timestamp are stored. GitHub and Hugging Face tokens remain in page memory only and are never included in the dashboard record. The activity log lives in the current tab and is not uploaded.

Mobile and compact browsers remain supported with reduced batch limits; whole-folder selection is desktop-only. This is a data intake and delivery tool, not a neural training runtime: no PSNR, SSIM, model-quality or FPS improvement is inferred from successful image publication.


## Performance update: off-main-thread validation and app-shell cache

Local image decoding and SHA-256 calculation now run in a bounded Web Worker pool instead of the page's main thread (up to three workers on desktop and one in compact/mobile mode). This keeps file inspection from monopolizing the interface thread; unsupported browsers automatically fall back to the existing main-thread validator. Hugging Face images reuse the dimensions and SHA-256 already computed during intake, avoiding a second decode and hash pass.

A same-origin Service Worker caches the static app shell and JavaScript modules. Repeat visits can load these assets from the local cache, and the HTML shell can be reopened offline after a successful cache install. GitHub and Hugging Face requests still require a network connection. On returning to the foreground, the runtime asks the service worker registration to check for an updated shell.

Background browser tabs remain subject to browser scheduling and throttling. The service worker does not upload data in the background, persist access tokens, or continue an intake after the page is closed. This keeps GitHub and Hugging Face credentials in page memory only. No fixed speed-up percentage is claimed without device-specific benchmarks.
