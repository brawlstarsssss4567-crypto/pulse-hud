# PULSE Recursive Learning v4 — Cloud data loader

This directory contains a browser-side, bounded-memory WebDataset loader, one-click Vision/SR sample preparation, a training-data publisher, and a GitHub experiment-report publisher. It does not train neural weights in the browser.

## Data path

1. pulse-cloud-trainer-v2.mjs owns the interface, one-click auto-selection, image checks and Recursive Learning v4 manifest.
2. pulse-webdataset-loader.mjs uses the official @huggingface/hub 2.18.1 SDK: datasetInfo pins an immutable dataset revision, listFiles discovers TAR shards, and downloadFile reads lazy Blob slices.
3. pulse-webdataset-core.mjs validates USTAR headers/checksums and builds a standards-compliant TAR package.
4. pulse-github-publisher.mjs commits selected training images, a manifest, attribution and a compact JSON experiment report. Explicit local file/folder uploads remain available as an additional action. GitHub writes are sequential and use a Fine-grained token held only in page memory.
5. The manifest describes Vision/SR v3, RTX Neural Denoising and Motion/FrameGen, plus Active Learning, Quality Lab, Evolution Gate and Experiment Ledger.

The loader deliberately does not call datasets-server.huggingface.co, /splits or /rows. It therefore avoids the Dataset Viewer generation path that returned HTTP 501 for WebDataset TAR repositories.

## Memory and network limits

- At most 2 MiB per TAR read window.
- At most 6 shards inspected per sampling action.
- At most 32 selected images.
- At most 2 MiB per image and 48 MiB of selected image payload.
- TAR shards are not saved to local storage; the Hub SDK reads only requested byte ranges.
- The Hugging Face token is passed directly to the Hub SDK in the page session; it is not written to localStorage, sessionStorage, IndexedDB or cookies.
- Preview object URLs are revoked when the dataset is replaced. No PULSE backend or database receives the token or image data.

The browser or operating system may maintain its own transport-level caches; the application itself does not create a persistent dataset cache.

## Track compatibility

The default dataset Phips/lucid-cc0-v2 contains ordinary image tiles and is used only for vision_sr. It is not a valid RTX Neural Denoising dataset: that track requires aligned noisy/clean HDR renders plus depth, normals and albedo guides. Motion / Frame Generation requires video sequences, depth and motion vectors. The UI blocks those two tracks for this source rather than pretending that ordinary photographs are suitable. The one-click button currently automates the Vision/SR path only.

## Export and actual training

The browser exports a small train-only TAR sample pack containing train/, pulse_training_manifest.json and attribution/use notes. It does not train the PyTorch SR network in the browser, create ONNX weights, or report PSNR/FPS gains.

For real SR training, extract the package into a workspace, prepare a separate validation directory from the independent Phips/lucid-val-512 dataset, run audit_dataset.py, then use train_pulse_sr.py. Preserve source-photo groups when preparing the complete dataset. Use an independent test set and the recursive-learning evolution gate before accepting a candidate model.

## Tests

Run:

    node --test payload/part4/training/cloud-trainer/test-cloud-trainer.mjs

The test suite covers TAR round-trip/parsing, checksum rejection, traversal-path rejection, pinned Hub revisions, bounded TAR sampling and the SR v3 export contract.


## One-click workflow and GitHub publishing

Press **Включить и запустить** to connect to the configured public dataset, scan a bounded number of TAR windows, choose a diverse set of train-only images, validate the samples, and prepare the TAR pack. This is data preparation, not model training.

To publish the run report automatically, provide a GitHub Fine-grained token with **Contents: Read and write** permission for the PULSE repository. The token remains only in the current page memory. The publisher commits a small JSON report under `payload/part4/training/web-runs/`; raw photographs, model weights, signing keys, APKs and API tokens are never committed. Without a GitHub token, preparation still works and the report remains local to the page.

The browser preselector is a quality/diversity heuristic. The actual prioritized replay sampler is `ActiveLearningReplaySampler` in the Python trainer; it uses only training MSE after a two-epoch warm-up. The independent Evolution Gate remains the sole route to research/production acceptance.


## User-selected GitHub file uploads

The GitHub panel provides two actions: select multiple files, or select a folder (Chromium directory picker). After the user chooses files, the page uploads them sequentially to a timestamped directory under `payload/part4/training/web-uploads/` on the configured branch. The browser does not scan the user's disk automatically; the user must explicitly choose the files or folder. Files over 8 MiB, batches over 30 MiB or 50 files, and common credential/key files are rejected or skipped. Large model checkpoints should use a model artifact store or Git LFS rather than the GitHub Contents API.


## Automatic data loading and GitHub publishing

When the page opens, the browser automatically connects to the configured public Hugging Face dataset, pins its immutable revision, samples one bounded TAR batch, runs image checks, selects up to 12 diverse train images and prepares the manifest. If the first sample window contains no usable images, the page displays a retry message and the manual “Загрузить ещё” action remains available.

The separate **Отправить подготовленные данные в GitHub** button publishes the selected train images, `pulse_training_manifest.json`, and `ATTRIBUTION.txt` under a timestamped folder in `payload/part4/training/web-uploads/`. The button is enabled only after validation. The one-click automatic run also publishes the data files and then the experiment report when a GitHub token is supplied.

GitHub publishing limits: 5–32 images, no image larger than 8 MiB, and no more than 48 MiB of image bytes per run. Contents API writes are deliberately sequential to avoid concurrent commit conflicts. If a batch fails after some files were committed, the error reports how many files GitHub accepted so far. The report is still metadata only; the prepared-data action is the one that uploads image bytes.

GitHub token input is normalized by removing pasted whitespace and zero-width formatting marks, then validated as ASCII before it is used in an HTTP header. Tokens are never written to browser storage. The auto-loader does not publish to GitHub by itself; publishing requires the explicit button or the one-click run with a valid token.
