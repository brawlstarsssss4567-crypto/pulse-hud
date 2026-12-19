# PULSE Training Core v4 — Cloud data loader

This directory contains a browser-side, bounded-memory WebDataset loader and a small train-only sample-pack exporter for the PULSE SR v3 training pipeline.

## Data path

1. pulse-cloud-trainer-v2.mjs owns the interface, sample selection, image checks and manifest creation.
2. pulse-webdataset-loader.mjs uses the official @huggingface/hub 2.18.1 SDK: datasetInfo pins an immutable dataset revision, listFiles discovers TAR shards, and downloadFile reads lazy Blob slices.
3. pulse-webdataset-core.mjs validates USTAR headers/checksums and builds a standards-compliant TAR package.
4. The exported pulse.training.dataset.v4 manifest identifies the PULSEReconstructionNet v3 contract: RGB x2, 48 channels, 12 residual-dense blocks, growth width 24.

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

The default dataset Phips/lucid-cc0-v2 contains ordinary image tiles and is used only for vision_sr. It is not a valid RTX Neural Denoising dataset: that track requires aligned noisy/clean HDR renders plus depth, normals and albedo guides. Motion / Frame Generation requires video sequences, depth and motion vectors. The UI blocks those two tracks for this source rather than pretending that ordinary photographs are suitable.

## Export and actual training

The browser exports a small train-only TAR sample pack containing train/, pulse_training_manifest.json and attribution/use notes. It does not train the PyTorch SR network in the browser, create ONNX weights, or report PSNR/FPS gains.

For real SR training, extract the package into a workspace, prepare a separate validation directory from the independent Phips/lucid-val-512 dataset, run audit_dataset.py, then use train_pulse_sr.py. Preserve source-photo groups when preparing the complete dataset. Use an independent test set and the recursive-learning evolution gate before accepting a candidate model.

## Tests

Run:

    node --test payload/part4/training/cloud-trainer/test-cloud-trainer.mjs

The test suite covers TAR round-trip/parsing, checksum rejection, traversal-path rejection, pinned Hub revisions, bounded TAR sampling and the SR v3 export contract.
