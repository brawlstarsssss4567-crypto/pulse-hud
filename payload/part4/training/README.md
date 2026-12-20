# PULSE Reconstruction training

This directory contains the PULSE x2 v4 compatibility trainer and the dedicated PULSE DLSS v5 Astra spatial/temporal research pipelines, plus PULSE FrameGen and PULSE RTX Neural Denoiser v2. The v5 spatial model has a standalone still-image trainer, paired evaluator, architecture-aware ONNX exporter and the same Android x2 tensor ABI. Temporal reconstruction is research-only until trained sequence data and renderer integration are available. The RTX denoiser is a separate guide-conditioned HDR reconstruction model, not a complete hardware ray-tracing implementation.

## PULSE DLSS v5 Astra training engine

The opt-in `train_pulse_sr.py --astra` mode retains the v4-compatible spatial graph while adding curriculum and disk-backed hard-example replay. The dedicated `train_astra_spatial.py` path trains the new v5 graph; the temporal trainer builds on that v5 spatial backbone. Both retain the 64x64 RGB to 128x128 RGB Android x2 tensor ABI. This is a PULSE research implementation, not NVIDIA DLSS code or pretrained NVIDIA weights.

- [PULSE DLSS v5 Astra architecture and operating contract](PULSE_DLSS_V5_ASTRA.md)
- `astra_benchmark.py` compares v4 and v5 quality and throughput on matched reports; a 20x MSE reduction is +13.0103 dB, not 20 dB.
- `train_astra_temporal.py` trains the separate temporal model from an audited frame-pair/motion manifest; `evaluate_astra_temporal.py` reads only its independent `test` sources.
- `astra_spatial_model.py` is the new single-frame x2 v5 backbone used by the temporal model; it retains bicubic identity at initialization and the same RGB x2 tensor ABI.
- `train_astra_spatial.py` is the standalone still-image v5 trainer for the audited image/SQLite SR corpus; `evaluate_astra_spatial.py` evaluates its checkpoint through the same 64x64 Android x2 tile ABI.
- Large prepared LUCID tile folders use `BoundedShuffleSampler` above 500,000 samples instead of allocating one active-learning priority score per tile; SQLite remains the preferred path for truly multi-million-source corpora with provenance IDs.
- `export_model.py` now selects the v4 or v5 spatial architecture from training metadata, applies the shared independent quality gate, exports ONNX and checks ONNX Runtime CPU parity.
- Android accepts the SQLite `SOURCE_IMAGE_RANDOM_PATCH` sample unit only when the signed manifest carries a valid corpus fingerprint, split-exclusive source groups, >=1M indexed tiles/source groups, and approved train/validation licence counts.
- [Astra temporal data format, manifest example and training commands](ASTRA_TEMPORAL_DATASET.md)
- [RTX Neural Denoiser capture, audit and dataset completion protocol](RTX_NEURAL_DENOISER_DATASET.md)
- `prepare_astra_temporal_video.py` builds a rights-aware sequence manifest and backward optical-flow sidecars from each licensed source video; it does not fabricate renderer ground-truth motion vectors or G-buffer guides.
- `audit_temporal_rtx_readiness.py` is the fail-closed combined dataset gate: 1M temporal training pairs, 1M RTX training tiles, 100 independent test source videos/scenes, and verified split integrity. A passing data gate is not a trained-model or Android production sign-off.
- `test_prepare_astra_temporal_video.py` covers forward/backward flow confidence bounds, out-of-frame rejection, licence attestation and source-ID path-traversal protection; the dedicated GitHub Actions workflow runs these tests.
- Experimental temporal model: `astra_temporal_model.py` (current/previous LR frames, backward motion, confidence and depth/normal/albedo guides; no production weights or runtime integration yet).
- `train_astra_temporal.py` supports low-VRAM gradient accumulation and activation checkpointing; temporal training requires its separately audited sequence dataset and is not trained by the still-image CPU smoke workflow.
- Enable it with `--astra` on `train_pulse_sr.py`.
- With `--index-db`, Astra writes a bounded difficulty database beside the model artifacts. Keep that SQLite file with the resumable checkpoint.
- Benchmark-only runs remain benchmark-only. Mixed degradations are staged only when `--degradation-profile mixed` is requested.
- The independent paired quality gate remains authoritative. No 20x PSNR or throughput gain is claimed until a controlled benchmark measures it.


## Confirmed CPU smoke snapshot

GitHub Actions run [50541599255](https://github.com/brawlstarsssss4567-crypto/pulse-hud/actions/runs/50541599255) completed a real v3 CPU smoke run (historical reference; not a v4 result): 8,192 training tiles, 2 epochs, and 136 held-out LUCID validation scenes. The measured result was **29.1065588 dB** absolute PSNR versus **27.9311109 dB** bicubic, a **+1.1754479 dB** gain; mean SSIM gain was **+0.0283782**, with no scene below the configured significant-regression threshold. ONNX Runtime CPU parity had a maximum absolute error of **2.3841858e-7**.

This checkpoint was not production-eligible: the gate correctly returned `INSUFFICIENT_TRAINING_SCALE` because it had only 8,192 tiles and 2 epochs (requirements: at least 1,000,000 tiles, 20 epochs, and 35.0 dB absolute PSNR). The LUCID card reports source-level separation, but the audit does not independently reconstruct original-photo IDs. This snapshot predates the later full-resolution source-tile/random-crop workflow change; later results must be recorded separately.

## Data sources and rights

See DATA_SOURCES.md for the reviewed source shortlist and licence notes. The default pipeline uses Phips/lucid-cc0-v2 (CC0-1.0) for training and Phips/lucid-val-512 (CC0-1.0) for paired, held-out evaluation. The downloader reads dataset cards, requires CC0 metadata, pins both datasets to immutable Hub revisions, records downloaded shard hashes, and keeps raw media outside Git.

The LUCID validation card reports source-level separation from its training stages. The audit records this as an upstream dataset-card assertion; it does not pretend to independently reconstruct original-photo IDs. Exact byte-level train/validation overlap and HR/x2 pairing are checked locally.

## Prepare a bounded pilot dataset

    python3 -m venv .venv
    . .venv/bin/activate
    pip install -r requirements.txt
    python prepare_lucid_dataset.py --output /absolute/path/to/pulse-lucid --train-shards 1 --max-train-images 2048

The downloader checks CC0-1.0 on both dataset cards, pins exact revisions, verifies every validation HR image has an exact 2:1 x2 counterpart, excludes and records unpaired extra LR files, and writes lucid_ingestion.json plus ATTRIBUTION.txt. The bounded CPU-smoke default stores one deterministic 128x128 crop per 256x256 tile. The full-GPU profile instead uses `--train-crop-size 0`, preserves each 256x256 source tile and lets the trainer select a fresh 128x128 crop on each epoch. Both modes remove each processed Hub archive from the explicit cache. The unit counted by the training gate is a LUCID tile, not a unique original photograph: the dataset card reports 1,169,792 tiles sourced from roughly 33,000 photos.

For all images in selected training shards, pass --max-train-images 0. To select the full 146-shard LUCID v2 corpus, pass --train-shards 146 --max-train-images 0; this requires roughly 158 GB plus cache and working space. Do not attempt the full corpus on a small CI runner.

## Kaggle free-GPU training

The repository includes `kaggle_pulse_x2_training.ipynb` for an interactive, free-GPU training attempt. Import the notebook into Kaggle, enable Internet and a GPU accelerator, then run all cells. Its default profile prepares 8 CC0 LUCID shards (no image cap), retains full 256x256 source tiles, samples a fresh 128x128 high-resolution patch from each tile every epoch, trains for 40 epochs, saves resumable checkpoints and evaluates the unchanged 136-scene held-out benchmark. It uses only the existing public repository code and does not use a Runpod pod or any paid GPU. Kaggle's free P100 availability and weekly GPU allowance are subject to its current quotas and queue; this path must be started by the project owner and does not run in the background.

The notebook intentionally does not sign or package its checkpoint. Eight shards are a large training experiment, but remain below the one-million-unique-tile production signing requirement. Continue adding audited shards and epochs only after reviewing the independent PSNR/SSIM report. The output version should be saved in Kaggle so `last_training_state.pt`, the dataset audit and prepared tiles can be reused after a session limit.

## RTX Neural Denoiser v2 performance architecture

The RTX neural model now uses a guide-conditioned multi-scale U-Net while preserving the 10-channel, 64x64 mobile input ABI and the exact noisy-radiance identity initialization. Depth, signed view normals and diffuse albedo are encoded into a learned feature modulation gate; three depthwise dilation branches provide fine-to-broad radiance context. The model architecture version is 2, so v1 checkpoints are deliberately rejected rather than silently loaded with changed weights.

For corpora above the configurable streaming threshold (default 1,000,000 tiles), the RTX trainer switches from a full permutation and per-tile difficulty arrays to bounded_shuffle_v1. Its shuffle memory is bounded by --shuffle-buffer-size (default 8,192 indices), and it yields every tile exactly once per epoch. Smaller experiments retain prioritized replay. The trainer also supports channels-last CUDA tensors, FP16 or BF16 autocast, configurable prefetch, gradient accumulation, and reports measured training tiles/second per epoch. Gradient accumulation correctly scales a final partial window.

Example large-corpus command:

    python train_pulse_neural_denoiser.py --data /data/pulse-rtx --output /data/pulse-rtx-artifacts --epochs 30 --batch-size 8 --num-workers 4 --prefetch-factor 4 --amp --amp-dtype auto --gradient-accumulation-steps 4 --streaming-sampler-threshold 1000000 --shuffle-buffer-size 8192

This is a training-side memory and throughput improvement; the current RTX manifest reader still materializes its scene/tile path list, so truly multi-million-tile RTX manifests need a subsequent SQLite/JSONL index migration before claiming end-to-end constant-memory data loading. No training throughput or quality gain is claimed until measured on a real GPU and independent path-traced test scenes.

## Multi-million-image streaming corpus

For corpora that outgrow a normal folder scan, build a SQLite index before training. The indexer walks the three split folders incrementally, stores image paths and provenance in SQLite, validates decoded-pixel SHA-256 duplicates, and rejects any original-source ID that crosses train/val/test. All files derived from one original photo must use the same `source_id`, source URL, license and attribution. These values are included in the index fingerprint. A partial first build can resume with `--append` and the same JSONL file; repeated rows are checked and skipped idempotently. It does not create a Python list of all image paths.

Expected folder layout:

    corpus/
      train/
      val/
      test/        # optional
      sources.jsonl

The UTF-8 JSONL sidecar contains one record per indexed image file. The `path` is relative to its split folder; `source_id` identifies the original photograph and must remain the same for every crop/tile derived from that source. The corpus target is **13,000,000 distinct original source IDs** across splits; the independent production training gate remains at least **1,000,000 unique train source IDs and 1,000,000 indexed train tiles**, plus at least 20 epochs. The training draw count can exceed indexed tiles when multiple virtual crops per tile are configured, but cannot inflate the unique-original count. Example:

    {"split":"train","path":"shard-0001/image-00001.png","source_id":"photo-00001","source_url":"https://example.org/source","license":"CC0-1.0"}
    {"split":"val","path":"scene-00001.png","source_id":"validation-photo-00001","source_url":"https://example.org/validation","license":"CC0-1.0"}

Supported license identifiers are CC0-1.0, CC-BY-4.0, CC-BY-SA-4.0, PUBLIC-DOMAIN and OWNED. Public-source URLs are required except for OWNED/PUBLIC-DOMAIN; CC-BY records also require an attribution field. The source sidecar itself is streamed into SQLite, not held in RAM. Keep the sidecar, image files and database on storage with enough free space; a multi-million-image corpus can require terabytes depending on resolution and encoding.

Build the index (default database commit batch: 10,000 rows). The report records real indexing throughput, total unique source groups, indexed tiles and progress toward 13 million originals:

    python payload/part4/training/build_streaming_index.py --data-root /data/pulse-corpus --index /data/pulse-corpus.sqlite --provenance-jsonl /data/pulse-corpus/sources.jsonl

Train 20 full epochs, generating one random 128x128 crop per source image per epoch:

    python payload/part4/training/train_pulse_sr.py --data /data/pulse-corpus --index-db /data/pulse-corpus.sqlite --output /data/pulse-artifacts --epochs 20 --batch-size 1 --gradient-accumulation-steps 8 --patches-per-image 1 --shuffle-buffer-size 65536 --num-workers 4 --prefetch-factor 4 --amp --dataset-provenance "Per-image source and license metadata is indexed in the SQLite corpus."

Set `--patches-per-image 2` or higher to generate more virtual training tiles from each source photograph per epoch. This increases the number of training draws and compute in direct proportion; it does not create duplicate files or claim that additional photographs were downloaded. The bounded shuffle sampler uses O(shuffle-buffer-size) Python memory rather than randperm(N), and streaming mode does not allocate per-image active-learning tensors. Actual throughput is recorded in `training_metrics.json` as samples/second.

Add more licensed material without rebuilding the existing index:

    python payload/part4/training/build_streaming_index.py --data-root /data/pulse-corpus --index /data/pulse-corpus.sqlite --provenance-jsonl /data/new-batch/sources.jsonl --append

The append records the previous index fingerprint. To resume an existing training run against this strictly append-only corpus, retain the validation split unchanged and pass `--allow-dataset-extension` plus a higher total epoch target. For example, after a 20-epoch checkpoint, use `--epochs 40` to give the expanded corpus 20 additional complete epochs. Dataset extensions with changed validation data or an unrelated index ancestry are rejected.

This architecture counts original source images separately from virtual crop tiles: at one crop per image, the source-image count and per-epoch training draws are equal; increasing `--patches-per-image` raises the tile/draw count without inflating the original-photo count.

## Train PULSE x2

    python train_pulse_sr.py --data /absolute/path/to/pulse-lucid --output artifacts --epochs 40 --batch-size 8 --dataset-provenance "Phips/lucid-cc0-v2 CC0-1.0; Phips/lucid-val-512 CC0-1.0; immutable revisions and source provenance retained."

The trainer generates 64x64 LR inputs from 128x128 HR patches. PULSE x2 v4 retains 12 residual-dense blocks, four-stage feature fusion and the sub-pixel x2 head, then adds a fixed Sobel-X/Sobel-Y/Laplacian feature stem plus half-, quarter- and global-context branches with identity-initialized channel attention. These are internal features only: the mobile ABI remains 3-channel RGB 64x64 in and RGB 128x128 out. The final residual head remains zero-initialized, so v4 starts from the exact bicubic baseline. This is a new research architecture, not a measured quality improvement; its PSNR/SSIM must be checked on the unchanged independent 136-scene benchmark before any promotion. The primary bicubic degradation path uses Pillow BICUBIC's Keys a = -0.5 kernel, matching the LR construction documented for the independent LUCID benchmark; PyTorch's built-in bicubic kernel is not used for this primary path. A regression test compares the tensor implementation with Pillow's reference resize. The final residual head starts at zero, making the untrained model exactly bicubic instead of adding random image noise. The default `psnr` loss profile optimizes weighted MSE directly, aligning the training objective with PSNR. The optional `--loss-profile balanced` profile combines L1, MSE and edge losses for broader perceptual tuning. The default `benchmark` degradation profile uses Pillow BICUBIC only, matching the independent LUCID x2 input construction without injected blur, quantization or noise. The optional `--degradation-profile mixed` profile retains the earlier bicubic/bilinear/area, blur, quantization and noise augmentation when optimizing for a broader renderer distribution. The selected profile is recorded in checkpoints and metrics; resume refuses to silently change it. CUDA FP16 autocast, channels-last memory layout, EMA weight averaging and resumable epoch checkpoints are supported. After each epoch, the raw and EMA models are both measured on validation; only the higher-PSNR weights are eligible to replace best.pt. The EMA shadow is checkpointed and resumed, including backward-compatible initialization from older checkpoints. Validation remains deterministic bicubic. Image caps are available for pilots; zero means use the complete audited split. Metrics are weighted by pixel/sample count rather than averaging batch averages.

EMA is enabled by default with a decay of 0.995. The optimizer's live weights and the EMA shadow are kept separate; the benchmark-selected best checkpoint is always the one that actually scored better on validation. Resume checkpoints preserve the EMA state and reject a changed decay so that a training run cannot silently switch averaging behaviour.

For GPUs with about 4 GB VRAM, start with a micro-batch and gradient accumulation instead of raising the batch in one step:

    python train_pulse_sr.py --data /absolute/path/to/pulse-lucid --output artifacts --epochs 40 --batch-size 1 --gradient-accumulation-steps 8 --amp --gradient-checkpointing --num-workers 0 --dataset-provenance "Phips/lucid-cc0-v2 CC0-1.0; Phips/lucid-val-512 CC0-1.0; immutable revisions and source provenance retained."

This keeps one training sample's activations live at a time while accumulating gradients for an effective batch size of 8. Optional gradient checkpointing recomputes each residual block's internal activations during backward, trading extra compute for lower peak activation memory. Both settings can reduce memory pressure; they do not guarantee higher throughput or fix an OOM caused by dimensions/model allocations outside those activations. Remove --gradient-checkpointing to use the original faster path. The change does not download data, duplicate the dataset, or change the resume format of older checkpoints; new checkpoints record effective batch size and the checkpointing mode in metrics. Keep the dataset outside the Git working tree and do not select the 158 GB full corpus on a nearly full SSD.

## Local Windows / RTX 3050 training (no cloud GPU)

After preparing the audited CC0 dataset once, run the launcher from the repository root in PowerShell:

    python .\payload\part4\training\run_local_training.py --data "D:\PULSE\lucid-dataset" --epochs 40

For a fresh local environment, install only what the selected task needs. If the dataset must be prepared on this laptop:

    python -m pip install -r .\payload\part4\training\requirements-local-data-preparation.txt

For the local training process, install the CUDA-enabled PyTorch wheel used by the repository GPU workflow, then the small training dependencies:

    python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0"
    python -m pip install -r .\payload\part4\training\requirements-local-training.txt

The local-training requirements contain only NumPy and Pillow; they intentionally omit ONNX Runtime, ONNX, cryptography and the Hugging Face downloader. Those are not needed after the audited dataset is already prepared. When a compatible CUDA PyTorch environment already exists, do not reinstall it.


    python .\payload\part4\training\run_local_training.py --data "D:\PULSE\lucid-dataset" --epochs 40

The launcher uses only the dataset directory you point it at; it does not download media, install packages, create a second Python environment, or contact a cloud GPU. It verifies the CC0 provenance manifest and required folders before starting. Checkpoints and metrics default to %LOCALAPPDATA%\PULSE\training\x2, outside the Git repository, and an existing last_training_state.pt is resumed automatically. Use --fresh to start a new run in the same output directory, or --allow-cpu for a slow CPU-only functional run.

The launcher reads the actual CUDA-visible VRAM and chooses a conservative profile. On a 4 GB RTX 3050 Laptop GPU it selects batch size 1, gradient accumulation 8, CUDA AMP and activation checkpointing. That is a starting profile, not a promise that every driver/PyTorch combination fits; the script stops with an actionable diagnostic when CUDA is not visible. The installed PyTorch build must be CUDA-enabled and compatible with the NVIDIA driver. The repository GPU workflow currently tests PyTorch 2.8.0 / CUDA 12.8 wheels.

The dataset and output paths are deliberately required to stay outside the Git working tree and separate from each other. The launcher checks free space for checkpoints but never copies the prepared dataset. Do not select all 146 LUCID shards on a low-space SSD.

## Independent paired evaluation

    python evaluate_paired_sr.py --checkpoint artifacts/best.pt --hr-dir /absolute/path/to/pulse-lucid/val --lr-dir /absolute/path/to/pulse-lucid/benchmark/x2 --dataset-provenance "Phips/lucid-val-512; CC0-1.0; immutable validation revision recorded in lucid_ingestion.json." --output artifacts/lucid_val_metrics.json

The evaluator requires matching relative filenames and exact x2 dimensions. It evaluates every held-out scene by invoking the model as the Android runtime does: one NCHW RGB 64x64 tile per call, stitched into the original scene with deterministic right/bottom replicate padding only when dimensions are not tile-aligned. The report declares `PULSE_ANDROID_X2_TILE_64X64`; export, signing, Android loading and APK verification all reject a benchmark produced through a different inference path. It reports PULSE and bicubic PSNR and SSIM globally and per image. The packaging gate additionally requires an absolute PULSE global PSNR of at least 35.000 dB on the independent paired LUCID benchmark. The signing gate requires at least 1,000,000 unique audited LUCID tiles (byte-identical duplicates do not count), 20 completed epochs, at least 100 unique audited held-out scenes, a global PSNR gain of at least 0.05 dB and no mean SSIM regression. It also checks scene-level robustness: the 10th-percentile per-scene PSNR gain must be at least -0.50 dB, the 10th-percentile SSIM gain must be at least -0.02, and no more than 25% of scenes may lose over 0.25 dB PSNR. These lower-tail checks prevent average metrics from concealing concentrated image-quality regressions. The signed manifest includes the training sample unit and SHA-256 of the full dataset audit; export refuses a mismatched or missing audit. The held-out LUCID set contains 136 whole-scene tiles. Its data card reports that its source photos are disjoint from the training stages; the project's local audit does not independently reconstruct original-photo IDs. CPU smoke pilots are deliberately ineligible for signing. The current exported network is x2 only; x4 inputs must not be reported as supported.

## Export and sign

    python export_model.py --checkpoint artifacts/best.pt --metrics artifacts/training_metrics.json --benchmark-metrics artifacts/lucid_val_metrics.json --output artifacts/model --version 0.1.0
    python sign_model.py --model-dir artifacts/model --generate-key

Export requires the independent paired benchmark. The model must beat bicubic by at least 0.05 dB on at least 100 held-out images before it can be signed or loaded by Android. A below-baseline model is still reported but cannot be packaged. Export runs ONNX validation and CPU ONNX Runtime parity checks. Keep the private signing key outside the repository and Android assets. The signing key must be retained securely by the project owner; never upload it as a workflow artifact or commit it to Git.

## Model limits and release gate

- Architecture v4: frequency-conditioned 12-block residual-dense trunk, half/quarter/global context pyramid, identity-initialized channel attention, PixelShuffle x2 and bicubic base plus zero-initialized detail residual. v3 checkpoints are preserved as legacy and are not loaded into v4.
- ABI: NCHW RGB float32, 64x64 input, 128x128 output, x2.
- Training data are natural-image tiles. They do not by themselves establish game-specific reconstruction quality.
- This is spatial super-resolution only. It does not implement full DLSS, temporal reconstruction, optical flow, frame generation, Vulkan rendering or ray tracing.
- The ONNX Runtime Java runner can execute a 64x64 tile. It is not automatically connected to arbitrary third-party game renderers.
- Do not claim successful production training until a real checkpoint, dataset audit, independent benchmark metrics, ONNX parity, signed model package and target-device performance/thermal tests all exist. The Android loader and internal APK verification re-check either the LUCID tile declaration or the signed SQLite source-image contract (source-split verification, corpus fingerprint, minimum indexed tiles and approved train/validation licences), plus the audit digest, signature and ONNX SHA-256.



## Experimental neural Frame Generation training

The separate frame-interpolation prototype trains a middle-frame predictor from licensed video triplets. It does not reuse the natural-image LUCID x2 set: Frame Generation needs temporally adjacent frames from a source video. The extractor requires a source manifest with a source ID, local video filename, source URL, exact licence and licence URL, attribution, and explicit commercial_use_allowed=true and training_use_confirmed=true attestations. Do not mark those fields true unless the source rights have been reviewed.

Prepare frames by whole source video so no source video crosses train/validation:

    python prepare_video_frames.py --videos /absolute/path/to/licensed-videos --source-manifest /absolute/path/to/video-sources.json --output /absolute/path/to/pulse-video-frames --validation-source held-out-video-01 --fps 30

The extractor writes separate train/<source-id>/ and val/<source-id>/ frame folders, a source-video SHA-256 manifest and attribution records. It rejects duplicate source bytes, duplicate basenames, unregistered files, unconfirmed training rights and source IDs shared across splits. Keep original videos and extracted frames outside Git.

Training supports automatic CUDA AMP and exact dataset-bound resume from last_training_state.pt. For long GPU runs, AMP is enabled by default on CUDA; resume with the same --epochs and exact audited dataset using --resume artifacts/framegen/last_training_state.pt. Checkpoints include optimizer, scheduler, scaler, best validation weights, and Python/NumPy/PyTorch/DataLoader RNG states. Resume is refused when the dataset audit hash or AMP mode changes.

Train the experimental midpoint model:

    python train_pulse_framegen.py --data /absolute/path/to/pulse-video-frames --output artifacts/framegen --epochs 40 --batch-size 8 --patch-size 128 --dataset-provenance 'Reviewed source videos; training rights and attribution recorded in dataset_sources.json.'

The training sample is three adjacent frames from one source video: frame 0 and frame 2 are model inputs, frame 1 is the target. All three receive the same crop and spatial augmentation. FrameGen architecture v2 is motion-compensated: a compact quarter-resolution head predicts two target-to-endpoint pixel-flow fields plus per-pixel visibility logits. The two endpoint frames are backward-warped into the middle-frame coordinate system, visibility-weighted, and refined by a learned RGB residual. Zero-initialized motion and residual heads preserve the exact linear-blend baseline at initialization; flow is bounded to a configurable 24-pixel default and receives a small spatial-smoothness penalty during training. Checkpoints record architecture version 2 and schema 3; old blend-only checkpoints are rejected rather than silently loaded into the changed network. The trainer records PSNR/SSIM against the linear-blend baseline, p10 triplet gain and regression fraction. A trained checkpoint is promoted only when held-out PSNR improves by at least 0.05 dB, mean SSIM does not regress, the p10 triplet gain is at least -0.50 dB, and no more than 25% of triplets lose over 0.25 dB. It must also improve PSNR by at least 0.05 dB inside a motion mask derived from endpoint-frame difference, with at least 0.5% of validation pixels classified as moving. The training loss weights moving pixels more heavily. This prevents nearly static scenes from dominating the benchmark; otherwise the exact linear-blend baseline remains the best checkpoint. The output metadata is deliberately marked EXPERIMENTAL_TRAINING_ONLY and android_package_eligible=false; there is currently no ONNX export, signed Android package, motion-vector input ABI or renderer dispatch for this neural model. The shader-based bidirectional interpolation remains a separate non-neural prototype. Never claim smoother gameplay or FPS gains until the trained model has been evaluated on independent source videos and measured in an integrated renderer.

## Full GPU training workflow

The Actions workflow keeps its small CPU smoke profile for regression checks. To run the full profile without merging this branch into `main`, open the existing **PULSE Black Hole — Internal Four-Part Update Verification** workflow, select branch `pulse-black-hole-foundation`, and run it manually. The workflow automatically calls this training workflow when the repository variable `PULSE_GPU_RUNNER_LABEL` is set; no new input fields or merge to `main` are required. The configured runner label must match a real GPU runner available to this repository. When the variable is absent, the manual run performs source-only verification and does not start training.

A full run requires a configured GPU runner. A GitHub-hosted T4 larger runner has 4 vCPUs, 28 GB RAM, 16 GB VRAM and 176 GB SSD; GitHub larger runners require an eligible Team or Enterprise organization and billing. A self-hosted Linux GPU runner can also be selected by its configured label. Store that exact runner label as the repository Actions variable `PULSE_GPU_RUNNER_LABEL`. The full profile uses all 146 training shards with no tile cap (1,169,792 LUCID tiles in the base corpus), preserves each 256x256 source tile, and samples a fresh random 128x128 crop from every tile on every training epoch. It trains for at least 20 epochs, with a VRAM-selected micro-batch, effective batch size 32, and CUDA AMP. The ordinary CPU CI smoke now uses up to 8,192 tiles from two shards for two epochs; it is a larger regression/quality pilot, not a production training run. It fails closed if CUDA is unavailable, free disk is insufficient, the independent quality gate does not pass, or the owner-held signing key secret is missing.

Before starting the full run, create an owner-held P-256 key outside the repository:

    openssl ecparam -name prime256v1 -genkey -noout -out pulse-x2-signing-key.pem
    base64 -w 0 pulse-x2-signing-key.pem

Store the base64 output as the repository Actions secret `PULSE_MODEL_SIGNING_KEY_B64`. Keep the original PEM secure and never commit or upload it.

Derive the matching public-key fingerprint and store the 64-character lowercase hex digest as the repository Actions variable `PULSE_MODEL_PUBLIC_KEY_SHA256`:

    openssl pkey -in pulse-x2-signing-key.pem -pubout -outform DER | sha256sum

Also store the exact GPU runner label as the repository Actions variable `PULSE_GPU_RUNNER_LABEL`. The branch's existing **PULSE Black Hole — Internal Four-Part Update Verification** workflow reads this variable and automatically calls the reusable full-GPU training workflow when run manually on `pulse-black-hole-foundation`.

The workflow signs only after the benchmark passes; it checks the ONNX hash, manifest signature, dataset audit and public-key fingerprint before including it in the internal APK. The fingerprint is embedded in the Android loader and checked again at runtime, so replacing both the model and the adjacent public-key asset does not create a new trust root.

The full profile caches the best/last checkpoints and the previous dataset audit between runs. It requires a self-hosted GPU runner with persistent storage: set the repository Actions variable `PULSE_DATA_ROOT` to an absolute path on that runner with at least 250 GB free for the base dataset and room for supplemental tiles. The first run downloads the complete base LUCID training corpus and its held-out validation set. Later runs append previously unused shards from the CC0 high-complexity LUCID family, preserving every existing training image and the unchanged validation split. The default source is `Phips/lucid-cc0-v2-hc-512`; after its unused shards are exhausted, set `PULSE_X2_SUPPLEMENTAL_REPO` to `Phips/lucid-cc0-v2-hc`. Exact decoded-pixel duplicates are discarded, and the extension refuses to proceed when no new unique tiles remain instead of silently recycling old shards. The same source collection may contain different crops from previously represented photographs; independent original-photo IDs are not claimed.

Set `PULSE_X2_NEW_TRAIN_SHARDS` to the number of new shards to append per full run (default 2). Increase `PULSE_X2_TARGET_EPOCHS` above the previous completed epoch count before each extension so the model actually trains on the newly added images. The trainer resumes only when the new audit cryptographically points to the exact previous audit, the prior dataset has been preserved, and the validation image content hash is unchanged. The model then trains over the cumulative dataset, not just the new batch, reducing the risk of forgetting older examples. Keep `PULSE_DATA_ROOT` on persistent storage; a fresh ephemeral folder is not a valid incremental-training store. Supplemental tiles are still natural-image x2 supervision, not a substitute for renderer-generated game scenes, depth, normals or motion-vector training.


## Recursive learning / active sample replay

The SR trainer now performs prioritized replay without sacrificing coverage:

- Every epoch visits all selected training tiles once in a shuffled base pass.
- After the two-epoch warm-up, an extra replay pool equal to 10% of the training set is drawn from tiles with higher measured training MSE.
- Replay remains disabled until the sampler has observed actual per-tile errors.
- Validation and independent test scenes are never used to assign sampling priorities.
- Per-tile error EMA and sampler configuration are checkpointed. On an append-only dataset extension, priorities are reset because the tile index mapping may have changed.
- Every finished SR run appends its checkpoint hash, dataset audit fingerprint, configuration and validation metrics to experiment_ledger.jsonl. The record remains PENDING_INDEPENDENT_BENCHMARK until the frozen independent benchmark evaluates the candidate.

The defaults are configurable with --active-learning-replay-fraction, --active-learning-warmup-epochs, --active-learning-ema-decay, and --active-learning-difficulty-power. Set replay fraction to 0 to disable extra replay while retaining normal shuffled full-coverage training.

This is a training-schedule improvement, not a guaranteed PSNR increase. Its value must be measured on the fixed independent benchmark, with 35.0 dB still required by the production gate.


### FrameGen active-learning integration

FrameGen uses the same sampler over source-isolated frame triplets. The base pass covers every triplet once; after warm-up, an additional replay pool is weighted by per-triplet motion-weighted reconstruction MSE. The replay therefore focuses on difficult moving content without dropping any training triplet. Per-triplet error EMA, observed masks and sampler configuration are saved in the FrameGen resume checkpoint. The validation loader remains sequential and is never used to assign training priorities.


## RTX Neural Denoiser v1 — paired path-traced render training

The RTX Neural track is separate from natural-image SR and video FrameGen. It consumes renderer-aligned noisy radiance plus G-buffer guides and predicts clean linear RGB radiance.

### Tile ABI

Each NPZ tile is exactly 64×64 and contains only five float32 arrays:

| Array | Shape | Meaning |
|---|---:|---|
| noisy_color | 64×64×3 | Low-sample linear RGB radiance |
| clean_color | 64×64×3 | Higher-sample linear RGB reference |
| linear_depth | 64×64×1 | Normalized positive view depth |
| view_normals | 64×64×3 | Signed view-space normal |
| diffuse_albedo | 64×64×3 | Albedo guide normalized to [0,1] |

The model input channel order is noisy RGB, depth, normals XYZ, albedo RGB (10 channels); output is clean RGB at the same 64×64 resolution. Radiance values are divided by the manifest's radiance_peak before model input/target. This keeps the network's numerical range predictable while preserving the original peak metadata.

### Dataset provenance and split safety

The example manifest describes the schema; its placeholder rights fields and hashes are deliberately invalid and must not be used as a dataset. A real manifest must include at least one train, validation and independent test scene. Each scene records the source scene hash/group, license, attribution, training/commercial-use attestations, render engine/version, noisy SPP, clean-reference SPP and exact tile hashes.

The audit rejects missing rights, reused tile content, invalid/non-finite arrays, wrong shapes, mismatched hashes, path traversal, a source scene appearing in more than one split, and paired noisy/clean renders whose radiance is effectively identical. It reports the minimum and mean noisy-to-reference radiance MAE across the audited tiles. The trainer audits the test split but never loads its tiles. The independent test split must only be opened by a separate final evaluator after training is frozen.

### Creating render pairs from a saved Blender scene

The Blender-side capture utility renders a low-SPP noisy pass and a higher-SPP clean reference with the same seed, plus depth, world-normal and diffuse-color guides. It transforms Cycles world-space normals into the camera's view basis, normalizes depth with the manifest's depth_far, and writes 64×64 NPZ tiles:

    blender --background scene.blend --python render_blender_rt_denoise.py -- --output ./rt-denoise-data --scene-id room-a-camera-01 --source-group-id original-room-a --split train --source-url https://example.org/scene --attribution "Scene creator" --license "CC BY 4.0" --commercial-use-allowed --training-use-confirmed

Repeat for separate source scenes in train, validation and test. Do not put different crops or camera views from the same source scene into different splits. The output folder grows by the rendered tile count; begin with a small resolution such as 128×128 and inspect free disk space before scaling up. The script requires a saved .blend file, an active camera, Cycles, and Blender's Python NumPy module.
\n### Training

Run from the training directory after the render dataset has been prepared:

    python audit_rt_denoise_dataset.py --data PATH_TO_RENDER_DATASET
    python train_pulse_neural_denoiser.py --data PATH_TO_RENDER_DATASET --output artifacts/rtx-neural --epochs 30 --batch-size 8 --device auto

Training-time spatial flips and quarter-turns transform the view-space normal X/Y components together with the images, depth and albedo guides, so the G-buffer remains geometrically aligned. The trainer uses the same full-coverage + prioritized replay policy as SR and FrameGen: every training tile is visited once per epoch, then an extra 10% hard-tile replay pool is introduced after two warm-up epochs. Per-tile training MSE priorities are checkpointed. Validation only selects checkpoints; it cannot establish independent-test readiness. Each run appends a PENDING_INDEPENDENT_TEST record to experiment_ledger.jsonl.

This track is an experimental neural reconstruction model, not yet integrated into the Android runtime and not a production RTX feature. A valid paired render corpus still has to be created and audited before training can begin.


### Exporting an experimental ONNX model

After the RTX trainer has written best.pt, training_metrics.json and dataset_audit.json:

    python export_rt_denoiser.py --data PATH_TO_RENDER_DATASET --training-metrics artifacts/rtx-neural/training_metrics.json --checkpoint artifacts/rtx-neural/best.pt --output artifacts/rtx-neural-export

The exporter checks the checkpoint architecture and input ABI, verifies the training audit hash, validates the ONNX graph, and compares ONNX Runtime CPU output against PyTorch. Its manifest deliberately remains EXPERIMENTAL_ONLY, packageEligible=false and independentTestStatus=NOT_EVALUATED. ONNX parity is not a quality benchmark and does not qualify the model for Android packaging.


### Independent RTX Neural test evaluation

Only after a checkpoint is frozen, run the independent test evaluator:

    python evaluate_rt_denoiser.py --data PATH_TO_RENDER_DATASET --checkpoint artifacts/rtx-neural/best.pt --output artifacts/rtx-neural-test.json --batch-size 8 --device auto

The evaluator opens only the manifest test scenes, never updates model weights, and reports global/per-scene PSNR versus the noisy-input baseline, SSIM, lower-tail gains, host-side inference latency and (when CUDA is used) peak GPU memory. It appends stable quality evidence to the same experiment_ledger.jsonl beside the checkpoint. Host timing remains in the JSON report and is not mixed into deterministic quality ledger comparisons. LPIPS and Android latency/memory are explicitly marked NOT_MEASURED, so this evaluator never promotes the model or enables Android packaging.


### Build a small self-contained RTX pilot dataset on Windows

For a first end-to-end check, the repository contains a procedural Blender scene generator and PowerShell driver. They use built-in primitives and procedural materials only; no outside models, images, textures or HDRIs are downloaded. The pilot creates 6 train scenes, 2 validation scenes and 2 independent test scenes, each rendered at 128×128 into four 64×64 tiles. The default capture is 4 SPP noisy versus 64 SPP clean, on CPU, with temporary .blend files removed after capture.

First inspect the generator and confirm the generated content is suitable for the rights attestations you intend to use. Then run PowerShell from the training directory (replace the Blender path and output folder):

    powershell -ExecutionPolicy Bypass -File .\generate_pulse_rt_pilot.ps1 -BlenderExe "C:\Program Files\Blender Foundation\Blender\blender.exe" -OutputData "D:\PULSE\rt-denoise-pilot" -ConfirmGeneratedContentRights

Use an empty output folder. The script audits the manifest and all NPZ hashes at the end. This 40-tile pilot validates the capture/audit/training interfaces only; it is far too small for production quality or the PULSE 35 dB target. It does not start training automatically and it does not upload data to the cloud.

After a successful audit, a tiny CPU smoke can be run with:

    python train_pulse_neural_denoiser.py --data D:\PULSE\rt-denoise-pilot --output D:\PULSE\rt-neural-smoke --epochs 3 --batch-size 1 --max-train-tiles 24 --max-validation-tiles 8 --device cpu

For real RTX Neural training, keep the full independent test split untouched and use a GPU-capable environment. Run the independent test evaluator only after freezing a checkpoint.


For a larger dataset, the PowerShell generator accepts independent scene counts. For example, 256 train scenes, 32 validation scenes and 100 independent test scenes (each at the default 128×128 = four 64×64 tiles):

    powershell -ExecutionPolicy Bypass -File .\generate_pulse_rt_pilot.ps1 -BlenderExe "C:\Path\To\blender.exe" -OutputData "D:\PULSE\rt-denoise-research" -ConfirmGeneratedContentRights -TrainScenes 256 -ValidationScenes 32 -TestScenes 100

This creates 1,024 training tiles, 128 validation tiles and 400 test tiles. It meets only the scene-count condition for the preliminary research gate; it does not guarantee that any quality, lower-tail or device-performance gate will pass. Rendering all scenes is a substantial local task, so start with the default 6/2/2 smoke first and check free disk space before scaling. Never reuse the same output folder for a second generation run.


## Free Kaggle notebook for RTX Neural

The standalone notebook kaggle_pulse_rtx_neural_training.ipynb clones this public branch, finds one user-attached render dataset under Kaggle Input, audits it, trains on an available Kaggle GPU, exports ONNX with CPU parity, and evaluates the independent test split. It uses no GitHub token or API key. Enable Internet and a GPU accelerator in Kaggle notebook settings, attach the dataset, then use Save Version / Save & Run All to retain artifacts under /kaggle/working/pulse-rtx-neural-artifacts.

This notebook is distinct from kaggle_pulse_x2_training.ipynb: it trains only the RTX Neural denoiser and does not alter PULSE x2 or FrameGen checkpoints.

## PULSE DLSS v6 candidate

The experimental V6 architecture, training entry point, evaluator integration and strict V5/V6 paired-benchmark comparator are documented in PULSE_DLSS_V6.md. V6 remains untrained until an actual run produces a checkpoint; intake images are not automatically merged into the audited training index or converted into paired HR/LR samples.
