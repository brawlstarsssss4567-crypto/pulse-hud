# PULSE Graphics AI — reviewed data-source shortlist

This registry distinguishes training candidates, independent evaluation sets, PBR/lighting assets and temporal video sources. Listing a dataset does not mean it has been downloaded or used to train weights.

## Single-image super-resolution

- [LUCID CC0 v2](https://huggingface.co/datasets/Phips/lucid-cc0-v2): dataset card states 1,169,792 256x256 PNG tiles, about 158 GB, CC0-1.0, from the PxHere CC0 source collection. The card describes about 33,000 source photographs. Preserve source identifiers and split by original photograph, never randomly by tile.
- [LUCID CC0 v2 HC](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc): high-complexity 256x256 subset, about 271,000 tiles / 35 GB, CC0-1.0; intended for fine-tuning.
- [LUCID CC0 v2 HC 512](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc-512): high-complexity 512x512 subset, about 100,866 tiles / 51 GB, CC0-1.0. Dataset viewer reports generation issues; verify downloaded shards locally.

The repository now includes prepare_lucid_dataset.py to download pinned CC0 Hub revisions, extract selected training TAR shards and paired gt/x2 validation shards, check exact x2 dimensions, and write a reproducible ingestion manifest. It keeps raw data outside Git. Source separation from the LUCID validation card is recorded as an upstream assertion, not independently re-derived from original-photo IDs.

## Incremental CC0 detail fine-tuning

- [LUCID CC0 v2 HC 512](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc-512): 100,866 512×512 high-complexity tiles, stated CC0-1.0. Used as an optional supplemental source after base pretraining. It comes from the same PxHere collection as the base LUCID corpus, so it adds higher-resolution/detail crops but does not establish a new set of independent original photographs.
- [LUCID CC0 v2 HC](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc): high-complexity subset, stated CC0-1.0. It is also derived from the base LUCID source and must be treated as a supplementary detail subset rather than independent photo provenance.

The incremental ingester pins immutable revisions, records per-shard SHA-256 values, compares decoded RGB pixel hashes against the existing training and validation folders, retains all prior training tiles, and refuses to repeat an exhausted shard set. These are supplemental fine-tuning tiles, not a claim that every tile is a previously unseen source photograph.

## Independent evaluation

- [LUCID val-512](https://huggingface.co/datasets/Phips/lucid-val-512): 136 whole-scene 512x512 GT tiles, each from a distinct photo, with matched x2 256x256 and x4 128x128 bicubic LR versions. Its card identifies the source imagery as UHD-IQA validation/test photos under CC0-1.0 and describes this split as source-disjoint from the LUCID training stages. Recommended primary evaluation set.
- [PSISRD_VAL125](https://huggingface.co/datasets/Phips/PSISRD_val125): 125 CC0-1.0 validation images with paired x2/x4 LR variants; 512x512 HR. Keep it out of training and use it as an independent secondary benchmark. The current paired evaluator handles x2 only.

## Graphics, materials and lighting

- [Poly Haven](https://polyhaven.com/): public 3D asset library; its site states the assets are CC0 and offers 16k+ HDRIs, PBR textures and game-ready models. Use it to build deterministic Blender scenes and render paired RGB/depth/normal/motion-vector outputs. It is not a ready-made paired SISR dataset; archive the exact asset page and licence notice per asset.
- [Dream Textures color + normal maps](https://huggingface.co/datasets/dream-textures/textures-color-normal-1k): 1,426 paired 512x512 color/normal materials, marked CC0-1.0. Use color maps as a texture-detail domain and normals as geometric supervision, not RGB targets.
- [RENI HDR](https://huggingface.co/datasets/jadgardner/reni-hdr): 1,704 equirectangular environment maps, stated CC0-1.0; useful for lighting/reflection research, not ordinary RGB SISR.
- UrbanSyn offers 7,500+ synthetic driving frames with depth/segmentation. Its terms include share-alike and additional usage limitations, so do not include it in the default mix until derived-weight distribution rights are reviewed.

## Video sources

Blender Foundation open movies below are CC BY 3.0. Their project pages permit commercial reuse subject to attribution. The sample manifest records Big Buck Bunny and Sintel. The pilot trains on Big Buck Bunny and reserves all of Sintel for validation, preventing adjacent-frame leakage.

| Film | Licence / source | Attribution |
|---|---|---|
| Big Buck Bunny | [Official 4K MP4 archive](https://download.blender.org/demo/movies/BBB/bbb_sunflower_2160p_30fps_normal.mp4.zip), [official licence](https://peach.blender.org/about/) | (c) copyright 2008, Blender Foundation / www.bigbuckbunny.org |
| Sintel | [Official 1080p MKV](https://download.blender.org/demo/movies/Sintel.2010.1080p.mkv), [sharing terms](https://durian.blender.org/sharing/) | (c) copyright Blender Foundation / durian.blender.org |

Tears of Steel is not in the sample: its production notes state that actors retain portrait and privacy rights and describe footage use as suitable for technical demos/showcases/tutorials. Obtain a separate rights review before considering it for a commercial training/product dataset.

Extracted video frames only train the current still-image model. A temporal model needs sequences plus ground-truth motion/depth or a reliable renderer-generated equivalent, and its own training/evaluation pipeline.

## Exclusions and reproducibility

- Open Images lists CC BY 2.0 URLs, but maintainers disclaim guarantees about every image's licence status. It is not a safe unattended commercial download source.
- Do not assume DIV2K or other classic restoration benchmarks permit commercial model training or redistribution; check terms individually.
- Keep raw downloads outside Git. Save dataset cards, licence pages, retrieval date, archive hashes, source IDs and attribution.
- Keep original images/videos disjoint between train and validation. Run audit_dataset.py before every training run.
- Keep dataset_audit.json, dataset_sources.json, metrics, checkpoint hash, ONNX parity report and licence notices together.
- Dataset discovery, passing code tests or an Android build is not evidence that a neural model was trained.
