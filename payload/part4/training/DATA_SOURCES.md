# PULSE Graphics AI — reviewed data-source shortlist

This registry distinguishes training candidates, independent evaluation sets, PBR/lighting assets and temporal video sources. Listing a dataset does not mean it has been downloaded or used to train weights.

## Single-image super-resolution

- [LUCID CC0 v2](https://huggingface.co/datasets/Phips/lucid-cc0-v2): dataset card states 1,169,792 256x256 PNG tiles, about 158 GB, CC0-1.0, from the PxHere CC0 source collection. The card describes about 33,000 source photographs. Preserve source identifiers and split by original photograph, never randomly by tile.
- [LUCID CC0 v2 HC](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc): high-complexity 256x256 subset, about 271,000 tiles / 35 GB, CC0-1.0; intended for fine-tuning.
- [LUCID CC0 v2 HC 512](https://huggingface.co/datasets/Phips/lucid-cc0-v2-hc-512): high-complexity 512x512 subset, about 100,866 tiles / 51 GB, CC0-1.0. Dataset viewer reports generation issues; verify downloaded shards locally.

Start with a bounded pilot, then scale. The project trainer currently expects a normal train/val image-folder layout; LUCID is published as WebDataset TAR shards and needs a source-aware conversion stage before feeding it to the trainer.

## Independent evaluation

- [PSISRD_VAL125](https://huggingface.co/datasets/Phips/PSISRD_val125): 125 CC0-1.0 validation images with paired x2/x4 LR variants. Keep it out of training. A dedicated evaluator is needed because the current trainer generates bicubic LR inputs itself.

## Graphics, materials and lighting

- [Poly Haven](https://polyhaven.com/): public 3D asset library; its site states the assets are CC0 and offers 16k+ HDRIs, PBR textures and game-ready models. Use it to build deterministic Blender scenes and render paired RGB/depth/normal/motion-vector outputs. It is not a ready-made paired SISR dataset; archive the exact asset page and licence notice per asset.
- [Dream Textures color + normal maps](https://huggingface.co/datasets/dream-textures/textures-color-normal-1k): 1,426 paired 512x512 color/normal materials, marked CC0-1.0. Use color maps as a texture-detail domain and normals as geometric supervision, not RGB targets.
- [RENI HDR](https://huggingface.co/datasets/jadgardner/reni-hdr): 1,704 equirectangular environment maps, stated CC0-1.0; useful for lighting/reflection research, not ordinary RGB SISR.
- UrbanSyn offers 7,500+ synthetic driving frames with depth/segmentation. Its terms include share-alike and additional usage limitations, so do not include it in the default mix until derived-weight distribution rights are reviewed.

## Video sources

Blender Foundation open movies below are CC BY 3.0. Their project pages permit commercial reuse subject to attribution. The sample manifest records Big Buck Bunny and Sintel. The pilot trains on Big Buck Bunny and reserves all of Sintel for validation, preventing adjacent-frame leakage.

| Film | Licence / source | Attribution |
|---|---|---|
| Big Buck Bunny | [4K file](https://commons.wikimedia.org/wiki/File:Big_Buck_Bunny_4K.webm), [official licence](https://peach.blender.org/about/) | (c) copyright 2008, Blender Foundation / www.bigbuckbunny.org |
| Sintel | [official download](https://durian.blender.org/download/), [sharing terms](https://durian.blender.org/sharing/) | (c) copyright Blender Foundation / durian.blender.org |

Tears of Steel is not in the sample: its production notes state that actors retain portrait and privacy rights and describe footage use as suitable for technical demos/showcases/tutorials. Obtain a separate rights review before considering it for a commercial training/product dataset.

Extracted video frames only train the current still-image model. A temporal model needs sequences plus ground-truth motion/depth or a reliable renderer-generated equivalent, and its own training/evaluation pipeline.

## Exclusions and reproducibility

- Open Images lists CC BY 2.0 URLs, but maintainers disclaim guarantees about every image's licence status. It is not a safe unattended commercial download source.
- Do not assume DIV2K or other classic restoration benchmarks permit commercial model training or redistribution; check terms individually.
- Keep raw downloads outside Git. Save dataset cards, licence pages, retrieval date, archive hashes, source IDs and attribution.
- Keep original images/videos disjoint between train and validation. Run audit_dataset.py before every training run.
- Keep dataset_audit.json, dataset_sources.json, metrics, checkpoint hash, ONNX parity report and licence notices together.
- Dataset discovery, passing code tests or an Android build is not evidence that a neural model was trained.