# furniture-cutout

Fine-tuning a segmentation model for product cut-outs, with a study of label noise on pale products.

## Motivation

This project started as practice based on a real Upwork brief: a client needed an automated background-removal pipeline for furniture product photos. Their existing model failed specifically on pale products (cream sofas, white marble tables), because their label-generation process clipped near-white pixels to pure white — which made pale product pixels indistinguishable from the background in the training masks.

This repo is **not** the client's proprietary work. It's an independent practice project built entirely on public datasets, designed to reproduce and study that failure mode, and to build the PyTorch skills (custom Dataset/DataLoader, training loop, loss functions, evaluation) that the brief required.

## What's in this repo

- A segmentation baseline (ResNet-34 encoder + U-Net decoder) fine-tuned on [DIS5K](https://xuebinqin.github.io/dis/index.html), oversampling furniture categories
- Custom PyTorch training pipeline: dataset class, combined BCE + IoU + boundary-weighted loss, IoU/boundary-IoU metrics, mixed-precision training, checkpointing and resuming
- An inference/visualization script for qualitative inspection of predictions
- *(planned)* A label-noise experiment: training on deliberately corrupted (near-white-clipped) labels vs. clean labels, with evaluation split by product brightness (dark/mid/pale)

## Dataset

See [`DATA.md`](DATA.md) for full sourcing, licensing, and terms-of-use details. In short: [DIS5K](https://xuebinqin.github.io/dis/index.html), used under its own terms of use (non-commercial, research/portfolio use), filtered and oversampled toward furniture-related categories (chairs, tables, benches, desks, beds, etc.).

Filenames in this repo's local copy use `__` instead of `#` as a category-field separator (the original DIS5K format uses `#`, which some platforms, including Kaggle's dataset uploader, reject as a forbidden filename character).

## Repo structure

```
furniture-cutout/
├── README.md
├── DATA.md              # dataset sources, licenses, terms of use
├── requirements.txt
├── scripts/
│   ├── check_data.py        # verify folder structure after download
│   ├── list_categories.py   # list DIS5K categories and counts per split
│   ├── test_dataset.py      # sanity-check the Dataset class
│   ├── make_safe_names.py   # rename files: '#' -> '__' for Kaggle compatibility
│   ├── train.py             # training loop
│   └── infer.py             # run a trained checkpoint on validation images, save visual comparisons
├── src/
│   ├── dataset.py        # DIS5K Dataset class, furniture category filter
│   ├── losses.py         # BCE + soft IoU + boundary-weighted loss
│   └── metrics.py        # per-sample IoU and boundary IoU
├── data/                 # (gitignored) local DIS5K copy
└── runs/                 # (gitignored) checkpoints, logs, inference previews
```

## Setup

```bash
pip install -r requirements.txt
```

Download DIS5K from the [official project page](https://xuebinqin.github.io/dis/index.html) and extract it to `data/DIS5K/`, or point the `DIS5K_ROOT` environment variable at wherever it lives (used for running on Kaggle or another machine):

```bash
export DIS5K_ROOT=/path/to/DIS5K
```

Verify the data:
```bash
python scripts/test_dataset.py
```

## Training

```bash
python scripts/train.py --epochs 30 --batch-size 8 --out runs/baseline
```

Key options:
- `--furniture-weight`: oversampling weight for furniture categories (default 4.0)
- `--limit`: cap on training images, useful for smoke-testing
- `--resume`: resume from `last.pt` in the output folder

Training was run on Kaggle's free T4 GPU. 30 epochs on the full 3,000-image DIS-TR split took approximately 2.3 hours.

## Baseline results (v1)

Model: ResNet-34 encoder (ImageNet pretrained) + U-Net decoder, 512×512 input, 30 epochs, furniture oversampling at 4×.

| Metric | Value (epoch 30) | Best (epoch 17–22) |
|---|---|---|
| Validation IoU (all categories) | 0.656 | — |
| Validation boundary IoU (all) | 0.680 | 0.685 (epoch 17) |
| Validation IoU (furniture only) | 0.727 | 0.733 (epoch 29) |
| Validation boundary IoU (furniture only) | 0.714 | 0.717 (epoch 22) |

Training loss dropped steadily from 1.46 to 0.33 over 30 epochs with no instability. Validation metrics plateaued after roughly epoch 18–20, indicating this architecture/resolution combination has converged on this data — further gains would need a different model (e.g. BiRefNet), higher resolution, or more/better data rather than more epochs.

Full epoch-by-epoch log: [`runs/baseline/log.csv`](runs/baseline/log.csv) *(not committed to git — see Reproducing section)*.

## Qualitative findings

**Good case:**
![Clean prediction on isolated object](docs/images/good_example.png)

**Failure case:**
![Hallucinated mask on cluttered scene](docs/images/failure_example.png)

Running inference on held-out furniture validation images (`scripts/infer.py`) surfaced a clear pattern:

**Works well**: single, clearly isolated furniture objects on plain or simple backgrounds (sand, grass, deck, plain walls). Edges — including thin legs and crossbars — are captured with only minor fraying.

**Fails on**: cluttered, multi-object real-world scenes, glass/mirror reflections, and busy background textures. In these cases the model hallucinates large false-positive regions that don't correspond to any real object (e.g. masking shadows on patterned stone tiles, or partially masking a chair's *reflection* in a glass partition as if it were additional furniture). The worst observed case produced a mask covering roughly half the image with no correspondence to the actual object.

This matches the expected gap between DIS5K's largely clean, single-object source photography and the messier conditions of real client photos (furniture in a lived-in room, a store, outdoors with clutter). It's a known scope limitation of this v1 baseline, not an evaluation bug — ground truth masks for the same images are clean, so the failure is specific to the model under scene complexity.

## Limitations (current version)

- No evaluation yet on an independent, hand-photographed real-world test set (planned)
- Fails on cluttered/multi-object scenes and reflections (see above)
- No confidence threshold tuning or calibration
- Label-noise experiment (the core motivating question — performance on pale products specifically) not yet run
- Furniture validation subset is small (36 images for DIS-VD), so furniture-specific metrics carry more epoch-to-epoch noise than the overall numbers

## Next steps

1. Build a small, hand-labeled real-world test set (30–50 photos, mix of dark/mid/pale products) for a true out-of-distribution evaluation
2. Run the label-noise experiment: train a second model on deliberately corrupted labels (simulating the client's near-white-clipping bug) and compare IoU across dark/mid/pale product groups against this clean-label baseline
3. Investigate the clutter/reflection failure mode — possibly via targeted augmentation (compositing onto busier backgrounds) or evaluating a stronger backbone
4. Export to ONNX and benchmark inference speed

## Reproducing

Checkpoints and logs (`runs/`) and the raw dataset (`data/`) are not committed to this repository (see `.gitignore`) due to size. To reproduce:
1. Follow the Setup and Training sections above
2. Or contact me for the trained checkpoint if you'd like to skip training

## License / attribution

Code in this repository is original. Dataset usage and licensing are documented in [`DATA.md`](DATA.md). The pretrained ResNet-34 encoder weights are ImageNet-pretrained, provided via `segmentation_models_pytorch` (MIT-licensed).