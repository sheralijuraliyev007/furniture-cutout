# furniture-cutout

Fine-tuning a segmentation model for product cut-outs, with a study of label noise on pale products.

## Motivation

This project started as practice based on a real Upwork brief: a client needed an automated background-removal pipeline for furniture product photos. Their existing model failed specifically on pale products (cream sofas, white marble tables), because their label-generation process clipped near-white pixels to pure white — which made pale product pixels indistinguishable from the background in the training masks.

This repo is **not** the client's proprietary work. It's an independent practice project built entirely on public datasets, designed to reproduce and study that failure mode, and to build the PyTorch skills (custom Dataset/DataLoader, training loop, loss functions, evaluation) that the brief required.

## What's in this repo

- A segmentation baseline (ResNet-34 encoder + U-Net decoder) fine-tuned on [DIS5K](https://xuebinqin.github.io/dis/index.html), oversampling furniture categories
- Custom PyTorch training pipeline: dataset class, combined BCE + IoU + boundary-weighted loss, IoU/boundary-IoU metrics, mixed-precision training, checkpointing and resuming
- An inference/visualization script for qualitative inspection of predictions
- A label-noise experiment: a script that simulates the client's near-white-clipping bug on clean data, a matched pair of models (clean labels vs. corrupted labels, same 254 images, same hyperparameters), and an evaluation broken down by product brightness (dark/mid/pale)

## Dataset

See [`DATA.md`](DATA.md) for full sourcing, licensing, and terms-of-use details. In short: [DIS5K](https://xuebinqin.github.io/dis/index.html), used under its own terms of use (non-commercial, research/portfolio use), filtered toward furniture-related categories (chairs, tables, benches, desks, beds, etc.).

Filenames in this repo's local copy use `__` instead of `#` as a category-field separator (the original DIS5K format uses `#`, which some platforms, including Kaggle's dataset uploader, reject as a forbidden filename character).

## Repo structure

```
furniture-cutout/
├── README.md
├── DATA.md                  # dataset sources, licenses, terms of use
├── requirements.txt
├── scripts/
│   ├── check_data.py            # verify folder structure after download
│   ├── list_categories.py       # list DIS5K categories and counts per split
│   ├── test_dataset.py          # sanity-check the clean Dataset class
│   ├── test_dataset_noisy.py    # sanity-check the noisy Dataset class
│   ├── make_safe_names.py       # rename files: '#' -> '__' for Kaggle compatibility
│   ├── make_noisy_labels.py     # simulate the white-clipping label bug, bucket by brightness
│   ├── check_buckets.py         # verify brightness-bucket distribution across splits
│   ├── train.py                 # training loop (clean, noisy, furniture-only modes)
│   ├── infer.py                 # run a trained checkpoint on validation images, save visual comparisons
│   └── eval_brightness.py       # compare clean vs. noisy models, IoU by brightness bucket
├── src/
│   ├── dataset.py            # DIS5K Dataset class (clean), furniture category filter
│   ├── dataset_noisy.py      # NoisyDIS5K Dataset class (corrupted labels)
│   ├── losses.py              # BCE + soft IoU + boundary-weighted loss
│   └── metrics.py             # per-sample IoU and boundary IoU
├── data/                     # (gitignored) local DIS5K and DIS5K_noisy copies
└── runs/                     # (gitignored) checkpoints, logs, inference previews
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

**Baseline (clean labels, full dataset):**
```bash
python scripts/train.py --epochs 30 --batch-size 8 --out runs/baseline
```

**Label-noise experiment (two matched runs, same 254 furniture images):**
```bash
# Generate corrupted labels + brightness manifest
python scripts/make_noisy_labels.py

# Clean-label model, restricted to the same 254 furniture images (fair comparison baseline)
python scripts/train.py --furniture-only --epochs 30 --batch-size 8 --out runs/clean_254

# Noisy-label model, same images, corrupted masks
python scripts/train.py --noisy --epochs 30 --batch-size 8 --out runs/noisy
```

Key training options:
- `--furniture-weight`: oversampling weight for furniture categories in the full-dataset baseline (default 4.0)
- `--furniture-only`: restrict training to the furniture subset only, no oversampling (used for the fair clean-vs-noisy comparison)
- `--noisy`: train on corrupted labels (`NoisyDIS5K`) instead of clean ones — validation always uses clean ground truth regardless of this flag, so metrics are never inflated by scoring against corrupted labels
- `--limit`: cap on training images, useful for smoke-testing
- `--resume`: resume from `last.pt` in the output folder

All training was run on Kaggle's free T4 GPU. The full 3,000-image baseline (30 epochs) took approximately 2.3 hours; each 254-image run (clean or noisy) took approximately 30 minutes.

## Baseline results (v1, full dataset)

Model: ResNet-34 encoder (ImageNet pretrained) + U-Net decoder, 512×512 input, 30 epochs, furniture oversampling at 4× within the full 3,000-image DIS-TR split.

| Metric | Value (epoch 30) | Best (epoch 17–22) |
|---|---|---|
| Validation IoU (all categories) | 0.656 | — |
| Validation boundary IoU (all) | 0.680 | 0.685 (epoch 17) |
| Validation IoU (furniture only) | 0.727 | 0.733 (epoch 29) |
| Validation boundary IoU (furniture only) | 0.714 | 0.717 (epoch 22) |

Training loss dropped steadily from 1.46 to 0.33 over 30 epochs with no instability. Validation metrics plateaued after roughly epoch 18–20, indicating this architecture/resolution combination has converged on this data — further gains would need a different model (e.g. BiRefNet), higher resolution, or more/better data rather than more epochs.

## Label-noise experiment results

**Setup.** `scripts/make_noisy_labels.py` composites each clean furniture image onto a white background using its true mask, then simulates the client's bug: any pixel with all three RGB channels ≥240 is clipped to pure white, and a new ("noisy") mask is re-derived by thresholding non-white pixels. This directly reproduces the client's failure mode — pale product regions blend into the white background and get silently erased from the label.

Each image is also bucketed by brightness — dark / mid / pale — based on the mean pixel value of the product region in the *original, uncorrupted* image (`DIS_TR` mean: dark 85/mid 170 split, adjusted so the pale bucket has a workable sample size: 22→50 images after lowering the mid/pale cutoff to 150).

**Models compared** (identical architecture, hyperparameters, and training set — only the labels differ):
- `clean_254`: trained on the 254 furniture images from DIS-TR, clean ground-truth masks
- `noisy`: trained on the same 254 images, corrupted masks

This controlled design isolates label quality as the only variable. (An earlier run also confirmed the 254-image training set size itself was not the limiting factor: the clean-254 model reached furniture IoU 0.687, close to the full 3,000-image baseline's 0.727 — so the gap below is attributable to label corruption, not data scarcity.)

**Evaluation.** Both models were run on all 199 held-out furniture images (DIS-VD + DIS-TE1–4, none seen during training by either model), scored against the original clean ground-truth masks, and grouped by brightness bucket:

| Bucket | N | Clean-label IoU | Noisy-label IoU | Gap |
|---|---|---|---|---|
| dark | 57 | 0.637 | 0.191 | 0.446 |
| mid | 114 | 0.644 | 0.233 | 0.411 |
| pale | 28 | 0.618 | 0.155 | **0.462** |

**Findings:**

- The clean-label model performs consistently (IoU 0.618–0.644) across all brightness levels — brightness alone isn't a difficulty factor when labels are accurate.
- The noisy-label model's performance collapses broadly (IoU 0.155–0.233) — roughly a two-thirds reduction across every bucket. The white-clipping corruption destroys bright highlights and specular regions on *all* products, not just pale ones, which is why even dark-product performance suffers heavily.
- The pale bucket shows both the lowest noisy-model IoU (0.155) and the largest clean-vs-noisy gap (0.462), consistent with the original hypothesis that pale products are hit hardest. The effect is real but moderate in this data (gap range 0.41–0.46 across buckets) rather than an extreme pale-only cliff — likely because the corruption threshold (≥240 on all channels) also clips bright regions of darker products (e.g. metal trim, white upholstery accents, glare).

**Honest caveat**: the pale bucket has only 28 evaluation images (vs. 57 dark, 114 mid), so its estimate carries more sampling noise than the other two buckets. The direction of the effect (pale is worst) is consistent with the hypothesis and with the underlying corruption mechanism, but the magnitude should be read as indicative rather than a tight statistical estimate.

Full script: [`scripts/eval_brightness.py`](scripts/eval_brightness.py).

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
- Fails on cluttered/multi-object scenes and reflections (see Qualitative findings)
- No confidence threshold tuning or calibration
- DIS5K's furniture subset is small (254 training images, 199 held-out) and skews toward dark/mid-brightness, real-world (non-studio) photography — pale products and clean catalog-style backgrounds are underrepresented relative to the client's actual use case
- The pale evaluation bucket (28 images) is small enough that its exact IoU gap should be read as indicative, not a precise estimate

## Next steps

1. Expand training data with [ABO](https://amazon-berkeley-objects.readthedocs.io/) (real product-catalog furniture, more pale examples, studio backgrounds) and/or COCO/LVIS furniture classes (more cluttered real-world scenes, targeting the failure mode above) — scoped but not yet started
2. Build a small, hand-labeled real-world test set (30–50 photos, mix of dark/mid/pale products) for a true out-of-distribution evaluation
3. Investigate the clutter/reflection failure mode — possibly via targeted augmentation (compositing onto busier backgrounds) or evaluating a stronger backbone
4. Export to ONNX and benchmark inference speed

## Reproducing

Checkpoints and logs (`runs/`) and the raw dataset (`data/`) are not committed to this repository (see `.gitignore`) due to size. To reproduce:
1. Follow the Setup and Training sections above
2. Or contact me for the trained checkpoints if you'd like to skip training

## License / attribution

Code in this repository is original. Dataset usage and licensing are documented in [`DATA.md`](DATA.md). The pretrained ResNet-34 encoder weights are ImageNet-pretrained, provided via `segmentation_models_pytorch` (MIT-licensed).