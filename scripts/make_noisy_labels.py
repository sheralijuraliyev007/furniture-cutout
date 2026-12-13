import sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import DATA, CORE_FURNITURE

OUT = Path(__file__).resolve().parent.parent / "data" / "DIS5K_noisy"

# Threshold for "near-white" clipping (simulates the client's label-editor bug)
WHITE_CLIP_THRESHOLD = 240    # pixel values >= this get clipped to 255
MASK_THRESHOLD = 250         # after clipping, pixels >= this are treated as "background"

# Brightness bucket boundaries, computed on the product's mean pixel value (0-255)
DARK_MAX = 85
MID_MAX = 150
# pale = anything above MID_MAX


def brightness_bucket(mean_val):
    if mean_val < DARK_MAX:
        return "dark"
    elif mean_val < MID_MAX:
        return "mid"
    else:
        return "pale"


def process_split(split, categories=None):
    im_dir = DATA / split / "im"
    gt_dir = DATA / split / "gt"
    out_im_dir = OUT / split / "im"
    out_gt_dir = OUT / split / "gt_noisy"
    out_im_dir.mkdir(parents=True, exist_ok=True)
    out_gt_dir.mkdir(parents=True, exist_ok=True)

    manifest = []

    for f in sorted(im_dir.iterdir()):
        if not f.is_file() or f.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        cat = f.stem.split("__")[3]
        if categories is not None and cat not in categories:
            continue
        gt_path = gt_dir / (f.stem + ".png")
        if not gt_path.exists():
            continue

        img = np.asarray(Image.open(f).convert("RGB"))
        mask = np.asarray(Image.open(gt_path).convert("L"))
        clean_mask_bin = (mask > 127)

        # mean brightness of the product itself (clean mask region)
        product_pixels = img[clean_mask_bin]
        if len(product_pixels) == 0:
            continue
        mean_val = product_pixels.mean()
        bucket = brightness_bucket(mean_val)

        # composite product onto pure white background using clean mask
        composite = np.full_like(img, 255)
        composite[clean_mask_bin] = img[clean_mask_bin]

        # simulate the client's bug: clip near-white pixels to pure white
        near_white = (composite >= WHITE_CLIP_THRESHOLD).all(axis=-1)
        composite[near_white] = 255

        # re-derive a noisy mask: anything not pure white is "foreground"
        is_background = (composite >= MASK_THRESHOLD).all(axis=-1)
        noisy_mask = np.where(is_background, 0, 255).astype(np.uint8)

        Image.fromarray(composite).save(out_im_dir / f.name)
        Image.fromarray(noisy_mask).save(out_gt_dir / (f.stem + ".png"))

        manifest.append({
            "file": f.stem,
            "category": cat,
            "split": split,
            "mean_brightness": round(float(mean_val), 1),
            "bucket": bucket,
        })

    return manifest


def main():
    import csv
    all_rows = []
    for split in ["DIS-TR", "DIS-VD", "DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"]:
        rows = process_split(split, categories=CORE_FURNITURE)
        print(f"{split}: {len(rows)} furniture images processed")
        all_rows.extend(rows)

    manifest_path = OUT / "manifest.csv"
    with open(manifest_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "category", "split", "mean_brightness", "bucket"])
        writer.writeheader()
        writer.writerows(all_rows)

    from collections import Counter
    bucket_counts = Counter(r["bucket"] for r in all_rows)
    print(f"\nTotal: {len(all_rows)} images")
    print(f"Brightness buckets: {dict(bucket_counts)}")
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()