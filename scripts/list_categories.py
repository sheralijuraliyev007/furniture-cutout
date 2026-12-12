from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
base = ROOT / "data" / "DIS5K"

for split in ["DIS-TR", "DIS-VD", "DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"]:
    im_dir = base / split / "im"
    files = [f for f in im_dir.iterdir()
             if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg"}]
    print(f"\n{split}: found {len(files)} image files in {im_dir}")
    if files:
        print("  real extension of first file:", files[0].suffix)

    counts = Counter()
    for f in files:
        parts = f.stem.split("#")
        if len(parts) >= 5:
            counts[(parts[1], parts[3])] += 1
        else:
            print("  Unexpected name:", f.name)

    print(f"  {sum(counts.values())} images, {len(counts)} categories")
    if split == "DIS-TR":
        for (group, cat), n in sorted(counts.items()):
            print(f"    {group:20s} {cat:25s} {n}")