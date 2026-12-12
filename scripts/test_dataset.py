import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import DIS5K, CORE_FURNITURE

for split in ["DIS-TR", "DIS-VD", "DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"]:
    all_ds = DIS5K(split)
    fur_ds = DIS5K(split, categories=CORE_FURNITURE)
    print(f"{split}: {len(all_ds)} total, {len(fur_ds)} core furniture")

img, mask = DIS5K("DIS-TR", categories=CORE_FURNITURE, train=True)[0]
print(img.shape, mask.shape, mask.unique())