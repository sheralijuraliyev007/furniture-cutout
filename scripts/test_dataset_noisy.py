import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import CORE_FURNITURE
from src.dataset_noisy import NoisyDIS5K

for split in ["DIS-TR", "DIS-VD", "DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"]:
    all_ds = NoisyDIS5K(split)
    fur_ds = NoisyDIS5K(split, categories=CORE_FURNITURE)
    print(f"{split}: {len(all_ds)} total, {len(fur_ds)} core furniture")

img, mask = NoisyDIS5K("DIS-TR", categories=CORE_FURNITURE, train=True)[0]
print(img.shape, mask.shape, mask.unique())