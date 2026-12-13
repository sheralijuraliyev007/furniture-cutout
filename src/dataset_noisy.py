import os
from pathlib import Path
from src.dataset import DIS5K

ROOT = Path(__file__).resolve().parent.parent
NOISY_DATA = Path(os.environ.get("DIS5K_NOISY_ROOT", ROOT / "data" / "DIS5K_noisy"))


class NoisyDIS5K(DIS5K):
    def __init__(self, split="DIS-TR", categories=None, size=512, train=False):
        super().__init__(split, categories, size, train, root=NOISY_DATA, gt_folder="gt_noisy")

    