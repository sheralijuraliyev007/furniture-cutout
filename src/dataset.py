import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DIS5K_ROOT", ROOT / "data" / "DIS5K"))

CORE_FURNITURE = {"Bed", "BunkBed", "Chair", "Desk", "DeskChair",
                  "Stool", "Table", "TableChair", "Bench"}

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class DIS5K(Dataset):
    def __init__(self, split="DIS-TR", categories=None, size=512, train=False,
                 root=None, gt_folder="gt"):
        data_root = Path(root) if root is not None else DATA
        im_dir, gt_dir = data_root / split / "im", data_root / split / gt_folder
        self.items = []
        for f in sorted(im_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            cat = f.stem.split("__")[3]
            if categories is not None and cat not in categories:
                continue
            gt = gt_dir / (f.stem + ".png")
            if gt.exists():
                self.items.append((f, gt, cat))
        self.size, self.train = size, train
    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        im_path, gt_path, _ = self.items[i]
        s = (self.size, self.size)
        img = Image.open(im_path).convert("RGB").resize(s, Image.BILINEAR)
        mask = Image.open(gt_path).convert("L").resize(s, Image.BILINEAR)

        if self.train and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        img = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255
        mask = torch.from_numpy(np.asarray(mask).copy()).float().unsqueeze(0) / 255
        mask = (mask > 0.5).float()
        img = (img - MEAN) / STD
        return img, mask