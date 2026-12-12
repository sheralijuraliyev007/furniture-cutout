import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp

from src.dataset import DIS5K, CORE_FURNITURE, MEAN, STD

def load_model(ckpt_path, device):
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model

def denormalize(img_tensor):
    img = img_tensor * STD + MEAN
    img = (img.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
    return img

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model("runs/baseline/best.pt", device)

    ds = DIS5K("DIS-VD", categories=CORE_FURNITURE, size=512)
    print(f"Running inference on {len(ds)} furniture validation images")

    out_dir = Path("runs/baseline/preview")
    out_dir.mkdir(parents=True, exist_ok=True)

    n = min(8, len(ds))
    for i in range(n):
        img, mask = ds[i]
        with torch.no_grad():
            logits = model(img.unsqueeze(0).to(device))
            pred = (torch.sigmoid(logits) > 0.5).float().cpu()[0, 0].numpy()

        orig = denormalize(img)
        gt = (mask[0].numpy() * 255).astype(np.uint8)
        pr = (pred * 255).astype(np.uint8)

        gt_rgb = np.stack([gt]*3, axis=-1)
        pr_rgb = np.stack([pr]*3, axis=-1)
        combined = np.concatenate([orig, gt_rgb, pr_rgb], axis=1)

        Image.fromarray(combined).save(out_dir / f"sample_{i:02d}.png")
        print(f"saved sample_{i:02d}.png")

    print(f"\nDone. Check {out_dir} — each image is [original | ground truth | prediction]")

if __name__ == "__main__":
    main()