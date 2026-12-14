import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch 
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
import csv
from src.dataset import DIS5K, CORE_FURNITURE, MEAN, STD



def compute_iou(pred, gt):
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return intersection / union if union > 0 else 0.0

def load_model(ckpt_path, device):
    model = smp.Unet('resnet34', encoder_weights=None, in_channels=3, classes=1)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model

device = "cuda" if torch.cuda.is_available() else "cpu"
clean_254 = load_model(ROOT/'runs'/'clean_254'/'best.pt', device)
noisy = load_model(ROOT/'runs'/'noisy'/'best.pt', device)


eval_rows = []
with open(ROOT / 'data' / 'DIS5K_noisy' / 'manifest.csv', mode='r', newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row['split'] == 'DIS-TR':
            continue 
        eval_rows.append(row)
# print(f"Evaluating on {len(eval_rows)} held-out images")

results = {'dark' : {'clean' : [], 'noisy' : []},
           'mid' : {'clean' : [] , 'noisy' : []},
           'pale' : {'clean' :[], 'noisy' : []}}
for row in eval_rows:
    file_stem = row["file"]
    split = row["split"]
    bucket = row["bucket"]
    img_path = ROOT / "data" / "DIS5K" / split / "im" / (file_stem + ".jpg")
    mask_path = ROOT / "data" / "DIS5K" / split / "gt" / (file_stem + ".png")

    img = Image.open(img_path).convert("RGB").resize((512, 512), Image.BILINEAR)
    img = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255
    img = (img - MEAN) / STD
    img = img.unsqueeze(0).to(device)

    mask = Image.open(mask_path).convert("L").resize((512,512), Image.BILINEAR)
    gt = (np.asarray(mask) > 127)

    with torch.no_grad():
        pred_clean = (torch.sigmoid(clean_254(img)) > .5)[0,0].cpu().numpy()
        pred_noisy = (torch.sigmoid(noisy(img)) > .5)[0,0].cpu().numpy()


    iou_clean = compute_iou(pred_clean, gt)
    iou_noisy = compute_iou(pred_noisy, gt)
    results[bucket]["clean"].append(iou_clean)
    results[bucket]["noisy"].append(iou_noisy)



print(f"{'Bucket':<8} {'N':<5} {'Clean IoU':<12} {'Noisy IoU':<12} {'Gap':<8}")
for bucket in ["dark", "mid", "pale"]:
    clean_scores = results[bucket]["clean"]
    noisy_scores = results[bucket]["noisy"]
    n = len(clean_scores)
    mean_clean = np.mean(clean_scores) if n > 0 else 0.0
    mean_noisy = np.mean(noisy_scores) if n > 0 else 0.0
    gap = mean_clean - mean_noisy
    print(f"{bucket:<8} {n:<5} {mean_clean:<12.4f} {mean_noisy:<12.4f} {gap:<8.4f}")