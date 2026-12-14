import argparse, csv, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
import segmentation_models_pytorch as smp

from src.dataset import DIS5K, CORE_FURNITURE
from src.dataset_noisy import NoisyDIS5K
from src.losses import SegLoss
from src.metrics import iou_per_sample, boundary_iou_per_sample


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/baseline")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--furniture-weight", type=float, default=4.0)
    p.add_argument("--limit", type=int, default=0, help="use only N train images (smoke test)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--noisy", action="store_true", help="train on noisy (corrupted) labels instead of clean")
    p.add_argument("--furniture-only", action="store_true", help="restrict training to furniture categories only, no oversampling")
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ious, bious = [], []
    for img, mask in loader:
        img, mask = img.to(device), mask.to(device)
        with torch.autocast(device_type=device, enabled=(device == "cuda")):
            logits = model(img)
        logits = logits.float()
        ious.append(iou_per_sample(logits, mask).cpu())
        bious.append(boundary_iou_per_sample(logits, mask).cpu())
    return torch.cat(ious).mean().item(), torch.cat(bious).mean().item()


def main():
    a = parse()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    DatasetClass = NoisyDIS5K if a.noisy else DIS5K
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("device:", device, "| out:", out)

    # ---- data ----
    train_ds = DatasetClass("DIS-TR", size=a.size, train=True)
    if a.limit:
        step = max(1, len(train_ds.items) // a.limit)
        train_ds.items = train_ds.items[::step][: a.limit]

    if a.furniture_only:
        train_ds.items = [item for item in train_ds.items if item[2] in CORE_FURNITURE]
    weights = [a.furniture_weight if c in CORE_FURNITURE else 1.0
               for _, _, c in train_ds.items]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    pin = device == "cuda"
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler,
                              num_workers=a.workers, pin_memory=pin, drop_last=True)
    val_all = DataLoader(DIS5K("DIS-VD", size=a.size), batch_size=a.batch_size,
                     num_workers=a.workers, pin_memory=pin)
    val_fur = DataLoader(DIS5K("DIS-VD", categories=CORE_FURNITURE, size=a.size),
                     batch_size=a.batch_size, num_workers=a.workers, pin_memory=pin)
    print(f"train {len(train_ds)} | val all {len(val_all.dataset)} | val furniture {len(val_fur.dataset)}")

    # ---- model / optimisation ----
    model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1).to(device)
    criterion = SegLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    start, best = 0, -1.0
    last_path = out / "last.pt"
    if a.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {start}")

    log_path = out / "log.csv"
    if not log_path.exists():
        log_path.write_text("epoch,train_loss,val_iou,val_biou,fur_iou,fur_biou,minutes\n")

    # ---- training loop ----
    for epoch in range(start, a.epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for img, mask in train_loader:
            img = img.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                logits = model(img)
            loss, _ = criterion(logits.float(), mask)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item(); n += 1
        sched.step()

        v_iou, v_biou = evaluate(model, val_all, device)
        f_iou, f_biou = evaluate(model, val_fur, device)
        mins = (time.time() - t0) / 60
        print(f"epoch {epoch+1}/{a.epochs} loss {total/n:.4f} | val IoU {v_iou:.4f} bIoU {v_biou:.4f} "
              f"| furniture IoU {f_iou:.4f} bIoU {f_biou:.4f} | {mins:.1f} min")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, f"{total/n:.4f}", f"{v_iou:.4f}", f"{v_biou:.4f}",
                                    f"{f_iou:.4f}", f"{f_biou:.4f}", f"{mins:.2f}"])

        if v_biou > best:
            best = v_biou
            torch.save(model.state_dict(), out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best}, last_path)


if __name__ == "__main__":
    main()