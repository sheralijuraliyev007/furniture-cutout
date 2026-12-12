import torch
from src.losses import boundary_band


@torch.no_grad()
def iou_per_sample(logits, target, thr=0.5, eps=1e-6):
    pred = (torch.sigmoid(logits) > thr).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = (pred + target - pred * target).sum(dim=(1, 2, 3))
    return (inter + eps) / (union + eps)


@torch.no_grad()
def boundary_iou_per_sample(logits, target, thr=0.5, k=7, eps=1e-6):
    pred = (torch.sigmoid(logits) > thr).float()
    band = boundary_band(target, k)
    inter = (pred * target * band).sum(dim=(1, 2, 3))
    union = ((pred + target - pred * target) * band).sum(dim=(1, 2, 3))
    return (inter + eps) / (union + eps)