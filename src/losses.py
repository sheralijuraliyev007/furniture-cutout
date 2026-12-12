import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_iou_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    union = (p + target - p * target).sum(dim=(1, 2, 3))
    return (1 - (inter + eps) / (union + eps)).mean()


def boundary_band(target, k=7):
    pad = k // 2
    dilated = F.max_pool2d(target, k, stride=1, padding=pad)
    eroded = -F.max_pool2d(-target, k, stride=1, padding=pad)
    return dilated - eroded  # 1 near the object outline, 0 elsewhere


class SegLoss(nn.Module):
    def __init__(self, w_bce=1.0, w_iou=1.0, w_edge=1.0, k=7):
        super().__init__()
        self.w_bce, self.w_iou, self.w_edge, self.k = w_bce, w_iou, w_edge, k

    def forward(self, logits, target):
        bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = bce_map.mean()
        iou = soft_iou_loss(logits, target)
        band = boundary_band(target, self.k)
        edge = (bce_map * band).sum() / (band.sum() + 1.0)
        total = self.w_bce * bce + self.w_iou * iou + self.w_edge * edge
        return total, {"bce": bce.item(), "iou": iou.item(), "edge": edge.item()}