"""Segmentation metrics: Dice, Hausdorff95, sensitivity, specificity."""
from __future__ import annotations

from typing import Tuple


def dice_coef(pred, target, smooth: float = 1e-6) -> float:
    """pred, target are bool / 0-1 tensors of same shape."""
    import torch
    pred = pred.bool()
    target = target.bool()
    inter = (pred & target).sum().item()
    denom = pred.sum().item() + target.sum().item()
    return (2.0 * inter + smooth) / (denom + smooth)


def sensitivity_specificity(pred, target) -> Tuple[float, float]:
    import torch
    pred = pred.bool()
    target = target.bool()
    tp = int((pred & target).sum().item())
    tn = int((~pred & ~target).sum().item())
    fp = int((pred & ~target).sum().item())
    fn = int((~pred & target).sum().item())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return float(sens), float(spec)


def hausdorff95(pred, target, spacing=(1.5, 1.5, 2.0)) -> float:
    """Use MONAI implementation; falls back to NaN if fails."""
    try:
        from monai.metrics import compute_hausdorff_distance
        import torch
        # expects shape (B, C, H, W, D) one-hot
        if pred.ndim == 3:
            pred = pred[None, None]
            target = target[None, None]
        hd = compute_hausdorff_distance(
            pred.float(), target.float(),
            include_background=False, percentile=95,
            spacing=list(spacing),
        )
        return float(hd.mean().item())
    except Exception:
        return float("nan")
