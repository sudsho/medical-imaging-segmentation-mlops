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
    """95th-percentile Hausdorff distance.

    Uses MONAI when available; otherwise falls back to a plain scipy
    implementation so the metric is still real offline. Returns NaN only
    if neither backend is available or a mask is empty.
    """
    try:
        from monai.metrics import compute_hausdorff_distance
        # expects shape (B, C, H, W, D) one-hot
        p, t = pred, target
        if p.ndim == 3:
            p = p[None, None]
            t = t[None, None]
        hd = compute_hausdorff_distance(
            p.float(), t.float(),
            include_background=False, percentile=95,
            spacing=list(spacing),
        )
        return float(hd.mean().item())
    except Exception:
        return _hausdorff95_scipy(pred, target, spacing)


def _hausdorff95_scipy(pred, target, spacing=(1.5, 1.5, 2.0)) -> float:
    """Directed-symmetric 95th percentile surface distance via scipy EDT."""
    try:
        import numpy as np
        from scipy.ndimage import distance_transform_edt

        def _to_np(a):
            try:
                import torch
                if isinstance(a, torch.Tensor):
                    return a.detach().cpu().numpy()
            except Exception:
                pass
            return np.asarray(a)

        p = _to_np(pred).astype(bool)
        t = _to_np(target).astype(bool)
        p = np.squeeze(p)
        t = np.squeeze(t)
        if p.sum() == 0 or t.sum() == 0:
            return float("nan")
        sp = tuple(spacing[: p.ndim]) if p.ndim <= len(spacing) else None
        dt_t = distance_transform_edt(~t, sampling=sp)
        dt_p = distance_transform_edt(~p, sampling=sp)
        # surface voxels approximated by all foreground voxels
        d_pt = dt_t[p]
        d_tp = dt_p[t]
        both = np.concatenate([d_pt, d_tp])
        return float(np.percentile(both, 95))
    except Exception:
        return float("nan")
