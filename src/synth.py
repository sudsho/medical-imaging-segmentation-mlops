"""Synthetic 3D CT-like volumes with a spherical blob to segment.

No downloads, no MONAI. Used by the offline CPU smoke and its test so the
segmentation pipeline can be exercised end-to-end with tiny tensors.
"""
from __future__ import annotations

import numpy as np
import torch


def make_blob_volume(
    size: int = 32,
    radius_range: tuple[float, float] = (5.0, 9.0),
    noise: float = 0.15,
    rng: np.random.Generator | None = None,
):
    """Return (image, label) as float32 / int64 tensors of shape (D, H, W).

    The image is background noise plus a bright sphere; the label is the
    binary sphere mask. Sphere center and radius are randomised per sample.
    """
    if rng is None:
        rng = np.random.default_rng()
    d = h = w = size
    zz, yy, xx = np.mgrid[0:d, 0:h, 0:w].astype(np.float32)
    margin = radius_range[1] + 1.0
    cz = rng.uniform(margin, size - margin)
    cy = rng.uniform(margin, size - margin)
    cx = rng.uniform(margin, size - margin)
    r = rng.uniform(*radius_range)
    dist2 = (zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2
    label = (dist2 <= r * r).astype(np.int64)

    image = rng.normal(0.0, noise, size=(d, h, w)).astype(np.float32)
    image += label.astype(np.float32) * 1.0  # bright foreground
    image = np.clip(image, 0.0, None)

    return torch.from_numpy(image), torch.from_numpy(label)


def make_batch(n: int, size: int = 32, seed: int = 0):
    """Return (images, labels) tensors of shape (N, 1, D, H, W) and (N, 1, D, H, W)."""
    rng = np.random.default_rng(seed)
    imgs, lbls = [], []
    for _ in range(n):
        img, lab = make_blob_volume(size=size, rng=rng)
        imgs.append(img[None])   # add channel dim
        lbls.append(lab[None])
    x = torch.stack(imgs, dim=0)
    y = torch.stack(lbls, dim=0)
    return x, y
