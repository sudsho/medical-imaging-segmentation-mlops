"""Custom sliding-window inference helper. Wraps MONAI's sliding_window_inference
with overlap, batch tiling, and gaussian blending across overlap regions."""
from __future__ import annotations

from typing import Sequence


def predict_volume(model, volume, patch_size: Sequence[int] = (96, 96, 96),
                   overlap: float = 0.5, sw_batch: int = 4):
    import torch
    from monai.inferers import sliding_window_inference

    if volume.ndim == 3:
        volume = volume[None, None]
    elif volume.ndim == 4:
        volume = volume[None]

    model.eval()
    with torch.no_grad():
        return sliding_window_inference(
            volume, patch_size, sw_batch, model,
            overlap=overlap, mode="gaussian",
        )


def tile_indices(shape: Sequence[int], patch: Sequence[int], overlap: float = 0.5):
    """Yield top-left voxel indices for tiling a volume."""
    step = [int(p * (1 - overlap)) for p in patch]
    out = []
    for d in range(0, max(shape[0] - patch[0], 0) + 1, step[0]):
        for h in range(0, max(shape[1] - patch[1], 0) + 1, step[1]):
            for w in range(0, max(shape[2] - patch[2], 0) + 1, step[2]):
                out.append((d, h, w))
    return out
