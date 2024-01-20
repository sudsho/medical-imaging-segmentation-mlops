"""Mask post-processing: keep top-K connected components, fill small holes, smooth."""
from __future__ import annotations


def keep_top_k_components(mask, k: int = 2):
    """Keep the K largest 3D connected components per label."""
    import numpy as np
    from scipy import ndimage as ndi  # type: ignore
    out = np.zeros_like(mask)
    for lbl in np.unique(mask):
        if lbl == 0:
            continue
        bw = mask == lbl
        cc, n = ndi.label(bw)
        if n == 0:
            continue
        sizes = ndi.sum(bw, cc, range(1, n + 1))
        order = np.argsort(sizes)[::-1]
        for rank, idx in enumerate(order):
            if rank >= k:
                break
            out[cc == (idx + 1)] = lbl
    return out


def fill_small_holes(mask, min_size: int = 100):
    import numpy as np
    from scipy import ndimage as ndi  # type: ignore
    inv = (mask == 0)
    cc, n = ndi.label(inv)
    if n == 0:
        return mask
    sizes = ndi.sum(inv, cc, range(1, n + 1))
    out = mask.copy()
    for i, s in enumerate(sizes, start=1):
        if s < min_size:
            out[cc == i] = 1
    return out
