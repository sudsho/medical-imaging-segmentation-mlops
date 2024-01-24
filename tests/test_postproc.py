"""Test mask post-processing."""
from __future__ import annotations

import numpy as np
import pytest


def test_keep_top_k_components():
    pytest.importorskip("scipy")
    from src.postproc import keep_top_k_components
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    mask[1:4, 1:4, 1:4] = 1   # large
    mask[6:7, 6:7, 6:7] = 1   # small
    mask[8:9, 1:2, 1:2] = 1   # tiny
    out = keep_top_k_components(mask, k=1)
    assert (out > 0).sum() == (1 * 3 ** 3)


def test_fill_small_holes():
    pytest.importorskip("scipy")
    from src.postproc import fill_small_holes
    mask = np.ones((6, 6, 6), dtype=np.uint8)
    mask[2:3, 2:3, 2:3] = 0
    out = fill_small_holes(mask, min_size=10)
    assert (out > 0).sum() == 6 ** 3
