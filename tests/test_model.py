"""Build the model factory and check forward shapes for a few configs."""
from __future__ import annotations

import pytest


def test_unet_forward_shape(small_cfg):
    pytest.importorskip("monai")
    pytest.importorskip("torch")
    import torch
    from src.model import build_model

    m = build_model(small_cfg).eval()
    x = torch.randn(1, 1, 32, 32, 32)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (1, 2, 32, 32, 32)


def test_model_param_count_reasonable(small_cfg):
    pytest.importorskip("monai")
    pytest.importorskip("torch")
    from src.model import build_model
    m = build_model(small_cfg)
    n = sum(p.numel() for p in m.parameters())
    # tiny config = small param count, sanity bound
    assert 1_000 < n < 10_000_000


def test_unknown_arch_raises(small_cfg):
    pytest.importorskip("monai")
    from src.model import build_model
    cfg = dict(small_cfg)
    cfg["model"] = dict(small_cfg["model"])
    cfg["model"]["arch"] = "FooNet"
    with pytest.raises(ValueError):
        build_model(cfg)
