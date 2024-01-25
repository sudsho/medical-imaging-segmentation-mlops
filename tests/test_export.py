"""Smoke test: build the model, export to TorchScript, run a forward pass."""
from __future__ import annotations

import pytest
import tempfile
from pathlib import Path


def test_torchscript_shape(tmp_path):
    pytest.importorskip("monai")
    pytest.importorskip("torch")
    import torch
    from src.utils import load_config
    from src.model import build_model

    cfg = load_config("configs/default.yaml")
    cfg["model"]["channels"] = [8, 16, 32]
    cfg["model"]["strides"] = [2, 2]
    cfg["model"]["num_res_units"] = 1

    m = build_model(cfg)
    m.eval()

    x = torch.randn(1, 1, 32, 32, 32)
    out = m(x)
    assert out.shape == (1, cfg["model"].get("out_channels", 2), 32, 32, 32)

    ts = torch.jit.trace(m, x)
    p = tmp_path / "model.pt"
    ts.save(str(p))
    assert p.exists() and p.stat().st_size > 0

    re = torch.jit.load(str(p))
    out2 = re(x)
    assert out2.shape == out.shape
