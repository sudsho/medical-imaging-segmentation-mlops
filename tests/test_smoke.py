"""Offline tiny-CPU smoke test: tiny 3D U-Net learns to segment a synthetic blob.

No MONAI / GPU / downloads. Exercises synth data, the plain-torch fallback
model, training, inference shape, and Dice / Hausdorff metrics.
"""
from __future__ import annotations

import torch

from src.metrics import dice_coef, hausdorff95
from src.synth import make_batch, make_blob_volume
from src.tiny_unet import build_tiny_model


def test_synth_shapes_and_foreground():
    img, lab = make_blob_volume(size=24)
    assert img.shape == (24, 24, 24)
    assert lab.shape == (24, 24, 24)
    assert lab.max().item() == 1
    assert 0 < int(lab.sum().item()) < lab.numel()


def test_tiny_unet_forward_shape():
    m = build_tiny_model().eval()
    x = torch.randn(1, 1, 32, 32, 32)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (1, 2, 32, 32, 32)


def test_hausdorff_scipy_fallback_real_number():
    a = torch.zeros(16, 16, 16, dtype=torch.bool)
    a[4:10, 4:10, 4:10] = True
    # identical masks -> HD95 == 0 (finite, not NaN)
    hd = hausdorff95(a, a)
    assert hd == 0.0


def test_smoke_dice_improves():
    torch.manual_seed(0)
    model = build_tiny_model()
    x_tr, y_tr = make_batch(4, size=32, seed=1)
    x_val, y_val = make_batch(2, size=32, seed=99)

    def mean_dice():
        model.eval()
        with torch.no_grad():
            pred = model(x_val).argmax(dim=1, keepdim=True)
        return sum(dice_coef(pred[i] > 0, y_val[i] > 0) for i in range(pred.shape[0])) / pred.shape[0]

    d0 = mean_dice()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    ce = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(30):
        opt.zero_grad()
        loss = ce(model(x_tr), y_tr[:, 0].long())
        loss.backward()
        opt.step()
    d1 = mean_dice()

    assert d1 > d0 + 0.05
    assert d1 > 0.5

    # inference mask has the right shape
    model.eval()
    with torch.no_grad():
        mask = model(x_val[:1]).argmax(dim=1)
    assert mask.shape == (1, 32, 32, 32)
