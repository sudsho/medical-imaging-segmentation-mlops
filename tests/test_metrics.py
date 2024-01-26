"""Test segmentation metrics on synthetic 3D arrays."""
from __future__ import annotations

import pytest
import torch


def test_dice_perfect():
    from src.metrics import dice_coef
    a = torch.zeros(8, 8, 8, dtype=torch.bool)
    a[2:5, 2:5, 2:5] = True
    assert dice_coef(a, a) == pytest.approx(1.0, abs=1e-3)


def test_dice_disjoint():
    from src.metrics import dice_coef
    a = torch.zeros(8, 8, 8, dtype=torch.bool)
    a[0:3, 0:3, 0:3] = True
    b = torch.zeros(8, 8, 8, dtype=torch.bool)
    b[5:8, 5:8, 5:8] = True
    d = dice_coef(a, b)
    assert d < 1e-3


def test_dice_half_overlap():
    from src.metrics import dice_coef
    a = torch.zeros(8, 8, 8, dtype=torch.bool)
    a[0:4, :, :] = True
    b = torch.zeros(8, 8, 8, dtype=torch.bool)
    b[2:6, :, :] = True
    d = dice_coef(a, b)
    assert 0.4 < d < 0.6


def test_sens_spec_basic():
    from src.metrics import sensitivity_specificity
    a = torch.zeros(8, 8, 8, dtype=torch.bool)
    a[0:4, :, :] = True
    s, sp = sensitivity_specificity(a, a)
    assert s == pytest.approx(1.0)
    assert sp == pytest.approx(1.0)


def test_sens_spec_no_target_voxels():
    from src.metrics import sensitivity_specificity
    a = torch.zeros(4, 4, 4, dtype=torch.bool)
    b = torch.zeros(4, 4, 4, dtype=torch.bool)
    s, sp = sensitivity_specificity(a, b)
    # both should be defined (no division by zero)
    assert 0.0 <= s <= 1.0
    assert 0.0 <= sp <= 1.0
