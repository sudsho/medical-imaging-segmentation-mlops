"""Tests for src.utils."""
from __future__ import annotations

import numpy as np
import pytest


def test_hu_window_clamps_and_rescales():
    from src.utils import hu_window
    arr = np.array([-2000, -1000, 0, 400, 1000], dtype=np.float32)
    out = hu_window(arr, lo=-1000, hi=400)
    assert pytest.approx(out[0], abs=1e-6) == 0.0
    assert pytest.approx(out[1], abs=1e-6) == 0.0
    assert pytest.approx(out[3], abs=1e-6) == 1.0
    assert pytest.approx(out[4], abs=1e-6) == 1.0
    assert 0.7 < out[2] < 0.75


def test_load_config(tmp_path):
    from src.utils import load_config
    p = tmp_path / "c.yaml"
    p.write_text("a: 1\nb:\n  c: 2\n")
    cfg = load_config(p)
    assert cfg["a"] == 1
    assert cfg["b"]["c"] == 2


def test_set_seed_runs():
    from src.utils import set_seed
    set_seed(123)


def test_ensure_dir(tmp_path):
    from src.utils import ensure_dir
    p = tmp_path / "a" / "b" / "c"
    out = ensure_dir(p)
    assert out.is_dir()
