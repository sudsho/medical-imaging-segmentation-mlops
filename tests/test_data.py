"""Test data utilities (no GPU / no real data needed)."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest


def test_split_dataset_deterministic():
    from src.data import split_dataset
    items = [{"image": f"i{i}.nii.gz", "label": f"l{i}.nii.gz"} for i in range(20)]
    a_train, a_val = split_dataset(items, val_ratio=0.2, seed=42)
    b_train, b_val = split_dataset(items, val_ratio=0.2, seed=42)
    assert a_train == b_train
    assert a_val == b_val
    assert len(a_val) == 4
    assert len(a_train) == 16


def test_split_no_overlap():
    from src.data import split_dataset
    items = [{"image": f"i{i}", "label": f"l{i}"} for i in range(50)]
    tr, va = split_dataset(items, val_ratio=0.2, seed=1)
    tr_imgs = {x["image"] for x in tr}
    va_imgs = {x["image"] for x in va}
    assert tr_imgs.isdisjoint(va_imgs)


def test_pair_image_label_matches_by_stem(tmp_path):
    from src.data import pair_image_label
    img = tmp_path / "imagesTr"
    lbl = tmp_path / "labelsTr"
    img.mkdir()
    lbl.mkdir()
    for n in ["a", "b", "c"]:
        (img / f"{n}.nii.gz").write_bytes(b"x")
        (lbl / f"{n}.nii.gz").write_bytes(b"x")
    pairs = pair_image_label(img, lbl)
    assert len(pairs) == 3
    assert all("image" in p and "label" in p for p in pairs)
