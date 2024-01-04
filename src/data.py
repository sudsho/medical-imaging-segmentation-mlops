"""3D NIfTI / DICOM loaders + MONAI transforms for lung CT."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def list_nifti(root: str | Path, suffix: str = ".nii.gz") -> list[Path]:
    root = Path(root)
    return sorted([p for p in root.rglob(f"*{suffix}") if p.is_file()])


def pair_image_label(image_dir: str | Path, label_dir: str | Path):
    """Match images to labels by stem; returns list[dict]."""
    images = {p.name.replace(".nii.gz", ""): p for p in list_nifti(image_dir)}
    labels = {p.name.replace(".nii.gz", ""): p for p in list_nifti(label_dir)}
    pairs = []
    for k, img in images.items():
        if k in labels:
            pairs.append({"image": str(img), "label": str(labels[k])})
    return pairs
