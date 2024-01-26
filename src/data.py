"""3D NIfTI / DICOM loaders + MONAI dataset wrappers for lung CT."""
from __future__ import annotations

from pathlib import Path
from typing import Optional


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


def split_dataset(items: list[dict], val_ratio: float = 0.2, seed: int = 42):
    import random
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    n_val = max(1, int(len(items) * val_ratio))
    return items[n_val:], items[:n_val]


def get_loaders(cfg: dict, train_files: list[dict], val_files: list[dict]):
    """Build train + val DataLoaders using MONAI CacheDataset."""
    from monai.data import CacheDataset, DataLoader
    from .transforms import build_train_transforms, build_val_transforms

    tr = build_train_transforms(cfg)
    vt = build_val_transforms(cfg)

    bs = cfg["data"].get("batch_size", 2)
    nw = cfg["data"].get("num_workers", 4)
    cache_rate = cfg["data"].get("cache_rate", 0.5)

    if train_files:
        ds_tr = CacheDataset(data=train_files, transform=tr, cache_rate=cache_rate, num_workers=nw)
        dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True)
    else:
        dl_tr = None
    if val_files:
        ds_vt = CacheDataset(data=val_files, transform=vt, cache_rate=cache_rate, num_workers=nw)
        dl_vt = DataLoader(ds_vt, batch_size=1, shuffle=False, num_workers=nw, pin_memory=True)
    else:
        dl_vt = None
    return dl_tr, dl_vt
