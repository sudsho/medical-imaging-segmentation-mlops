"""MONAI transforms for 3D CT lung segmentation."""
from __future__ import annotations


def build_train_transforms(cfg: dict):
    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
        ScaleIntensityRanged, CropForegroundd, RandCropByPosNegLabeld,
        RandFlipd, RandRotate90d, RandShiftIntensityd, ToTensord,
    )
    keys = ["image", "label"]
    d = cfg["data"]
    return Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=d["pixdim"], mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys="image", a_min=d["a_min"], a_max=d["a_max"],
                             b_min=d["b_min"], b_max=d["b_max"], clip=d["clip"]),
        CropForegroundd(keys=keys, source_key="image"),
        RandCropByPosNegLabeld(
            keys=keys, label_key="label",
            spatial_size=d["spatial_size"],
            pos=d["pos"], neg=d["neg"],
            num_samples=d["num_samples"],
            image_key="image", image_threshold=0,
        ),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
        RandRotate90d(keys=keys, prob=0.2, max_k=3),
        RandShiftIntensityd(keys="image", offsets=0.10, prob=0.5),
        ToTensord(keys=keys),
    ])


def build_val_transforms(cfg: dict):
    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
        ScaleIntensityRanged, CropForegroundd, ToTensord,
    )
    keys = ["image", "label"]
    d = cfg["data"]
    return Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=d["pixdim"], mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys="image", a_min=d["a_min"], a_max=d["a_max"],
                             b_min=d["b_min"], b_max=d["b_max"], clip=d["clip"]),
        CropForegroundd(keys=keys, source_key="image"),
        ToTensord(keys=keys),
    ])
