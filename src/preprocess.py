"""3D CT preprocessing: resample, HU window, save NIfTI."""
from __future__ import annotations

import argparse
from pathlib import Path

# heavy imports deferred for cli speed
def _imports():
    import SimpleITK as sitk  # type: ignore
    import numpy as np
    return sitk, np


def resample_to_spacing(img, target_spacing=(1.5, 1.5, 2.0)):
    sitk, _ = _imports()
    orig_spacing = img.GetSpacing()
    orig_size = img.GetSize()
    new_size = [
        int(round(orig_size[i] * (orig_spacing[i] / target_spacing[i])))
        for i in range(3)
    ]
    return sitk.Resample(
        img,
        new_size,
        sitk.Transform(),
        sitk.sitkLinear,
        img.GetOrigin(),
        target_spacing,
        img.GetDirection(),
        0.0,
        img.GetPixelID(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--out", dest="out_dir", required=True)
    ap.add_argument("--spacing", type=float, nargs=3, default=[1.5, 1.5, 2.0])
    args = ap.parse_args()

    sitk, _ = _imports()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for nii in sorted(in_dir.rglob("*.nii.gz")):
        img = sitk.ReadImage(str(nii))
        rs = resample_to_spacing(img, tuple(args.spacing))
        out_path = out_dir / nii.name
        sitk.WriteImage(rs, str(out_path))
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
