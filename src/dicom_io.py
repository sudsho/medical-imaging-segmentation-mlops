"""DICOM series -> numpy/SimpleITK helpers."""
from __future__ import annotations

from pathlib import Path
from typing import List


def list_series(root: str | Path) -> List[Path]:
    """Top-level dirs that contain .dcm files (one series per dir)."""
    root = Path(root)
    series: list[Path] = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if d.is_dir() and any(d.glob("*.dcm")):
            series.append(d)
    return series


def read_series(series_dir: str | Path):
    import SimpleITK as sitk  # type: ignore
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(series_dir))
    if not files:
        raise FileNotFoundError(f"no DICOM series found in {series_dir}")
    reader.SetFileNames(files)
    return reader.Execute()


def dicom_to_nifti(series_dir: str | Path, out_path: str | Path):
    import SimpleITK as sitk  # type: ignore
    img = read_series(series_dir)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_path))
    return out_path
