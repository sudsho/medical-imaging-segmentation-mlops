"""Run inference on a single NIfTI volume; write a NIfTI mask."""
from __future__ import annotations

import argparse
from pathlib import Path

from .utils import load_config, get_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("predict")

    import torch
    import numpy as np
    import SimpleITK as sitk  # type: ignore
    from monai.inferers import sliding_window_inference
    from monai.transforms import (
        Compose, LoadImage, EnsureChannelFirst, Orientation, Spacing,
        ScaleIntensityRange, ToTensor,
    )
    from .model import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    d = cfg["data"] if "pixdim" in cfg["data"] else {
        "pixdim": [1.5, 1.5, 2.0], "a_min": -1000, "a_max": 400,
        "b_min": 0.0, "b_max": 1.0, "clip": True,
        "spatial_size": [96, 96, 96],
    }
    pre = Compose([
        LoadImage(image_only=True),
        EnsureChannelFirst(),
        Orientation(axcodes="RAS"),
        Spacing(pixdim=d["pixdim"], mode="bilinear"),
        ScaleIntensityRange(a_min=d["a_min"], a_max=d["a_max"], b_min=d["b_min"], b_max=d["b_max"], clip=d["clip"]),
        ToTensor(),
    ])
    img = pre(args.in_path).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = sliding_window_inference(img, d["spatial_size"], 4, model, overlap=0.5)
    pred = logits.argmax(dim=1).cpu().numpy().astype(np.uint8).squeeze()
    try:
        from .postproc import keep_top_k_components, fill_small_holes
        pred = keep_top_k_components(pred, k=2)
        pred = fill_small_holes(pred, min_size=200)
    except Exception:
        pass

    # write back
    ref = sitk.ReadImage(args.in_path)
    out = sitk.GetImageFromArray(np.transpose(pred, (2, 1, 0)))
    out.CopyInformation(ref)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out, args.out)
    log.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
