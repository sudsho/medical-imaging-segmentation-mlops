"""Run inference on one volume + compute metrics if a label is provided."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils import load_config, get_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("eval-vol")

    import numpy as np
    import SimpleITK as sitk  # type: ignore
    import torch
    from monai.inferers import sliding_window_inference
    from src.model import build_model
    from src.metrics import dice_coef, hausdorff95, sensitivity_specificity

    img = sitk.ReadImage(args.image)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    arr = np.clip(arr, -1000, 400)
    arr = (arr + 1000.0) / 1400.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    x = torch.from_numpy(arr)[None, None].to(device)
    with torch.no_grad():
        logits = sliding_window_inference(x, [96, 96, 96], 4, model, overlap=0.5)
    pred = logits.argmax(dim=1).cpu().numpy().astype(np.uint8).squeeze()

    out = {"pred_shape": list(pred.shape), "fg_voxels": int((pred > 0).sum())}
    if args.label:
        lbl = sitk.ReadImage(args.label)
        y = sitk.GetArrayFromImage(lbl).astype(np.uint8)
        if y.shape != pred.shape:
            log.warning(f"shape mismatch: pred {pred.shape} vs label {y.shape}")
        else:
            tp = torch.from_numpy(pred > 0)
            ty = torch.from_numpy(y > 0)
            out["dice"] = dice_coef(tp, ty)
            out["hd95"] = hausdorff95(tp, ty)
            s, sp = sensitivity_specificity(tp, ty)
            out["sensitivity"] = s
            out["specificity"] = sp

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
