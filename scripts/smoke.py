"""Offline tiny-CPU smoke for the 3D lung-segmentation pipeline.

Trains a tiny 3D U-Net on tiny SYNTHETIC volumes (a bright sphere to segment),
runs inference, and reports Dice + Hausdorff95 on a held-out fixture. No GPU,
no downloads, no MONAI / nnU-Net / Triton / AWS required.

If MONAI happens to be installed it is used for the model; otherwise the plain
-torch TinyUNet3D fallback is used. Either way the smoke is fully offline.

Run:
    python scripts/smoke.py
    make smoke
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.metrics import dice_coef, hausdorff95, sensitivity_specificity  # noqa: E402
from src.synth import make_batch  # noqa: E402


def _build_model():
    """Prefer MONAI UNet if available; else plain-torch TinyUNet3D fallback."""
    try:
        from src.model import build_model  # noqa: F401
        cfg = {
            "model": {
                "arch": "UNet", "in_channels": 1, "out_channels": 2,
                "channels": [8, 16, 32], "strides": [2, 2],
                "num_res_units": 1, "norm": "BATCH", "dropout": 0.0,
            }
        }
        m = build_model(cfg)
        return m, "MONAI UNet"
    except Exception:
        from src.tiny_unet import build_tiny_model
        return build_tiny_model(in_channels=1, out_channels=2, base=8), "plain-torch TinyUNet3D (MONAI fallback)"


def _mean_dice(model, x, y) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1, keepdim=True)
    tot, n = 0.0, 0
    for i in range(pred.shape[0]):
        tot += dice_coef(pred[i] > 0, y[i] > 0)
        n += 1
    return tot / max(n, 1)


def main() -> int:
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cpu")

    size = 32
    print(f"[smoke] device={device.type}  volume={size}^3  (synthetic, no download)")

    model, model_name = _build_model()
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[smoke] model: {model_name}  params={n_params:,}")

    # tiny synthetic datasets
    x_tr, y_tr = make_batch(6, size=size, seed=1)
    x_val, y_val = make_batch(3, size=size, seed=99)
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)
    print(f"[smoke] train={tuple(x_tr.shape)}  val={tuple(x_val.shape)}  "
          f"fg fraction={float((y_tr > 0).float().mean()):.4f}")

    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    ce = torch.nn.CrossEntropyLoss()

    dice_start = _mean_dice(model, x_val, y_val)
    print(f"[smoke] val Dice before training: {dice_start:.4f}")

    steps = 40
    model.train()
    for step in range(steps):
        opt.zero_grad()
        logits = model(x_tr)
        loss = ce(logits, y_tr[:, 0].long())
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == steps - 1:
            d = _mean_dice(model, x_val, y_val)
            model.train()
            print(f"[smoke] step {step:3d} | loss {loss.item():.4f} | val Dice {d:.4f}")

    dice_end = _mean_dice(model, x_val, y_val)

    # inference on a single held-out fixture -> mask of the right shape
    model.eval()
    with torch.no_grad():
        mask = model(x_val[:1]).argmax(dim=1)  # (1, D, H, W)
    assert mask.shape == (1, size, size, size), f"bad mask shape {tuple(mask.shape)}"

    pred0 = mask[0] > 0
    gt0 = y_val[0, 0] > 0
    dice0 = dice_coef(pred0, gt0)
    hd95 = hausdorff95(pred0, gt0)
    sens, spec = sensitivity_specificity(pred0, gt0)

    print(f"[smoke] inference mask shape: {tuple(mask.shape)}  (expected (1, {size}, {size}, {size}))")
    print(f"[smoke] fixture Dice={dice0:.4f}  Hausdorff95={hd95:.3f}  "
          f"sens={sens:.3f}  spec={spec:.3f}")
    print(f"[smoke] val Dice improved: {dice_start:.4f} -> {dice_end:.4f}")

    ok = (dice_end > dice_start + 0.05) and (dice_end > 0.5) and mask.shape == (1, size, size, size)
    print(f"[smoke] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
