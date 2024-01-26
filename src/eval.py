"""Evaluate a trained checkpoint on held-out data. Reports Dice / HD95 / sens / spec."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .utils import load_config, set_seed, get_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="outputs/eval_metrics.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    log = get_logger("eval")

    import torch
    from monai.inferers import sliding_window_inference
    from .data import pair_image_label, split_dataset, get_loaders
    from .model import build_model
    from .metrics import dice_coef, hausdorff95, sensitivity_specificity

    root = Path(args.data_root or cfg["paths"]["processed_dir"])
    pairs = pair_image_label(root / "imagesTr", root / "labelsTr")
    if not pairs:
        log.warning(f"no image/label pairs in {root}")
        return
    _, va = split_dataset(pairs, val_ratio=0.2, seed=cfg["seed"])
    _, dl_va = get_loaders(cfg, [], va)
    if dl_va is None:
        log.warning("empty val set")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    sw = cfg["data"].get("spatial_size", [96, 96, 96])
    dice_list, hd_list, sens_list, spec_list = [], [], [], []
    with torch.no_grad():
        for b in dl_va:
            x = b["image"].to(device)
            y = b["label"].to(device)
            logits = sliding_window_inference(x, sw, 4, model, overlap=0.5)
            pred = logits.argmax(dim=1, keepdim=True)
            for i in range(pred.shape[0]):
                p_i = pred[i] > 0
                y_i = y[i] > 0
                dice_list.append(dice_coef(p_i, y_i))
                hd_list.append(hausdorff95(p_i.cpu(), y_i.cpu()))
                s, sp = sensitivity_specificity(p_i, y_i)
                sens_list.append(s)
                spec_list.append(sp)

    metrics = {
        "n_cases": len(dice_list),
        "dice_mean": float(_mean(dice_list)),
        "dice_std": float(_std(dice_list)),
        "hd95_mean": float(_mean([h for h in hd_list if not _is_nan(h)])),
        "sensitivity_mean": float(_mean(sens_list)),
        "specificity_mean": float(_mean(spec_list)),
    }
    log.info(f"metrics: {metrics}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(metrics, f, indent=2)


def _mean(xs):
    return sum(xs) / max(len(xs), 1)


def _std(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def _is_nan(x):
    return x != x


if __name__ == "__main__":
    main()
