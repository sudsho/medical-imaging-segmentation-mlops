"""Train 3D lung segmentation. MONAI trainer + MLflow logging."""
from __future__ import annotations

import argparse
from pathlib import Path

from .utils import load_config, set_seed, get_logger, ensure_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    log = get_logger("train")

    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    import mlflow

    from .data import pair_image_label, split_dataset, get_loaders
    from .model import build_model
    from .losses import build_loss

    paths = cfg["paths"]
    root = Path(args.data_root or paths["processed_dir"])
    pairs = pair_image_label(root / "imagesTr", root / "labelsTr")
    log.info(f"found {len(pairs)} train pairs")
    tr, va = split_dataset(pairs, val_ratio=0.2, seed=cfg["seed"])

    dl_tr, dl_va = get_loaders(cfg, tr, va)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    loss_fn = build_loss(cfg)

    opt = AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    sched = CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"].get("amp", False))

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    ckpt_dir = ensure_dir(paths["ckpt_dir"])
    best_dice = 0.0

    with mlflow.start_run():
        mlflow.log_params({
            "lr": cfg["train"]["lr"],
            "epochs": cfg["train"]["epochs"],
            "loss": cfg["loss"]["name"],
            "arch": cfg["model"].get("arch", "UNet"),
            "patch": tuple(cfg["data"].get("spatial_size", cfg["data"].get("patch_size", [96] * 3))),
            "amp": cfg["train"].get("amp", False),
            "weight_decay": cfg["train"]["weight_decay"],
        })
        mlflow.log_artifact(args.config, artifact_path="config")

        for ep in range(cfg["train"]["epochs"]):
            model.train()
            ep_loss = 0.0
            for batch in dl_tr:
                x = batch["image"].to(device)
                y = batch["label"].to(device)
                opt.zero_grad()
                with torch.cuda.amp.autocast(enabled=cfg["train"].get("amp", False)):
                    logits = model(x)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                if cfg["train"].get("grad_clip"):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
                scaler.step(opt)
                scaler.update()
                ep_loss += loss.item()
            sched.step()
            ep_loss /= max(len(dl_tr), 1)
            log.info(f"epoch {ep} | train loss {ep_loss:.4f}")
            mlflow.log_metric("train_loss", ep_loss, step=ep)

            if ep % cfg["train"]["val_every"] == 0:
                dice = _validate(model, dl_va, cfg, device)
                mlflow.log_metric("val_dice", dice, step=ep)
                log.info(f"epoch {ep} | val dice {dice:.4f}")
                if dice > best_dice:
                    best_dice = dice
                    torch.save(model.state_dict(), ckpt_dir / "best.pt")

    log.info(f"done. best dice = {best_dice:.4f}")


def _validate(model, loader, cfg, device):
    import torch
    from monai.inferers import sliding_window_inference
    from .metrics import dice_coef
    model.eval()
    accum = 0.0
    n = 0
    sw = cfg["data"]["spatial_size"] if "spatial_size" in cfg["data"] else cfg["data"].get("patch_size", [96, 96, 96])
    with torch.no_grad():
        for b in loader:
            x = b["image"].to(device)
            y = b["label"].to(device)
            logits = sliding_window_inference(x, sw, 4, model, overlap=0.5)
            pred = logits.argmax(dim=1, keepdim=True)
            for i in range(pred.shape[0]):
                accum += dice_coef(pred[i] > 0, y[i] > 0)
                n += 1
    return accum / max(n, 1)


if __name__ == "__main__":
    main()
