"""Loss functions for 3D segmentation."""
from __future__ import annotations


def build_loss(cfg: dict):
    from monai.losses import DiceCELoss, DiceLoss, DiceFocalLoss, TverskyLoss
    name = cfg["loss"]["name"]
    if name == "dice":
        return DiceLoss(to_onehot_y=True, softmax=True)
    if name == "dice_ce":
        return DiceCELoss(
            to_onehot_y=True, softmax=True,
            lambda_dice=cfg["loss"].get("dice_weight", 1.0),
            lambda_ce=cfg["loss"].get("ce_weight", 1.0),
        )
    if name == "dice_focal":
        return DiceFocalLoss(to_onehot_y=True, softmax=True, gamma=2.0)
    if name == "tversky":
        return TverskyLoss(to_onehot_y=True, softmax=True, alpha=0.3, beta=0.7)
    raise ValueError(f"unknown loss: {name}")
