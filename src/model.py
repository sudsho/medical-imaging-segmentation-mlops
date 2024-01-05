"""3D segmentation model factory. Wraps MONAI UNet."""
from __future__ import annotations


def build_model(cfg: dict):
    from monai.networks.nets import UNet, UNETR
    m = cfg["model"]
    arch = m.get("arch", "UNet")
    if arch == "UNet":
        return UNet(
            spatial_dims=3,
            in_channels=m.get("in_channels", 1),
            out_channels=m.get("out_channels", 2),
            channels=m.get("channels", [16, 32, 64, 128, 256]),
            strides=m.get("strides", [2, 2, 2, 2]),
            num_res_units=m.get("num_res_units", 2),
            norm=m.get("norm", "BATCH"),
            dropout=m.get("dropout", 0.0),
        )
    elif arch == "UNETR":
        return UNETR(
            in_channels=m.get("in_channels", 1),
            out_channels=m.get("out_channels", 2),
            img_size=tuple(m.get("img_size", [96, 96, 96])),
            feature_size=m.get("feature_size", 16),
            hidden_size=m.get("hidden_size", 768),
            mlp_dim=m.get("mlp_dim", 3072),
            num_heads=m.get("num_heads", 12),
            pos_embed=m.get("pos_embed", "perceptron"),
            norm_name=m.get("norm_name", "instance"),
            res_block=True,
            dropout_rate=m.get("dropout_rate", 0.0),
        )
    raise ValueError(f"unknown arch: {arch}")
