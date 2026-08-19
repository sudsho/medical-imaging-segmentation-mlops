"""Plain-torch tiny 3D U-Net used as an offline fallback when MONAI is absent.

This exists so the CPU smoke has zero heavy dependencies (no MONAI / nnU-Net).
The real training path still uses the MONAI UNet from ``src.model.build_model``.
A tiny 2D variant is provided for even faster smokes.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv_block_3d(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(cin, cout, kernel_size=3, padding=1),
        nn.BatchNorm3d(cout),
        nn.ReLU(inplace=True),
        nn.Conv3d(cout, cout, kernel_size=3, padding=1),
        nn.BatchNorm3d(cout),
        nn.ReLU(inplace=True),
    )


class TinyUNet3D(nn.Module):
    """A minimal 3-level 3D U-Net. Few channels, ~a few tens of thousands of params."""

    def __init__(self, in_channels: int = 1, out_channels: int = 2, base: int = 8) -> None:
        super().__init__()
        self.enc1 = _conv_block_3d(in_channels, base)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = _conv_block_3d(base, base * 2)
        self.pool2 = nn.MaxPool3d(2)
        self.bottleneck = _conv_block_3d(base * 2, base * 4)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = _conv_block_3d(base * 4, base * 2)
        self.up1 = nn.ConvTranspose3d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = _conv_block_3d(base * 2, base)
        self.head = nn.Conv3d(base, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def build_tiny_model(in_channels: int = 1, out_channels: int = 2, base: int = 8) -> nn.Module:
    return TinyUNet3D(in_channels=in_channels, out_channels=out_channels, base=base)
