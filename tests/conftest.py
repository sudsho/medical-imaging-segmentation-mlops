"""pytest fixtures shared across tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MLFLOW_TRACKING_URI", "file:./mlruns_test")


@pytest.fixture()
def small_cfg():
    return {
        "seed": 0,
        "paths": {"raw_dir": "data/raw", "processed_dir": "data/processed",
                  "output_dir": "outputs", "ckpt_dir": "checkpoints"},
        "data": {"pixdim": [1.5, 1.5, 2.0], "a_min": -1000, "a_max": 400,
                 "b_min": 0.0, "b_max": 1.0, "clip": True,
                 "spatial_size": [32, 32, 32], "patch_size": [32, 32, 32],
                 "batch_size": 1, "num_workers": 0, "cache_rate": 0.0,
                 "pos": 1.0, "neg": 1.0, "num_samples": 1, "fold": 0, "n_folds": 5},
        "model": {"arch": "UNet", "in_channels": 1, "out_channels": 2,
                  "channels": [8, 16, 32], "strides": [2, 2],
                  "num_res_units": 1, "norm": "BATCH", "dropout": 0.0},
        "loss": {"name": "dice_ce", "ce_weight": 0.5, "dice_weight": 0.5},
        "train": {"epochs": 1, "lr": 1e-3, "weight_decay": 1e-5,
                  "amp": False, "grad_clip": None, "val_every": 1},
        "mlflow": {"tracking_uri": "file:./mlruns_test", "experiment": "t"},
    }
