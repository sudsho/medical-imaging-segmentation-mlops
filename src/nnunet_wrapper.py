"""Thin wrapper around nnUNetv2 CLI.

We don't reinvent training; nnUNet is a strong baseline for 3D medical seg. This
module wires our config + dataset layout into the nnUNetv2 commands.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path


def _env(cfg: dict) -> dict:
    e = os.environ.copy()
    raw = Path(cfg["paths"]["raw_dir"]).absolute()
    e.setdefault("nnUNet_raw", str(raw))
    e.setdefault("nnUNet_preprocessed", str(raw.parent / "nnunet_preprocessed"))
    e.setdefault("nnUNet_results", str(raw.parent / "nnunet_results"))
    return e


def plan_and_preprocess(cfg: dict, task_id: int):
    cmd = [
        "nnUNetv2_plan_and_preprocess",
        "-d", str(task_id),
        "--verify_dataset_integrity",
    ]
    return subprocess.run(cmd, env=_env(cfg), check=True)


def train(cfg: dict, task_id: int, fold: int = 0, configuration: str = "3d_fullres"):
    cmd = [
        "nnUNetv2_train",
        str(task_id), configuration, str(fold),
        "--npz",
    ]
    return subprocess.run(cmd, env=_env(cfg), check=True)


def predict(cfg: dict, task_id: int, in_dir: str, out_dir: str,
            configuration: str = "3d_fullres", fold: int = 0):
    cmd = [
        "nnUNetv2_predict",
        "-i", in_dir,
        "-o", out_dir,
        "-d", str(task_id),
        "-c", configuration,
        "-f", str(fold),
    ]
    return subprocess.run(cmd, env=_env(cfg), check=True)
