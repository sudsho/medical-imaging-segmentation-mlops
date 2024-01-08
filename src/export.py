"""Export a trained checkpoint to TorchScript and ONNX for Triton serving."""
from __future__ import annotations

import argparse
from pathlib import Path

from .utils import load_config, get_logger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", default="triton/model_repository")
    ap.add_argument("--format", choices=["torchscript", "onnx", "both"], default="both")
    ap.add_argument("--patch", type=int, nargs=3, default=[96, 96, 96])
    args = ap.parse_args()

    cfg = load_config(args.config)
    log = get_logger("export")

    import torch
    from .model import build_model

    model = build_model(cfg)
    sd = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()

    out_root = Path(args.out_dir)
    dummy = torch.randn(1, cfg["model"].get("in_channels", 1), *args.patch)

    if args.format in ("torchscript", "both"):
        ts_dir = out_root / "lung_seg_ts" / "1"
        ts_dir.mkdir(parents=True, exist_ok=True)
        scripted = torch.jit.trace(model, dummy)
        scripted.save(str(ts_dir / "model.pt"))
        log.info(f"wrote TorchScript to {ts_dir / 'model.pt'}")

    if args.format in ("onnx", "both"):
        onnx_dir = out_root / "lung_seg_onnx" / "1"
        onnx_dir.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model, dummy, str(onnx_dir / "model.onnx"),
            input_names=["input"], output_names=["output"],
            dynamic_axes={
                "input": {0: "batch", 2: "d", 3: "h", 4: "w"},
                "output": {0: "batch", 2: "d", 3: "h", 4: "w"},
            },
            opset_version=17,
        )
        log.info(f"wrote ONNX to {onnx_dir / 'model.onnx'}")


if __name__ == "__main__":
    main()
