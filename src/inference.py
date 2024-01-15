"""SageMaker inference handler. Used by the SageMaker pytorch-inference image."""
from __future__ import annotations

import io
import json
from typing import Any

import numpy as np


def model_fn(model_dir: str):
    import torch
    import os
    ts_path = os.path.join(model_dir, "model.pt")
    if not os.path.exists(ts_path):
        ts_path = os.path.join(model_dir, "1", "model.pt")
    model = torch.jit.load(ts_path, map_location="cpu")
    model.eval()
    return model


def input_fn(request_body, request_content_type):
    if request_content_type in ("application/x-npy", "application/octet-stream"):
        return np.load(io.BytesIO(request_body))
    if request_content_type == "application/json":
        d = json.loads(request_body)
        return np.asarray(d["volume"], dtype=np.float32)
    raise ValueError(f"unsupported content_type: {request_content_type}")


def predict_fn(input_data, model):
    import torch
    x = torch.from_numpy(input_data).float()
    if x.ndim == 3:
        x = x[None, None]
    elif x.ndim == 4:
        x = x[None]
    with torch.no_grad():
        logits = model(x)
    return logits.argmax(dim=1).cpu().numpy().astype(np.uint8)


def output_fn(prediction, content_type):
    if content_type == "application/x-npy":
        buf = io.BytesIO()
        np.save(buf, prediction)
        return buf.getvalue()
    return json.dumps({"shape": list(prediction.shape), "fg": int((prediction > 0).sum())})
