"""FastAPI gateway in front of Triton serving the lung segmentation model."""
from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from .schemas import HealthResponse, PredictResponse, InfoResponse

API_VERSION = "0.1.0"
TRITON_URL = os.getenv("TRITON_URL", "localhost:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "lung_seg_ensemble")

app = FastAPI(title="med-seg-api", version=API_VERSION)


def _triton_client():
    import tritonclient.http as httpclient
    return httpclient.InferenceServerClient(url=TRITON_URL, verbose=False)


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        client = _triton_client()
        live = client.is_server_live()
        ready = client.is_server_ready()
        models: list[str] = []
        if ready:
            try:
                idx = client.get_model_repository_index()
                models = [m["name"] for m in idx]
            except Exception:
                models = []
        return HealthResponse(status="ok" if (live and ready) else "degraded",
                              triton_ready=bool(ready), triton_models=models)
    except Exception:
        return HealthResponse(status="degraded", triton_ready=False)


@app.get("/info", response_model=InfoResponse)
def info():
    return InfoResponse(version=API_VERSION, triton_url=TRITON_URL, model_name=MODEL_NAME)


@app.get("/metrics")
def metrics():
    """Plain-text Prometheus exposition. Counts only here; latency comes from Triton itself."""
    lines = [
        "# HELP med_seg_api_requests_total Total /predict requests",
        "# TYPE med_seg_api_requests_total counter",
        f"med_seg_api_requests_total {_state['n_requests']}",
        "# HELP med_seg_api_errors_total Total /predict errors",
        "# TYPE med_seg_api_errors_total counter",
        f"med_seg_api_errors_total {_state['n_errors']}",
    ]
    return "\n".join(lines) + "\n"


_state: dict[str, int] = {"n_requests": 0, "n_errors": 0}


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    _state["n_requests"] += 1
    t0 = time.time()
    raw = await file.read()
    case_id = file.filename or "case"

    if not (case_id.endswith(".nii") or case_id.endswith(".nii.gz")):
        _state["n_errors"] += 1
        raise HTTPException(415, "expected .nii or .nii.gz upload")
    if len(raw) == 0:
        _state["n_errors"] += 1
        raise HTTPException(400, "empty upload")
    if len(raw) > 500 * 1024 * 1024:
        _state["n_errors"] += 1
        raise HTTPException(413, "volume too large (>500MB)")

    try:
        import SimpleITK as sitk  # type: ignore
        tmp = Path("/tmp") / f"_in_{int(time.time()*1000)}.nii.gz"
        tmp.write_bytes(raw)
        img = sitk.ReadImage(str(tmp))
        arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (D, H, W)
        spacing = list(img.GetSpacing())
    except Exception as e:
        raise HTTPException(400, f"could not read NIfTI: {e}")

    # call Triton via wrapper
    try:
        from ..triton_client import TritonClient
        tc = TritonClient(url=TRITON_URL, model_name=MODEL_NAME)
        inp = arr[None, None, ...]  # (B, C, D, H, W)
        mask = tc.infer(inp).squeeze().astype(np.uint8)
    except Exception as e:
        _state["n_errors"] += 1
        raise HTTPException(502, f"triton infer failed: {e}")
    fg = int((mask > 0).sum())
    bg = int((mask == 0).sum())
    duration_ms = (time.time() - t0) * 1000
    return PredictResponse(
        case_id=case_id,
        shape=list(mask.shape),
        fg_voxels=fg,
        bg_voxels=bg,
        spacing=spacing,
        duration_ms=duration_ms,
    )
