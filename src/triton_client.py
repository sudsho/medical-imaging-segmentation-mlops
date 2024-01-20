"""Thin Triton HTTP client wrapper."""
from __future__ import annotations

from typing import Any


class TritonClient:
    def __init__(self, url: str = "localhost:8000", model_name: str = "lung_seg_ensemble"):
        import tritonclient.http as httpclient
        self._http = httpclient
        self.client = httpclient.InferenceServerClient(url=url, verbose=False)
        self.model_name = model_name

    def health(self) -> dict[str, Any]:
        return {
            "live": self.client.is_server_live(),
            "ready": self.client.is_server_ready(),
            "model_ready": self.client.is_model_ready(self.model_name),
        }

    def infer(self, volume):
        """volume: (B, C, D, H, W) float32 numpy."""
        inp = self._http.InferInput("raw_volume", volume.shape, "FP32")
        inp.set_data_from_numpy(volume)
        out = self._http.InferRequestedOutput("mask")
        result = self.client.infer(self.model_name, [inp], outputs=[out])
        return result.as_numpy("mask")
