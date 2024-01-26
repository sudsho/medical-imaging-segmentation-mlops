"""Test the Triton client wrapper using a fake stub (no live server)."""
from __future__ import annotations

import pytest


def test_triton_client_calls_stub(monkeypatch):
    pytest.importorskip("tritonclient.http")
    import tritonclient.http as httpclient

    class _FakeResult:
        def as_numpy(self, name):
            import numpy as np
            return np.zeros((1, 96, 96, 96), dtype=np.uint8)

    class _FakeClient:
        def __init__(self, *a, **k): pass
        def is_server_live(self): return True
        def is_server_ready(self): return True
        def is_model_ready(self, name): return True
        def infer(self, name, inputs, outputs):
            return _FakeResult()

    monkeypatch.setattr(httpclient, "InferenceServerClient", _FakeClient)

    from src.triton_client import TritonClient
    import numpy as np
    tc = TritonClient(url="x", model_name="lung_seg_ensemble")
    h = tc.health()
    assert h["live"] and h["ready"] and h["model_ready"]
    out = tc.infer(np.zeros((1, 1, 96, 96, 96), dtype=np.float32))
    assert out.shape == (1, 96, 96, 96)
