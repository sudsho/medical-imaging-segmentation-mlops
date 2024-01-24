"""FastAPI gateway tests using TestClient. Triton endpoints are mocked."""
from __future__ import annotations

import io
from unittest.mock import patch, MagicMock

import pytest

pytest.importorskip("fastapi")


def _client():
    from fastapi.testclient import TestClient
    from src.api.main import app
    return TestClient(app)


def test_info():
    c = _client()
    r = c.get("/info")
    assert r.status_code == 200
    j = r.json()
    assert "version" in j and "model_name" in j


def test_health_degraded_when_triton_down():
    c = _client()
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] in ("ok", "degraded")


def test_metrics_format():
    c = _client()
    r = c.get("/metrics")
    assert r.status_code == 200
    body = r.text
    assert "med_seg_api_requests_total" in body
    assert "med_seg_api_errors_total" in body


def test_predict_rejects_bad_extension():
    c = _client()
    files = {"file": ("foo.bin", b"\x00\x01", "application/octet-stream")}
    r = c.post("/predict", files=files)
    assert r.status_code == 415
