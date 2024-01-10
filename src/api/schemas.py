from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    triton_ready: bool = False
    triton_models: list[str] = Field(default_factory=list)


class PredictResponse(BaseModel):
    case_id: str
    shape: list[int]
    fg_voxels: int
    bg_voxels: int
    spacing: list[float] | None = None
    dice_self: float | None = None
    duration_ms: float


class InfoResponse(BaseModel):
    name: str = "med-seg-api"
    version: str
    triton_url: str
    model_name: str
