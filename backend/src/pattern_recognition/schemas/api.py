"""Pydantic models matching the frontend API contract."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    classes: list[str]
    detail: str | None = None


class PredictionMessage(BaseModel):
    type: Literal["prediction"] = "prediction"
    label: str | None
    smoothed_label: str | None
    timestamp: str
    processing_ms: float
    model_available: bool
    error: str | None = None


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    error: str
    timestamp: str
