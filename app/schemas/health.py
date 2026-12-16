"""Health check and service statistics schemas."""
from typing import Any, Dict

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str


class ServiceStatsResponse(BaseModel):
    total_detections: int
    total_frames: int
    active_trackers: int
    uptime: str
    uptime_seconds: float
    model_loaded: bool
    websocket: Dict[str, Any]
