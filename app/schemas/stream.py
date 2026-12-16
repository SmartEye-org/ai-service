"""Stream management response schemas."""
from typing import Any, Dict, List

from pydantic import BaseModel


class StreamActionResponse(BaseModel):
    status: str
    camera_id: str
    message: str
    active_connections: int = 0


class StreamStatusResponse(BaseModel):
    active_cameras: List[str]
    total_connections: int
    camera_connections: Dict[str, int]
    statistics: Dict[str, Any]
