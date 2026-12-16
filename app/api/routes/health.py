"""Health check and runtime statistics routes."""
from fastapi import APIRouter

from app.core.config import settings
from app.core.utils import utc_now_iso
from app.schemas.health import HealthResponse, ServiceStatsResponse
from app.services.detection_pipeline import get_detection_service
from app.services.websocket_manager import manager

router = APIRouter(tags=["health"])


@router.get("/", response_model=HealthResponse)
async def root() -> HealthResponse:
    """Root health check endpoint."""
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        timestamp=utc_now_iso(),
    )


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Detailed health check endpoint."""
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        timestamp=utc_now_iso(),
    )


@router.get(f"{settings.API_V1_PREFIX}/stats", response_model=ServiceStatsResponse)
async def get_stats() -> ServiceStatsResponse:
    """Return live inference and WebSocket connection statistics."""
    metrics = get_detection_service().get_metrics()
    return ServiceStatsResponse(
        **metrics,
        websocket=manager.get_stats(),
    )
