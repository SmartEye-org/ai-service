"""REST endpoints for inspecting and controlling WebSocket stream clients."""
from fastapi import APIRouter

from app.core.config import settings
from app.schemas.stream import StreamActionResponse, StreamStatusResponse
from app.services.websocket_manager import manager

router = APIRouter(tags=["streams"])


@router.post(f"{settings.API_V1_PREFIX}/stream/start", response_model=StreamActionResponse)
@router.post("/stream/start", response_model=StreamActionResponse, include_in_schema=False)
async def start_stream(camera_id: str) -> StreamActionResponse:
    """Check active WebSocket subscribers and report stream status for camera_id."""
    connections = manager.get_camera_connections(camera_id)
    has_clients = connections > 0
    return StreamActionResponse(
        status="started" if has_clients else "no_clients",
        camera_id=camera_id,
        active_connections=connections,
        message=(
            f"Streaming started for camera {camera_id}"
            if has_clients
            else "No active clients connected"
        ),
    )


@router.post(f"{settings.API_V1_PREFIX}/stream/stop", response_model=StreamActionResponse)
@router.post("/stream/stop", response_model=StreamActionResponse, include_in_schema=False)
async def stop_stream(camera_id: str) -> StreamActionResponse:
    """Notify subscribed WebSocket clients that streaming has stopped."""
    await manager.send_to_camera(
        camera_id,
        {
            "type": "stream_stopped",
            "camera_id": camera_id,
            "message": "Stream stopped by server",
        },
    )
    return StreamActionResponse(
        status="stopped",
        camera_id=camera_id,
        active_connections=manager.get_camera_connections(camera_id),
        message=f"Streaming stopped for camera {camera_id}",
    )


@router.get(f"{settings.API_V1_PREFIX}/stream/status", response_model=StreamStatusResponse)
@router.get("/stream/status", response_model=StreamStatusResponse, include_in_schema=False)
async def stream_status() -> StreamStatusResponse:
    """Return active stream subscriptions and connection stats."""
    stats = manager.get_stats()
    camera_details = {
        cam_id: manager.get_camera_connections(cam_id)
        for cam_id in manager.active_connections
    }
    return StreamStatusResponse(
        active_cameras=list(manager.active_connections.keys()),
        total_connections=stats["active_connections"],
        camera_connections=camera_details,
        statistics=stats,
    )
