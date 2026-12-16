"""WebSocket endpoints for real-time frame detection and monitoring."""
import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.config import settings
from app.core.utils import utc_now_iso
from app.services.detection_pipeline import get_detection_service
from app.services.websocket_manager import manager

logger = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/detect/{camera_id}")
async def websocket_detect(websocket: WebSocket, camera_id: str) -> None:
    """Receive binary JPEG/PNG frames over WebSocket and stream JSON detection results."""
    await manager.connect(websocket, camera_id)

    try:
        while True:
            data = await websocket.receive_bytes()
            if len(data) > settings.WS_MAX_MESSAGE_SIZE:
                await websocket.send_json(
                    {
                        "type": "error",
                        "camera_id": camera_id,
                        "error": f"Frame exceeds max size ({settings.WS_MAX_MESSAGE_SIZE} bytes)",
                    }
                )
                continue

            try:
                result = await get_detection_service().detect_from_bytes_async(
                    data, camera_id
                )
                await websocket.send_json(
                    {
                        "type": "detection",
                        "camera_id": camera_id,
                        "data": result,
                    }
                )
            except Exception as exc:
                logger.error("Detection error for camera %s: %s", camera_id, exc)
                await websocket.send_json(
                    {
                        "type": "error",
                        "camera_id": camera_id,
                        "error": str(exc),
                    }
                )

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        logger.info("WebSocket disconnected for camera %s", camera_id)
    except Exception as exc:
        logger.error("WebSocket error for camera %s: %s", camera_id, exc)
        manager.disconnect(websocket)


@router.websocket("/ws/monitor")
async def websocket_monitor(websocket: WebSocket) -> None:
    """Monitoring WebSocket channel with periodic heartbeat."""
    await manager.connect(websocket, "monitor")

    try:
        await websocket.send_json(
            {
                "type": "stats",
                "data": manager.get_stats(),
            }
        )

        while True:
            try:
                message = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=settings.WS_HEARTBEAT_INTERVAL,
                )
                if message == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                await websocket.send_json(
                    {
                        "type": "heartbeat",
                        "timestamp": utc_now_iso(),
                    }
                )

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as exc:
        logger.error("Monitor WebSocket error: %s", exc)
        manager.disconnect(websocket)
