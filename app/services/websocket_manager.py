"""WebSocket connection pool manager for real-time detection streaming."""
import logging
from typing import Any, Dict, Set

from fastapi import WebSocket

from app.core.utils import utc_now_iso

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manage active WebSocket connections grouped by camera_id."""

    def __init__(self) -> None:
        self.active_connections: Dict[str, Set[WebSocket]] = {}
        self.connection_camera_map: Dict[WebSocket, str] = {}
        self.stats: Dict[str, int] = {
            "total_connections": 0,
            "active_connections": 0,
            "messages_sent": 0,
            "errors": 0,
        }

    async def connect(self, websocket: WebSocket, camera_id: str) -> None:
        """Accept and register a WebSocket connection for a camera."""
        await websocket.accept()
        self.active_connections.setdefault(camera_id, set()).add(websocket)
        self.connection_camera_map[websocket] = camera_id

        self.stats["total_connections"] += 1
        self.stats["active_connections"] += 1
        logger.info(
            "WebSocket connected for camera %s (active=%d)",
            camera_id,
            self.stats["active_connections"],
        )

    def disconnect(self, websocket: WebSocket) -> None:
        """Unregister a disconnected WebSocket connection."""
        camera_id = self.connection_camera_map.pop(websocket, None)
        if camera_id is None:
            return

        camera_set = self.active_connections.get(camera_id)
        if camera_set is not None:
            camera_set.discard(websocket)
            if not camera_set:
                del self.active_connections[camera_id]

        self.stats["active_connections"] = max(0, self.stats["active_connections"] - 1)
        logger.info(
            "WebSocket disconnected for camera %s (active=%d)",
            camera_id,
            self.stats["active_connections"],
        )

    async def send_to_camera(self, camera_id: str, message: Dict[str, Any]) -> None:
        """Send JSON message to all clients subscribed to camera_id."""
        connections = self.active_connections.get(camera_id)
        if not connections:
            return

        disconnected: Set[WebSocket] = set()
        for connection in list(connections):
            try:
                await connection.send_json(message)
                self.stats["messages_sent"] += 1
            except Exception as exc:
                logger.error("Error sending to camera %s: %s", camera_id, exc)
                disconnected.add(connection)
                self.stats["errors"] += 1

        for connection in disconnected:
            self.disconnect(connection)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        """Broadcast JSON message to all connected cameras."""
        for camera_id in list(self.active_connections.keys()):
            await self.send_to_camera(camera_id, message)

    def get_stats(self) -> Dict[str, Any]:
        return {
            **self.stats,
            "cameras_monitored": len(self.active_connections),
            "timestamp": utc_now_iso(),
        }

    def get_camera_connections(self, camera_id: str) -> int:
        return len(self.active_connections.get(camera_id, set()))


manager = ConnectionManager()
