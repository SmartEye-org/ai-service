"""Application configuration via pydantic-settings."""
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Smart Residential AI Service"
    VERSION: str = "2.0.0"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    # Servers
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    GRPC_PORT: int = 50051
    GRPC_MAX_WORKERS: int = 4

    # Models
    YOLO_MODEL_PATH: str = "models/yolov8n.pt"
    FACE_DB_PATH: str = "embeddings_data/face_db.npz"

    # Detection thresholds
    PERSON_CONFIDENCE: float = 0.5
    FACE_CONFIDENCE: float = 0.5
    POSE_CONFIDENCE: float = 0.4
    TRACKER_IOU_THRESHOLD: float = 0.3
    TRACKER_MAX_AGE: int = 15

    # CORS
    ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:3001"

    # Streaming & upload limits
    STREAM_FPS: int = 5
    BATCH_SIZE: int = 4
    FRAME_SKIP: int = 2
    MAX_CONCURRENT_STREAMS: int = 10
    DETECTION_TIMEOUT: float = 2.0
    MAX_UPLOAD_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB

    # WebSocket
    WS_HEARTBEAT_INTERVAL: int = 30
    WS_MAX_MESSAGE_SIZE: int = 10 * 1024 * 1024  # 10 MB

    @property
    def cors_origins(self) -> List[str]:
        if self.ALLOWED_ORIGINS.strip() == "*":
            return ["*"]
        return [
            origin.strip()
            for origin in self.ALLOWED_ORIGINS.split(",")
            if origin.strip()
        ]

    @property
    def cors_allow_credentials(self) -> bool:
        """Disable credentials when wildcard origin is configured (CORS spec)."""
        return "*" not in self.cors_origins


settings = Settings()
