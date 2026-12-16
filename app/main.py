"""FastAPI application entrypoint and lifecycle management."""
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import detection, health, streams
from app.api.ws import endpoints as ws_endpoints
from app.core.config import settings
from app.core.logging import configure_logging
from app.services.detection_pipeline import (
    get_detection_service,
    release_detection_service,
)

configure_logging(debug=settings.DEBUG)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load ML models once at startup and release resources cleanly on shutdown."""
    logger.info("Starting %s v%s", settings.APP_NAME, settings.VERSION)
    get_detection_service()
    logger.info("AI Service ready")
    try:
        yield
    finally:
        release_detection_service()
        logger.info("AI Service shut down cleanly")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health.router)
    application.include_router(detection.router)
    application.include_router(streams.router)
    application.include_router(ws_endpoints.router)

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
