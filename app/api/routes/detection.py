"""HTTP image detection endpoints (single-frame and batch)."""
import logging
from typing import List, Optional, Tuple

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from app.core.config import settings
from app.core.utils import utc_now_iso
from app.schemas.detection import (
    BatchDetectionResponse,
    DetectionResponse,
    build_ngsi_ld_entities,
)
from app.services.detection_pipeline import get_detection_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["detection"])


async def _read_validated_image(upload: UploadFile) -> bytes:
    """Read uploaded bytes and enforce maximum upload size."""
    contents = await upload.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image file")
    if len(contents) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds max size of {settings.MAX_UPLOAD_SIZE_BYTES} bytes",
        )
    return contents


async def _handle_single_detection(
    image: UploadFile,
    camera_id: str,
) -> DetectionResponse:
    contents = await _read_validated_image(image)
    service = get_detection_service()

    try:
        results = await service.detect_from_bytes_async(contents, camera_id=camera_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Detection failed for camera %s: %s", camera_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Detection failed") from exc

    entities = build_ngsi_ld_entities(results["detections"], camera_id)
    return DetectionResponse(
        **results,
        ngsi_ld_entities=entities,
    )


@router.post(f"{settings.API_V1_PREFIX}/detect", response_model=DetectionResponse)
@router.post("/detect", response_model=DetectionResponse, include_in_schema=False)
async def detect_persons(
    image: UploadFile = File(...),
    camera_id_form: Optional[str] = Form(None, alias="camera_id"),
    camera_id_query: Optional[str] = Query(
        None, alias="camera_id", include_in_schema=False
    ),
    location: Optional[str] = Form(None),
) -> DetectionResponse:
    """Detect persons, analyze behavior, and generate NGSI-LD entities from an image."""
    del location  # Reserved for location-aware zone rules
    effective_camera_id = camera_id_form or camera_id_query or "camera-01"
    return await _handle_single_detection(image, effective_camera_id)


@router.post(
    f"{settings.API_V1_PREFIX}/detect/batch",
    response_model=BatchDetectionResponse,
)
@router.post(
    "/detect/batch",
    response_model=BatchDetectionResponse,
    include_in_schema=False,
)
async def detect_batch(
    images: List[UploadFile] = File(...),
    camera_ids: Optional[List[str]] = Form(None),
) -> BatchDetectionResponse:
    """Process multiple images concurrently in worker threads."""
    resolved_ids = camera_ids or [f"camera-{i}" for i in range(len(images))]
    if len(images) != len(resolved_ids):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Number of images ({len(images)}) must match "
                f"number of camera_ids ({len(resolved_ids)})"
            ),
        )

    frames: List[Tuple[bytes, str]] = []
    for img, cam_id in zip(images, resolved_ids):
        content = await _read_validated_image(img)
        frames.append((content, cam_id))

    results = await get_detection_service().detect_batch(frames)
    return BatchDetectionResponse(
        batch_size=len(results),
        results=results,
        timestamp=utc_now_iso(),
    )
