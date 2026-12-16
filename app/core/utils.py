"""Shared pure utilities for CV geometry, embeddings, timestamps, and model loading."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Tuple

if TYPE_CHECKING:
    import numpy as np

ARCFACE_EMBEDDING_DIM = 512

_torch_load_patched = False


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def format_uptime(seconds: float) -> str:
    """Format elapsed seconds into a compact human-readable string."""
    total_seconds = max(0, int(seconds))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-10) -> np.ndarray:
    """L2-normalize an embedding vector or matrix safely."""
    import numpy as np

    norm = np.sqrt(np.maximum(np.sum(np.square(x), axis=axis, keepdims=True), eps))
    return x / norm


def clamp_bbox(bbox: List[int], width: int, height: int) -> Tuple[int, int, int, int]:
    """Clamp [x1, y1, x2, y2] coordinates to image bounds."""
    x1, y1, x2, y2 = bbox
    return (
        max(0, min(width, int(x1))),
        max(0, min(height, int(y1))),
        max(0, min(width, int(x2))),
        max(0, min(height, int(y2))),
    )


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes into a BGR OpenCV image array."""
    import cv2
    import numpy as np

    if not image_bytes:
        raise ValueError("Empty image payload")

    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image data")
    return img


def patch_torch_load() -> None:
    """Ensure PyTorch 2.6+ loads Ultralytics YOLOv8 checkpoints cleanly (idempotent)."""
    global _torch_load_patched
    if _torch_load_patched:
        return

    import torch

    original_torch_load = torch.load

    def _patched_torch_load(f, *args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return original_torch_load(f, *args, **kwargs)

    torch.load = _patched_torch_load
    _torch_load_patched = True
