"""InsightFace (ArcFace) face detection and 512-dim embedding recognition service."""
import logging
import os
import threading
from typing import Dict, List, Optional

import numpy as np

from app.core.utils import (
    ARCFACE_EMBEDDING_DIM,
    clamp_bbox,
    l2_normalize,
    utc_now_iso,
)

logger = logging.getLogger(__name__)


def _select_insightface_ctx() -> int:
    """Return GPU ctx_id=0 if CUDA is available, else CPU ctx_id=-1."""
    try:
        import torch

        return 0 if torch.cuda.is_available() else -1
    except Exception:
        return -1


class FaceDetector:
    """
    Detects faces and matches 512-dim ArcFace embeddings against a local `.npz` store.
    Intended to be lazily initialized when face detection/recognition is requested.
    """

    def __init__(
        self,
        db_path: str = "embeddings_data/face_db.npz",
        confidence_threshold: float = 0.5,
    ) -> None:
        from insightface.app import FaceAnalysis

        self.confidence_threshold = confidence_threshold
        ctx_id = _select_insightface_ctx()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if ctx_id == 0
            else ["CPUExecutionProvider"]
        )

        logger.info(
            "Initializing InsightFace buffalo_l (ctx_id=%d, threshold=%.2f)",
            ctx_id,
            confidence_threshold,
        )
        self.app = FaceAnalysis(name="buffalo_l", providers=providers)
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))

        self.embeddings_db: np.ndarray = np.empty((0, ARCFACE_EMBEDDING_DIM), dtype=np.float32)
        self.names_db: np.ndarray = np.empty((0,), dtype=str)
        self._load_database(db_path)

    def _load_database(self, db_path: str) -> None:
        if not os.path.exists(db_path):
            logger.warning(
                "Face database not found at %s — run scripts/build_face_db.py to populate",
                db_path,
            )
            return

        data = np.load(db_path, allow_pickle=False)
        embeddings = data["embeddings"]
        names = data["names"]

        if embeddings.ndim != 2 or embeddings.shape[1] != ARCFACE_EMBEDDING_DIM:
            raise ValueError(
                f"Expected ({ARCFACE_EMBEDDING_DIM},)-dim ArcFace embeddings, got {embeddings.shape}"
            )

        self.embeddings_db = l2_normalize(embeddings)
        self.names_db = names
        logger.info("Loaded %d face embeddings from %s", len(self.names_db), db_path)

    def detect(
        self, image: np.ndarray, roi: Optional[List[int]] = None
    ) -> List[Dict]:
        """Detect and match faces in a BGR image or clamped ROI."""
        h, w = image.shape[:2]
        if roi:
            x1, y1, x2, y2 = clamp_bbox(roi, w, h)
            if x2 <= x1 or y2 <= y1:
                return []
            img_crop = image[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1
        else:
            img_crop = image
            offset_x, offset_y = 0, 0

        if img_crop.size == 0:
            return []

        faces = self.app.get(img_crop)
        now = utc_now_iso()
        detections: List[Dict] = []

        for idx, face in enumerate(faces):
            fx1, fy1, fx2, fy2 = face.bbox.astype(int)
            abs_bbox = [
                int(fx1 + offset_x),
                int(fy1 + offset_y),
                int(fx2 + offset_x),
                int(fy2 + offset_y),
            ]

            person_name = "Unknown"
            confidence = 0.0
            embedding = l2_normalize(face.embedding.reshape(1, -1))

            if len(self.embeddings_db) > 0:
                sims = (self.embeddings_db @ embedding.T).flatten()
                best_idx = int(np.argmax(sims))
                best_score = float(sims[best_idx])
                if best_score >= self.confidence_threshold:
                    person_name = str(self.names_db[best_idx])
                    confidence = best_score

            detections.append(
                {
                    "face_id": idx,
                    "name": person_name,
                    "bbox": abs_bbox,
                    "confidence": confidence,
                    "embedding": embedding.flatten().tolist(),
                    "landmarks": [],
                    "timestamp": now,
                }
            )

        return detections

    def get_known_identities(self) -> List[str]:
        return sorted(set(self.names_db.tolist()))

    def release(self) -> None:
        logger.info("FaceDetector released")


_face_detector_instance: Optional[FaceDetector] = None
_face_detector_lock = threading.Lock()


def get_face_detector(
    db_path: Optional[str] = None,
    confidence_threshold: Optional[float] = None,
) -> FaceDetector:
    """Thread-safe lazy singleton accessor for FaceDetector."""
    global _face_detector_instance
    if _face_detector_instance is None:
        with _face_detector_lock:
            if _face_detector_instance is None:
                from app.core.config import settings

                _face_detector_instance = FaceDetector(
                    db_path=db_path or settings.FACE_DB_PATH,
                    confidence_threshold=(
                        confidence_threshold
                        if confidence_threshold is not None
                        else settings.FACE_CONFIDENCE
                    ),
                )
    return _face_detector_instance
