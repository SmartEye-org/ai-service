"""YOLOv8 person detection wrapper (class 0 — person only)."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List

from app.core.utils import patch_torch_load, utc_now_iso

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


class PersonDetector:
    """Detect persons in BGR frames using YOLOv8."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        confidence_threshold: float = 0.5,
    ) -> None:
        patch_torch_load()
        import torch
        from ultralytics import YOLO

        self.confidence_threshold = confidence_threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(
            "Loading YOLO model from %s (device=%s, conf=%.2f)",
            model_path,
            self.device,
            confidence_threshold,
        )
        self.model = YOLO(model_path)
        self._torch = torch
        logger.info("PersonDetector ready")

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """Run YOLOv8 inference filtering exclusively for class 0 (person)."""
        with self._torch.no_grad():
            results = self.model.predict(
                frame,
                classes=[0],
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )

        now = utc_now_iso()
        detections: List[Dict] = []

        for result in results:
            if result.boxes is None:
                continue
            for idx, box in enumerate(result.boxes):
                conf = float(box.conf[0])
                if conf < self.confidence_threshold:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append(
                    {
                        "person_id": idx,
                        "bbox": [x1, y1, x2, y2],
                        "confidence": conf,
                        "timestamp": now,
                    }
                )

        return detections
