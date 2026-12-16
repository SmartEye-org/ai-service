"""Thread-safe MediaPipe FaceDetection wrapper for fast person-ROI face presence checks."""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any, List

from app.core.utils import clamp_bbox

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


class FacePresenceDetector:
    """
    Checks whether a face is visible inside a person bounding box.
    Uses thread-local MediaPipe FaceDetection instances because MediaPipe graphs
    are not safe to share concurrently across threads.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        model_selection: int = 0,
    ) -> None:
        self.min_detection_confidence = min_detection_confidence
        self.model_selection = model_selection
        self._local = threading.local()
        self._instances_lock = threading.Lock()
        self._instances: List[Any] = []

    def _get_detector(self) -> Any:
        detector = getattr(self._local, "detector", None)
        if detector is None:
            import mediapipe as mp

            detector = mp.solutions.face_detection.FaceDetection(
                model_selection=self.model_selection,
                min_detection_confidence=self.min_detection_confidence,
            )
            self._local.detector = detector
            with self._instances_lock:
                self._instances.append(detector)
        return detector

    def has_face_in_roi(self, frame: np.ndarray, bbox: List[int]) -> bool:
        """Return True if at least one face is detected inside the clamped person ROI."""
        import cv2

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = clamp_bbox(bbox, w, h)
        if x2 <= x1 or y2 <= y1:
            return False

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return False

        rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        result = self._get_detector().process(rgb_roi)
        return bool(result.detections)

    def release(self) -> None:
        """Close all thread-local MediaPipe FaceDetection graphs."""
        with self._instances_lock:
            for detector in self._instances:
                try:
                    detector.close()
                except Exception as exc:
                    logger.warning("Error closing FaceDetection instance: %s", exc)
            self._instances.clear()
