"""
DetectionPipeline — Main AI inference orchestrator.
Pipeline: YOLOv8 person detect -> Pose behavior analysis -> Per-camera IoU tracking -> ROI face presence.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from app.core.utils import decode_image, format_uptime, utc_now_iso
from app.services.behavior_analyzer import VIOLATION_ACTIONS, BehaviorAnalyzer
from app.services.face_presence import FacePresenceDetector
from app.services.person_detector import PersonDetector
from app.services.tracker import PersonTracker

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


class DetectionPipeline:
    """Coordinates person detection, pose classification, tracking, and face presence checks."""

    def __init__(
        self,
        person_detector: PersonDetector,
        behavior_analyzer: BehaviorAnalyzer,
        face_presence: FacePresenceDetector,
        iou_threshold: float = 0.3,
        max_age: int = 15,
    ) -> None:
        self.person_detector = person_detector
        self.behavior_analyzer = behavior_analyzer
        self.face_presence = face_presence
        self.iou_threshold = iou_threshold
        self.max_age = max_age

        self._trackers: Dict[str, PersonTracker] = {}
        self._tracker_locks: Dict[str, threading.Lock] = {}
        self._registry_lock = threading.Lock()

        self._started_at = time.monotonic()
        self._metrics_lock = threading.Lock()
        self._total_frames = 0
        self._total_detections = 0

        logger.info("DetectionPipeline initialized (YOLO + Pose + FacePresence + Tracker)")

    def _get_tracker_and_lock(
        self, camera_id: str
    ) -> Tuple[PersonTracker, threading.Lock]:
        with self._registry_lock:
            if camera_id not in self._trackers:
                self._trackers[camera_id] = PersonTracker(
                    camera_id=camera_id,
                    iou_threshold=self.iou_threshold,
                    max_age=self.max_age,
                )
                self._tracker_locks[camera_id] = threading.Lock()
            return self._trackers[camera_id], self._tracker_locks[camera_id]

    def process_frame(
        self, frame: np.ndarray, camera_id: str = "default"
    ) -> Dict[str, Any]:
        """Run full synchronous inference pipeline on a BGR frame."""
        now = utc_now_iso()

        # 1. YOLOv8 person detection (class 0 only)
        raw_detections = self.person_detector.detect(frame)

        # 2. Thread-safe MediaPipe pose behavior analysis per person ROI
        for det in raw_detections:
            behavior = self.behavior_analyzer.analyze(frame, det["bbox"])
            det["action"] = behavior["action"]
            det["behavior_confidence"] = behavior["confidence"]

        # 3. Per-camera IoU tracking with lock protection for concurrent calls
        tracker, lock = self._get_tracker_and_lock(camera_id)
        with lock:
            active_tracks = tracker.update(raw_detections)

        # 4. Thread-safe face presence check & violation mapping from smoothed action
        output_detections: List[Dict[str, Any]] = []
        violations: List[Dict[str, Any]] = []

        for track in active_tracks:
            face_detected = self.face_presence.has_face_in_roi(frame, track.bbox)
            violation_info = VIOLATION_ACTIONS.get(track.action)
            has_violation = violation_info is not None

            try:
                person_num = int(track.track_id.split("-")[-1])
            except (ValueError, IndexError):
                person_num = 0

            det_record: Dict[str, Any] = {
                "track_id": track.track_id,
                "person_id": person_num,
                "bbox": track.bbox,
                "confidence": round(track.confidence, 3),
                "action": track.action,
                "face_detected": face_detected,
                "behavior_confidence": round(track.behavior_confidence, 3),
                "violation_detected": has_violation,
                "violation_type": violation_info["type"] if has_violation else None,
                "violation_severity": (
                    violation_info["severity"] if has_violation else None
                ),
                "violation_description": (
                    violation_info["description"] if has_violation else None
                ),
                "timestamp": now,
            }
            output_detections.append(det_record)
            if has_violation:
                violations.append(det_record)

        with self._metrics_lock:
            self._total_frames += 1
            self._total_detections += len(output_detections)

        return {
            "camera_id": camera_id,
            "timestamp": now,
            "total_persons": len(output_detections),
            "detections": output_detections,
            "violations": violations,
        }

    def detect_from_bytes(
        self, image_bytes: bytes, camera_id: str = "unknown"
    ) -> Dict[str, Any]:
        """Decode raw image bytes and process the frame."""
        frame = decode_image(image_bytes)
        return self.process_frame(frame, camera_id=camera_id)

    async def detect_from_bytes_async(
        self, image_bytes: bytes, camera_id: str = "unknown"
    ) -> Dict[str, Any]:
        """Offload CPU-bound detection to a worker thread without blocking asyncio."""
        return await asyncio.to_thread(
            self.detect_from_bytes, image_bytes, camera_id
        )

    async def detect_batch(
        self, frames: List[Tuple[bytes, str]]
    ) -> List[Dict[str, Any]]:
        """Process a batch of (image_bytes, camera_id) concurrently across worker threads."""
        tasks = [
            self.detect_from_bytes_async(image_bytes, camera_id)
            for image_bytes, camera_id in frames
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        output: List[Dict[str, Any]] = []
        for idx, result in enumerate(results):
            if isinstance(result, Exception):
                camera_id = frames[idx][1]
                logger.error("Batch detection error for %s: %s", camera_id, result)
                output.append(
                    {
                        "detections": [],
                        "violations": [],
                        "total_persons": 0,
                        "camera_id": camera_id,
                        "error": str(result),
                        "timestamp": utc_now_iso(),
                    }
                )
            else:
                output.append(result)
        return output

    def get_metrics(self) -> Dict[str, Any]:
        """Return live runtime statistics for /api/v1/stats."""
        elapsed = time.monotonic() - self._started_at
        with self._metrics_lock:
            total_detections = self._total_detections
            total_frames = self._total_frames
        with self._registry_lock:
            active_trackers = len(self._trackers)

        return {
            "total_detections": total_detections,
            "total_frames": total_frames,
            "active_trackers": active_trackers,
            "uptime": format_uptime(elapsed),
            "uptime_seconds": round(elapsed, 2),
            "model_loaded": True,
        }

    def release(self) -> None:
        self.face_presence.release()
        self.behavior_analyzer.release()
        logger.info("DetectionPipeline resources released")


_service_instance: Optional[DetectionPipeline] = None
_service_lock = threading.Lock()


def get_detection_service() -> DetectionPipeline:
    """Thread-safe lazy singleton accessor for DetectionPipeline."""
    global _service_instance
    if _service_instance is None:
        with _service_lock:
            if _service_instance is None:
                from app.core.config import settings

                _service_instance = DetectionPipeline(
                    person_detector=PersonDetector(
                        model_path=settings.YOLO_MODEL_PATH,
                        confidence_threshold=settings.PERSON_CONFIDENCE,
                    ),
                    behavior_analyzer=BehaviorAnalyzer(
                        min_detection_confidence=settings.POSE_CONFIDENCE,
                    ),
                    face_presence=FacePresenceDetector(
                        min_detection_confidence=settings.FACE_CONFIDENCE,
                    ),
                    iou_threshold=settings.TRACKER_IOU_THRESHOLD,
                    max_age=settings.TRACKER_MAX_AGE,
                )
    return _service_instance


def release_detection_service() -> None:
    """Release singleton resources during graceful shutdown."""
    global _service_instance
    with _service_lock:
        if _service_instance is not None:
            _service_instance.release()
            _service_instance = None
