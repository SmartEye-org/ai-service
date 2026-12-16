"""
BehaviorAnalyzer — Thread-safe MediaPipe Pose-based behavior classification.

Actions detected:
- standing : person is upright, minimal leg movement
- walking  : legs alternating at moderate stride
- running  : legs alternating rapidly / high stride
- sitting  : hips low, knees near ankles
- lying    : body nearly horizontal
- unknown  : pose not visible or low confidence
"""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any, Dict, List

from app.core.utils import clamp_bbox

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

# MediaPipe Pose landmark indices
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

# Violation rules — actions that trigger security/safety alerts
VIOLATION_ACTIONS: Dict[str, Dict[str, str]] = {
    "lying": {
        "type": "lying",
        "severity": "high",
        "description": "Person detected lying on ground",
    },
    "running": {
        "type": "running",
        "severity": "medium",
        "description": "Person running in restricted area",
    },
}

ACTION_TO_BEHAVIOR_TYPE: Dict[str, int] = {
    "unknown": 0,
    "standing": 1,
    "sitting": 2,
    "walking": 3,
    "running": 4,
    "lying": 5,
    "fighting": 6,
    "crowding": 7,
}


def action_to_behavior_type(action: str) -> int:
    """Map action string to BehaviorType protobuf enum integer value."""
    return ACTION_TO_BEHAVIOR_TYPE.get(action.lower(), 0)


class BehaviorAnalyzer:
    """
    Analyzes human pose within a person bounding box to classify behavior.
    Uses thread-local MediaPipe Pose Lite instances for safe concurrent inference.
    """

    def __init__(self, min_detection_confidence: float = 0.4) -> None:
        self.min_detection_confidence = min_detection_confidence
        self._local = threading.local()
        self._instances_lock = threading.Lock()
        self._instances: List[Any] = []
        logger.info(
            "BehaviorAnalyzer configured with MediaPipe Pose Lite (conf=%.2f)",
            min_detection_confidence,
        )

    def _get_pose(self) -> Any:
        pose = getattr(self._local, "pose", None)
        if pose is None:
            import mediapipe as mp

            pose = mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=0,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=0.5,
            )
            self._local.pose = pose
            with self._instances_lock:
                self._instances.append(pose)
        return pose

    def analyze(self, frame: np.ndarray, bbox: List[int]) -> Dict[str, Any]:
        """Analyze behavior for a single person ROI in BGR frame."""
        import cv2

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = clamp_bbox(bbox, w, h)
        if x2 <= x1 or y2 <= y1:
            return self._unknown_result()

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return self._unknown_result()

        rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        results = self._get_pose().process(rgb_roi)
        if not results.pose_landmarks:
            return self._unknown_result()

        landmarks = results.pose_landmarks.landmark
        action = self._classify_action(landmarks)

        violation_info = VIOLATION_ACTIONS.get(action)
        has_violation = violation_info is not None

        return {
            "action": action,
            "confidence": float(landmarks[NOSE].visibility),
            "violation": has_violation,
            "violation_type": violation_info["type"] if has_violation else None,
            "violation_severity": (
                violation_info["severity"] if has_violation else None
            ),
            "violation_description": (
                violation_info["description"] if has_violation else None
            ),
            "keypoints": self._extract_keypoints(landmarks),
        }

    def _classify_action(self, landmarks: Any) -> str:
        """Classify action from normalized pose landmarks (0-1 coordinates)."""
        try:
            nose = landmarks[NOSE]
            l_hip = landmarks[LEFT_HIP]
            r_hip = landmarks[RIGHT_HIP]
            l_knee = landmarks[LEFT_KNEE]
            r_knee = landmarks[RIGHT_KNEE]
            l_ankle = landmarks[LEFT_ANKLE]
            r_ankle = landmarks[RIGHT_ANKLE]
            l_shoulder = landmarks[LEFT_SHOULDER]
            r_shoulder = landmarks[RIGHT_SHOULDER]

            if l_hip.visibility < 0.3 or r_hip.visibility < 0.3:
                return "unknown"

            hip_y = (l_hip.y + r_hip.y) / 2
            knee_y = (l_knee.y + r_knee.y) / 2
            ankle_y = (l_ankle.y + r_ankle.y) / 2
            shoulder_y = (l_shoulder.y + r_shoulder.y) / 2
            nose_y = nose.y

            # Lying: body nearly horizontal (nose and hips aligned vertically)
            if abs(nose_y - hip_y) < 0.18:
                return "lying"

            # Sitting: hips low, knees near ankle height
            if hip_y > 0.55 and (knee_y - ankle_y) < 0.18:
                return "sitting"

            # Running: high ankle vertical separation and raised upper body
            ankle_diff = abs(l_ankle.y - r_ankle.y)
            if ankle_diff > 0.18 and shoulder_y < 0.45:
                return "running"

            # Walking: moderate alternating stride
            if ankle_diff > 0.10:
                return "walking"

            # Standing: upright posture
            if hip_y < 0.65:
                return "standing"

            return "unknown"
        except (IndexError, AttributeError):
            return "unknown"

    def _extract_keypoints(self, landmarks: Any) -> Dict[str, Dict[str, float]]:
        key_indices = {
            "nose": NOSE,
            "left_shoulder": LEFT_SHOULDER,
            "right_shoulder": RIGHT_SHOULDER,
            "left_hip": LEFT_HIP,
            "right_hip": RIGHT_HIP,
            "left_knee": LEFT_KNEE,
            "right_knee": RIGHT_KNEE,
            "left_ankle": LEFT_ANKLE,
            "right_ankle": RIGHT_ANKLE,
        }
        return {
            name: {
                "x": round(float(landmarks[idx].x), 3),
                "y": round(float(landmarks[idx].y), 3),
                "visibility": round(float(landmarks[idx].visibility), 3),
            }
            for name, idx in key_indices.items()
        }

    @staticmethod
    def _unknown_result() -> Dict[str, Any]:
        return {
            "action": "unknown",
            "confidence": 0.0,
            "violation": False,
            "violation_type": None,
            "violation_severity": None,
            "violation_description": None,
            "keypoints": None,
        }

    def release(self) -> None:
        """Close all thread-local MediaPipe Pose instances."""
        with self._instances_lock:
            for pose in self._instances:
                try:
                    pose.close()
                except Exception as exc:
                    logger.warning("Error closing Pose instance: %s", exc)
            self._instances.clear()
