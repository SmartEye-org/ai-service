"""Unit tests for pose-based behavior classification and proto enum mapping."""
from dataclasses import dataclass
from typing import Dict
import unittest

from app.services.behavior_analyzer import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    VIOLATION_ACTIONS,
    BehaviorAnalyzer,
    action_to_behavior_type,
)


@dataclass
class _Landmark:
    x: float = 0.5
    y: float = 0.5
    visibility: float = 0.9


def _make_landmarks(overrides: Dict[int, _Landmark]):
    landmarks = [_Landmark() for _ in range(33)]
    for idx, lm in overrides.items():
        landmarks[idx] = lm
    return landmarks


class TestBehaviorAnalyzer(unittest.TestCase):
    def setUp(self) -> None:
        self.analyzer = BehaviorAnalyzer(min_detection_confidence=0.4)

    def test_classifies_lying_when_nose_near_hip_y(self) -> None:
        lms = _make_landmarks(
            {
                NOSE: _Landmark(y=0.50),
                LEFT_HIP: _Landmark(y=0.55),
                RIGHT_HIP: _Landmark(y=0.55),
            }
        )
        self.assertEqual(self.analyzer._classify_action(lms), "lying")

    def test_classifies_running_with_high_ankle_separation(self) -> None:
        lms = _make_landmarks(
            {
                NOSE: _Landmark(y=0.10),
                LEFT_SHOULDER: _Landmark(y=0.25),
                RIGHT_SHOULDER: _Landmark(y=0.25),
                LEFT_HIP: _Landmark(y=0.48),
                RIGHT_HIP: _Landmark(y=0.48),
                LEFT_KNEE: _Landmark(y=0.65),
                RIGHT_KNEE: _Landmark(y=0.65),
                LEFT_ANKLE: _Landmark(y=0.95),
                RIGHT_ANKLE: _Landmark(y=0.70),
            }
        )
        self.assertEqual(self.analyzer._classify_action(lms), "running")

    def test_classifies_standing(self) -> None:
        lms = _make_landmarks(
            {
                NOSE: _Landmark(y=0.10),
                LEFT_SHOULDER: _Landmark(y=0.25),
                RIGHT_SHOULDER: _Landmark(y=0.25),
                LEFT_HIP: _Landmark(y=0.50),
                RIGHT_HIP: _Landmark(y=0.50),
                LEFT_KNEE: _Landmark(y=0.75),
                RIGHT_KNEE: _Landmark(y=0.75),
                LEFT_ANKLE: _Landmark(y=0.95),
                RIGHT_ANKLE: _Landmark(y=0.94),
            }
        )
        self.assertEqual(self.analyzer._classify_action(lms), "standing")

    def test_returns_unknown_when_hips_not_visible(self) -> None:
        lms = _make_landmarks(
            {
                LEFT_HIP: _Landmark(visibility=0.1),
                RIGHT_HIP: _Landmark(visibility=0.1),
            }
        )
        self.assertEqual(self.analyzer._classify_action(lms), "unknown")

    def test_proto_enum_mapping_and_violations(self) -> None:
        self.assertEqual(action_to_behavior_type("standing"), 1)
        self.assertEqual(action_to_behavior_type("running"), 4)
        self.assertEqual(action_to_behavior_type("lying"), 5)
        self.assertEqual(action_to_behavior_type("unrecognized"), 0)
        self.assertIn("lying", VIOLATION_ACTIONS)
        self.assertIn("running", VIOLATION_ACTIONS)


if __name__ == "__main__":
    unittest.main()
