"""Unit tests for IoU multi-person tracker and action smoothing."""
import unittest

from app.services.tracker import PersonTracker, compute_iou


class TestTracker(unittest.TestCase):
    def test_compute_iou_cases(self) -> None:
        self.assertAlmostEqual(compute_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0, places=4)
        self.assertEqual(compute_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertEqual(compute_iou([10, 10, 5, 5], [0, 0, 10, 10]), 0.0)
        self.assertGreater(compute_iou([0, 0, 10, 10], [5, 0, 15, 10]), 0.3)

    def test_stable_track_id_and_action_smoothing(self) -> None:
        tracker = PersonTracker(camera_id="cam-1", iou_threshold=0.3, max_age=2)

        # Frame 1: single frame should not falsely confirm a violation yet
        t1 = tracker.update([{"bbox": [10, 10, 100, 200], "confidence": 0.9, "action": "lying", "behavior_confidence": 0.85}])
        self.assertEqual(len(t1), 1)
        track_id = t1[0].track_id
        self.assertEqual(t1[0].action, "unknown")

        # Frame 2: second consecutive "lying" confirms action
        t2 = tracker.update([{"bbox": [12, 10, 102, 200], "confidence": 0.92, "action": "lying", "behavior_confidence": 0.88}])
        self.assertEqual(len(t2), 1)
        self.assertEqual(t2[0].track_id, track_id)
        self.assertEqual(t2[0].action, "lying")
        self.assertAlmostEqual(t2[0].behavior_confidence, 0.88, places=3)

    def test_non_violation_action_reported_on_frame_1(self) -> None:
        tracker = PersonTracker(camera_id="cam-2", iou_threshold=0.3, max_age=2)
        t1 = tracker.update(
            [{"bbox": [10, 10, 100, 200], "confidence": 0.9, "action": "standing"}]
        )
        self.assertEqual(t1[0].action, "standing")

    def test_stale_track_eviction(self) -> None:
        tracker = PersonTracker(camera_id="cam-1", max_age=1)
        tracker.update([{"bbox": [0, 0, 50, 50], "confidence": 0.9, "action": "standing"}])
        self.assertEqual(len(tracker.get_all_tracks()), 1)

        tracker.update([])
        self.assertEqual(len(tracker.get_all_tracks()), 1)

        tracker.update([])
        self.assertEqual(len(tracker.get_all_tracks()), 0)


if __name__ == "__main__":
    unittest.main()
