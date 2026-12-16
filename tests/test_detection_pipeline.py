"""Unit tests for DetectionPipeline orchestration, metrics, and concurrency safety."""
from concurrent.futures import ThreadPoolExecutor
import unittest

from app.services.detection_pipeline import DetectionPipeline


class _StubPersonDetector:
    def detect(self, frame):
        del frame
        return [{"person_id": 0, "bbox": [10, 10, 110, 210], "confidence": 0.91}]


class _StubBehaviorAnalyzer:
    def analyze(self, frame, bbox):
        del frame, bbox
        return {"action": "lying", "confidence": 0.77, "violation": True}

    def release(self) -> None:
        pass


class _StubFacePresence:
    def has_face_in_roi(self, frame, bbox) -> bool:
        del frame, bbox
        return True

    def release(self) -> None:
        pass


class TestDetectionPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = DetectionPipeline(
            person_detector=_StubPersonDetector(),
            behavior_analyzer=_StubBehaviorAnalyzer(),
            face_presence=_StubFacePresence(),
        )
        self.dummy_frame = object()

    def test_preserves_behavior_confidence_and_triggers_violation_after_confirmation(
        self,
    ) -> None:
        r1 = self.pipeline.process_frame(self.dummy_frame, camera_id="cam-01")
        self.assertEqual(r1["total_persons"], 1)
        self.assertEqual(r1["detections"][0]["behavior_confidence"], 0.77)
        self.assertEqual(r1["detections"][0]["confidence"], 0.91)
        self.assertFalse(r1["detections"][0]["violation_detected"])
        self.assertEqual(len(r1["violations"]), 0)

        r2 = self.pipeline.process_frame(self.dummy_frame, camera_id="cam-01")
        self.assertTrue(r2["detections"][0]["violation_detected"])
        self.assertEqual(r2["detections"][0]["violation_type"], "lying")
        self.assertEqual(len(r2["violations"]), 1)

        metrics = self.pipeline.get_metrics()
        self.assertEqual(metrics["total_frames"], 2)
        self.assertEqual(metrics["total_detections"], 2)
        self.assertEqual(metrics["active_trackers"], 1)

    def test_concurrent_multi_camera_processing(self) -> None:
        def _worker(cam_idx: int):
            return self.pipeline.process_frame(
                self.dummy_frame, camera_id=f"cam-{cam_idx}"
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, range(8)))

        self.assertEqual(len(results), 8)
        self.assertEqual(self.pipeline.get_metrics()["active_trackers"], 8)


if __name__ == "__main__":
    unittest.main()
