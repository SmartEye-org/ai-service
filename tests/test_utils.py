"""Unit tests for shared core utilities."""
import importlib.util
import unittest

from app.core.utils import (
    ARCFACE_EMBEDDING_DIM,
    clamp_bbox,
    format_uptime,
    l2_normalize,
    utc_now_iso,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class TestCoreUtils(unittest.TestCase):
    def test_arcface_embedding_dim_is_512(self) -> None:
        self.assertEqual(ARCFACE_EMBEDDING_DIM, 512)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed in host Python")
    def test_l2_normalize_unit_vector(self) -> None:
        import numpy as np

        vec = np.array([3.0, 4.0], dtype=np.float32)
        normed = l2_normalize(vec)
        self.assertAlmostEqual(float(np.linalg.norm(normed)), 1.0, places=5)
        self.assertAlmostEqual(float(normed[0]), 0.6, places=5)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed in host Python")
    def test_l2_normalize_matrix_and_zero_guard(self) -> None:
        import numpy as np

        mat = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        normed = l2_normalize(mat)
        self.assertEqual(normed.shape, (2, 2))
        self.assertAlmostEqual(float(np.linalg.norm(normed[0])), 0.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(normed[1])), 1.0, places=5)

    def test_clamp_bbox(self) -> None:
        self.assertEqual(clamp_bbox([-10, -5, 700, 500], 640, 480), (0, 0, 640, 480))
        self.assertEqual(clamp_bbox([10, 20, 100, 200], 640, 480), (10, 20, 100, 200))

    def test_format_uptime(self) -> None:
        self.assertEqual(format_uptime(45), "45s")
        self.assertEqual(format_uptime(125), "2m 5s")
        self.assertEqual(format_uptime(3665), "1h 1m 5s")
        self.assertEqual(format_uptime(-5), "0s")

    def test_utc_now_iso_contains_timezone(self) -> None:
        ts = utc_now_iso()
        self.assertTrue(ts.endswith("+00:00") or ts.endswith("Z"))


if __name__ == "__main__":
    unittest.main()
