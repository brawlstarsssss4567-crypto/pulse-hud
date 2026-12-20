from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name("prepare_astra_temporal_video.py")
SPEC = importlib.util.spec_from_file_location("prepare_astra_temporal_video", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TemporalVideoPreparationTests(unittest.TestCase):
    def test_zero_motion_has_full_confidence(self) -> None:
        backward = np.zeros((8, 9, 2), dtype=np.float32)
        forward = np.zeros_like(backward)
        confidence = MODULE.consistency_confidence(backward, forward)
        self.assertEqual(confidence.shape, (8, 9))
        self.assertTrue(np.isfinite(confidence).all())
        self.assertTrue(np.allclose(confidence, 1.0, atol=1e-6))

    def test_out_of_bounds_motion_is_rejected(self) -> None:
        backward = np.zeros((8, 9, 2), dtype=np.float32)
        backward[..., 0] = 100.0
        forward = np.zeros_like(backward)
        confidence = MODULE.consistency_confidence(backward, forward)
        self.assertTrue(np.all(confidence == 0.0))

    def test_confidence_is_bounded(self) -> None:
        backward = np.zeros((8, 9, 2), dtype=np.float32)
        forward = np.zeros_like(backward)
        backward[3, 3, 0] = 0.75
        confidence = MODULE.consistency_confidence(backward, forward)
        self.assertGreaterEqual(float(confidence.min()), 0.0)
        self.assertLessEqual(float(confidence.max()), 1.0)

    def test_unlicensed_training_source_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "explicitly training-"):
            MODULE.build_source(
                Path("missing.mp4"), Path("unused"), source_id="test-source",
                split="train", source_url="https://example.org/source",
                title="test", license_name="CC0",
                license_url="https://example.org/license", attribution="creator",
                training_allowed=False, commercial_use_allowed=True,
                frame_stride=1, max_pairs=0, flow_levels=3, flow_winsize=21,
                flow_iterations=3,
            )

    def test_source_id_rejects_path_traversal(self) -> None:
        with self.assertRaisesRegex(ValueError, "source_id"):
            MODULE.build_source(
                Path("missing.mp4"), Path("unused"), source_id="../escape",
                split="train", source_url="https://example.org/source",
                title="test", license_name="CC0",
                license_url="https://example.org/license", attribution="creator",
                training_allowed=True, commercial_use_allowed=True,
                frame_stride=1, max_pairs=0, flow_levels=3, flow_winsize=21,
                flow_iterations=3,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
