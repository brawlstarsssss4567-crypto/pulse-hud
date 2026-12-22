"""Tests for real-video Temporal/Motion dataset preparation contracts."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from prepare_v6_temporal_video_dataset import (
    compute_backward_motion,
    validate_source_manifest,
)


def source(source_id: str, split: str) -> dict[str, object]:
    return {
        "id": source_id,
        "file": f"{source_id}.mp4",
        "title": f"Open movie {source_id}",
        "split": split,
        "source_url": "https://example.org/source",
        "download_url": "https://example.org/video.mp4",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "Example Studio",
        "training_allowed": True,
        "commercial_use_allowed": True,
    }


class V6TemporalVideoDatasetTests(unittest.TestCase):
    def test_manifest_requires_all_three_whole_source_splits(self):
        manifest = {
            "sources": [
                source("training-a", "train"),
                source("validation-a", "validation"),
                source("test-a", "test"),
            ]
        }
        loaded = validate_source_manifest(manifest)
        self.assertEqual(len(loaded), 3)

    def test_manifest_rejects_missing_training_rights(self):
        item = source("training-a", "train")
        item["training_allowed"] = False
        with self.assertRaises(ValueError):
            validate_source_manifest({
                "sources": [
                    item,
                    source("validation-a", "validation"),
                    source("test-a", "test"),
                ]
            })

    def test_manifest_rejects_split_with_no_source(self):
        with self.assertRaises(ValueError):
            validate_source_manifest({
                "sources": [
                    source("training-a", "train"),
                    source("validation-a", "validation"),
                ]
            })

    def test_flow_and_confidence_keep_the_temporal_tensor_abi(self):
        height, width = 96, 128
        previous = np.zeros((height, width, 3), dtype=np.uint8)
        previous[24:68, 32:80] = (220, 180, 90)
        current = np.zeros_like(previous)
        current[24:68, 38:86] = (220, 180, 90)

        flow, confidence = compute_backward_motion(previous, current)

        self.assertEqual(flow.shape, (2, height, width))
        self.assertEqual(confidence.shape, (1, height, width))
        self.assertEqual(flow.dtype, np.float32)
        self.assertEqual(confidence.dtype, np.float32)
        self.assertTrue(np.isfinite(flow).all())
        self.assertTrue(np.isfinite(confidence).all())
        self.assertGreaterEqual(float(confidence.min()), 0.0)
        self.assertLessEqual(float(confidence.max()), 1.0)

    def test_motion_inputs_with_mismatched_shapes_are_rejected(self):
        previous = np.zeros((64, 64, 3), dtype=np.uint8)
        current = np.zeros((64, 63, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            compute_backward_motion(previous, current)


if __name__ == "__main__":
    unittest.main()
