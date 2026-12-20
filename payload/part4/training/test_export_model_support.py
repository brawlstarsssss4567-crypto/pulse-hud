from __future__ import annotations

import sys
import unittest
from pathlib import Path

V6_ROOT = Path(__file__).resolve().parents[1] / "v6"
if str(V6_ROOT) not in sys.path:
    sys.path.insert(0, str(V6_ROOT))

from pulse_v6_spatial_model import PULSEV6SpatialNet
from astra_spatial_model import PULSEAstraSpatialReconstructionNet
from export_model_support import (
    V4_ARCHITECTURE,
    V5_ARCHITECTURE,
    V6_ARCHITECTURE,
    build_export_model,
)
from model import PULSEReconstructionNet


class ExportModelSupportTests(unittest.TestCase):
    def test_builds_v4_model_from_legacy_training_metrics(self):
        model, name, version = build_export_model({
            "architecture": V4_ARCHITECTURE,
            "model_architecture_version": 4,
        })
        self.assertIsInstance(model, PULSEReconstructionNet)
        self.assertEqual(name, V4_ARCHITECTURE)
        self.assertEqual(version, 4)

    def test_builds_v5_model_from_recorded_architecture_config(self):
        config = {
            "channels": 16,
            "groups": 2,
            "blocks_per_group": 1,
            "growth_channels": 8,
        }
        model, name, version = build_export_model({
            "architecture": V5_ARCHITECTURE,
            "model_architecture_version": 5,
            "architecture_config": config,
        })
        self.assertIsInstance(model, PULSEAstraSpatialReconstructionNet)
        self.assertEqual(model.architecture_config, config)
        self.assertEqual(name, V5_ARCHITECTURE)
        self.assertEqual(version, 5)

    def test_builds_v6_model_from_exact_recorded_architecture_config(self):
        config = {"channels": 8, "depth": 2, "heads": 2, "window_size": 4}
        model, name, version = build_export_model({
            "architecture": V6_ARCHITECTURE,
            "model_architecture_version": 6,
            "architecture_config": config,
        })
        self.assertIsInstance(model, PULSEV6SpatialNet)
        self.assertEqual(model.architecture_config, config)
        self.assertEqual(name, V6_ARCHITECTURE)
        self.assertEqual(version, 6)

    def test_rejects_v6_metrics_without_architecture_config(self):
        with self.assertRaisesRegex(ValueError, "missing architecture_config"):
            build_export_model({
                "architecture": V6_ARCHITECTURE,
                "model_architecture_version": 6,
            })

    def test_rejects_invalid_v6_architecture_config(self):
        with self.assertRaisesRegex(ValueError, "missing or invalid"):
            build_export_model({
                "architecture": V6_ARCHITECTURE,
                "model_architecture_version": 6,
                "architecture_config": {"channels": 8, "depth": 2, "heads": 2},
            })

    def test_rejects_v6_metrics_with_wrong_architecture_version(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model architecture"):
            build_export_model({
                "architecture": V6_ARCHITECTURE,
                "model_architecture_version": 5,
                "architecture_config": {"channels": 8, "depth": 2, "heads": 2, "window_size": 4},
            })

    def test_rejects_v5_metrics_without_architecture_config(self):
        with self.assertRaisesRegex(ValueError, "missing architecture_config"):
            build_export_model({
                "architecture": V5_ARCHITECTURE,
                "model_architecture_version": 5,
            })

    def test_rejects_wrong_architecture_version(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model architecture"):
            build_export_model({
                "architecture": V5_ARCHITECTURE,
                "model_architecture_version": 4,
                "architecture_config": {
                    "channels": 8,
                    "groups": 2,
                    "blocks_per_group": 1,
                    "growth_channels": 4,
                },
            })

    def test_rejects_invalid_v5_configuration(self):
        with self.assertRaisesRegex(ValueError, "missing or invalid"):
            build_export_model({
                "architecture": V5_ARCHITECTURE,
                "model_architecture_version": 5,
                "architecture_config": {
                    "channels": 8,
                    "groups": 2,
                    "blocks_per_group": 1,
                },
            })


if __name__ == "__main__":
    unittest.main()
