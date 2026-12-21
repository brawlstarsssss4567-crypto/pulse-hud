"""ONNX/ONNX Runtime parity tests for V6 multi-input model tracks."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from pulse_v6_motion_model import PULSEV6MotionEngineNet
from pulse_v6_rtx_model import PULSEV6NeuralRTXNet
from pulse_v6_temporal_model import PULSEV6TemporalReconstructionNet
from export_pulse_v6_tracks import export_track

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


@unittest.skipUnless(ONNX_AVAILABLE, "ONNX and ONNX Runtime test dependencies are not installed")
class PULSEV6MultiTrackOnnxTests(unittest.TestCase):
    def test_temporal_onnx_multi_input_abi_parity(self):
        torch.manual_seed(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = PULSEV6TemporalReconstructionNet(
                spatial_channels=8, spatial_depth=1, spatial_heads=2,
                spatial_window_size=4, temporal_channels=8, temporal_blocks=1,
                max_motion_pixels=16.0,
            )
            checkpoint = root / "temporal.pt"
            torch.save(model.state_dict(), checkpoint)
            report = export_track(
                "temporal_sr", checkpoint, root / "out",
                model_config={
                    "spatial_channels": 8, "spatial_depth": 1, "spatial_heads": 2,
                    "spatial_window_size": 4, "temporal_channels": 8,
                    "temporal_blocks": 1, "max_motion_pixels": 16.0,
                },
                tolerance=5e-4,
            )
            self.assertTrue(report["parity"]["passed"])
            self.assertEqual(report["model_id"], "pulse.v6.temporal")
            self.assertGreater(report["onnx_bytes"], 0)
            self.assertEqual(report["deployment_status"], "EXPERIMENTAL_UNSIGNED")
            self.assertEqual(report["quality_gate_status"], "NOT_EVALUATED")
            self.assertFalse(report["source_split"]["verified"])
            self.assertEqual(len(report["input_abi"]["names"]), 5)
            self.assertEqual(report["output_abi"]["shape"], [1, 3, 128, 128])

    def test_rtx_onnx_ten_channel_abi_parity(self):
        torch.manual_seed(2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = PULSEV6NeuralRTXNet(base_channels=8)
            checkpoint = root / "rtx.pt"
            torch.save(model.state_dict(), checkpoint)
            report = export_track(
                "rtx_denoise", checkpoint, root / "out",
                model_config={"base_channels": 8},
                tolerance=5e-4,
            )
            self.assertTrue(report["parity"]["passed"])
            self.assertEqual(report["model_id"], "pulse.v6.neural_rtx")
            self.assertGreater(report["onnx_bytes"], 0)
            self.assertEqual(report["deployment_status"], "EXPERIMENTAL_UNSIGNED")
            self.assertEqual(report["quality_gate_status"], "NOT_EVALUATED")
            self.assertFalse(report["source_split"]["verified"])
            self.assertEqual(report["input_abi"]["shapes"]["noisy_radiance_depth_normals_albedo"], [1, 10, 64, 64])
            self.assertEqual(report["output_abi"]["shape"], [1, 3, 64, 64])

    def test_motion_onnx_two_frame_abi_parity(self):
        torch.manual_seed(3)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = PULSEV6MotionEngineNet(channels=8, blocks=1, max_motion_pixels=8.0)
            checkpoint = root / "motion.pt"
            torch.save(model.state_dict(), checkpoint)
            report = export_track(
                "frame_generation", checkpoint, root / "out",
                model_config={"channels": 8, "blocks": 1, "max_motion_pixels": 8.0},
                tolerance=5e-4,
            )
            self.assertTrue(report["parity"]["passed"])
            self.assertEqual(report["model_id"], "pulse.v6.motion")
            self.assertGreater(report["onnx_bytes"], 0)
            self.assertEqual(report["deployment_status"], "EXPERIMENTAL_UNSIGNED")
            self.assertEqual(report["quality_gate_status"], "NOT_EVALUATED")
            self.assertFalse(report["source_split"]["verified"])
            self.assertEqual(report["input_abi"]["shapes"]["frame0_rgb"], [1, 3, 128, 128])
            self.assertEqual(report["output_abi"]["shape"], [1, 3, 128, 128])


if __name__ == "__main__":
    unittest.main()
