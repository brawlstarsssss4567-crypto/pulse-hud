from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

try:
    import onnx
    import onnxruntime as ort
except ImportError:
    onnx = None
    ort = None

from astra_spatial_model import PULSEAstraSpatialReconstructionNet
from model import PULSEReconstructionNet


@unittest.skipIf(onnx is None or ort is None, "ONNX and ONNX Runtime export dependencies are not installed")
class PULSEOnnxExportParityTests(unittest.TestCase):
    def assert_model_onnx_parity(self, model: torch.nn.Module) -> None:
        model = model.cpu().eval()
        example = torch.rand(1, 3, 64, 64, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.onnx"
            torch.onnx.export(
                model,
                example,
                str(path),
                opset_version=17,
                input_names=["lr_rgb"],
                output_names=["sr_rgb"],
                do_constant_folding=True,
            )
            graph = onnx.load(str(path))
            onnx.checker.check_model(graph)
            with torch.inference_mode():
                expected = model(example).cpu().numpy()
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            actual = session.run(["sr_rgb"], {"lr_rgb": example.numpy()})[0]
            self.assertEqual(actual.shape, (1, 3, 128, 128))
            self.assertTrue(np.isfinite(actual).all())
            self.assertLessEqual(float(np.max(np.abs(expected - actual))), 1e-4)

    def test_v4_onnx_parity_remains_compatible(self):
        self.assert_model_onnx_parity(
            PULSEReconstructionNet(channels=8, blocks=4, growth_channels=4)
        )

    def test_v5_astra_onnx_parity_uses_android_x2_tensor_shape(self):
        self.assert_model_onnx_parity(
            PULSEAstraSpatialReconstructionNet(
                channels=8, groups=2, blocks_per_group=1, growth_channels=4
            )
        )


if __name__ == "__main__":
    unittest.main()
