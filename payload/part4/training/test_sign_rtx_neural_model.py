from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
except ImportError:
    hashes = serialization = ec = None

MODULE_PATH = Path(__file__).with_name("sign_rtx_neural_model.py")
SPEC = importlib.util.spec_from_file_location("sign_rtx_neural_model", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RTXResearchSignerTests(unittest.TestCase):
    def valid_manifest(self, model: Path) -> dict:
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        return {
            "status": "RESEARCH_PACKAGE_READY",
            "modelId": "pulse.rtx.neural_denoiser",
            "version": "0.1.0",
            "fileName": "model.onnx",
            "inputAbi": "PULSE_RTX_NEURAL_DENOISE_64X64_10CH",
            "inputName": "noisy_rgb_depth_normal_albedo",
            "outputName": "clean_linear_rgb",
            "inputChannels": 10,
            "tileWidth": 64,
            "tileHeight": 64,
            "outputChannels": 3,
            "precision": "fp32",
            "packageEligible": True,
            "productionEligible": False,
            "qualityGate": "RESEARCH_QUALITY_PASS",
            "trainingTilesUsed": 1_000_000,
            "trainingEpochs": 20,
            "independentTestScenes": 100,
            "sha256": digest,
            "onnxSha256": digest,
            "datasetAuditSha256": "a" * 64,
            "testManifestSha256": "b" * 64,
            "modelBytes": model.stat().st_size,
            "onnxRuntimeParityMaxAbsError": 1e-6,
            "psnrGainOverNoisyDb": 0.08,
            "meanSsimGain": 0.001,
        }

    def test_signing_requires_scale_and_independent_quality_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "model.onnx"
            model.write_bytes(b"synthetic ONNX fixture")
            manifest = self.valid_manifest(model)
            MODULE.validate_package(manifest, model)
            manifest["independentTestScenes"] = 99
            with self.assertRaisesRegex(ValueError, "independent test scenes"):
                MODULE.validate_package(manifest, model)
            manifest["independentTestScenes"] = 100
            manifest["productionEligible"] = True
            with self.assertRaisesRegex(ValueError, "non-production"):
                MODULE.validate_package(manifest, model)

    @unittest.skipIf(ec is None, "cryptography is installed in model-training workflows")
    def test_owner_key_signs_manifest_and_emits_distinct_android_key(self):
        with tempfile.TemporaryDirectory(prefix="pulse-rtx-sign-") as temp:
            root = Path(temp)
            package = root / "rtx-neural"
            package.mkdir()
            model = package / "model.onnx"
            model.write_bytes(b"synthetic ONNX fixture for RTX signer")
            manifest_path = package / "manifest.json"
            manifest_path.write_text(json.dumps(self.valid_manifest(model)), encoding="utf-8")
            key_path = root / "owner-rtx-key.pem"
            result = MODULE.sign_package(package, key_path, generate_key=True)
            self.assertEqual(result["status"], "SIGNED_RESEARCH_PACKAGE")
            self.assertTrue(key_path.is_file())
            self.assertTrue((package / "manifest.sig").is_file())
            public_path = package / "keys" / "pulse-rtx-neural-public.der"
            self.assertTrue(public_path.is_file())
            public_key = serialization.load_der_public_key(public_path.read_bytes())
            serialized = manifest_path.read_bytes()
            public_key.verify(
                base64.b64decode((package / "manifest.sig").read_text(encoding="ascii")),
                serialized,
                ec.ECDSA(hashes.SHA256()),
            )
            signed = json.loads(serialized)
            self.assertEqual(signed["signingPublicKeySha256"], result["public_key_sha256"])
            self.assertFalse(signed["productionEligible"])


if __name__ == "__main__":
    unittest.main()
