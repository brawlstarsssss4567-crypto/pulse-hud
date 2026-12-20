from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HAS_CRYPTOGRAPHY = importlib.util.find_spec("cryptography") is not None
ROOT = Path(__file__).resolve().parents[3]
SIGNER = Path(__file__).with_name("sign_model.py")


@unittest.skipUnless(HAS_CRYPTOGRAPHY, "cryptography is installed in the model-training workflow")
class SignModelPackageTests(unittest.TestCase):
    def test_owner_key_signs_a_verified_streaming_corpus_package(self):
        with tempfile.TemporaryDirectory(prefix="pulse-stream-sign-test-") as directory:
            root = Path(directory)
            model_dir = root / "model"
            model_dir.mkdir()
            model = model_dir / "model.onnx"
            model.write_bytes(b"synthetic ONNX fixture for streaming package-signing test")
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            manifest = {
                "qualityGate": "PASS",
                "trainingImagesUsed": 1_000_000,
                "trainingFilesUsed": 1_000_000,
                "trainingIndexedTilesUsed": 1_000_000,
                "trainingSampleUnit": "SOURCE_IMAGE_RANDOM_PATCH",
                "trainingDataLicenseAudit": {"CC0-1.0": 1_000_000},
                "trainingSourceSplitVerified": True,
                "trainingCorpusFingerprint": "c" * 64,
                "datasetAuditSha256": "b" * 64,
                "trainingEpochs": 20,
                "benchmarkImages": 136,
                "benchmarkInferenceAbi": "PULSE_ANDROID_X2_TILE_64X64",
                "benchmarkTileSize": 64,
                "benchmarkDataset": "Phips/lucid-val-512 CC0-1.0; 136 held-out images.",
                "benchmarkGainDb": 0.05,
                "benchmarkSsimGain": 0.0,
                "sha256": digest,
                "modelBytes": model.stat().st_size,
            }
            manifest_path = model_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
            private_key = root / "owner-key.pem"
            result = subprocess.run(
                [sys.executable, str(SIGNER), "--model-dir", str(model_dir),
                 "--private-key", str(private_key), "--generate-key"],
                check=True, capture_output=True, text=True,
            )
            self.assertTrue((model_dir / "manifest.sig").is_file(), result.stdout)
            self.assertTrue((model_dir / "keys" / "pulse-reconstruction-public.der").is_file(), result.stdout)

    def test_owner_key_signs_manifest_and_emits_android_der_public_key(self):
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        with tempfile.TemporaryDirectory(prefix="pulse-sign-test-") as directory:
            root = Path(directory)
            model_dir = root / "model"
            model_dir.mkdir()
            model = model_dir / "model.onnx"
            model.write_bytes(b"synthetic ONNX fixture for package-signing test")
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            manifest = {
                "qualityGate": "PASS",
                "trainingImagesUsed": 1_000_000,
                "trainingSampleUnit": "LUCID_TILE",
                "trainingFilesUsed": 1_000_000,
                "trainingIndexedTilesUsed": 1_000_000,
                "datasetAuditSha256": "b" * 64,
                "trainingEpochs": 20,
                "benchmarkImages": 136,
                "benchmarkInferenceAbi": "PULSE_ANDROID_X2_TILE_64X64",
                "benchmarkTileSize": 64,
                "benchmarkDataset": "Phips/lucid-val-512 CC0-1.0; 136 held-out images.",
                "benchmarkGainDb": 0.05,
                "benchmarkSsimGain": 0.0,
                "sha256": digest,
                "modelBytes": model.stat().st_size,
            }
            manifest_path = model_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
            private_key = root / "owner-key.pem"

            result = subprocess.run(
                [
                    sys.executable,
                    str(SIGNER),
                    "--model-dir",
                    str(model_dir),
                    "--private-key",
                    str(private_key),
                    "--generate-key",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            signature_path = model_dir / "manifest.sig"
            public_der = model_dir / "keys" / "pulse-reconstruction-public.der"
            self.assertTrue(signature_path.is_file(), result.stdout)
            self.assertTrue(public_der.is_file(), result.stdout)
            self.assertTrue(private_key.is_file())
            self.assertFalse((model_dir / "public-key.pem").exists())
            public_key = serialization.load_der_public_key(public_der.read_bytes())
            self.assertIsInstance(public_key, ec.EllipticCurvePublicKey)
            public_key.verify(
                __import__("base64").b64decode(signature_path.read_text(encoding="ascii")),
                manifest_path.read_bytes(),
                ec.ECDSA(hashes.SHA256()),
            )


if __name__ == "__main__":
    unittest.main()
