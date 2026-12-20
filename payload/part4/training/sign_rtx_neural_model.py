#!/usr/bin/env python3
"""Sign a PULSE RTX Neural research package after strict dataset and test gates."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


def validate_package(manifest: dict[str, Any], model_path: Path) -> None:
    """Fail closed unless export, data scale and independent scene gate all agree."""
    if manifest.get("modelId") != "pulse.rtx.neural_denoiser":
        raise ValueError("Unexpected RTX Neural model ID.")
    if not SEMVER_RE.fullmatch(str(manifest.get("version", ""))):
        raise ValueError("Model version must be semantic x.y.z.")
    if manifest.get("fileName") != "model.onnx":
        raise ValueError("RTX package model filename must be model.onnx.")
    if manifest.get("inputAbi") != "PULSE_RTX_NEURAL_DENOISE_64X64_10CH":
        raise ValueError("RTX model input ABI does not match the Android contract.")
    if manifest.get("inputName") != "noisy_rgb_depth_normal_albedo":
        raise ValueError("Unexpected RTX model input tensor name.")
    if manifest.get("outputName") != "clean_linear_rgb":
        raise ValueError("Unexpected RTX model output tensor name.")
    if manifest.get("inputChannels") != 10 or manifest.get("tileWidth") != 64 or manifest.get("tileHeight") != 64:
        raise ValueError("RTX model tile dimensions or input channel count do not match the mobile ABI.")
    if manifest.get("outputChannels") != 3 or manifest.get("precision") != "fp32":
        raise ValueError("RTX model output ABI or precision is unsupported.")
    if manifest.get("packageEligible") is not True:
        raise ValueError("Export did not pass the RTX research package eligibility gate.")
    if manifest.get("productionEligible") is not False:
        raise ValueError("RTX research model must remain non-production.")
    if manifest.get("qualityGate") != "RESEARCH_QUALITY_PASS":
        raise ValueError("Independent RTX research quality gate did not pass.")
    if int(manifest.get("trainingTilesUsed", 0)) < 1_000_000:
        raise ValueError("RTX model uses fewer than one million audited training tiles.")
    if int(manifest.get("trainingEpochs", 0)) < 20:
        raise ValueError("RTX model has fewer than 20 completed epochs.")
    if int(manifest.get("independentTestScenes", 0)) < 100:
        raise ValueError("RTX model has fewer than 100 independent test scenes.")
    for field in ("sha256", "datasetAuditSha256", "testManifestSha256"):
        if not SHA256_RE.fullmatch(str(manifest.get(field, ""))):
            raise ValueError(f"{field} must be a lowercase SHA-256 digest.")
    parity = manifest.get("onnxRuntimeParityMaxAbsError")
    psnr_gain = manifest.get("psnrGainOverNoisyDb")
    ssim_gain = manifest.get("meanSsimGain")
    if isinstance(parity, bool) or not isinstance(parity, (int, float)) or not 0 <= parity <= 1e-4:
        raise ValueError("ONNX Runtime parity must be measured and at most 1e-4.")
    if isinstance(psnr_gain, bool) or not isinstance(psnr_gain, (int, float)) or not math.isfinite(psnr_gain) or psnr_gain < 0.05:
        raise ValueError("Independent RTX PSNR gain must be at least 0.05 dB.")
    if isinstance(ssim_gain, bool) or not isinstance(ssim_gain, (int, float)) or not math.isfinite(ssim_gain) or ssim_gain < 0:
        raise ValueError("Independent RTX mean SSIM gain must be non-negative.")
    if not model_path.is_file():
        raise FileNotFoundError(f"RTX ONNX model does not exist: {model_path}")
    actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if actual_hash != manifest["sha256"] or actual_hash != manifest.get("onnxSha256"):
        raise ValueError("RTX ONNX SHA-256 does not match the export manifest.")
    if model_path.stat().st_size != int(manifest.get("modelBytes", -1)):
        raise ValueError("RTX ONNX byte size does not match the export manifest.")


def sign_package(package_dir: Path, private_key_path: Path, *, generate_key: bool = False) -> dict[str, str]:
    package_dir = package_dir.resolve()
    private_key_path = private_key_path.expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[3]
    if os.path.commonpath([str(repository_root), str(private_key_path)]) == str(repository_root):
        raise ValueError("Private signing key must be stored outside the repository.")

    manifest_path = package_dir / "manifest.json"
    model_path = package_dir / "model.onnx"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("RTX package manifest must be a JSON object.")
    validate_package(manifest, model_path)

    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    if not private_key_path.exists():
        if not generate_key:
            raise FileNotFoundError(f"Owner signing key not found: {private_key_path}")
        key = ec.generate_private_key(ec.SECP256R1())
        pem = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        fd = os.open(private_key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(pem)
    else:
        key = serialization.load_pem_private_key(private_key_path.read_bytes(), password=None)
        if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
            raise ValueError("Owner signing key must be an ECDSA P-256 private key.")

    public_der = key.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    fingerprint = hashlib.sha256(public_der).hexdigest()
    manifest["status"] = "SIGNED_RESEARCH_PACKAGE"
    manifest["signingAlgorithm"] = "ECDSA_P256_SHA256"
    manifest["signingPublicKeySha256"] = fingerprint
    serialized = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    signature = key.sign(serialized, ec.ECDSA(hashes.SHA256()))
    key.public_key().verify(signature, serialized, ec.ECDSA(hashes.SHA256()))

    manifest_path.write_bytes(serialized)
    (package_dir / "manifest.sig").write_text(base64.b64encode(signature).decode("ascii") + "\n", encoding="ascii")
    keys_dir = package_dir / "keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    (keys_dir / "pulse-rtx-neural-public.der").write_bytes(public_der)
    return {
        "status": manifest["status"],
        "public_key_sha256": fingerprint,
        "manifest": str(manifest_path),
        "signature": str(package_dir / "manifest.sig"),
        "public_key": str(keys_dir / "pulse-rtx-neural-public.der"),
        "private_key": str(private_key_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=Path("artifacts/rtx-neural-export"))
    parser.add_argument(
        "--private-key",
        type=Path,
        default=Path.home() / ".config" / "pulse-black-hole" / "rtx-neural-signing-key.pem",
    )
    parser.add_argument("--generate-key", action="store_true")
    args = parser.parse_args()
    print(json.dumps(
        sign_package(args.package_dir, args.private_key, generate_key=args.generate_key),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
