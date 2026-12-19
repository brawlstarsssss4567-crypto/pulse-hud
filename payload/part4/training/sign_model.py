#!/usr/bin/env python3
"""Sign a PULSE ONNX manifest with an external P-256 private key."""
from __future__ import annotations
import argparse
import base64
import os
from pathlib import Path
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("../models"))
    parser.add_argument("--private-key", type=Path,
        default=Path.home() / ".config" / "pulse-black-hole" / "model-signing-key.pem")
    parser.add_argument("--generate-key", action="store_true")
    args = parser.parse_args()
    model_dir = args.model_dir.resolve()
    key_path = args.private_key.expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[3]
    if os.path.commonpath([str(repository_root), str(key_path)]) == str(repository_root):
        parser.error("The private signing key must be stored outside the repository.")
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file() or not (model_dir / "model.onnx").is_file():
        parser.error("Export the ONNX model and manifest before signing.")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if not key_path.exists():
        if not args.generate_key:
            parser.error(f"Signing key not found at {key_path}; pass --generate-key to create it.")
        private_key = ec.generate_private_key(ec.SECP256R1())
        pem = private_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption())
        descriptor = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(pem)
    else:
        private_key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        if not isinstance(private_key, ec.EllipticCurvePrivateKey) or not isinstance(private_key.curve, ec.SECP256R1):
            parser.error("The model-signing key must be an ECDSA P-256 private key.")
    manifest = manifest_path.read_bytes()
    signature = private_key.sign(manifest, ec.ECDSA(hashes.SHA256()))
    private_key.public_key().verify(signature, manifest, ec.ECDSA(hashes.SHA256()))
    keys_dir = model_dir / "keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    public_der = private_key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    (keys_dir / "pulse-reconstruction-public.der").write_bytes(public_der)
    (model_dir / "manifest.sig").write_text(base64.b64encode(signature).decode("ascii") + "\n", encoding="ascii")
    print(f"Signed manifest: {manifest_path}")
    print(f"Bundled public key: {keys_dir / 'pulse-reconstruction-public.der'}")
    print(f"Private key remains outside repository: {key_path}")

if __name__ == "__main__":
    main()
