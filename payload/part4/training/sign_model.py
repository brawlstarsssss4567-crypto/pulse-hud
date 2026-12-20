#!/usr/bin/env python3
"""Sign a PULSE ONNX manifest with an external P-256 private key."""
from __future__ import annotations
import argparse,base64,hashlib,json,os,math
from pathlib import Path
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import ec
def main()->None:
    p=argparse.ArgumentParser()
    p.add_argument("--model-dir",type=Path,default=Path("../models"))
    p.add_argument("--private-key",type=Path,default=Path.home()/".config"/"pulse-black-hole"/"model-signing-key.pem")
    p.add_argument("--generate-key",action="store_true"); a=p.parse_args()
    model_dir=a.model_dir.resolve(); key_path=a.private_key.expanduser().resolve()
    root=Path(__file__).resolve().parents[3]
    if os.path.commonpath([str(root),str(key_path)])==str(root): p.error("Private signing key must be stored outside the repository.")
    manifest_path=model_dir/"manifest.json"; model_path=model_dir/"model.onnx"
    if not manifest_path.is_file() or not model_path.is_file(): p.error("Export the ONNX model and manifest before signing.")
    data=json.loads(manifest_path.read_text(encoding="utf-8"))
    gain=data.get("benchmarkGainDb"); ssim_gain=data.get("benchmarkSsimGain")
    benchmark_provenance=data.get("benchmarkDataset")
    benchmark_abi=data.get("benchmarkInferenceAbi")
    audit_hash=data.get("datasetAuditSha256")
    sample_unit=data.get("trainingSampleUnit")
    indexed_tiles=data.get("trainingIndexedTilesUsed",data.get("trainingFilesUsed",0))
    allowed_licenses={"CC0-1.0","CC-BY-4.0","CC-BY-SA-4.0","PUBLIC-DOMAIN","OWNED"}
    if sample_unit=="LUCID_TILE":
        training_source_contract=True
    elif sample_unit=="SOURCE_IMAGE_RANDOM_PATCH":
        license_audit=data.get("trainingDataLicenseAudit")
        corpus_fingerprint=data.get("trainingCorpusFingerprint")
        training_source_contract=(
            data.get("trainingSourceSplitVerified") is True
            and isinstance(corpus_fingerprint,str)
            and __import__("re").fullmatch(r"[a-f0-9]{64}",corpus_fingerprint) is not None
            and isinstance(license_audit,dict)
            and bool(license_audit)
            and set(license_audit).issubset(allowed_licenses)
            and all(isinstance(value,int) and not isinstance(value,bool) and value>0
                    for value in license_audit.values())
        )
    else:
        training_source_contract=False
    if (data.get("qualityGate")!="PASS" or data.get("trainingImagesUsed",0)<1_000_000
            or indexed_tiles<1_000_000
            or data.get("trainingFilesUsed",0)<indexed_tiles
            or not training_source_contract
            or benchmark_abi!="PULSE_ANDROID_X2_TILE_64X64" or data.get("benchmarkTileSize")!=64
            or not isinstance(audit_hash,str) or not __import__("re").fullmatch(r"[a-f0-9]{64}",audit_hash)
            or data.get("trainingEpochs",0)<20 or data.get("benchmarkImages",0)<100
            or not isinstance(benchmark_provenance,str)
            or "Phips/lucid-val-512" not in benchmark_provenance or "CC0-1.0" not in benchmark_provenance
            or not isinstance(gain,(int,float)) or not math.isfinite(gain) or gain<0.05
            or not isinstance(ssim_gain,(int,float)) or not math.isfinite(ssim_gain) or ssim_gain<0.0):
        p.error("Independent PSNR/SSIM and audited source/license/scale gates did not pass; this model cannot be signed.")
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=data.get("sha256") or model_path.stat().st_size!=data.get("modelBytes"):
        p.error("ONNX model hash or size does not match the manifest.")
    key_path.parent.mkdir(parents=True,exist_ok=True)
    if not key_path.exists():
        if not a.generate_key: p.error(f"Signing key not found at {key_path}; pass --generate-key to create it.")
        key=ec.generate_private_key(ec.SECP256R1())
        pem=key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption())
        fd=os.open(key_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"wb") as stream: stream.write(pem)
    else:
        key=serialization.load_pem_private_key(key_path.read_bytes(),password=None)
        if not isinstance(key,ec.EllipticCurvePrivateKey) or not isinstance(key.curve,ec.SECP256R1): p.error("Signing key must be ECDSA P-256.")
    raw=manifest_path.read_bytes(); signature=key.sign(raw,ec.ECDSA(hashes.SHA256()))
    key.public_key().verify(signature,raw,ec.ECDSA(hashes.SHA256()))
    keys=model_dir/"keys"; keys.mkdir(parents=True,exist_ok=True)
    public_der=key.public_key().public_bytes(serialization.Encoding.DER,serialization.PublicFormat.SubjectPublicKeyInfo)
    (keys/"pulse-reconstruction-public.der").write_bytes(public_der)
    (model_dir/"manifest.sig").write_text(base64.b64encode(signature).decode("ascii")+"\n",encoding="ascii")
    print(f"Signed manifest: {manifest_path}")
    print(f"Bundled public key: {keys/'pulse-reconstruction-public.der'}")
    print(f"Private key remains outside repository: {key_path}")
if __name__=="__main__": main()
