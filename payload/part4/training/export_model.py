#!/usr/bin/env python3
"""Export a trained PULSE x2 checkpoint and gate it on an independent benchmark."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from model import MODEL_ARCHITECTURE_VERSION, PULSEReconstructionNet
from quality_gate import assess_quality_gate
def sha256_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()
def main()->None:
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,default=Path("artifacts/best.pt"))
    p.add_argument("--metrics",type=Path,default=Path("artifacts/training_metrics.json"))
    p.add_argument("--benchmark-metrics",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("../models"))
    p.add_argument("--version",default="1.0.0")
    a=p.parse_args()
    if not a.checkpoint.is_file() or not a.metrics.is_file() or not a.benchmark_metrics.is_file(): p.error("checkpoint, training metrics and independent benchmark metrics must exist")
    if not __import__("re").fullmatch(r"\d+\.\d+\.\d+",a.version): p.error("version must use MAJOR.MINOR.PATCH")
    training=json.loads(a.metrics.read_text(encoding="utf-8")); benchmark=json.loads(a.benchmark_metrics.read_text(encoding="utf-8"))
    if not isinstance(training,dict) or not isinstance(benchmark,dict): p.error("training and benchmark reports must be JSON objects")
    if training.get("model_architecture_version") != MODEL_ARCHITECTURE_VERSION:
        p.error(
            "training metrics architecture version does not match the exporter "
            f"(expected v{MODEL_ARCHITECTURE_VERSION}, got {training.get('model_architecture_version')!r})"
        )
    provenance=str(training.get("dataset_provenance","")).strip()
    if len(provenance)<12: p.error("training metadata must include documented dataset provenance")
    audit_name=training.get("dataset_audit")
    if audit_name != "dataset_audit.json": p.error("training metadata references an unexpected dataset audit path")
    audit_path=a.metrics.parent/audit_name
    if not audit_path.is_file(): p.error("the dataset audit report is missing")
    audit_hash=sha256_file(audit_path)
    if audit_hash != training.get("dataset_audit_sha256"): p.error("dataset audit report hash mismatch")
    audit=json.loads(audit_path.read_text(encoding="utf-8"))
    lucid=audit.get("lucid_ingestion",{})
    streaming_contract = audit.get("streaming_index_schema") == 2
    if streaming_contract:
        from quality_gate import ALLOWED_STREAMING_LICENSES
        if training.get("train_sample_unit") != "SOURCE_IMAGE_RANDOM_PATCH":
            p.error("SQLite corpus training requires SOURCE_IMAGE_RANDOM_PATCH sample metadata.")
        if training.get("streaming_index_schema") != 2 or training.get("index_fingerprint") != audit.get("index_fingerprint"):
            p.error("Streaming index fingerprint/schema does not match the dataset audit.")
        if audit.get("source_group_split_verified") is not True or audit.get("source_group_overlap") != 0:
            p.error("Streaming source groups are not verified as split-exclusive.")
        for label in ("train_license_counts", "validation_license_counts"):
            counts = audit.get(label)
            if not isinstance(counts, dict) or not counts or not set(counts).issubset(ALLOWED_STREAMING_LICENSES):
                p.error(f"Streaming {label} is missing or contains an unapproved license.")
        if training.get("train_license_counts") != audit.get("train_license_counts"):
            p.error("Training license summary does not match the audited SQLite corpus.")
        if training.get("source_group_split_verified") is not True:
            p.error("Training metrics do not confirm source-group split verification.")
    elif training.get("train_sample_unit") != "LUCID_TILE":
        p.error("PULSE Android package requires audited LUCID_TILE or verified SQLite source-image training.")
    if streaming_contract:
        source_images_used = training.get("train_source_images_used")
        indexed_tiles_used = training.get("train_index_tiles_used")
        training_tiles_used = training.get("train_images_used")
        patches_per_image = training.get("patches_per_image")
        audited_source_groups = audit.get("train_source_groups")
        if (not isinstance(source_images_used, int) or source_images_used < 1
                or not isinstance(indexed_tiles_used, int) or indexed_tiles_used < 1
                or not isinstance(training_tiles_used, int) or training_tiles_used < 1
                or not isinstance(patches_per_image, int) or patches_per_image < 1
                or not isinstance(audited_source_groups, int) or audited_source_groups < source_images_used
                or training_tiles_used != indexed_tiles_used * patches_per_image
                or source_images_used > indexed_tiles_used):
            p.error("Streaming original-source, indexed-tile and virtual-crop counts are inconsistent.")
        if indexed_tiles_used > audit.get("train_images", 0):
            p.error("Training used more indexed tiles than the audited SQLite corpus contains.")
        if indexed_tiles_used < 1_000_000:
            p.error("Streaming package requires at least one million indexed training tiles.")
        if audit.get("validation_images") != training.get("validation_images_audited"):
            p.error("Unique audited validation count does not match training metrics")
        if training.get("validation_images_used", 0) > audit.get("validation_images", 0):
            p.error("Validation loader used more images than the audited SQLite corpus contains.")
    else:
        if lucid.get("train_sample_unit") != "LUCID_TILE" or lucid.get("train_license") != "cc0-1.0":
            p.error("audited training samples are not licensed LUCID tiles")
        if (lucid.get("validation_license") != "cc0-1.0"
                or lucid.get("upstream_source_disjoint_status") != "UPSTREAM_DATASET_CARD_ASSERTION"
                or lucid.get("source_disjoint_independently_verified") is not False):
            p.error("LUCID validation provenance does not match the reviewed audit contract")
        if audit.get("lucid_ingestion", {}).get("train_samples") != training.get("train_images_used"):
            p.error("training file count does not match the LUCID ingestion manifest")
        if audit.get("validation_images") != training.get("validation_images_audited"):
            p.error("unique audited validation count does not match training metrics")
        if audit.get("lucid_ingestion", {}).get("validation_samples") != training.get("validation_images_used"):
            p.error("validation file count does not match the LUCID ingestion manifest")
    if audit.get("train_images") != training.get("train_images_audited"):
        p.error("unique audited train source count does not match training metrics")
    checkpoint_hash=sha256_file(a.checkpoint)
    try: gate=assess_quality_gate(benchmark,checkpoint_hash,training)
    except (TypeError,ValueError) as error: p.error(str(error))
    a.output.mkdir(parents=True,exist_ok=True)
    model=PULSEReconstructionNet().cpu().eval()
    model.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True),strict=True)
    example=torch.rand(1,3,64,64,dtype=torch.float32); model_path=a.output/"model.onnx"
    torch.onnx.export(model,example,str(model_path),opset_version=17,input_names=["lr_rgb"],output_names=["sr_rgb"],do_constant_folding=True,)
    graph=onnx.load(str(model_path)); onnx.checker.check_model(graph)
    with torch.no_grad(): reference=model(example).numpy()
    session=ort.InferenceSession(str(model_path),providers=["CPUExecutionProvider"])
    actual=session.run(["sr_rgb"],{"lr_rgb":example.numpy()})[0]
    max_error=float(np.max(np.abs(reference-actual)))
    if not np.isfinite(actual).all() or max_error>1e-4: raise RuntimeError(f"ONNX parity check failed (max abs error {max_error:.8f})")
    manifest={
      "abiVersion":1,"modelId":"pulse.reconstruction.mobile","version":a.version,
      "modelArchitecture":"PULSEReconstructionNet-x2",
      "modelArchitectureVersion":MODEL_ARCHITECTURE_VERSION,
      "fileName":"model.onnx","modelBytes":model_path.stat().st_size,"maxTensorBytes":3*128*128*4,
      "inputWidth":64,"inputHeight":64,"inputChannels":3,"outputWidth":128,"outputHeight":128,
      "precision":"fp32","scaleFactor":2,"sha256":sha256_file(model_path),
      "datasetProvenance":provenance,"trainingImagesUsed":gate["train_images"],
      "trainingFilesUsed":training["train_images_used"],"trainingSampleUnit":training["train_sample_unit"],
      "trainingDataLicenseAudit":training.get("train_license_counts",{}),
      "trainingSourceSplitVerified":training.get("source_group_split_verified",False),
      "trainingCorpusFingerprint":training.get("index_fingerprint",""),
      "trainingIndexedTilesUsed":training.get("train_index_tiles_used",training.get("train_images_used",0)),
      "trainingOriginalSourceGroupsUsed":training.get("train_source_images_used",training.get("train_images_audited",0)),
      "corpusOriginalSourceImages":training.get("corpus_original_source_images"),
      "targetOriginalSourceImages":training.get("target_original_source_images",13_000_000),
      "trainingVirtualCropsPerTile":training.get("patches_per_image",1),
      "datasetAuditSha256":training["dataset_audit_sha256"],"trainingEpochs":training["epochs"],
      "validationPsnrDb":training["best_validation_psnr_db"],
      "validationMetricType":"SYNTHETIC_BICUBIC_PATCH_VALIDATION",
      "benchmarkDataset":benchmark.get("dataset_provenance",""),
      "benchmarkInferenceAbi":benchmark.get("inference_abi",""),"benchmarkTileSize":benchmark.get("tile_size",0),
      "benchmarkImages":gate["images"],
      "benchmarkPulsePsnrDb":benchmark.get("pulse_global_psnr_db"),
      "benchmarkBicubicPsnrDb":benchmark.get("bicubic_global_psnr_db"),
      "benchmarkGainDb":gate["gain_db"],"benchmarkPulseSsim":benchmark.get("pulse_mean_ssim"),
      "benchmarkBicubicSsim":benchmark.get("bicubic_mean_ssim"),"benchmarkSsimGain":gate["ssim_gain"],
      "benchmarkP10ImageGainDb":gate["p10_image_gain_db"],
      "benchmarkP10ImageSsimGain":gate["p10_image_ssim_gain"],
      "benchmarkPsnrRegressionFraction":gate["psnr_regression_fraction"],
      "qualityGate":gate["status"],"qualityGateMinimumGainDb":gate["minimum_gain_db"],
      "qualityGateMinimumSsimGain":gate["minimum_ssim_gain"],
      "qualityGateMinimumP10ImageGainDb":gate["minimum_p10_image_gain_db"],
      "qualityGateMinimumP10ImageSsimGain":gate["minimum_p10_image_ssim_gain"],
      "qualityGateMaximumSignificantPsnrRegressionFraction":gate["maximum_significant_psnr_regression_fraction"],
      "qualityGateMinimumTrainImages":gate["minimum_train_images"],
      "qualityGateMinimumTrainEpochs":gate["minimum_train_epochs"],"onnxOpset":17,
      "onnxRuntimeParityMaxAbsError":max_error}
    manifest_path=a.output/"manifest.json"
    manifest_path.write_text(json.dumps(manifest,sort_keys=True,separators=(",",":"),ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"ONNX model: {model_path} ({manifest['modelBytes']} bytes)")
    print(f"SHA-256: {manifest['sha256']} | parity max error: {max_error:.8f}")
    print(f"Independent benchmark: {gate['status']} | images={gate['images']} | gain={gate['gain_db']}")
    if gate["status"]!="PASS": print("Model is not eligible for signing or Android packaging.")
    else: print("Benchmark gate passed; sign manifest.json before Android packaging.")
if __name__=="__main__": main()
