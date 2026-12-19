"""Independent benchmark and training-scale gate for PULSE x2 model packaging."""
from __future__ import annotations
import math
from typing import Any
MIN_BENCHMARK_IMAGES=100
MIN_GAIN_DB=0.05
MIN_SSIM_GAIN=0.0
MIN_TRAIN_IMAGES=1_000_000
MIN_TRAIN_EPOCHS=20

def assess_quality_gate(metrics:dict[str,Any],checkpoint_sha256:str,
                        training:dict[str,Any]|None=None,
                        min_images:int=MIN_BENCHMARK_IMAGES,
                        min_gain_db:float=MIN_GAIN_DB,
                        min_ssim_gain:float=MIN_SSIM_GAIN)->dict[str,Any]:
    if not isinstance(metrics,dict): raise ValueError("Benchmark report must be a JSON object.")
    if not isinstance(training,dict): raise ValueError("Training metrics must be a JSON object.")
    if metrics.get("model")!="PULSEReconstructionNet-x2" or metrics.get("scale_factor")!=2:
        raise ValueError("Benchmark report is not for the PULSE x2 model.")
    if metrics.get("checkpoint_sha256")!=checkpoint_sha256:
        raise ValueError("Benchmark report checkpoint hash does not match the exported checkpoint.")
    provenance=metrics.get("dataset_provenance")
    if not isinstance(provenance,str) or len(provenance.strip())<12:
        raise ValueError("Benchmark provenance must identify the held-out dataset and licence.")
    train_images=training.get("train_images_used")
    epochs=training.get("epochs")
    if not isinstance(train_images,int) or not isinstance(epochs,int) or train_images<0 or epochs<0:
        raise ValueError("Training image count or epoch count is invalid.")
    if train_images<MIN_TRAIN_IMAGES or epochs<MIN_TRAIN_EPOCHS:
        return {"status":"INSUFFICIENT_TRAINING_SCALE","images":metrics.get("images_evaluated",0),
                "gain_db":None,"ssim_gain":None,"train_images":train_images,"epochs":epochs,
                "minimum_train_images":MIN_TRAIN_IMAGES,"minimum_train_epochs":MIN_TRAIN_EPOCHS,
                "minimum_gain_db":min_gain_db,"minimum_ssim_gain":min_ssim_gain}
    images=metrics.get("images_evaluated")
    if not isinstance(images,int) or images<0: raise ValueError("Benchmark image count is invalid.")
    if images<min_images:
        return {"status":"INSUFFICIENT_VALIDATION_COVERAGE","images":images,"gain_db":None,"ssim_gain":None,
                "train_images":train_images,"epochs":epochs,"minimum_train_images":MIN_TRAIN_IMAGES,
                "minimum_train_epochs":MIN_TRAIN_EPOCHS,"minimum_gain_db":min_gain_db,
                "minimum_ssim_gain":min_ssim_gain}
    pulse=float(metrics.get("pulse_global_psnr_db",float("nan")))
    baseline=float(metrics.get("bicubic_global_psnr_db",float("nan")))
    pulse_ssim=float(metrics.get("pulse_mean_ssim",float("nan")))
    baseline_ssim=float(metrics.get("bicubic_mean_ssim",float("nan")))
    if not all(math.isfinite(x) for x in (pulse,baseline,pulse_ssim,baseline_ssim)):
        raise ValueError("Benchmark PSNR and SSIM values must be finite.")
    if not all(-1.0<=x<=1.0 for x in (pulse_ssim,baseline_ssim)):
        raise ValueError("Benchmark SSIM values are outside the valid range.")
    gain=pulse-baseline; ssim_gain=pulse_ssim-baseline_ssim
    status="PASS" if gain>=min_gain_db and ssim_gain>=min_ssim_gain else "BELOW_BICUBIC"
    return {"status":status,"images":images,"gain_db":gain,"ssim_gain":ssim_gain,
            "train_images":train_images,"epochs":epochs,"minimum_train_images":MIN_TRAIN_IMAGES,
            "minimum_train_epochs":MIN_TRAIN_EPOCHS,"minimum_gain_db":min_gain_db,
            "minimum_ssim_gain":min_ssim_gain}
