"""Independent benchmark gate for PULSE x2 model packaging."""
from __future__ import annotations
import math
from typing import Any
MIN_BENCHMARK_IMAGES=100
MIN_GAIN_DB=0.05
def assess_quality_gate(metrics:dict[str,Any],checkpoint_sha256:str,
                        min_images:int=MIN_BENCHMARK_IMAGES,
                        min_gain_db:float=MIN_GAIN_DB)->dict[str,Any]:
    if metrics.get("model")!="PULSEReconstructionNet-x2" or metrics.get("scale_factor")!=2:
        raise ValueError("Benchmark report is not for the PULSE x2 model.")
    if metrics.get("checkpoint_sha256")!=checkpoint_sha256:
        raise ValueError("Benchmark report checkpoint hash does not match the exported checkpoint.")
    images=metrics.get("images_evaluated")
    if not isinstance(images,int) or images<0: raise ValueError("Benchmark image count is invalid.")
    if images<min_images:
        return {"status":"INSUFFICIENT_VALIDATION_COVERAGE","images":images,"gain_db":None,"minimum_gain_db":min_gain_db}
    pulse=float(metrics.get("pulse_global_psnr_db",float("nan")))
    baseline=float(metrics.get("bicubic_global_psnr_db",float("nan")))
    if not math.isfinite(pulse) or not math.isfinite(baseline): raise ValueError("Benchmark PSNR values must be finite.")
    gain=pulse-baseline
    return {"status":"PASS" if gain>=min_gain_db else "BELOW_BICUBIC","images":images,"gain_db":gain,"minimum_gain_db":min_gain_db}
