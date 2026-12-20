"""Strict same-content benchmark comparison between PULSE DLSS v5 Astra and v6."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
from typing import Any
V5_MODEL="PULSEAstraSpatialReconstructionNet-x2"
V6_MODEL="PULSEDLSSV6ReconstructionNet-x2"
def _finite(value:Any,label:str)->float:
    try: result=float(value)
    except (TypeError,ValueError) as error: raise ValueError(f"{label} must be finite.") from error
    if not math.isfinite(result): raise ValueError(f"{label} must be finite.")
    return result
def _scenes(report:dict[str,Any],label:str)->list[str]:
    rows=report.get("per_image")
    if not isinstance(rows,list) or not rows: raise ValueError(f"{label} report has no per-image results.")
    names=[]
    for row in rows:
        if not isinstance(row,dict) or not isinstance(row.get("image"),str) or not row["image"]: raise ValueError(f"{label} report has an invalid scene row.")
        names.append(row["image"]); _finite(row.get("gain_db"),f"{label} scene PSNR gain"); _finite(row.get("ssim_gain"),f"{label} scene SSIM gain")
    if len(set(names))!=len(names): raise ValueError(f"{label} report contains duplicate scenes.")
    return names
def compare_v5_v6(v5:dict[str,Any],v6:dict[str,Any])->dict[str,Any]:
    if not isinstance(v5,dict) or not isinstance(v6,dict): raise ValueError("Both reports must be JSON objects.")
    for report,model,version,label in ((v5,V5_MODEL,5,"v5"),(v6,V6_MODEL,6,"v6")):
        if report.get("model")!=model or report.get("model_architecture_version")!=version: raise ValueError(f"{label} report has the wrong model identity.")
        if report.get("scale_factor")!=2 or report.get("tile_size")!=64 or report.get("inference_abi")!="PULSE_ANDROID_X2_TILE_64X64": raise ValueError(f"{label} report does not use the fixed Android x2 ABI.")
        for key in ("benchmark_pairs_sha256","checkpoint_sha256"):
            value=report.get(key)
            if not isinstance(value,str) or len(value)!=64: raise ValueError(f"{label} report is missing {key}.")
        provenance=report.get("dataset_provenance")
        if not isinstance(provenance,str) or len(provenance.strip())<12: raise ValueError(f"{label} report lacks provenance.")
        if report.get("images_evaluated")!=len(_scenes(report,label)): raise ValueError(f"{label} image count mismatch.")
    for key in ("dataset_provenance","benchmark_pairs_sha256","inference_abi","tile_size","scale_factor","images_evaluated"):
        if v5[key]!=v6[key]: raise ValueError(f"v5 and v6 must use byte-identical paired benchmark content and matching {key}.")
    rows5,rows6=v5["per_image"],v6["per_image"]
    if _scenes(v5,"v5")!=_scenes(v6,"v6"): raise ValueError("v5 and v6 must evaluate the same scenes in the same order.")
    p5,p6=_finite(v5.get("pulse_global_psnr_db"),"v5 PSNR"),_finite(v6.get("pulse_global_psnr_db"),"v6 PSNR")
    s5,s6=_finite(v5.get("pulse_mean_ssim"),"v5 SSIM"),_finite(v6.get("pulse_mean_ssim"),"v6 SSIM")
    if not (0<=s5<=1 and 0<=s6<=1): raise ValueError("SSIM values must be in [0,1].")
    return {"schema_version":1,"comparison":"PULSE_DLSS_V5_ASTRA_VS_V6",
        "benchmark":{"dataset_provenance":v5["dataset_provenance"],"benchmark_pairs_sha256":v5["benchmark_pairs_sha256"],
            "images_evaluated":v5["images_evaluated"],"inference_abi":v5["inference_abi"],
            "v5_checkpoint_sha256":v5["checkpoint_sha256"],"v6_checkpoint_sha256":v6["checkpoint_sha256"]},
        "quality":{"v5_psnr_db":p5,"v6_psnr_db":p6,"psnr_gain_db":p6-p5,"mse_reduction_factor":math.pow(10.0,(p6-p5)/10.0),
            "v5_mean_ssim":s5,"v6_mean_ssim":s6,"ssim_gain":s6-s5,"v6_global_psnr_improved":p6>p5,"v6_mean_ssim_not_regressed":s6>=s5},
        "per_scene_deltas":[{"image":a["image"],"gain_delta_db":float(b["gain_db"])-float(a["gain_db"]),"ssim_gain_delta":float(b["ssim_gain"])-float(a["ssim_gain"])} for a,b in zip(rows5,rows6)],
        "claim_note":"Measured quality comparison only; no speedup, production readiness or game-frame performance is implied."}
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--v5",type=Path,required=True); p.add_argument("--v6",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("pulse_v5_v6_comparison.json")); a=p.parse_args()
    result=compare_v5_v6(json.loads(a.v5.read_text(encoding="utf-8")),json.loads(a.v6.read_text(encoding="utf-8")))
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
