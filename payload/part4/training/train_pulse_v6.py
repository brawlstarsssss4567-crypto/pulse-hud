"""Train the capacity-retuned PULSE DLSS v6 spatial candidate."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from astra_v6_model import PULSEDLSSV6ReconstructionNet
from train_astra_spatial import run_training

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,default=Path("artifacts/pulse-dlss-v6"))
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--batch-size",type=int,default=5)
    p.add_argument("--gradient-accumulation-steps",type=int,default=1)
    p.add_argument("--learning-rate",type=float,default=2e-4)
    p.add_argument("--num-workers",type=int,default=0)
    p.add_argument("--prefetch-factor",type=int,default=2)
    p.add_argument("--device",default="cpu")
    p.add_argument("--amp",action="store_true")
    p.add_argument("--amp-dtype",choices=("auto","fp16","bf16"),default="auto")
    p.add_argument("--gradient-checkpointing",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--loss-profile",choices=("psnr","balanced"),default="psnr")
    p.add_argument("--mse-weight",type=float,default=8.0)
    p.add_argument("--edge-weight",type=float,default=0.04)
    p.add_argument("--degradation-profile",choices=("benchmark","mixed"),default="benchmark")
    p.add_argument("--ema-decay",type=float,default=0.995)
    p.add_argument("--max-train-images",type=int,default=2048)
    p.add_argument("--max-validation-images",type=int,default=512)
    p.add_argument("--index-db",type=Path)
    p.add_argument("--patches-per-image",type=int,default=1)
    p.add_argument("--shuffle-buffer-size",type=int,default=65536)
    p.add_argument("--active-learning-replay-fraction",type=float,default=0.05)
    p.add_argument("--active-learning-warmup-epochs",type=int,default=2)
    p.add_argument("--active-learning-ema-decay",type=float,default=0.90)
    p.add_argument("--seed",type=int,default=20261220)
    p.add_argument("--dataset-provenance",required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--extend-schedule",action="store_true")
    # The first 32x6 CPU pilot narrowly trailed V5. Retest a wider/deeper
    # 40x8 configuration while keeping the default parameter budget below 200k.
    p.add_argument("--channels",type=int,default=40)
    p.add_argument("--blocks",type=int,default=8)
    p.add_argument("--detail-residual-scale",type=float,default=0.15)
    p.add_argument("--confidence-bias-init",type=float,default=1.0)
    a=p.parse_args()
    model=PULSEDLSSV6ReconstructionNet(
        channels=a.channels,blocks=a.blocks,
        detail_residual_scale=a.detail_residual_scale,
        confidence_bias_init=a.confidence_bias_init,
    )
    result=run_training(a.data,a.output,epochs=a.epochs,batch_size=a.batch_size,
        gradient_accumulation_steps=a.gradient_accumulation_steps,learning_rate=a.learning_rate,
        num_workers=a.num_workers,prefetch_factor=a.prefetch_factor,device_name=a.device,amp=a.amp,
        amp_dtype=a.amp_dtype,gradient_checkpointing=a.gradient_checkpointing,loss_profile=a.loss_profile,
        mse_weight=a.mse_weight,edge_weight=a.edge_weight,degradation_profile=a.degradation_profile,
        ema_decay=a.ema_decay,max_train_images=a.max_train_images,max_validation_images=a.max_validation_images,
        index_db=a.index_db,patches_per_image=a.patches_per_image,shuffle_buffer_size=a.shuffle_buffer_size,
        active_learning_replay_fraction=a.active_learning_replay_fraction,active_learning_warmup_epochs=a.active_learning_warmup_epochs,
        active_learning_ema_decay=a.active_learning_ema_decay,seed=a.seed,dataset_provenance=a.dataset_provenance,
        resume=a.resume,extend_schedule=a.extend_schedule,model=model)
    print(json.dumps({k:v for k,v in result.items() if k!="history"},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
