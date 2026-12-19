#!/usr/bin/env python3
"""Train the PULSE x2 RGB reconstruction model on owned/licensed high-resolution images."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from audit_dataset import audit_dataset
from model import PULSEReconstructionNet

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class HighResolutionPatches(Dataset):
    def __init__(self, folder: Path, training: bool) -> None:
        self.files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        self.training = training
        if not self.files:
            raise RuntimeError(f"No supported images found in {folder}")
        self.valid_files = []
        for path in self.files:
            try:
                with Image.open(path) as image:
                    if image.width >= 128 and image.height >= 128:
                        self.valid_files.append(path)
            except Exception:
                continue
        if not self.valid_files:
            raise RuntimeError(f"No readable images at least 128x128 pixels in {folder}")

    def __len__(self) -> int:
        return len(self.valid_files)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.valid_files[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
            max_x = image.width - 128
            max_y = image.height - 128
            if self.training:
                left = random.randint(0, max_x) if max_x else 0
                top = random.randint(0, max_y) if max_y else 0
            else:
                left, top = max_x // 2, max_y // 2
            patch = image.crop((left, top, left + 128, top + 128))
            if self.training and random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if self.training and random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if self.training and random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.ROTATE_90)
            array = np.asarray(patch, dtype=np.float32).copy() / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def edge_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    gray_pred = prediction.mean(dim=1, keepdim=True)
    gray_target = target.mean(dim=1, keepdim=True)
    kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                            dtype=prediction.dtype, device=prediction.device).view(1, 1, 3, 3)
    kernel_y = kernel_x.transpose(2, 3)
    pred_x, pred_y = F.conv2d(gray_pred, kernel_x, padding=1), F.conv2d(gray_pred, kernel_y, padding=1)
    target_x, target_y = F.conv2d(gray_target, kernel_x, padding=1), F.conv2d(gray_target, kernel_y, padding=1)
    return F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y)


def make_low_resolution(target: torch.Tensor, training: bool) -> torch.Tensor:
    low = F.interpolate(target, size=(64, 64), mode="bicubic", align_corners=False, antialias=True)
    if training:
        low = low + torch.randn_like(low) * 0.002
    return torch.clamp(low, 0.0, 1.0)


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss, total_psnr, batches = 0.0, 0.0, 0
    for target in loader:
        target = target.to(device, non_blocking=True)
        low = make_low_resolution(target, training=False)
        prediction = model(low)
        mse = F.mse_loss(prediction, target).clamp_min(1e-10)
        total_loss += float(F.l1_loss(prediction, target).item())
        total_psnr += float((-10.0 * torch.log10(mse)).item())
        batches += 1
    if not batches:
        raise RuntimeError("Validation dataset is empty.")
    return total_loss / batches, total_psnr / batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dataset-provenance", required=True,
                        help="Describe the source and licence/ownership of the training images.")
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size and learning-rate must be positive")
    if len(args.dataset_provenance.strip()) < 12:
        parser.error("dataset-provenance must identify the source and usage rights")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    audit = audit_dataset(args.data, args.dataset_provenance)
    (args.output / "dataset_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8"
    )
    train_data = HighResolutionPatches(args.data / "train", training=True)
    val_data = HighResolutionPatches(args.data / "val", training=False)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = PULSEReconstructionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    args.output.mkdir(parents=True, exist_ok=True)
    best_psnr = float("-inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total, batches = 0.0, 0
        for target in train_loader:
            target = target.to(device, non_blocking=True)
            low = make_low_resolution(target, training=True)
            prediction = model(low)
            loss = F.l1_loss(prediction, target) + 0.08 * edge_loss(prediction, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_total += float(loss.detach().item())
            batches += 1
        val_l1, val_psnr = validate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": train_total / max(1, batches),
               "validation_l1": val_l1, "validation_psnr_db": val_psnr}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.cpu().state_dict(), args.output / "best.pt")
            model.to(device)

    metadata = {
        "architecture": "PULSEReconstructionNet-x2",
        "dataset_provenance": args.dataset_provenance.strip(),
        "dataset_audit": "dataset_audit.json",
        "train_images": audit["train_images"],
        "validation_images": audit["validation_images"],
        "seed": args.seed,
        "epochs": args.epochs,
        "best_validation_psnr_db": best_psnr,
        "history": history,
        "torch_version": torch.__version__,
    }
    (args.output / "training_metrics.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Best checkpoint: {args.output / 'best.pt'} | validation PSNR: {best_psnr:.3f} dB")


if __name__ == "__main__":
    main()
