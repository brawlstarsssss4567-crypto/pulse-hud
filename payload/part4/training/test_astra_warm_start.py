from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from astra_spatial_model import PULSEAstraSpatialReconstructionNet
from astra_warm_start import warm_start_v4_to_astra


class AstraWarmStartTests(unittest.TestCase):
    def make_source(self, model: PULSEAstraSpatialReconstructionNet) -> dict[str, torch.Tensor]:
        target = model.state_dict()
        source: dict[str, torch.Tensor] = {
            "stem.weight": torch.full_like(target["stem.weight"], 0.125),
            "stem.bias": torch.full_like(target["stem.bias"], 0.125),
            "body_tail.weight": torch.full_like(target["body_tail.weight"], 0.125),
            "body_tail.bias": torch.full_like(target["body_tail.bias"], 0.125),
            "upsample.0.weight": torch.full_like(target["upsample.0.weight"], 0.125),
            "upsample.0.bias": torch.full_like(target["upsample.0.bias"], 0.125),
            "output.weight": torch.full_like(target["output.weight"], 0.125),
            "output.bias": torch.full_like(target["output.bias"], 0.125),
            "context.global_projection.weight": torch.full_like(target["context.global_projection.weight"], 0.125),
            "context.global_projection.bias": torch.full_like(target["context.global_projection.bias"], 0.125),
            "context.fusion.weight": torch.full_like(target["context.fusion.weight"], 0.125),
            "context.fusion.bias": torch.full_like(target["context.fusion.bias"], 0.125),
        }
        for block in range(4):
            for source_layer, target_layer in (("convs.0", "conv1"), ("convs.1", "conv2"), ("fusion", "fusion")):
                for suffix in ("weight", "bias"):
                    source[f"body.{block}.{source_layer}.{suffix}"] = torch.full_like(
                        target[f"groups.{block // 2}.{block % 2}.{target_layer}.{suffix}"], 0.125
                    )
        for index in range(3):
            for suffix in ("weight", "bias"):
                source[f"context.local.branches.{index}.{suffix}"] = torch.full_like(
                    target[f"context.local.branches.{index}.0.{suffix}"], 0.125
                )
        return source

    def write_fixture(self, root: Path, model: PULSEAstraSpatialReconstructionNet):
        checkpoint = root / "v4.pt"
        metrics = root / "v4-training-metrics.json"
        torch.save(self.make_source(model), checkpoint)
        metrics.write_text(json.dumps({
            "architecture": "PULSEReconstructionNet-x2",
            "model_architecture_version": 4,
            "train_content_sha256": "a" * 64,
            "validation_content_sha256": "b" * 64,
            "validation_images_audited": 136,
        }), encoding="utf-8")
        return checkpoint, metrics

    def make_model(self):
        return PULSEAstraSpatialReconstructionNet(
            channels=16, groups=2, blocks_per_group=2, growth_channels=8
        )

    def test_v4_transfer_copies_approved_tensors_and_records_coverage(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, metrics = self.write_fixture(Path(temp), model)
            report = warm_start_v4_to_astra(
                model, checkpoint, metrics,
                expected_train_content_sha256="a" * 64,
                expected_validation_content_sha256="b" * 64,
            )
        self.assertEqual(report["source_architecture_version"], 4)
        self.assertEqual(report["target_architecture_version"], 5)
        self.assertGreaterEqual(report["target_parameter_coverage"], 0.35)
        self.assertFalse(report["optimizer_state_imported"])
        self.assertTrue(report["loaded_tensor_count"] > 10)
        torch.testing.assert_close(
            model.stem.weight,
            torch.full_like(model.stem.weight, 0.125),
        )

    def test_v4_transfer_requires_matching_training_dataset(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, metrics = self.write_fixture(Path(temp), model)
            with self.assertRaisesRegex(ValueError, "training content"):
                warm_start_v4_to_astra(
                    model, checkpoint, metrics,
                    expected_train_content_sha256="c" * 64,
                    expected_validation_content_sha256="b" * 64,
                )

    def test_v4_transfer_rejects_non_v4_metadata(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, metrics = self.write_fixture(Path(temp), model)
            data = json.loads(metrics.read_text())
            data["model_architecture_version"] = 5
            metrics.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "measured PULSE V4"):
                warm_start_v4_to_astra(
                    model, checkpoint, metrics,
                    expected_train_content_sha256="a" * 64,
                    expected_validation_content_sha256="b" * 64,
                )


if __name__ == "__main__":
    unittest.main()
