from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from astra_spatial_model import PULSEAstraSpatialReconstructionNet
from astra_warm_start import warm_start_astra_v6_to_astra_v6, warm_start_v4_to_astra
from model import PULSEReconstructionNet


class AstraWarmStartTests(unittest.TestCase):
    def make_source(self, model: PULSEAstraSpatialReconstructionNet) -> dict[str, torch.Tensor]:
        target = model.state_dict()
        source: dict[str, torch.Tensor] = {
            "stem.weight": torch.full_like(target["stem.weight"], 0.125),
            "stem.bias": torch.full_like(target["stem.bias"], 0.125),
            "shallow.weight": torch.full_like(target["shallow.weight"], 0.125),
            "shallow.bias": torch.full_like(target["shallow.bias"], 0.125),
            "body_tail.weight": torch.full_like(target["body_tail.weight"], 0.125),
            "body_tail.bias": torch.full_like(target["body_tail.bias"], 0.125),
            "upsample.0.weight": torch.full_like(target["upsample.0.weight"], 0.125),
            "upsample.0.bias": torch.full_like(target["upsample.0.bias"], 0.125),
            "output.weight": torch.full_like(target["output.weight"], 0.125),
            "output.bias": torch.full_like(target["output.bias"], 0.125),
            "refine.weight": torch.full_like(target["refine.weight"], 0.125),
            "refine.bias": torch.full_like(target["refine.bias"], 0.125),
            "context.global_projection.weight": torch.full_like(target["context.global_projection.weight"], 0.125),
            "context.global_projection.bias": torch.full_like(target["context.global_projection.bias"], 0.125),
            "context.fusion.weight": torch.full_like(target["context.fusion.weight"], 0.125),
            "context.fusion.bias": torch.full_like(target["context.fusion.bias"], 0.125),
        }
        target_block_count = (
            model.architecture_config["groups"] * model.architecture_config["blocks_per_group"]
        )
        source_block_count = 12 if model.architecture_config["groups"] == 4 else target_block_count
        for target_index in range(target_block_count):
            source_index = round(
                target_index * (source_block_count - 1) / max(1, target_block_count - 1)
            )
            target_group, target_block = divmod(
                target_index, model.architecture_config["blocks_per_group"]
            )
            for source_layer, target_layer in (("convs.0", "conv1"), ("convs.1", "conv2"), ("fusion", "fusion")):
                for suffix in ("weight", "bias"):
                    source[f"body.{source_index}.{source_layer}.{suffix}"] = torch.full_like(
                        target[f"groups.{target_group}.{target_block}.{target_layer}.{suffix}"], 0.125
                    )
        source["feature_fusion.weight"] = torch.full_like(target["group_fusion.weight"], 0.25)
        source["feature_fusion.bias"] = torch.full_like(target["group_fusion.bias"], 0.25)
        source["context.local.fusion.weight"] = torch.full_like(
            target["context.local.fusion.weight"], 0.375
        )
        source["context.local.fusion.bias"] = torch.full_like(
            target["context.local.fusion.bias"], 0.375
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
            channels=16, groups=4, blocks_per_group=3, growth_channels=8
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
        self.assertEqual(report["target_architecture_version"], 6)
        self.assertGreaterEqual(report["target_parameter_coverage"], 0.35)
        self.assertFalse(report["optimizer_state_imported"])
        self.assertTrue(report["loaded_tensor_count"] > 10)
        self.assertEqual(report["method"], "audited_v4_to_v5_astra_tensor_transfer_v3")
        fusion_mapping = [
            item for item in report["loaded_tensors"]
            if item["target"] == "group_fusion.weight"
        ]
        self.assertEqual(len(fusion_mapping), 1)
        self.assertEqual(fusion_mapping[0]["source"], "feature_fusion.weight")
        self.assertEqual(
            fusion_mapping[0]["mapping"], "exact_v4_four_stage_fusion_transfer"
        )
        self.assertNotIn("group_fusion=mean_identity", report["neutral_initializations"])
        torch.testing.assert_close(
            model.stem.weight,
            torch.full_like(model.stem.weight, 0.125),
        )
        torch.testing.assert_close(
            model.group_fusion.weight,
            torch.full_like(model.group_fusion.weight, 0.25),
        )
        torch.testing.assert_close(
            model.shallow.weight,
            torch.full_like(model.shallow.weight, 0.125),
        )
        torch.testing.assert_close(
            model.refine.weight,
            torch.full_like(model.refine.weight, 0.125),
        )
        local_fusion_mapping = [
            item for item in report["loaded_tensors"]
            if item["target"] == "context.local.fusion.weight"
        ]
        self.assertEqual(len(local_fusion_mapping), 1)
        self.assertEqual(local_fusion_mapping[0]["mapping"], "same_role_same_shape")
        torch.testing.assert_close(
            model.context.local.fusion.weight,
            torch.full_like(model.context.local.fusion.weight, 0.375),
        )

    def test_aligned_warm_start_reproduces_v4_forward_before_finetuning(self):
        v4 = PULSEReconstructionNet(
            channels=16, blocks=12, growth_channels=8
        ).eval()
        astra = self.make_model().eval()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "real-v4.pt"
            metrics = root / "real-v4-metrics.json"
            torch.save(v4.state_dict(), checkpoint)
            metrics.write_text(json.dumps({
                "architecture": "PULSEReconstructionNet-x2",
                "model_architecture_version": 4,
                "train_content_sha256": "a" * 64,
                "validation_content_sha256": "b" * 64,
                "validation_images_audited": 136,
            }), encoding="utf-8")
            report = warm_start_v4_to_astra(
                astra, checkpoint, metrics,
                expected_train_content_sha256="a" * 64,
                expected_validation_content_sha256="b" * 64,
            )
        self.assertEqual(report["loaded_tensor_count"], 110)
        self.assertEqual(report["skipped_tensors"], [])
        low = torch.rand(1, 3, 13, 15)
        with torch.no_grad():
            expected = v4(low)
            actual = astra(low)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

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
            data["model_architecture_version"] = 6
            metrics.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "measured PULSE V4"):
                warm_start_v4_to_astra(
                    model, checkpoint, metrics,
                    expected_train_content_sha256="a" * 64,
                    expected_validation_content_sha256="b" * 64,
                )


    def test_astra_v6_seed_transfers_weights_with_fresh_training_state(self):
        source_model = self.make_model()
        with torch.no_grad():
            source_model.stem.weight.fill_(0.375)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "astra-v6.pt"
            metrics = root / "astra-v6-training-metrics.json"
            torch.save(source_model.state_dict(), checkpoint)
            metrics.write_text(json.dumps({
                "architecture": "PULSEAstraSpatialReconstructionNet-x2",
                "model_architecture_version": 6,
                "architecture_config": source_model.architecture_config,
                "train_content_sha256": "c" * 64,
                "validation_content_sha256": "b" * 64,
            }), encoding="utf-8")
            target_model = self.make_model()
            report = warm_start_astra_v6_to_astra_v6(
                target_model,
                checkpoint,
                metrics,
                expected_validation_content_sha256="b" * 64,
            )
        self.assertEqual(
            report["method"],
            "audited_astra_v6_to_astra_v6_weight_transfer_v1",
        )
        self.assertEqual(report["loaded_tensor_count"], len(source_model.state_dict()))
        self.assertFalse(report["optimizer_state_imported"])
        self.assertFalse(report["ema_state_imported"])
        self.assertTrue(report["training_split_may_change"])
        torch.testing.assert_close(
            target_model.stem.weight,
            torch.full_like(target_model.stem.weight, 0.375),
        )

    def test_astra_v6_seed_requires_identical_validation_content(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "astra-v6.pt"
            metrics = root / "astra-v6-training-metrics.json"
            torch.save(model.state_dict(), checkpoint)
            metrics.write_text(json.dumps({
                "architecture": "PULSEAstraSpatialReconstructionNet-x2",
                "model_architecture_version": 6,
                "architecture_config": model.architecture_config,
                "train_content_sha256": "c" * 64,
                "validation_content_sha256": "b" * 64,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "validation content fingerprint"):
                warm_start_astra_v6_to_astra_v6(
                    self.make_model(),
                    checkpoint,
                    metrics,
                    expected_validation_content_sha256="d" * 64,
                )

    def test_astra_v6_seed_rejects_architecture_config_mismatch(self):
        model = self.make_model()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "astra-v6.pt"
            metrics = root / "astra-v6-training-metrics.json"
            torch.save(model.state_dict(), checkpoint)
            config = dict(model.architecture_config)
            config["channels"] += 8
            metrics.write_text(json.dumps({
                "architecture": "PULSEAstraSpatialReconstructionNet-x2",
                "model_architecture_version": 6,
                "architecture_config": config,
                "train_content_sha256": "c" * 64,
                "validation_content_sha256": "b" * 64,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "architecture_config"):
                warm_start_astra_v6_to_astra_v6(
                    self.make_model(),
                    checkpoint,
                    metrics,
                    expected_validation_content_sha256="b" * 64,
                )


if __name__ == "__main__":
    unittest.main()
