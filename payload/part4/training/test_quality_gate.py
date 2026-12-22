import unittest

from quality_gate import assess_quality_gate, MIN_TRAIN_IMAGES


class QualityGateTests(unittest.TestCase):
    def metrics(self):
        return {
            "model": "PULSEReconstructionNet-x2",
            "scale_factor": 2,
            "inference_abi": "PULSE_ANDROID_X2_TILE_64X64",
            "tile_size": 64,
            "checkpoint_sha256": "a" * 64,
            "images_evaluated": 136,
            "pulse_global_psnr_db": 35.2,
            "bicubic_global_psnr_db": 35.0,
            "pulse_mean_ssim": 0.91,
            "bicubic_mean_ssim": 0.90,
            "p10_image_gain_db": -0.05,
            "p10_image_ssim_gain": -0.001,
            "psnr_regression_fraction": 0.05,
            "inference_abi": "PULSE_ANDROID_X2_TILE_64X64",
            "tile_size": 64,
            "dataset_provenance": "Phips/lucid-val-512 CC0-1.0 held-out validation.",
        }

    def training(self):
        return {
            "train_images_used": MIN_TRAIN_IMAGES,
            "train_images_audited": MIN_TRAIN_IMAGES,
            "validation_images_audited": 136,
            "train_sample_unit": "LUCID_TILE",
            "dataset_audit_sha256": "b" * 64,
            "dataset_provenance": "Phips/lucid-cc0-v2 CC0-1.0 training tiles.",
            "epochs": 20,
        }

    def test_passes_only_with_real_psnr_ssim_and_audited_training_scale(self):
        result = assess_quality_gate(self.metrics(), "a" * 64, self.training())
        self.assertEqual(result["status"], "PASS")
        self.assertAlmostEqual(result["gain_db"], 0.2)
        self.assertAlmostEqual(result["ssim_gain"], 0.01)
        self.assertEqual(result["train_images"], MIN_TRAIN_IMAGES)
        self.assertEqual(result["db_gain_analysis"]["target_gain_db"], 10.0)
        self.assertFalse(result["db_gain_analysis"]["target_reached"])
        self.assertEqual(result["db_gain_analysis"]["gain_class"], "SMALL_GAIN")

    def test_rejects_point_zero_one_db_as_below_the_existing_research_threshold(self):
        metrics = self.metrics()
        metrics["pulse_global_psnr_db"] = 35.01
        metrics["bicubic_global_psnr_db"] = 35.0
        result = assess_quality_gate(metrics, "a" * 64, self.training())
        self.assertEqual(result["status"], "BELOW_BICUBIC")
        self.assertEqual(result["db_gain_analysis"]["gain_class"], "MICRO_GAIN_NOT_A_MILESTONE")
        self.assertFalse(result["db_gain_analysis"]["target_reached"])

    def test_marks_ten_db_as_the_stretch_target_only_when_measured(self):
        metrics = self.metrics()
        metrics["pulse_global_psnr_db"] = 45.0
        metrics["bicubic_global_psnr_db"] = 35.0
        result = assess_quality_gate(metrics, "a" * 64, self.training())
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["db_gain_analysis"]["target_reached"])
        self.assertAlmostEqual(result["db_gain_analysis"]["mse_ratio_vs_baseline"], 0.1)

    def test_lucid_tile_count_is_not_reported_as_original_source_photo_count(self):
        result = assess_quality_gate(self.metrics(), "a" * 64, self.training())
        self.assertEqual(result["training_source_type"], "lucid")
        self.assertEqual(result["train_images"], MIN_TRAIN_IMAGES)
        self.assertIsNone(result["train_source_images"])

    def test_accepts_audited_astra_v5_spatial_benchmark(self):
        metrics = self.metrics()
        metrics["model"] = "PULSEAstraSpatialReconstructionNet-x2"
        metrics["model_architecture_version"] = 5
        training = self.training()
        training["architecture"] = "PULSEAstraSpatialReconstructionNet-x2"
        training["model_architecture_version"] = 5
        result = assess_quality_gate(metrics, "a" * 64, training)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["inference_abi"], "PULSE_ANDROID_X2_TILE_64X64")

    def test_rejects_mismatched_astra_v5_architecture_version(self):
        metrics = self.metrics()
        metrics["model"] = "PULSEAstraSpatialReconstructionNet-x2"
        metrics["model_architecture_version"] = 4
        with self.assertRaisesRegex(ValueError, "architecture version"):
            assess_quality_gate(metrics, "a" * 64, self.training())

    def test_rejects_v5_training_metrics_paired_with_v4_benchmark(self):
        training = self.training()
        training["architecture"] = "PULSEAstraSpatialReconstructionNet-x2"
        with self.assertRaisesRegex(ValueError, "architectures do not match"):
            assess_quality_gate(self.metrics(), "a" * 64, training)

    def test_blocks_absolute_psnr_below_35_db_target(self):
        metrics = self.metrics()
        metrics["pulse_global_psnr_db"] = 34.999
        metrics["bicubic_global_psnr_db"] = 34.8
        self.assertEqual(
            assess_quality_gate(metrics, "a" * 64, self.training())["status"],
            "BELOW_TARGET_PSNR",
        )

    def test_reports_absolute_psnr_target(self):
        result = assess_quality_gate(self.metrics(), "a" * 64, self.training())
        self.assertEqual(result["absolute_psnr_db"], 35.2)
        self.assertEqual(result["minimum_absolute_psnr_db"], 35.0)

    def test_blocks_small_training_pilot(self):
        training = self.training()
        training["train_images_used"] = 128
        training["train_images_audited"] = 128
        training["epochs"] = 1
        result = assess_quality_gate(self.metrics(), "a" * 64, training)
        self.assertEqual(result["status"], "INSUFFICIENT_TRAINING_SCALE")
        self.assertAlmostEqual(result["gain_db"], 0.2)
        self.assertAlmostEqual(result["ssim_gain"], 0.01)

    def test_blocks_duplicate_inflated_file_count(self):
        training = self.training()
        training["train_images_used"] = MIN_TRAIN_IMAGES
        training["train_images_audited"] = MIN_TRAIN_IMAGES - 1
        self.assertEqual(
            assess_quality_gate(self.metrics(), "a" * 64, training)["status"],
            "INSUFFICIENT_TRAINING_SCALE",
        )

    def test_rejects_non_lucid_training_unit(self):
        training = self.training()
        training["train_sample_unit"] = "IMAGE_FILE"
        with self.assertRaisesRegex(ValueError, "LUCID_TILE"):
            assess_quality_gate(self.metrics(), "a" * 64, training)

    def streaming_training(self):
        training = self.training()
        training.update({
            "train_images_audited": MIN_TRAIN_IMAGES,
            "train_source_images_used": MIN_TRAIN_IMAGES,
            "train_index_tiles_used": MIN_TRAIN_IMAGES,
            "train_images_used": MIN_TRAIN_IMAGES,
            "train_sample_unit": "SOURCE_IMAGE_RANDOM_PATCH",
            "dataset_provenance": "SQLite streaming corpus; per-image rights and source IDs verified.",
            "streaming_index_schema": 2,
            "index_fingerprint": "c" * 64,
            "train_license_counts": {"CC0-1.0": MIN_TRAIN_IMAGES},
            "source_group_split_verified": True,
        })
        return training

    def test_accepts_audited_streaming_training_contract_at_the_same_scale_gate(self):
        result = assess_quality_gate(self.metrics(), "a" * 64, self.streaming_training())
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["training_source_type"], "streaming")
        self.assertEqual(result["train_images"], MIN_TRAIN_IMAGES)

    def test_virtual_crops_do_not_inflate_unique_source_image_gate(self):
        training = self.streaming_training()
        training["train_images_audited"] = 1000
        training["train_source_images_used"] = 1000
        training["train_index_tiles_used"] = 1000
        training["train_images_used"] = MIN_TRAIN_IMAGES
        training["train_corpus_images_audited"] = 1000
        result = assess_quality_gate(self.metrics(), "a" * 64, training)
        self.assertEqual(result["status"], "INSUFFICIENT_TRAINING_SCALE")
        self.assertEqual(result["train_images"], 1000)

    def test_one_photo_with_many_tiles_does_not_inflate_unique_source_count(self):
        training = self.streaming_training()
        training["train_source_images_used"] = 1000
        training["train_index_tiles_used"] = MIN_TRAIN_IMAGES
        training["train_images_used"] = MIN_TRAIN_IMAGES
        result = assess_quality_gate(self.metrics(), "a" * 64, training)
        self.assertEqual(result["status"], "INSUFFICIENT_TRAINING_SCALE")
        self.assertEqual(result["train_images"], 1000)
        self.assertEqual(result["training_tiles"], MIN_TRAIN_IMAGES)

    def test_rejects_unapproved_streaming_license(self):
        training = self.streaming_training()
        training["train_license_counts"] = {"UNKNOWN-LICENSE": MIN_TRAIN_IMAGES}
        with self.assertRaisesRegex(ValueError, "Unapproved streaming training license"):
            assess_quality_gate(self.metrics(), "a" * 64, training)

    def test_rejects_missing_dataset_audit_digest(self):
        training = self.training()
        training["dataset_audit_sha256"] = "not-a-hash"
        with self.assertRaisesRegex(ValueError, "audit SHA-256"):
            assess_quality_gate(self.metrics(), "a" * 64, training)

    def test_rejects_benchmark_from_non_android_execution_path(self):
        metrics = self.metrics()
        metrics["inference_abi"] = "WHOLE_IMAGE_FORWARD"
        with self.assertRaisesRegex(ValueError, "exact Android 64x64 tile"):
            assess_quality_gate(metrics, "a" * 64, self.training())

    def test_rejects_wrong_android_tile_size(self):
        metrics = self.metrics()
        metrics["tile_size"] = 128
        with self.assertRaisesRegex(ValueError, "exact Android 64x64 tile"):
            assess_quality_gate(metrics, "a" * 64, self.training())

    def test_rejects_missing_training_provenance(self):
        training = self.training()
        training["dataset_provenance"] = "unknown source"
        with self.assertRaisesRegex(ValueError, "Training provenance"):
            assess_quality_gate(self.metrics(), "a" * 64, training)

    def test_blocks_insufficient_validation_coverage(self):
        metrics = self.metrics()
        training = self.training()
        training["validation_images_audited"] = 20
        self.assertEqual(
            assess_quality_gate(metrics, "a" * 64, training)["status"],
            "INSUFFICIENT_VALIDATION_COVERAGE",
        )

    def test_blocks_duplicate_inflated_benchmark_rows(self):
        metrics = self.metrics()
        training = self.training()
        training["validation_images_audited"] = 135
        self.assertEqual(
            assess_quality_gate(metrics, "a" * 64, training)["status"],
            "INSUFFICIENT_VALIDATION_COVERAGE",
        )

    def test_blocks_model_below_bicubic_psnr(self):
        metrics = self.metrics()
        metrics["pulse_global_psnr_db"] = 35.1
        metrics["bicubic_global_psnr_db"] = 35.2
        self.assertEqual(
            assess_quality_gate(metrics, "a" * 64, self.training())["status"],
            "BELOW_BICUBIC",
        )

    def test_blocks_model_with_ssim_regression(self):
        metrics = self.metrics()
        metrics["pulse_mean_ssim"] = 0.899
        self.assertEqual(
            assess_quality_gate(metrics, "a" * 64, self.training())["status"],
            "BELOW_BICUBIC",
        )

    def test_rejects_checkpoint_mismatch(self):
        with self.assertRaisesRegex(ValueError, "checkpoint hash"):
            assess_quality_gate(self.metrics(), "c" * 64, self.training())

    def test_rejects_missing_benchmark_provenance(self):
        metrics = self.metrics()
        metrics["dataset_provenance"] = ""
        with self.assertRaisesRegex(ValueError, "Benchmark provenance"):
            assess_quality_gate(metrics, "a" * 64, self.training())

    def test_blocks_bad_lower_tail_scene_quality(self):
        metrics = self.metrics()
        metrics["p10_image_gain_db"] = -0.51
        self.assertEqual(
            assess_quality_gate(metrics, "a" * 64, self.training())["status"],
            "SCENE_QUALITY_REGRESSION",
        )

    def test_blocks_too_many_significant_scene_regressions(self):
        metrics = self.metrics()
        metrics["psnr_regression_fraction"] = 0.251
        self.assertEqual(
            assess_quality_gate(metrics, "a" * 64, self.training())["status"],
            "SCENE_QUALITY_REGRESSION",
        )

    def test_blocks_ssim_regression_in_lower_tail(self):
        metrics = self.metrics()
        metrics["p10_image_ssim_gain"] = -0.021
        self.assertEqual(
            assess_quality_gate(metrics, "a" * 64, self.training())["status"],
            "SCENE_QUALITY_REGRESSION",
        )

    def test_ssim_delta_uses_full_difference_domain_before_thresholding(self):
        metrics = self.metrics()
        metrics["p10_image_ssim_gain"] = -1.1
        self.assertEqual(
            assess_quality_gate(metrics, "a" * 64, self.training())["status"],
            "SCENE_QUALITY_REGRESSION",
        )

    def test_rejects_non_finite_distribution_metrics(self):
        metrics = self.metrics()
        metrics["p10_image_gain_db"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Per-scene"):
            assess_quality_gate(metrics, "a" * 64, self.training())

    def test_rejects_non_finite_metrics(self):
        metrics = self.metrics()
        metrics["pulse_global_psnr_db"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            assess_quality_gate(metrics, "a" * 64, self.training())


    def v6_metrics(self):
        metrics = self.metrics()
        metrics["model"] = "PULSEV6SpatialNet-x2"
        metrics["model_architecture_version"] = 6
        return metrics

    def v6_training(self):
        training = self.training()
        training.update({
            "architecture": "PULSEV6SpatialNet-x2",
            "model_architecture_version": 6,
            "train_sample_unit": "LUCID_SOURCE_PHOTO",
            "dataset_provenance": "Phips/lucid-cc0-v2 historical union + Phips/lucid-cc0-v2-hc-512 CC0-1.0.",
            "train_source_images_used": MIN_TRAIN_IMAGES,
            "train_index_tiles_used": MIN_TRAIN_IMAGES,
            "source_group_split_verified": True,
            "source_group_split_manifest_sha256": "c" * 64,
            "train_license_counts": {"CC0-1.0": MIN_TRAIN_IMAGES},
            "validation_license_counts": {"CC0-1.0": 136},
        })
        return training

    def test_accepts_v6_source_photo_training_only_with_full_quality_and_scale(self):
        result = assess_quality_gate(self.v6_metrics(), "a" * 64, self.v6_training())
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["training_source_type"], "lucid_source_photo")
        self.assertEqual(result["train_source_images"], MIN_TRAIN_IMAGES)
        self.assertEqual(result["training_sample_unit"], "LUCID_SOURCE_PHOTO")

    def test_v6_gate_rejects_a_small_source_photo_dataset(self):
        training = self.v6_training()
        training["train_source_images_used"] = 6782
        training["train_index_tiles_used"] = 6782
        training["train_images_used"] = 6782
        training["train_images_audited"] = 6782
        result = assess_quality_gate(self.v6_metrics(), "a" * 64, training)
        self.assertEqual(result["status"], "INSUFFICIENT_TRAINING_SCALE")

    def test_v6_gate_rejects_legacy_tile_contract(self):
        training = self.v6_training()
        training["train_sample_unit"] = "LUCID_TILE"
        with self.assertRaisesRegex(ValueError, "LUCID_SOURCE_PHOTO"):
            assess_quality_gate(self.v6_metrics(), "a" * 64, training)

    def test_v6_gate_rejects_missing_source_split_fingerprint(self):
        training = self.v6_training()
        training["source_group_split_manifest_sha256"] = ""
        with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
            assess_quality_gate(self.v6_metrics(), "a" * 64, training)


if __name__ == "__main__":
    unittest.main()
