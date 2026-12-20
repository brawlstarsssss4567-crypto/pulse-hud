import math
import unittest

from db_metrics import analyze_psnr_gain


class PsnrGainDiagnosticsTests(unittest.TestCase):
    def test_ten_db_means_ninety_percent_mse_reduction(self):
        report = analyze_psnr_gain(38.0, 28.0)
        self.assertTrue(report["target_reached"])
        self.assertEqual(report["gain_class"], "TEN_DB_TARGET_REACHED")
        self.assertAlmostEqual(report["mse_ratio_vs_baseline"], 0.1, places=12)
        self.assertAlmostEqual(report["mse_reduction_fraction_vs_baseline"], 0.9, places=12)
        self.assertAlmostEqual(report["required_candidate_psnr_db"], 38.0)
        self.assertAlmostEqual(report["additional_mse_reduction_factor_needed"], 1.0)

    def test_point_zero_one_db_is_a_micro_gain_not_a_milestone(self):
        report = analyze_psnr_gain(28.01, 28.0)
        self.assertFalse(report["target_reached"])
        self.assertEqual(report["gain_class"], "MICRO_GAIN_NOT_A_MILESTONE")
        self.assertAlmostEqual(report["mse_ratio_vs_baseline"], math.pow(10.0, -0.001))
        self.assertGreater(report["additional_mse_reduction_factor_needed"], 9.9)
        self.assertGreater(report["additional_mse_reduction_fraction_needed"], 0.89)

    def test_negative_gain_is_reported_as_regression(self):
        report = analyze_psnr_gain(27.0, 28.0)
        self.assertEqual(report["gain_class"], "REGRESSION")
        self.assertLess(report["mse_reduction_fraction_vs_baseline"], 0.0)
        self.assertFalse(report["target_reached"])

    def test_material_gain_below_ten_db_is_not_marked_as_target(self):
        report = analyze_psnr_gain(30.0, 28.0)
        self.assertEqual(report["gain_class"], "MATERIAL_GAIN_BELOW_STRETCH_TARGET")
        self.assertFalse(report["target_reached"])

    def test_rejects_non_finite_values_and_non_positive_target(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            analyze_psnr_gain(float("nan"), 28.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            analyze_psnr_gain(38.0, 28.0, 0.0)


if __name__ == "__main__":
    unittest.main()
