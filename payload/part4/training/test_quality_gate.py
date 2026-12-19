import unittest
from quality_gate import assess_quality_gate
class QualityGateTests(unittest.TestCase):
    def metrics(self):
        return {"model":"PULSEReconstructionNet-x2","scale_factor":2,"checkpoint_sha256":"a"*64,
                "images_evaluated":136,"pulse_global_psnr_db":31.2,"bicubic_global_psnr_db":31.0,
                "pulse_mean_ssim":0.91,"bicubic_mean_ssim":0.90,"dataset_provenance":"LUCID val-512 CC0-1.0 held-out validation."}
    def test_passes_only_with_real_psnr_and_ssim_margin(self):
        r=assess_quality_gate(self.metrics(),"a"*64); self.assertEqual(r["status"],"PASS")
        self.assertAlmostEqual(r["gain_db"],0.2); self.assertAlmostEqual(r["ssim_gain"],0.01)
    def test_blocks_model_below_bicubic_psnr(self):
        m=self.metrics(); m["pulse_global_psnr_db"]=30.9
        self.assertEqual(assess_quality_gate(m,"a"*64)["status"],"BELOW_BICUBIC")
    def test_blocks_model_with_ssim_regression(self):
        m=self.metrics(); m["pulse_mean_ssim"]=0.899
        self.assertEqual(assess_quality_gate(m,"a"*64)["status"],"BELOW_BICUBIC")
    def test_blocks_insufficient_validation_coverage(self):
        m=self.metrics(); m["images_evaluated"]=20
        self.assertEqual(assess_quality_gate(m,"a"*64)["status"],"INSUFFICIENT_VALIDATION_COVERAGE")
    def test_rejects_checkpoint_mismatch(self):
        with self.assertRaisesRegex(ValueError,"checkpoint hash"): assess_quality_gate(self.metrics(),"b"*64)
    def test_rejects_missing_benchmark_provenance(self):
        m=self.metrics(); m["dataset_provenance"]=""
        with self.assertRaisesRegex(ValueError,"provenance"): assess_quality_gate(m,"a"*64)
    def test_rejects_non_finite_metrics(self):
        m=self.metrics(); m["pulse_global_psnr_db"]=float("nan")
        with self.assertRaisesRegex(ValueError,"finite"): assess_quality_gate(m,"a"*64)
if __name__=="__main__": unittest.main()
