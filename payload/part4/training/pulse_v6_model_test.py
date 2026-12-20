from __future__ import annotations
import unittest,torch
from torch.nn import functional as F
from astra_v6_model import PULSE_DLSS_V6_ARCHITECTURE_VERSION,PULSEDLSSV6ReconstructionNet
from compare_pulse_v5_v6 import compare_v5_v6
from export_model_support import V6_ARCHITECTURE,build_export_model
class PulseV6Tests(unittest.TestCase):
    def model(self): return PULSEDLSSV6ReconstructionNet(channels=16,blocks=2)
    def test_identity_version_and_mobile_capacity(self):
        model=PULSEDLSSV6ReconstructionNet(); self.assertEqual(PULSE_DLSS_V6_ARCHITECTURE_VERSION,6)
        self.assertLess(sum(p.numel() for p in model.parameters()),200_000)
        mobile=PULSEDLSSV6ReconstructionNet(channels=40,blocks=8)
        self.assertLess(sum(p.numel() for p in mobile.parameters()),200_000)
        self.assertAlmostEqual(mobile.architecture_config["detail_residual_scale"],0.15)
        self.assertAlmostEqual(mobile.architecture_config["confidence_bias_init"],1.0)
    def test_zero_head_is_exact_bicubic_and_confidence_starts_trainable(self):
        model=self.model().eval(); low=torch.rand(2,3,13,17)
        with torch.no_grad():
            aux=model.forward_with_aux(low); out=aux["prediction"]
            base=F.interpolate(low,scale_factor=2,mode="bicubic",align_corners=False).clamp(0,1)
        torch.testing.assert_close(out,base,rtol=0,atol=0)
        self.assertEqual(tuple(out.shape),(2,3,26,34))
        expected=torch.sigmoid(torch.tensor(1.0))
        torch.testing.assert_close(aux["confidence"].mean(),expected,rtol=1e-5,atol=1e-5)
    def test_adaptive_weights_are_normalized(self):
        with torch.no_grad(): out=self.model().eval().forward_with_aux(torch.rand(2,3,8,11))
        torch.testing.assert_close(out["scale_weights"].sum(1),torch.ones(2,1,1),rtol=1e-6,atol=1e-6)
        torch.testing.assert_close(out["kernel_weights"].sum(2),torch.ones(2,2,1,1),rtol=1e-6,atol=1e-6)
    def test_trainable_path_and_checkpointing(self):
        model=self.model().train(); model.set_gradient_checkpointing(True); model(torch.rand(1,3,8,8)).square().mean().backward()
        grad=model.detail_head.weight.grad; self.assertIsNotNone(grad); self.assertTrue(torch.isfinite(grad).all()); self.assertGreater(grad.abs().sum().item(),0)
    def test_input_and_capacity_validation(self):
        with self.assertRaises(ValueError): self.model()(torch.rand(1,4,8,8))
        with self.assertRaises(ValueError): PULSEDLSSV6ReconstructionNet(channels=4)
        with self.assertRaises(ValueError): PULSEDLSSV6ReconstructionNet(blocks=13)
        with self.assertRaises(ValueError): PULSEDLSSV6ReconstructionNet(detail_residual_scale=0.0)
        with self.assertRaises(ValueError): PULSEDLSSV6ReconstructionNet(confidence_bias_init=9.0)
    def test_export_factory_restores_legacy_and_retuned_v6_configs(self):
        legacy={"channels":16,"blocks":2}
        old_model,name,ver=build_export_model({"architecture":V6_ARCHITECTURE,"model_architecture_version":6,"architecture_config":legacy})
        self.assertIsInstance(old_model,PULSEDLSSV6ReconstructionNet)
        self.assertAlmostEqual(old_model.architecture_config["detail_residual_scale"],0.10)
        self.assertAlmostEqual(old_model.architecture_config["confidence_bias_init"],0.0)
        self.assertEqual(name,V6_ARCHITECTURE); self.assertEqual(ver,6)
        retuned={"channels":40,"blocks":8,"detail_residual_scale":0.15,"confidence_bias_init":1.0}
        new_model,name,ver=build_export_model({"architecture":V6_ARCHITECTURE,"model_architecture_version":6,"architecture_config":retuned})
        self.assertEqual(new_model.architecture_config,retuned)
        self.assertEqual(name,V6_ARCHITECTURE); self.assertEqual(ver,6)
    def test_comparator_requires_same_frozen_pairs(self):
        base={"dataset_provenance":"Pinned CC0 evaluation corpus","benchmark_pairs_sha256":"a"*64,"checkpoint_sha256":"c"*64,
              "inference_abi":"PULSE_ANDROID_X2_TILE_64X64","tile_size":64,"scale_factor":2,"images_evaluated":1,
              "per_image":[{"image":"scene.png","gain_db":0.1,"ssim_gain":0.01}]}
        v5=dict(base,model="PULSEAstraSpatialReconstructionNet-x2",model_architecture_version=5,pulse_global_psnr_db=30,pulse_mean_ssim=.9)
        v6=dict(base,model=V6_ARCHITECTURE,model_architecture_version=6,pulse_global_psnr_db=30.2,pulse_mean_ssim=.91)
        self.assertAlmostEqual(compare_v5_v6(v5,v6)["quality"]["psnr_gain_db"],.2)
        with self.assertRaisesRegex(ValueError,"byte-identical"): compare_v5_v6(v5,dict(v6,benchmark_pairs_sha256="b"*64))
if __name__=="__main__": unittest.main()
