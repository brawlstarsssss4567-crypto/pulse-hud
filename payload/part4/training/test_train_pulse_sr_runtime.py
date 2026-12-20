import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from train_pulse_sr import (
        build_adamw_optimizer,
        resolve_amp_precision,
    )


@unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
class PulseSrRuntimeOptimizationTests(unittest.TestCase):
    def test_cpu_uses_fp32_regardless_of_auto_amp_selection(self):
        dtype, name = resolve_amp_precision(torch.device("cpu"), "auto")
        self.assertIs(dtype, torch.float32)
        self.assertEqual(name, "fp32")

    def test_cuda_auto_prefers_bf16_when_supported(self):
        dtype, name = resolve_amp_precision(
            torch.device("cuda"), "auto", bf16_supported=True
        )
        self.assertIs(dtype, torch.bfloat16)
        self.assertEqual(name, "bf16")

    def test_cuda_auto_falls_back_to_fp16_without_bf16_support(self):
        dtype, name = resolve_amp_precision(
            torch.device("cuda"), "auto", bf16_supported=False
        )
        self.assertIs(dtype, torch.float16)
        self.assertEqual(name, "fp16")

    def test_explicit_fp16_is_preserved_for_reproducible_comparison(self):
        dtype, name = resolve_amp_precision(
            torch.device("cuda"), "fp16", bf16_supported=True
        )
        self.assertIs(dtype, torch.float16)
        self.assertEqual(name, "fp16")

    def test_explicit_bf16_is_rejected_when_not_supported(self):
        with self.assertRaisesRegex(ValueError, "does not report BF16 support"):
            resolve_amp_precision(
                torch.device("cuda"), "bf16", bf16_supported=False
            )

    def test_cpu_optimizer_uses_portable_adamw_fallback(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer, implementation = build_adamw_optimizer(
            [parameter], learning_rate=1e-3, weight_decay=1e-5,
            device=torch.device("cpu"),
        )
        self.assertEqual(implementation, "standard")
        optimizer.zero_grad(set_to_none=True)
        parameter.grad = torch.tensor([1.0])
        optimizer.step()
        self.assertLess(float(parameter.item()), 1.0)


if __name__ == "__main__":
    unittest.main()
