import unittest

try:
    import torch
    from torch.nn import functional as F
except ImportError:
    torch = None
    F = None

if torch is not None:
    from model import (
        MODEL_ARCHITECTURE_VERSION,
        ChannelAttention,
        CrossScaleDetailFusion,
        AdaptiveStageFusion,
        PooledGlobalAttention,
        SpatialAttention,
        FixedFrequencyFeatures,
        MultiScaleContextBlock,
        PyramidContextBlock,
        PULSEReconstructionNet,
        ResidualDenseBlock,
    )


@unittest.skipIf(torch is None, "PyTorch is installed only in the model-training workflow")
class PULSEReconstructionModelTests(unittest.TestCase):
    def test_v5_unifies_frequency_dense_cross_scale_pyramid_and_pixelshuffle(self):
        model = PULSEReconstructionNet()
        self.assertEqual(MODEL_ARCHITECTURE_VERSION, 5)
        self.assertEqual(len(model.body), 12)
        self.assertTrue(all(isinstance(block, ResidualDenseBlock) for block in model.body))
        self.assertIsInstance(model.frequency_features, FixedFrequencyFeatures)
        self.assertEqual(model.stem.in_channels, 12)
        self.assertIsInstance(model.cross_scale_detail, CrossScaleDetailFusion)
        self.assertIsInstance(model.context, PyramidContextBlock)
        self.assertIsInstance(model.context.local, MultiScaleContextBlock)
        self.assertEqual(len(model.context.local.branches), 3)
        self.assertIsInstance(model.context.attention, ChannelAttention)
        self.assertIsInstance(model.stage_fusion, AdaptiveStageFusion)
        self.assertIsInstance(model.global_attention, PooledGlobalAttention)
        self.assertIsInstance(model.context.spatial_attention, SpatialAttention)
        self.assertEqual(model.global_attention.heads, 4)
        self.assertIsInstance(model.upsample[1], torch.nn.PixelShuffle)
        self.assertLess(sum(parameter.numel() for parameter in model.parameters()), 1_500_000)


    def test_fixed_frequency_features_preserve_rgb_and_emit_edge_channels(self):
        extractor = FixedFrequencyFeatures()
        rgb = torch.zeros(1, 3, 17, 19)
        rgb[:, :, 8:, :] = 1.0
        features = extractor(rgb)
        self.assertEqual(tuple(features.shape), (1, 12, 17, 19))
        torch.testing.assert_close(features[:, :3], rgb)
        self.assertGreater(float(features[:, 3:].abs().max()), 0.0)

    def test_channel_attention_is_identity_initialized(self):
        attention = ChannelAttention(16).eval()
        value = torch.rand(2, 16, 11, 13)
        with torch.no_grad():
            actual = attention(value)
        torch.testing.assert_close(actual, value, rtol=0.0, atol=1e-7)

    def test_cross_scale_detail_fusion_preserves_shape_and_backpropagates(self):
        fusion = CrossScaleDetailFusion(16).train()
        features = torch.rand(2, 16, 17, 19, requires_grad=True)
        cues = torch.rand(2, 9, 17, 19, requires_grad=True)
        actual = fusion(features, cues)
        self.assertEqual(tuple(actual.shape), tuple(features.shape))
        actual.square().mean().backward()
        self.assertIsNotNone(fusion.detail_projection[0].weight.grad)
        self.assertIsNotNone(fusion.gate[-1].weight.grad)
        self.assertIsNotNone(cues.grad)

    def test_cross_scale_detail_fusion_rejects_misaligned_cues(self):
        fusion = CrossScaleDetailFusion(16)
        with self.assertRaisesRegex(ValueError, "nine"):
            fusion(torch.rand(1, 16, 8, 8), torch.rand(1, 8, 8, 8))
        with self.assertRaisesRegex(ValueError, "align"):
            fusion(torch.rand(1, 16, 8, 8), torch.rand(1, 9, 7, 8))

    def test_adaptive_stage_fusion_learns_spatial_weights(self):
        fusion = AdaptiveStageFusion(16, stages=4).train()
        stages = [torch.rand(2, 16, 13, 15, requires_grad=True) for _ in range(4)]
        actual = fusion(stages)
        self.assertEqual(tuple(actual.shape), (2, 16, 13, 15))
        actual.square().mean().backward()
        self.assertIsNotNone(fusion.score.weight.grad)
        self.assertTrue(all(item.grad is not None for item in stages))

    def test_adaptive_stage_fusion_rejects_mismatched_stages(self):
        fusion = AdaptiveStageFusion(16, stages=4)
        with self.assertRaisesRegex(ValueError, "exactly 4"):
            fusion([torch.rand(1, 16, 8, 8)])
        with self.assertRaisesRegex(ValueError, "matching"):
            fusion([torch.rand(1, 16, 8, 8), torch.rand(1, 16, 8, 8),
                    torch.rand(1, 16, 7, 8), torch.rand(1, 16, 8, 8)])

    def test_pooled_global_attention_is_identity_initialized_and_backpropagates(self):
        attention = PooledGlobalAttention(16, heads=4, grid_size=4).train()
        value = torch.rand(2, 16, 17, 19, requires_grad=True)
        with torch.no_grad():
            identity = attention(value)
        torch.testing.assert_close(identity, value, rtol=0.0, atol=1e-7)
        attention(value).square().mean().backward()
        self.assertIsNotNone(attention.projection.weight.grad)
        self.assertIsNotNone(attention.qkv.weight.grad)

    def test_spatial_attention_is_identity_initialized(self):
        attention = SpatialAttention().eval()
        value = torch.rand(2, 16, 11, 13)
        torch.testing.assert_close(attention(value), value, rtol=0.0, atol=1e-7)

    def test_pyramid_context_handles_odd_spatial_dimensions_and_backpropagates(self):
        context = PyramidContextBlock(16).train()
        value = torch.rand(2, 16, 17, 19, requires_grad=True)
        actual = context(value)
        self.assertEqual(tuple(actual.shape), tuple(value.shape))
        actual.square().mean().backward()
        self.assertIsNotNone(context.half_scale[0].weight.grad)
        self.assertIsNotNone(context.quarter_scale[0].weight.grad)

    def test_rejects_invalid_architecture_dimensions(self):
        with self.assertRaisesRegex(ValueError, "channels"):
            PULSEReconstructionNet(channels=4)
        with self.assertRaisesRegex(ValueError, "blocks"):
            PULSEReconstructionNet(blocks=0)
        with self.assertRaisesRegex(ValueError, "growth_channels"):
            PULSEReconstructionNet(growth_channels=2)

    def test_psnr_loss_profile_optimizes_weighted_mse_only(self):
        from train_pulse_sr import combine_training_losses

        l1 = torch.tensor(0.20)
        mse = torch.tensor(0.01)
        edges = torch.tensor(0.30)
        actual = combine_training_losses(l1, mse, edges, "psnr", 8.0, 0.04)
        self.assertAlmostEqual(float(actual), 0.08, places=7)

    def test_balanced_loss_profile_preserves_l1_mse_and_edge_terms(self):
        from train_pulse_sr import combine_training_losses

        l1 = torch.tensor(0.20)
        mse = torch.tensor(0.01)
        edges = torch.tensor(0.30)
        actual = combine_training_losses(l1, mse, edges, "balanced", 8.0, 0.04)
        self.assertAlmostEqual(float(actual), 0.292, places=7)

    def test_loss_profile_rejects_unknown_value(self):
        from train_pulse_sr import combine_training_losses

        values = torch.tensor(0.1)
        with self.assertRaisesRegex(ValueError, "loss profile"):
            combine_training_losses(values, values, values, "unknown", 1.0, 1.0)

    def test_benchmark_degradation_profile_matches_pillow_without_random_noise(self):
        from train_pulse_sr import make_low_resolution, pillow_bicubic_downsample_x2

        target = torch.rand(2, 3, 128, 128)
        torch.manual_seed(7)
        first = make_low_resolution(target, training=True)
        torch.manual_seed(991)
        second = make_low_resolution(target, training=True)
        expected = pillow_bicubic_downsample_x2(target)
        torch.testing.assert_close(first, expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(second, expected, rtol=0.0, atol=0.0)

    def test_mixed_degradation_profile_is_opt_in(self):
        from train_pulse_sr import make_low_resolution

        target = torch.rand(1, 3, 128, 128)
        with self.assertRaisesRegex(ValueError, "degradation_profile"):
            make_low_resolution(target, training=True, degradation_profile="unknown")

    def test_training_bicubic_downsample_matches_pillow_lucid_filter(self):
        import numpy as np
        from PIL import Image
        from train_pulse_sr import pillow_bicubic_downsample_x2

        rng = np.random.default_rng(42)
        pixels = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        expected = np.asarray(
            Image.fromarray(pixels, mode="RGB").resize((64, 64), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        source = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        actual = pillow_bicubic_downsample_x2(source).squeeze(0).permute(1, 2, 0).numpy()
        self.assertLessEqual(float(np.max(np.abs(actual - expected))), 1.0 / 255.0)

    def test_pillow_bicubic_downsample_rejects_invalid_shapes(self):
        from train_pulse_sr import pillow_bicubic_downsample_x2
        with self.assertRaisesRegex(ValueError, "NCHW RGB"):
            pillow_bicubic_downsample_x2(torch.rand(1, 1, 128, 128))
        with self.assertRaisesRegex(ValueError, "even"):
            pillow_bicubic_downsample_x2(torch.rand(1, 3, 127, 128))

    def test_zero_initialized_residual_matches_bicubic_baseline(self):
        torch.manual_seed(7)
        model = PULSEReconstructionNet().eval()
        low = torch.rand(2, 3, 64, 64)
        with torch.no_grad():
            actual = model(low)
            expected = torch.clamp(
                F.interpolate(low, scale_factor=2.0, mode="bicubic", align_corners=False),
                0.0,
                1.0,
            )
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-7)

    def test_residual_head_learns_from_first_backward_pass(self):
        model = PULSEReconstructionNet().train()
        low = torch.rand(1, 3, 64, 64)
        target = torch.rand(1, 3, 128, 128)
        loss = F.mse_loss(model(low), target)
        loss.backward()
        self.assertIsNotNone(model.output.weight.grad)
        self.assertGreater(float(model.output.weight.grad.abs().sum()), 0.0)

    def test_dense_trunk_receives_gradient_after_output_head_is_opened(self):
        model = PULSEReconstructionNet().train()
        with torch.no_grad():
            model.output.weight.normal_(mean=0.0, std=0.01)
        low = torch.rand(1, 3, 64, 64)
        target = torch.rand(1, 3, 128, 128)
        F.mse_loss(model(low), target).backward()
        gradient = model.body[0].convs[0].weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_full_tile_dataset_produces_random_crops_for_epoch_level_diversity(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        from PIL import Image
        from train_pulse_sr import HighResolutionPatches

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pixels = np.arange(256 * 256 * 3, dtype=np.uint32).reshape(256, 256, 3)
            pixels = (pixels % 256).astype(np.uint8)
            Image.fromarray(pixels, mode="RGB").save(folder / "tile.png")
            dataset = HighResolutionPatches(folder, training=True)
            with patch("train_pulse_sr.random.randint", side_effect=[0, 0]), patch(
                "train_pulse_sr.random.random", return_value=1.0
            ):
                top_left = dataset[0]
            with patch("train_pulse_sr.random.randint", side_effect=[128, 128]), patch(
                "train_pulse_sr.random.random", return_value=1.0
            ):
                bottom_right = dataset[0]
            self.assertEqual(tuple(top_left.shape), (3, 128, 128))
            self.assertEqual(tuple(bottom_right.shape), (3, 128, 128))
            self.assertFalse(torch.equal(top_left, bottom_right))

    def test_gradient_accumulation_weights_partial_final_micro_batch(self):
        from train_pulse_sr import gradient_accumulation_window

        # 10 samples with batch size 4 produce micro-batches of 4, 4 and 2.
        self.assertEqual(gradient_accumulation_window(1, 3, 2, 4, 10), (8, False))
        self.assertEqual(gradient_accumulation_window(2, 3, 2, 4, 10), (8, True))
        self.assertEqual(gradient_accumulation_window(3, 3, 2, 4, 10), (2, True))

    def test_gradient_accumulation_can_be_disabled(self):
        from train_pulse_sr import gradient_accumulation_window

        self.assertEqual(gradient_accumulation_window(1, 3, 1, 4, 9), (4, True))
        self.assertEqual(gradient_accumulation_window(2, 3, 1, 4, 9), (4, True))
        self.assertEqual(gradient_accumulation_window(3, 3, 1, 4, 9), (1, True))

    def test_gradient_accumulation_rejects_invalid_loader_shape(self):
        from train_pulse_sr import gradient_accumulation_window

        with self.assertRaisesRegex(ValueError, "total_steps"):
            gradient_accumulation_window(1, 2, 2, 4, 9)
        with self.assertRaisesRegex(ValueError, "positive"):
            gradient_accumulation_window(1, 1, 0, 4, 2)

    def test_ema_smooths_parameters_and_copies_registered_buffers(self):
        from train_pulse_sr import update_ema

        source = torch.nn.BatchNorm2d(3)
        ema = torch.nn.BatchNorm2d(3)
        with torch.no_grad():
            for parameter in source.parameters():
                parameter.fill_(2.0)
            for parameter in ema.parameters():
                parameter.zero_()
            source.running_mean.fill_(1.0)
            source.running_var.fill_(3.0)
            source.num_batches_tracked.fill_(7)
            ema.running_mean.zero_()
            ema.running_var.zero_()
            ema.num_batches_tracked.fill_(1)

        update_ema(ema, source, decay=0.75)
        torch.testing.assert_close(ema.weight, torch.full_like(ema.weight, 0.5))
        torch.testing.assert_close(ema.bias, torch.full_like(ema.bias, 0.5))
        torch.testing.assert_close(ema.running_mean, source.running_mean)
        torch.testing.assert_close(ema.running_var, source.running_var)
        self.assertEqual(int(ema.num_batches_tracked), 7)

    def test_ema_zero_decay_copies_live_parameters(self):
        from train_pulse_sr import update_ema

        source = torch.nn.Linear(3, 2)
        ema = torch.nn.Linear(3, 2)
        with torch.no_grad():
            for parameter in source.parameters():
                parameter.fill_(1.25)
            for parameter in ema.parameters():
                parameter.zero_()
        update_ema(ema, source, decay=0.0)
        for actual, expected in zip(ema.parameters(), source.parameters()):
            torch.testing.assert_close(actual, expected)

    def test_ema_rejects_invalid_decay(self):
        from train_pulse_sr import update_ema

        model = torch.nn.Linear(2, 2)
        with self.assertRaisesRegex(ValueError, "decay"):
            update_ema(model, model, decay=1.0)

    def test_gradient_checkpointing_preserves_forward_and_backward(self):
        torch.manual_seed(19)
        reference = PULSEReconstructionNet().train()
        checkpointed = PULSEReconstructionNet().train()
        checkpointed.load_state_dict(reference.state_dict())
        with torch.no_grad():
            reference.output.weight.normal_(mean=0.0, std=0.01)
            reference.output.bias.normal_(mean=0.0, std=0.01)
            checkpointed.load_state_dict(reference.state_dict())
        checkpointed.set_gradient_checkpointing(True)

        low = torch.rand(1, 3, 64, 64)
        target = torch.rand(1, 3, 128, 128)
        reference_loss = F.mse_loss(reference(low), target)
        checkpointed_loss = F.mse_loss(checkpointed(low), target)
        torch.testing.assert_close(checkpointed_loss, reference_loss, rtol=0.0, atol=1e-7)

        reference_loss.backward()
        checkpointed_loss.backward()
        for (reference_name, reference_parameter), (checkpointed_name, checkpointed_parameter) in zip(
            reference.named_parameters(), checkpointed.named_parameters()
        ):
            self.assertEqual(reference_name, checkpointed_name)
            self.assertIsNotNone(checkpointed_parameter.grad)
            torch.testing.assert_close(
                checkpointed_parameter.grad, reference_parameter.grad, rtol=1e-5, atol=1e-7
            )

    def test_gradient_checkpointing_is_inactive_for_eval_inference(self):
        torch.manual_seed(23)
        model = PULSEReconstructionNet().eval()
        low = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            baseline = model(low)
            model.set_gradient_checkpointing(True)
            actual = model(low)
        torch.testing.assert_close(actual, baseline, rtol=0.0, atol=0.0)

    def test_resume_can_extend_epoch_target_with_a_new_cosine_phase(self):
        from train_pulse_sr import restore_training_scheduler

        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=20, eta_min=2e-5
        )
        for _ in range(20):
            optimizer.step()
            scheduler.step()
        previous_lr = optimizer.param_groups[0]["lr"]
        restored, extended = restore_training_scheduler(
            optimizer, scheduler.state_dict(), 20, 40, 2e-4
        )
        self.assertTrue(extended)
        self.assertEqual(restored.T_max, 20)
        self.assertEqual(restored.last_epoch, 0)
        self.assertGreater(optimizer.param_groups[0]["lr"], previous_lr)
        restart_lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        restored.step()
        self.assertLess(optimizer.param_groups[0]["lr"], restart_lr)

    def test_resume_same_epoch_target_restores_existing_schedule(self):
        from train_pulse_sr import restore_training_scheduler

        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=20, eta_min=2e-5
        )
        for _ in range(7):
            optimizer.step()
            scheduler.step()
        state = scheduler.state_dict()
        saved_lr = optimizer.param_groups[0]["lr"]
        restored, extended = restore_training_scheduler(optimizer, state, 20, 20, 2e-4)
        self.assertFalse(extended)
        self.assertEqual(restored.state_dict(), state)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], saved_lr, places=12)

    def test_resume_rejects_reducing_epoch_target(self):
        from train_pulse_sr import restore_training_scheduler

        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=40, eta_min=2e-5
        )
        with self.assertRaisesRegex(ValueError, "cannot reduce"):
            restore_training_scheduler(optimizer, scheduler.state_dict(), 40, 20, 2e-4)

    def test_multiple_epoch_extensions_use_global_completed_epoch(self):
        from train_pulse_sr import restore_training_scheduler

        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        initial = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=20, eta_min=2e-5
        )
        for _ in range(20):
            optimizer.step()
            initial.step()

        phase_two, extended = restore_training_scheduler(
            optimizer, initial.state_dict(), 20, 40, 2e-4, saved_completed_epochs=20
        )
        self.assertTrue(extended)
        self.assertEqual(phase_two.T_max, 20)
        for _ in range(20):
            optimizer.step()
            phase_two.step()

        phase_three, extended_again = restore_training_scheduler(
            optimizer, phase_two.state_dict(), 40, 60, 2e-4, saved_completed_epochs=40
        )
        self.assertTrue(extended_again)
        self.assertEqual(phase_three.T_max, 20)
        self.assertEqual(phase_three.last_epoch, 0)



if __name__ == "__main__":
    unittest.main()
