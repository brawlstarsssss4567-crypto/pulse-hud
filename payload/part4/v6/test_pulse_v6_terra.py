"""Tests for Terra evidence gates and strict checkpoint composition."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import torch

from compose_pulse_v6_terra import compose_state_dicts
from pulse_v6_terra import (
    TerraFrameFeatures,
    TerraManifestError,
    TerraProfile,
    build_terra_plan,
    load_terra_manifest,
    validate_terra_manifest,
)


class TerraManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = load_terra_manifest()

    def test_manifest_has_four_distinct_track_candidates(self):
        self.assertEqual(
            set(self.manifest["candidates"]),
            {"spatial_sr", "temporal_sr", "rtx_denoise", "frame_generation"},
        )

    def test_all_candidate_checkpoint_hashes_are_registered(self):
        for candidate in self.manifest["candidates"].values():
            digest = candidate["checkpoint"]["sha256"]
            self.assertEqual(len(digest), 64)
            self.assertTrue(all(char in "0123456789abcdef" for char in digest))

    def test_manifest_rejects_missing_track(self):
        broken = json.loads(json.dumps(self.manifest))
        del broken["candidates"]["temporal_sr"]
        with self.assertRaises(TerraManifestError):
            validate_terra_manifest(broken)

    def test_manifest_rejects_invalid_checkpoint_hash(self):
        broken = json.loads(json.dumps(self.manifest))
        broken["candidates"]["spatial_sr"]["checkpoint"]["sha256"] = "not-a-hash"
        with self.assertRaises(TerraManifestError):
            validate_terra_manifest(broken)


class TerraSelectionTests(unittest.TestCase):
    def test_spatial_is_the_default_single_frame_fallback(self):
        plan = build_terra_plan(TerraFrameFeatures())
        self.assertEqual(plan.selected_tracks, ("spatial_sr",))
        self.assertTrue(plan.can_execute_spatial_fallback)
        self.assertFalse(plan.production_ready)

    def test_compatible_history_selects_temporal_expert_in_research(self):
        plan = build_terra_plan(TerraFrameFeatures(
            has_history=True,
            history_compatible=True,
            has_depth=True,
            has_forward_motion=True,
        ))
        self.assertIn("spatial_sr", plan.selected_tracks)
        self.assertIn("temporal_sr", plan.selected_tracks)

    def test_camera_cut_invalidates_temporal_history(self):
        plan = build_terra_plan(TerraFrameFeatures(
            has_history=True,
            history_compatible=True,
            camera_cut=True,
            has_depth=True,
            has_forward_motion=True,
        ))
        self.assertNotIn("temporal_sr", plan.selected_tracks)
        temporal = next(item for item in plan.decisions if item.track == "temporal_sr")
        self.assertEqual(temporal.status, "SKIPPED_INPUTS")

    def test_motion_requires_endpoint_pair_bidirectional_motion_and_depth(self):
        incomplete = build_terra_plan(TerraFrameFeatures(
            has_frame_pair=True,
            has_forward_motion=True,
            has_depth=True,
        ))
        self.assertNotIn("frame_generation", incomplete.selected_tracks)
        complete = build_terra_plan(TerraFrameFeatures(
            has_frame_pair=True,
            has_forward_motion=True,
            has_backward_motion=True,
            has_depth=True,
        ))
        self.assertIn("frame_generation", complete.selected_tracks)

    def test_rtx_is_held_below_quality_gate_by_default(self):
        plan = build_terra_plan(TerraFrameFeatures(
            has_noisy_radiance=True,
            has_depth=True,
            has_view_normals=True,
            has_albedo=True,
        ))
        self.assertNotIn("rtx_denoise", plan.selected_tracks)
        rtx = next(item for item in plan.decisions if item.track == "rtx_denoise")
        self.assertEqual(rtx.status, "HELD_FOR_QUALITY")

    def test_rtx_can_be_explicitly_opted_into_as_low_gain_experiment(self):
        plan = build_terra_plan(
            TerraFrameFeatures(
                has_noisy_radiance=True,
                has_depth=True,
                has_view_normals=True,
                has_albedo=True,
            ),
            allow_experimental_rtx=True,
        )
        self.assertIn("rtx_denoise", plan.selected_tracks)
        rtx = next(item for item in plan.decisions if item.track == "rtx_denoise")
        self.assertEqual(rtx.status, "SELECTED_EXPERIMENTAL_LOW_GAIN_OPT_IN")

    def test_all_tracks_are_ordered_by_the_pipeline_contract(self):
        plan = build_terra_plan(
            TerraFrameFeatures(
                has_noisy_radiance=True,
                has_depth=True,
                has_view_normals=True,
                has_albedo=True,
                has_history=True,
                history_compatible=True,
                has_forward_motion=True,
                has_backward_motion=True,
                has_frame_pair=True,
            ),
            allow_experimental_rtx=True,
        )
        self.assertEqual(
            plan.selected_tracks,
            ("rtx_denoise", "spatial_sr", "temporal_sr", "frame_generation"),
        )

    def test_current_research_checkpoints_are_blocked_from_production(self):
        plan = build_terra_plan(
            TerraFrameFeatures(
                has_color=True,
                has_noisy_radiance=True,
                has_depth=True,
                has_view_normals=True,
                has_albedo=True,
                has_history=True,
                history_compatible=True,
                has_forward_motion=True,
                has_backward_motion=True,
                has_frame_pair=True,
            ),
            profile=TerraProfile.PRODUCTION,
            allow_experimental_rtx=True,
        )
        self.assertEqual(plan.selected_tracks, ())
        self.assertFalse(plan.production_ready)
        self.assertTrue(all(
            item.status == "BLOCKED_PRODUCTION_GATE"
            for item in plan.decisions
        ))


class TerraCheckpointCompositionTests(unittest.TestCase):
    def test_replaces_only_the_strictly_matching_spatial_namespace(self):
        spatial = {
            "stem.weight": torch.full((2, 2), 7.0),
            "stem.bias": torch.full((2,), 3.0),
        }
        temporal = {
            "spatial_model.stem.weight": torch.zeros((2, 2)),
            "spatial_model.stem.bias": torch.zeros((2,)),
            "temporal_head.weight": torch.full((1, 2), 11.0),
        }
        composed, report = compose_state_dicts(spatial, temporal)
        self.assertTrue(torch.equal(composed["spatial_model.stem.weight"], spatial["stem.weight"]))
        self.assertTrue(torch.equal(composed["spatial_model.stem.bias"], spatial["stem.bias"]))
        self.assertTrue(torch.equal(composed["temporal_head.weight"], temporal["temporal_head.weight"]))
        self.assertEqual(report["spatial_tensor_count"], 2)
        self.assertTrue(report["temporal_adapter_preserved"])
        self.assertFalse(report["parameter_averaging"])

    def test_rejects_missing_spatial_tensor_key(self):
        spatial = {"stem.weight": torch.ones((2, 2)), "stem.bias": torch.ones((2,))}
        temporal = {"spatial_model.stem.weight": torch.zeros((2, 2))}
        with self.assertRaises(ValueError):
            compose_state_dicts(spatial, temporal)

    def test_rejects_shape_mismatch(self):
        spatial = {"stem.weight": torch.ones((2, 2))}
        temporal = {"spatial_model.stem.weight": torch.zeros((3, 2))}
        with self.assertRaises(ValueError):
            compose_state_dicts(spatial, temporal)

    def test_rejects_dtype_mismatch(self):
        spatial = {"stem.weight": torch.ones((2, 2), dtype=torch.float32)}
        temporal = {"spatial_model.stem.weight": torch.zeros((2, 2), dtype=torch.float64)}
        with self.assertRaises(ValueError):
            compose_state_dicts(spatial, temporal)


if __name__ == "__main__":
    unittest.main()
