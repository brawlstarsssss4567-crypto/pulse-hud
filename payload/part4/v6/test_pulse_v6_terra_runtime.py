"""Tests for the Terra-to-V6 runtime selection adapter."""
from __future__ import annotations

import unittest

from contracts import RuntimeRejected, Track
from pulse_v6_terra import TerraFrameFeatures, TerraPlan, TerraProfile, build_terra_plan
from pulse_v6_terra_runtime import PULSEV6TerraRuntime


class TerraRuntimeAdapterTests(unittest.TestCase):
    def test_selected_tracks_are_translated_in_v6_pipeline_order(self):
        plan = build_terra_plan(TerraFrameFeatures(
            has_noisy_radiance=True,
            has_depth=True,
            has_view_normals=True,
            has_albedo=True,
            has_history=True,
            history_compatible=True,
            has_forward_motion=True,
            has_backward_motion=True,
            has_frame_pair=True,
        ), allow_experimental_rtx=True)
        requested = PULSEV6TerraRuntime.requested_tracks_for_plan(plan)
        self.assertEqual(
            requested,
            (
                Track.RTX_DENOISE,
                Track.SPATIAL_SR,
                Track.TEMPORAL_SR,
                Track.FRAME_GENERATION,
            ),
        )

    def test_spatial_only_plan_remains_valid_fallback(self):
        plan = build_terra_plan(TerraFrameFeatures())
        self.assertEqual(
            PULSEV6TerraRuntime.requested_tracks_for_plan(plan),
            (Track.SPATIAL_SR,),
        )

    def test_empty_plan_is_rejected(self):
        plan = TerraPlan(
            profile=TerraProfile.PRODUCTION,
            selected_tracks=(),
            decisions=(),
            production_ready=False,
        )
        with self.assertRaises(RuntimeRejected):
            PULSEV6TerraRuntime.requested_tracks_for_plan(plan)


if __name__ == "__main__":
    unittest.main()
