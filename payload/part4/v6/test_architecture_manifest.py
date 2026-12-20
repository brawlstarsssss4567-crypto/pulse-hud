"""Structural validation for the machine-readable V6 module graph."""
import json
from pathlib import Path
import unittest


MANIFEST_PATH = Path(__file__).with_name("architecture-manifest.json")


class ArchitectureManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.modules = {item["id"]: item for item in cls.manifest["modules"]}

    def test_all_required_tracks_are_present(self):
        track_ids = {item["id"] for item in self.manifest["tracks"]}
        self.assertEqual(
            track_ids,
            {"spatial_sr", "temporal_sr", "rtx_denoise", "frame_generation"},
        )

    def test_every_dependency_resolves(self):
        for module in self.manifest["modules"]:
            for dependency in module["depends_on"]:
                self.assertIn(dependency, self.modules, module["id"])

    def test_dependency_graph_is_acyclic(self):
        visiting = set()
        visited = set()

        def visit(module_id):
            if module_id in visiting:
                self.fail(f"dependency cycle detected at {module_id}")
            if module_id in visited:
                return
            visiting.add(module_id)
            for dependency in self.modules[module_id]["depends_on"]:
                visit(dependency)
            visiting.remove(module_id)
            visited.add(module_id)

        for module_id in self.modules:
            visit(module_id)

    def test_experimental_non_goals_are_explicit(self):
        non_goals = set(self.manifest["non_goals_of_phase_0"])
        self.assertIn("trained_v6_weights", non_goals)
        self.assertIn("production_vulkan_dispatch", non_goals)
        self.assertIn("claimed_psnr_or_fps_gain", non_goals)

    def test_research_and_production_thresholds_are_separate(self):
        policy = self.manifest["promotion_policy"]
        self.assertTrue(policy["research_acceptance_is_not_production_approval"])
        self.assertGreaterEqual(policy["production_absolute_psnr_db"], 35.0)


if __name__ == "__main__":
    unittest.main()
