"""Tests for licensed video frame extraction and source-level split isolation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from audit_dataset import audit_dataset
from prepare_video_frames import load_source_manifest, prepare_dataset


class PrepareVideoFramesTests(unittest.TestCase):
    def make_source(self, source_id: str, filename: str) -> dict[str, object]:
        return {
            "id": source_id,
            "file": filename,
            "title": source_id.replace("-", " ").title(),
            "source_url": "https://example.org/source",
            "license": "CC BY 3.0",
            "license_url": "https://creativecommons.org/licenses/by/3.0/",
            "attribution": "Example creator",
            "commercial_use_allowed": True,
            "training_use_confirmed": True,
        }

    def fake_ffmpeg(self, command: list[str], check: bool) -> None:
        self.last_ffmpeg_command = command
        output = Path(command[-1])
        source = Path(command[command.index("-i") + 1]).name
        value = sum(source.encode("utf-8")) % 180
        output.parent.mkdir(parents=True, exist_ok=True)
        for index in (1, 2):
            Image.new("RGB", (256, 256), (value, index * 40, 10)).save(
                output.parent / f"frame_{index:08d}.png"
            )

    def test_extracts_and_splits_by_whole_source_video(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            videos = root / "videos"
            videos.mkdir()
            (videos / "train.mov").write_bytes(b"train-video-source")
            (videos / "val.webm").write_bytes(b"validation-video-source")
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({"sources": [
                self.make_source("training-clip", "train.mov"),
                self.make_source("validation-clip", "val.webm"),
            ]}), encoding="utf-8")
            sources = json.loads(manifest.read_text(encoding="utf-8"))["sources"]
            sources[0]["start_seconds"] = 17.5
            sources[1]["start_seconds"] = 42
            manifest.write_text(json.dumps({"sources": sources}), encoding="utf-8")
            output = root / "prepared"
            with patch("prepare_video_frames.subprocess.run", side_effect=self.fake_ffmpeg):
                report = prepare_dataset(videos, output, manifest, {"validation-clip"}, max_frames=2)
            self.assertTrue((output / "train/training-clip/frame_00000001.png").is_file())
            self.assertTrue((output / "val/validation-clip/frame_00000001.png").is_file())
            self.assertEqual(report["frame_counts"], {"train": 2, "val": 2})
            self.assertEqual(self.last_ffmpeg_command[self.last_ffmpeg_command.index("-ss") + 1], "42")
            self.assertTrue((output / "ATTRIBUTION.txt").is_file())
            audit = audit_dataset(output, "CC BY 3.0 source films; rights reviewed and credits retained.")
            self.assertEqual(audit["source_groups"]["source_group_overlap"], 0)
            prepared_manifest = json.loads((output / "dataset_sources.json").read_text(encoding="utf-8"))
            self.assertTrue(all(source["commercial_use_allowed"] for source in prepared_manifest["sources"]))
            self.assertTrue(all(source["training_use_confirmed"] for source in prepared_manifest["sources"]))
            self.assertEqual(
                {source["id"]: source["start_seconds"] for source in prepared_manifest["sources"]},
                {"training-clip": 17.5, "validation-clip": 42.0},
            )

    def test_reserves_a_third_source_video_for_independent_test(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            videos = root / "videos"
            videos.mkdir()
            for filename, payload in (
                ("train.mp4", b"train-source"),
                ("validation.mp4", b"validation-source"),
                ("test.webm", b"independent-test-source"),
            ):
                (videos / filename).write_bytes(payload)
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({"sources": [
                self.make_source("training-clip", "train.mp4"),
                self.make_source("validation-clip", "validation.mp4"),
                self.make_source("test-clip", "test.webm"),
            ]}), encoding="utf-8")
            output = root / "prepared"
            with patch("prepare_video_frames.subprocess.run", side_effect=self.fake_ffmpeg):
                report = prepare_dataset(
                    videos,
                    output,
                    manifest,
                    {"validation-clip"},
                    fps=15,
                    max_frames=20,
                    test_sources={"test-clip"},
                )
            self.assertTrue((output / "train/training-clip/frame_00000001.png").is_file())
            self.assertTrue((output / "val/validation-clip/frame_00000001.png").is_file())
            self.assertTrue((output / "test/test-clip/frame_00000001.png").is_file())
            self.assertEqual(report["schema_version"], 2)
            self.assertEqual(report["frame_counts"], {"train": 2, "val": 2, "test": 2})
            self.assertIn("whole-source-video; no source video crosses train/val/test", report["split_policy"])
            audit = audit_dataset(
                output,
                "Three source-disjoint video sources with commercial and training rights confirmed.",
            )
            self.assertEqual(audit["source_groups"]["source_group_overlap"], 0)
            self.assertEqual(audit["source_groups"]["train_sources"], 1)
            self.assertEqual(audit["source_groups"]["validation_sources"], 1)
            self.assertEqual(audit["source_groups"]["test_sources"], 1)
            self.assertEqual(audit["test_images"], 2)

    def test_rejects_overlapping_validation_and_test_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            videos = root / "videos"
            videos.mkdir()
            (videos / "only.mp4").write_bytes(b"only-source")
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({"sources": [
                self.make_source("only-source", "only.mp4"),
            ]}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "must be disjoint"):
                prepare_dataset(
                    videos,
                    root / "prepared",
                    manifest,
                    {"only-source"},
                    test_sources={"only-source"},
                )

    def test_rejects_unconfirmed_training_rights(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "sources.json"
            source = self.make_source("clip-one", "clip-one.mp4")
            source["training_use_confirmed"] = False
            manifest.write_text(json.dumps({"sources": [source]}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Training permission"):
                load_source_manifest(manifest)

    def test_requires_distinct_training_and_validation_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            videos = root / "videos"
            videos.mkdir()
            (videos / "only.mp4").write_bytes(b"only-video")
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({"sources": [
                self.make_source("only-source", "only.mp4"),
            ]}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "At least one source video"):
                prepare_dataset(videos, root / "out", manifest, {"only-source"})

    def test_rejects_duplicate_video_basenames(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            videos = root / "videos"
            (videos / "one").mkdir(parents=True)
            (videos / "two").mkdir()
            (videos / "one/clip.mp4").write_bytes(b"first")
            (videos / "two/clip.mp4").write_bytes(b"second")
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({"sources": [
                self.make_source("train-clip", "clip.mp4"),
                self.make_source("val-clip", "other.mp4"),
            ]}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Duplicate video basenames"):
                prepare_dataset(videos, root / "out", manifest, {"val-clip"})
            self.assertFalse((root / "out").exists())

    def test_rejects_missing_video_before_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            videos = root / "videos"
            videos.mkdir()
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({"sources": [
                self.make_source("train-clip", "train.mp4"),
                self.make_source("val-clip", "val.mp4"),
            ]}), encoding="utf-8")
            output = root / "out"
            with self.assertRaisesRegex(RuntimeError, "Missing video"):
                prepare_dataset(videos, output, manifest, {"val-clip"})
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
