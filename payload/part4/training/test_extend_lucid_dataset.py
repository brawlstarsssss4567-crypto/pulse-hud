from __future__ import annotations

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from audit_dataset import audit_dataset
from extend_lucid_dataset import extend_lucid_dataset


PROVENANCE = "Phips LUCID CC0-1.0; source and training rights recorded."
SUPPLEMENTAL_REPO = "Phips/lucid-cc0-v2-hc-512"
SUPPLEMENTAL_REVISION = "c" * 40


def png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (256, 256)) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, format="PNG")
    return stream.getvalue()


def write_tar(path: Path, images: dict[str, bytes]) -> None:
    with tarfile.open(path, "w") as archive:
        for name, payload in images.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(payload)
            archive.addfile(entry, io.BytesIO(payload))


class FakeApi:
    def __init__(self, names: list[str], license_id: str = "cc0-1.0") -> None:
        self.names = names
        self.license_id = license_id

    def dataset_info(self, repo_id: str, revision: str):
        return SimpleNamespace(
            sha=SUPPLEMENTAL_REVISION,
            card_data={"license": self.license_id},
        )

    def list_repo_files(self, repo_id: str, repo_type: str, revision: str):
        return self.names


class ExtendLucidDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "dataset"
        (self.data / "train").mkdir(parents=True)
        (self.data / "val").mkdir(parents=True)
        (self.data / "benchmark" / "x2").mkdir(parents=True)
        Image.new("RGB", (128, 128), (10, 20, 30)).save(self.data / "train" / "base.png")
        Image.new("RGB", (256, 256), (40, 50, 60)).save(self.data / "val" / "heldout.png")
        Image.new("RGB", (128, 128), (40, 50, 60)).save(
            self.data / "benchmark" / "x2" / "heldout.png"
        )
        manifest = {
            "schema_version": 1,
            "training": {
                "repo_id": "Phips/lucid-cc0-v2",
                "revision": "a" * 40,
                "license": "cc0-1.0",
                "sample_unit": "LUCID_TILE",
                "shards": [],
                "samples": ["base.png"],
            },
            "validation": {
                "repo_id": "Phips/lucid-val-512",
                "revision": "b" * 40,
                "license": "cc0-1.0",
                "ground_truth_shards": [],
                "x2_shards": [],
                "samples": ["heldout.png"],
                "unpaired_x2_excluded": [],
            },
            "split_policy": {"status": "UPSTREAM_DATASET_CARD_ASSERTION"},
        }
        (self.data / "lucid_ingestion.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        self.audit_path = self.root / "dataset_audit.json"
        self.write_audit()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_audit(self) -> dict:
        report = audit_dataset(self.data, PROVENANCE)
        self.audit_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return report

    def archive_mapping(self, entries: dict[str, dict[str, bytes]]) -> dict[str, Path]:
        mapping: dict[str, Path] = {}
        for name, images in entries.items():
            path = self.root / name
            write_tar(path, images)
            mapping[name] = path
        return mapping

    def run_extension(self, names: list[str], mapping: dict[str, Path], shards: int = 1):
        def download(**kwargs):
            return str(mapping[kwargs["filename"]])

        return extend_lucid_dataset(
            self.data,
            self.audit_path,
            source_repo=SUPPLEMENTAL_REPO,
            train_shards=shards,
            api=FakeApi(names),
            download=download,
        )

    def test_appends_new_tiles_and_preserves_every_previous_image(self) -> None:
        original = (self.data / "train" / "base.png").read_bytes()
        mapping = self.archive_mapping({
            "shard-00000.tar": {"fresh.png": png_bytes((70, 80, 90), (512, 512))}
        })
        result = self.run_extension(["shard-00000.tar"], mapping)
        report = audit_dataset(self.data, PROVENANCE)
        self.assertEqual(result["added_images"], 1)
        self.assertEqual(report["train_images"], 2)
        self.assertEqual((self.data / "train" / "base.png").read_bytes(), original)
        self.assertEqual(
            report["lucid_ingestion"]["parent_dataset_audit_sha256"],
            result["parent_dataset_audit_sha256"],
        )
        manifest = json.loads((self.data / "lucid_ingestion.json").read_text())
        self.assertEqual(manifest["training"]["supplemental_sources"][0]["shards"][0]["file"],
                         "shard-00000.tar")

    def test_next_extension_uses_a_different_unseen_shard(self) -> None:
        mapping = self.archive_mapping({
            "shard-00000.tar": {"fresh0.png": png_bytes((70, 80, 90))},
            "shard-00001.tar": {"fresh1.png": png_bytes((100, 110, 120))},
        })
        self.run_extension(["shard-00000.tar", "shard-00001.tar"], mapping)
        self.write_audit()
        result = self.run_extension(["shard-00000.tar", "shard-00001.tar"], mapping)
        self.assertEqual(result["added_shards"][0]["file"], "shard-00001.tar")
        self.assertEqual(audit_dataset(self.data, PROVENANCE)["train_images"], 3)

    def test_refuses_to_extend_if_existing_images_changed_after_audit(self) -> None:
        Image.new("RGB", (128, 128), (1, 2, 3)).save(self.data / "train" / "base.png")
        mapping = self.archive_mapping({
            "shard-00000.tar": {"fresh.png": png_bytes((70, 80, 90))}
        })
        with self.assertRaisesRegex(RuntimeError, "no longer matches the previous audit"):
            self.run_extension(["shard-00000.tar"], mapping)
        self.assertFalse((self.data / "train" / "supplemental").exists())

    def test_pixel_duplicates_are_not_added_or_relabelled_as_new(self) -> None:
        mapping = self.archive_mapping({
            "shard-00000.tar": {"same.png": png_bytes((10, 20, 30))}
        })
        original_manifest = (self.data / "lucid_ingestion.json").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "No new unique images"):
            self.run_extension(["shard-00000.tar"], mapping)
        self.assertEqual((self.data / "lucid_ingestion.json").read_bytes(), original_manifest)
        self.assertEqual(audit_dataset(self.data, PROVENANCE)["train_images"], 1)

    def test_rejects_non_cc0_supplemental_source(self) -> None:
        mapping = self.archive_mapping({
            "shard-00000.tar": {"fresh.png": png_bytes((70, 80, 90))}
        })
        def download(**kwargs):
            return str(mapping[kwargs["filename"]])
        with self.assertRaisesRegex(RuntimeError, "Expected CC0-1.0"):
            extend_lucid_dataset(
                self.data, self.audit_path, source_repo=SUPPLEMENTAL_REPO,
                api=FakeApi(["shard-00000.tar"], license_id="cc-by-4.0"),
                download=download,
            )


if __name__ == "__main__":
    unittest.main()
