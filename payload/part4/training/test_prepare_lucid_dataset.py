from __future__ import annotations
import io, tarfile, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from prepare_lucid_dataset import prepare_lucid_dataset
from audit_dataset import audit_dataset

TRAIN_SHA="a"*40
VAL_SHA="b"*40
def png(color,size=(256,256)):
    b=io.BytesIO(); Image.new("RGB",size,color).save(b,format="PNG"); return b.getvalue()
def make_tar(path,members):
    with tarfile.open(path,"w") as tar:
        for name,payload in members.items():
            info=tarfile.TarInfo(name); info.size=len(payload); tar.addfile(info,io.BytesIO(payload))
class FakeApi:
    def __init__(self,license="cc0-1.0"): self.license=license
    def dataset_info(self,repo_id,revision):
        return SimpleNamespace(sha=TRAIN_SHA if repo_id=="Phips/lucid-cc0-v2" else VAL_SHA,
            card_data={"license":self.license if repo_id=="Phips/lucid-cc0-v2" else "cc0-1.0"})
    def list_repo_files(self,repo_id,repo_type,revision):
        return ["shard-00000.tar"] if repo_id=="Phips/lucid-cc0-v2" else ["gt/shard-00000.tar","x2/shard-00000.tar"]
class PrepareLucidDatasetTests(unittest.TestCase):
    def fixture(self,root,mismatch=False,wrong_scale=False):
        cache=root/"cache"; cache.mkdir()
        train,gt,x2=cache/"train.tar",cache/"gt.tar",cache/"x2.tar"
        make_tar(train,{"001.png":png((20,40,60)),"002.png":png((30,50,70))})
        make_tar(gt,{"001.png":png((80,90,100),(512,512)),"002.png":png((100,110,120),(512,512))})
        lr={"001.png":png((80,90,100),(300,256) if wrong_scale else (256,256)),"002.png":png((100,110,120))}
        if mismatch: lr.pop("002.png")
        make_tar(x2,lr)
        return {("Phips/lucid-cc0-v2","shard-00000.tar"):train,("Phips/lucid-val-512","gt/shard-00000.tar"):gt,("Phips/lucid-val-512","x2/shard-00000.tar"):x2}
    def test_prepares_pinned_cc0_and_auditable_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mapping=self.fixture(root)
            def download(**kw): return str(mapping[(kw["repo_id"],kw["filename"])])
            out=root/"dataset"; result=prepare_lucid_dataset(out,api=FakeApi(),download=download,max_train_images=2)
            self.assertEqual(len(result["training"]["samples"]),2); self.assertEqual(len(result["validation"]["samples"]),2)
            report=audit_dataset(out,"LUCID CC0-1.0 training and held-out validation; rights recorded.")
            self.assertEqual(report["lucid_ingestion"]["train_license"],"cc0-1.0")
            self.assertFalse(report["lucid_ingestion"]["source_disjoint_independently_verified"])
    def test_rejects_non_cc0(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mapping=self.fixture(root)
            def download(**kw): return str(mapping[(kw["repo_id"],kw["filename"])])
            with self.assertRaisesRegex(RuntimeError,"Expected CC0-1.0"): prepare_lucid_dataset(root/"out",api=FakeApi("cc-by-4.0"),download=download)
    def test_excludes_unpaired_extra_lr_images_but_keeps_all_gt_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mapping=self.fixture(root)
            extra=root/"cache"/"extra-x2.tar"
            make_tar(extra,{"001.png":png((80,90,100)),"002.png":png((100,110,120)),"003.png":png((120,130,140))})
            mapping[("Phips/lucid-val-512","x2/shard-00000.tar")]=extra
            def download(**kw): return str(mapping[(kw["repo_id"],kw["filename"])])
            out=root/"out"; result=prepare_lucid_dataset(out,api=FakeApi(),download=download)
            self.assertEqual(len(result["validation"]["samples"]),2)
            self.assertEqual(result["validation"]["unpaired_x2_excluded"],["shard-00000/003.png"])
            self.assertFalse((out/"benchmark/x2/shard-00000/003.png").exists())

    def test_rejects_missing_lr_key(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mapping=self.fixture(root,mismatch=True)
            def download(**kw): return str(mapping[(kw["repo_id"],kw["filename"])])
            with self.assertRaisesRegex(RuntimeError,"no x2 counterpart"): prepare_lucid_dataset(root/"out",api=FakeApi(),download=download)
            self.assertFalse((root/"out").exists())
    def test_rejects_wrong_scale(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mapping=self.fixture(root,wrong_scale=True)
            def download(**kw): return str(mapping[(kw["repo_id"],kw["filename"])])
            with self.assertRaisesRegex(RuntimeError,"not exact x2"): prepare_lucid_dataset(root/"out",api=FakeApi(),download=download)
    def test_training_tiles_are_cropped_deterministically_to_128(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mapping=self.fixture(root)
            def download(**kw): return str(mapping[(kw["repo_id"],kw["filename"])])
            out=root/"dataset"
            prepare_lucid_dataset(out,api=FakeApi(),download=download,max_train_images=2,train_crop_size=128)
            train_files=sorted((out/"train").rglob("*.png"))
            self.assertEqual(len(train_files),2)
            for path in train_files:
                with Image.open(path) as image:
                    self.assertEqual(image.size,(128,128))

    def test_full_gpu_profile_preserves_256px_tiles_for_epoch_random_crops(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mapping=self.fixture(root)
            def download(**kw): return str(mapping[(kw["repo_id"],kw["filename"])])
            out=root/"dataset"
            prepare_lucid_dataset(
                out,api=FakeApi(),download=download,max_train_images=2,train_crop_size=0
            )
            train_files=sorted((out/"train").rglob("*.png"))
            self.assertEqual(len(train_files),2)
            for path in train_files:
                with Image.open(path) as image:
                    self.assertEqual(image.size,(256,256))

    def test_processed_archive_is_removed_from_explicit_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); mapping=self.fixture(root)
            cache=root/"cache"
            archive=mapping[("Phips/lucid-cc0-v2","shard-00000.tar")]
            def download(**kw): return str(mapping[(kw["repo_id"],kw["filename"])])
            prepare_lucid_dataset(root/"out",api=FakeApi(),download=download,max_train_images=2,cache_dir=cache)
            self.assertFalse(archive.exists())

    def test_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"out"; out.mkdir()
            with self.assertRaisesRegex(RuntimeError,"already exists"): prepare_lucid_dataset(out,api=FakeApi(),download=lambda **kw:"unused")
if __name__=="__main__": unittest.main()
