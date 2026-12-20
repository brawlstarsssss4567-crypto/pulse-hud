#!/usr/bin/env python3
"""Download pinned CC0 LUCID shards and prepare paired x2 training/evaluation folders."""
from __future__ import annotations
import argparse, hashlib, json, random, re, tarfile, tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable
from PIL import Image

TRAIN_REPO="Phips/lucid-cc0-v2"
VAL_REPO="Phips/lucid-val-512"
EXTS={".png",".jpg",".jpeg",".webp",".bmp"}
REVISION_RE=re.compile(r"^[0-9a-f]{40,64}$",re.I)

def sha256_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def card_license(info:Any)->str|None:
    card=getattr(info,"card_data",None)
    value=card.get("license") if isinstance(card,dict) else getattr(card,"license",None)
    return str(value).strip().lower() if value else None

def select_spread(items:list[str],count:int)->list[str]:
    """Choose deterministic, evenly spaced entries instead of always taking the first shards."""
    if count<1: raise RuntimeError("count must be positive")
    if count>=len(items): return list(items)
    if count==1: return [items[len(items)//2]]
    return [items[int(round(i*(len(items)-1)/(count-1)))] for i in range(count)]

def extract_images(archive:Path,destination:Path,prefix:str|None=None,limit:int=0,
                   crop_size:int=0,seed:int=20261219)->list[str]:
    """Extract a seeded random sample without replacement from the entire TAR shard."""
    if limit<0 or crop_size<0: raise RuntimeError("limit and crop_size cannot be negative")
    written=[]; seen=set(); candidates=[]
    with tarfile.open(archive,"r:*") as tar:
        for member in tar:
            if not member.isfile(): continue
            path=PurePosixPath(member.name.replace("\\","/"))
            if path.is_absolute() or not path.parts or any(p in ("",".","..") for p in path.parts):
                raise RuntimeError(f"Unsafe TAR member path: {member.name!r}")
            parts=list(path.parts)
            if prefix and parts and parts[0].lower()==prefix.lower(): parts=parts[1:]
            if not parts or Path(parts[-1]).suffix.lower() not in EXTS: continue
            key=PurePosixPath(*parts).as_posix()
            if key in seen: raise RuntimeError(f"Duplicate TAR image key: {key}")
            seen.add(key)
            candidates.append((member,key))
        # Seeded shuffle avoids systematic selection of the first archive members.
        random.Random(seed).shuffle(candidates)
        for member,key in candidates:
            if limit and len(written)>=limit: break
            source=tar.extractfile(member)
            if source is None: continue
            try:
                with Image.open(source) as opened:
                    image=opened.convert("RGB")
                    if image.width<128 or image.height<128: continue
                    if crop_size:
                        if image.width<crop_size or image.height<crop_size: continue
                        digest=hashlib.sha256(f"{seed}:{member.name}".encode("utf-8")).digest()
                        max_x=image.width-crop_size; max_y=image.height-crop_size
                        left=int.from_bytes(digest[:8],"big")%(max_x+1)
                        top=int.from_bytes(digest[8:16],"big")%(max_y+1)
                        image=image.crop((left,top,left+crop_size,top+crop_size))
                    target=destination/key; target.parent.mkdir(parents=True,exist_ok=True)
                    image.save(target,format="PNG",optimize=True); written.append(key)
            except Exception:
                continue
    return written

def get_archive(download:Callable[...,str],repo:str,name:str,revision:str,cache_dir:Path|None)->Path:
    args={"repo_id":repo,"filename":name,"repo_type":"dataset","revision":revision}
    if cache_dir is not None: args["cache_dir"]=str(cache_dir)
    return Path(download(**args))

def release_cached_archive(path:Path,cache_dir:Path|None)->None:
    """Remove a processed Hub cache entry without touching files outside that cache."""
    if cache_dir is None: return
    cache_root=cache_dir.resolve(); candidate=Path(path)
    try: candidate.absolute().relative_to(cache_root)
    except ValueError: return
    was_symlink=candidate.is_symlink(); resolved=candidate.resolve()
    if candidate.exists() or was_symlink: candidate.unlink()
    if was_symlink:
        try: resolved.relative_to(cache_root)
        except ValueError: return
        if resolved.is_file() and resolved.parent.name=="blobs": resolved.unlink()


def prepare_lucid_dataset(output:Path,train_shards:int=1,max_train_images:int=2048,
                          cache_dir:Path|None=None,api:Any|None=None,
                          download:Callable[...,str]|None=None,
                          train_crop_size:int=128)->dict[str,Any]:
    if train_shards<1 or max_train_images<0: raise RuntimeError("train_shards must be positive; max_train_images cannot be negative (0 means unlimited).")
    if train_crop_size not in (0,128): raise RuntimeError("train_crop_size must be 0 or 128.")
    if output.exists(): raise RuntimeError(f"Output directory already exists: {output}")
    if api is None or download is None:
        from huggingface_hub import HfApi,hf_hub_download
        api=api or HfApi(); download=download or hf_hub_download
    ti=api.dataset_info(TRAIN_REPO,revision="main"); vi=api.dataset_info(VAL_REPO,revision="main")
    tr=str(getattr(ti,"sha","")); vr=str(getattr(vi,"sha",""))
    if not REVISION_RE.fullmatch(tr) or not REVISION_RE.fullmatch(vr): raise RuntimeError("Hub did not return immutable dataset revisions.")
    tl,vl=card_license(ti),card_license(vi)
    if tl!="cc0-1.0" or vl!="cc0-1.0": raise RuntimeError(f"Expected CC0-1.0 on both dataset cards; train={tl!r}, validation={vl!r}.")
    tfiles=api.list_repo_files(TRAIN_REPO,repo_type="dataset",revision=tr)
    train_archives=sorted(n for n in tfiles if re.fullmatch(r"shard-\d+\.tar",Path(n).name,re.I))
    if not train_archives: raise RuntimeError("No LUCID training shard-*.tar archives found.")
    selected=select_spread(train_archives,min(train_shards,len(train_archives)))
    vfiles=api.list_repo_files(VAL_REPO,repo_type="dataset",revision=vr)
    gt=sorted(n for n in vfiles if n.startswith("gt/") and n.endswith(".tar"))
    x2=sorted(n for n in vfiles if n.startswith("x2/") and n.endswith(".tar"))
    if not gt or not x2 or [Path(n).name for n in gt]!=[Path(n).name for n in x2]:
        raise RuntimeError("LUCID val-512 must expose matching gt/ and x2/ TAR shards.")
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pulse-lucid-",dir=output.parent) as temp:
        root=Path(temp)/"dataset"; train_keys=[]; train_report=[]
        for shard_index,name in enumerate(selected):
            remaining=max_train_images-len(train_keys) if max_train_images else 0
            if max_train_images and remaining<=0: break
            shards_left=len(selected)-shard_index
            quota=(remaining+shards_left-1)//shards_left if max_train_images else 0
            archive=get_archive(download,TRAIN_REPO,name,tr,cache_dir); shard=Path(name).stem
            try:
                archive_hash=sha256_file(archive)
                keys=extract_images(
                    archive,root/"train"/shard,limit=quota,crop_size=train_crop_size,
                    seed=20261220+shard_index,
                )
            finally:
                release_cached_archive(archive,cache_dir)
            if not keys: raise RuntimeError(f"No usable images in {TRAIN_REPO}/{name}.")
            train_keys.extend(f"{shard}/{k}" for k in keys)
            train_report.append({"file":name,"sha256":archive_hash,"samples_selected":len(keys),"sample_quota":quota})
        val_keys=[]; gt_report=[]; x2_report=[]; excluded_x2=[]
        for gn,xn in zip(gt,x2):
            shard=Path(gn).stem
            ga=get_archive(download,VAL_REPO,gn,vr,cache_dir)
            try:
                gh=sha256_file(ga)
                gkeys=extract_images(ga,root/"val"/shard,"gt")
            finally:
                release_cached_archive(ga,cache_dir)
            xa=get_archive(download,VAL_REPO,xn,vr,cache_dir)
            try:
                xh=sha256_file(xa)
                xkeys=extract_images(xa,root/"benchmark"/"x2"/shard,"x2")
            finally:
                release_cached_archive(xa,cache_dir)
            missing_x2=sorted(set(gkeys)-set(xkeys))
            extra_x2=sorted(set(xkeys)-set(gkeys))
            if missing_x2:
                raise RuntimeError(f"Validation GT images have no x2 counterpart in {shard}: {missing_x2[:12]}")
            x2_dir=root/"benchmark"/"x2"/shard
            for extra in extra_x2:
                (x2_dir/extra).unlink()
            for key in gkeys:
                with Image.open(root/"val"/shard/key) as hi, Image.open(root/"benchmark"/"x2"/shard/key) as lo:
                    if (hi.width,hi.height)!=(lo.width*2,lo.height*2):
                        raise RuntimeError(f"Validation pair {shard}/{key} is not exact x2.")
            val_keys.extend(f"{shard}/{k}" for k in gkeys)
            excluded_x2.extend(f"{shard}/{k}" for k in extra_x2)
            gt_report.append({"file":gn,"sha256":gh})
            x2_report.append({"file":xn,"sha256":xh})
        if not train_keys or not val_keys: raise RuntimeError("Prepared LUCID dataset is empty.")
        manifest={
          "schema_version":1,
          "training":{"repo_id":TRAIN_REPO,"revision":tr,"license":tl,"dataset_card_url":f"https://huggingface.co/datasets/{TRAIN_REPO}","sample_unit":"LUCID_TILE","prepared_crop_size":train_crop_size,"sampling_method":"SEEDED_RANDOM_WITHOUT_REPLACEMENT_STRATIFIED_ACROSS_SPREAD_SHARDS","requested_samples":max_train_images or None,"selected_shards":[item["file"] for item in train_report],"shards":train_report,"samples":sorted(train_keys)},
          "validation":{"repo_id":VAL_REPO,"revision":vr,"license":vl,"dataset_card_url":f"https://huggingface.co/datasets/{VAL_REPO}","ground_truth_shards":gt_report,"x2_shards":x2_report,"samples":sorted(val_keys),"unpaired_x2_excluded":sorted(excluded_x2)},
          "split_policy":{"status":"UPSTREAM_DATASET_CARD_ASSERTION","description":"LUCID val-512 identifies UHD-IQA validation/test photos and reports source separation from LUCID training stages. The training corpus is PxHere CC0. Original-photo IDs are not independently re-derived here."}
        }
        (root/"lucid_ingestion.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        (root/"ATTRIBUTION.txt").write_text("PULSE Graphics training data\nTraining: Phips/lucid-cc0-v2 — CC0-1.0, PxHere source collection.\nValidation: Phips/lucid-val-512 — CC0-1.0, UHD-IQA validation/test photographs.\nImmutable revisions, shard hashes and source-split provenance are in lucid_ingestion.json.\nRaw media, checkpoints and signing keys are not stored in Git.\n",encoding="utf-8")
        root.rename(output)
    return manifest

def main()->None:
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train-shards",type=int,default=1); p.add_argument("--max-train-images",type=int,default=2048,help="Pilot cap; 0 extracts all images from selected shards.")
    p.add_argument("--cache-dir",type=Path,default=None)
    p.add_argument("--train-crop-size",type=int,choices=(0,128),default=128); a=p.parse_args()
    result=prepare_lucid_dataset(a.output,a.train_shards,a.max_train_images,a.cache_dir,train_crop_size=a.train_crop_size)
    print(json.dumps({"training_tiles":len(result["training"]["samples"]),"validation_images":len(result["validation"]["samples"]),"training_revision":result["training"]["revision"],"validation_revision":result["validation"]["revision"],"source_disjoint_status":result["split_policy"]["status"]},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
