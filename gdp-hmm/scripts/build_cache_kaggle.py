#!/usr/bin/env python
"""Stream-build the compact GDP-HMM cache directly from HuggingFace zips (zy2024/GDP-HMM_Challenge)
WITHOUT unzipping raw archives to disk — designed to fit inside Kaggle's free CPU notebook limits:

  - Downloads ONE zip at a time to --tmp-dir (/kaggle/tmp):
      * train_HaN.zip  (17.6 GB) -> builds all HaN train + valid plans -> deletes zip
      * train_Lung.zip (21.4 GB) -> builds all Lung train + valid plans -> deletes zip
      * (optional --splits test: valid_HaN_withdose.zip 2.8 GB + valid_Lung_withdose.zip 1.9 GB)
  - Reads each raw .npz directly from the zip in RAM (zero extra extraction disk space!).
  - Uses the exact same quantization, cropping, OAR/PTV encoding, and manifest schema as scripts/build_cache.py
    (~13.4 GB total for 128x128x208 -> fits inside Kaggle's 20 GB /kaggle/working so you can Save Output -> New Dataset!).
  - Runs on a free Kaggle CPU notebook (uses 0 hours of GPU quota) and is 100% resumable.

Usage on Kaggle (CPU notebook, Internet ON):
    !pip install -q huggingface_hub
    !python scripts/build_cache_kaggle.py --out /kaggle/working/c128x128x208 --crop 128 128 208 --workers 4
"""
import argparse
import io
import json
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_cache as bc  # noqa: E402
from src.utils.config import load_config  # noqa: E402


ZIP_BY_SPLIT_SITE = {
    # (dev_split, site_name) -> HuggingFace filename in zy2024/GDP-HMM_Challenge
    ("train", "HaN"): "train_HaN.zip",
    ("valid", "HaN"): "train_HaN.zip",
    ("train", "Lung"): "train_Lung.zip",
    ("valid", "Lung"): "train_Lung.zip",
    ("test", "HaN"): "valid_HaN_withdose.zip",
    ("test", "Lung"): "valid_Lung_withdose.zip",
}


def build_plan_from_bytes(raw_bytes: bytes, cid: str, row, ctx: dict):
    """Exact copy of scripts/build_cache.py:build_plan, reading raw .npz directly from in-memory bytes."""
    with np.load(io.BytesIO(raw_bytes), allow_pickle=True) as z:
        d = z["arr_0"].item()

    raw_pid, pid = bc.pids(cid)
    ents = bc.ptv_entries(ctx["PTV"], pid)
    high = next((e for e in ents if e[0] == "PTV_High"), None)
    if high is None:
        raise KeyError("no PTV_High entry in PTV_DICT")
    if high[1] not in d:
        raise KeyError(f"PTV_High mask '{high[1]}' missing in the npz")

    size = tuple(ctx["crop"])
    shape = d["img"].shape
    iso = np.asarray(d["isocenter"], float)
    dose_gy, nscale = bc.dose_in_gy(d, high[1], high[3])
    body_full = d["Body"] > 0.5
    crop = lambda a, fill=0: bc.crop_pad(a, iso, size, fill)

    body = crop(body_full.astype(np.uint8))
    ct = np.rint(np.clip(crop(d["img"], ctx["ct_pad_hu"]), ctx["down_hu"], ctx["up_hu"])).astype(np.int16)
    label_cgy = np.clip(np.rint(crop(dose_gy) * body * 100.0), 0, 65535).astype(np.uint16)

    site = float(row.site)
    oar_dict = bc.HAN_OAR_DICT if bc.site_name(site) == "HaN" else bc.LUNG_OAR_DICT
    need = ctx["OBJ"].get(raw_pid, list(oar_dict))
    oar_idx = np.zeros(size, np.uint8)
    for name, idx in oar_dict.items():
        if name in need and name in d:
            m = crop(d[name]) > 0.5
            oar_idx = np.where(m, np.maximum(oar_idx, idx), oar_idx).astype(np.uint8)

    ents_sorted = sorted(ents, key=lambda e: e[3])
    code_of = {e[0]: k + 1 for k, e in enumerate(ents_sorted)}
    rx_table = np.zeros(4, np.float32)
    for e in ents_sorted:
        rx_table[code_of[e[0]]] = e[3]
    lvl_opt = np.zeros(size, np.uint8)
    lvl_struct = np.zeros(size, np.uint8)
    for lvl, opt, struct, rx in ents:
        c = code_of[lvl]
        if opt in d:
            lvl_opt = np.maximum(lvl_opt, ((crop(d[opt]) > 0.5) * c).astype(np.uint8))
        nm2 = opt if lvl == "PTV_High" else struct
        if nm2 in d:
            lvl_struct = np.maximum(lvl_struct, ((crop(d[nm2]) > 0.5) * c).astype(np.uint8))

    beam = crop(d["beam_plate"]).astype(np.float16)
    nz = beam[beam > 0].astype(np.float32)
    angle = crop(bc.make_angle_plate_3d(d, shape, iso)).astype(np.float16)

    lo, hi = bc.crop_bounds(shape, iso, size)
    m5 = (dose_gy > 5) & body_full
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    m5_in = m5[sl]
    sum_in = float(dose_gy[sl][m5_in].sum())
    sum_all = float(dose_gy[m5].sum())
    rx = {e[0]: e[3] for e in ents}
    scalars = dict(
        id=cid, pid=raw_pid, split=str(row.dev_split), site=site, cohort=int(row.cohort),
        isVMAT=int(bool(d.get("isVMAT", 0))),
        n_angles=int(len(d["angle_list"])) if "angle_list" in d else 0,
        n_levels=len(ents),
        rx_high=rx.get("PTV_High", 0.0), rx_mid=rx.get("PTV_Mid", 0.0), rx_low=rx.get("PTV_Low", 0.0),
        norm_scale=float(nscale),
        beam_p99=float(np.percentile(nz, 99)) if nz.size else 1.0,
        n5_crop=int(m5_in.sum()), n5_full=int(m5.sum()), sum5_outside_gy=sum_all - sum_in,
    )
    arrays = dict(
        ct=ct, label_cgy=label_cgy, body=body, oar_idx=oar_idx,
        lvl_opt=lvl_opt, lvl_struct=lvl_struct, beam=beam, angle=angle,
        rx_table=rx_table, iso=iso.astype(np.float64), ori_shape=np.asarray(shape, np.int64),
    )
    return arrays, scalars


def process_zip(zip_path: Path, rows_df: pd.DataFrame, out: Path, ctx: dict, workers: int, man_path: Path, fail_path: Path):
    """Stream-process all needed rows from a single .zip archive without extracting it to disk."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        by_cid = {}
        for info in zf.infolist():
            if info.filename.endswith(".npz") and not info.is_dir():
                by_cid[bc.cid_of(info.filename)] = info.filename

    todo_rows = [r for _, r in rows_df.iterrows() if r.cid in by_cid]
    missing = len(rows_df) - len(todo_rows)
    print(f"  zip {zip_path.name}: {len(todo_rows)} plans to build ({missing} not in this zip)")
    if not todo_rows:
        return 0

    t_start = time.time()
    n_ok = 0

    def _worker(r):
        t0 = time.time()
        try:
            # Open zip handle per worker call for thread-safe concurrent reads
            with zipfile.ZipFile(zip_path, "r") as zf:
                raw_bytes = zf.read(by_cid[r.cid])
            arrays, sc = build_plan_from_bytes(raw_bytes, r.cid, r, ctx)
            rel, nbytes = bc.write_plan(out, arrays, sc)
            sc.update(relpath=rel, bytes=nbytes, build_s=round(time.time() - t0, 2))
            return sc, None
        except Exception as e:
            return None, dict(id=r.cid, error=repr(e)[:300])

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for sc, err in ex.map(_worker, todo_rows):
            if err:
                pd.DataFrame([err]).to_csv(fail_path, mode="a", header=not fail_path.exists(), index=False)
                print(f"  FAILED {err['id']}: {err['error'][:120]}", flush=True)
                continue
            pd.DataFrame([sc]).to_csv(man_path, mode="a", header=not man_path.exists(), index=False)
            n_ok += 1
            if n_ok % 50 == 0 or n_ok == len(todo_rows):
                el = time.time() - t_start
                print(f"  [{n_ok}/{len(todo_rows)}] {sc['id']} ({el:.0f}s elapsed)", flush=True)
    return n_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Output cache directory (e.g. /kaggle/working/c128x128x208)")
    ap.add_argument("--tmp-dir", default="/kaggle/tmp/gdp_raw_zips", help="Temp folder for downloading 1 zip at a time")
    ap.add_argument("--repo-id", default="zy2024/GDP-HMM_Challenge", help="HuggingFace dataset repo ID")
    ap.add_argument("--config", default="configs/experiments/unet3d_l1.yaml")
    ap.add_argument("--crop", type=int, nargs=3, default=[128, 128, 208])
    ap.add_argument("--splits", nargs="+", default=["valid", "train"], help="Splits to cache (add 'test' only for Phase 4)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ct-pad-hu", type=float, default=-1000.0)
    ap.add_argument("--keep-zips", action="store_true", help="Do not delete downloaded zips after processing")
    ap.add_argument("--local-zips-dir", default=None, help="Skip HF download and read zips already in this folder")
    args = ap.parse_args()

    cfg = load_config(str(ROOT / args.config) if not Path(args.config).exists() else args.config)
    d = cfg.data
    csv_path = ROOT / "meta_files" / "meta_data.csv"
    ptv_path = ROOT / "meta_files" / "PTV_DICT.json"
    obj_path = ROOT / "meta_files" / "Pat_Obj_DICT.json"
    crop = tuple(args.crop)

    with open(ptv_path) as f:
        PTV = json.load(f)
    with open(obj_path) as f:
        OBJ = json.load(f)
    ctx = dict(PTV=PTV, OBJ=OBJ, crop=crop, ct_pad_hu=args.ct_pad_hu, down_hu=float(d.down_HU), up_hu=float(d.up_HU))

    out = Path(args.out)
    (out / "plans").mkdir(parents=True, exist_ok=True)
    cm = dict(
        version=bc.VERSION, crop=list(crop), dose_div=float(d.dose_div_factor),
        down_hu=float(d.down_HU), up_hu=float(d.up_HU), denom_hu=float(d.denom_norm_HU),
        ct_pad_hu=args.ct_pad_hu, source_csv="meta_files/meta_data.csv",
    )
    json.dump(cm, open(out / "cache_meta.json", "w"), indent=1)

    meta = pd.read_csv(csv_path)
    meta["cid"] = meta.npz_path.map(bc.cid_of)
    meta["pid"] = meta.cid.map(lambda c: bc.pids(c)[0])
    meta["site_name"] = meta.site.map(bc.site_name)
    bad = set(d.get("exclude_ids", []) or [])
    meta = meta[~meta.cid.isin(bad)]
    meta = meta[meta.dev_split.isin(args.splits)].copy()

    man_path = out / "manifest.csv"
    fail_path = out / "failures.csv"
    done = set()
    if man_path.exists():
        man_old = pd.read_csv(man_path)
        done = {i for i in man_old.id if (out / "plans" / f"{i}.npz").exists()}
    todo = meta[~meta.cid.isin(done)].copy()
    print(f"Total requested: {len(meta)} plans | already cached: {len(done)} | remaining: {len(todo)}")
    if todo.empty:
        print("Cache is already complete!")
        return

    # Group remaining plans by required HuggingFace zip (process 1 zip at a time to stay within disk limits!)
    todo["zip_name"] = [ZIP_BY_SPLIT_SITE[(s, st)] for s, st in zip(todo.dev_split, todo.site_name)]
    zip_order = list(dict.fromkeys(todo["zip_name"].tolist()))

    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for zname in zip_order:
        sub = todo[todo["zip_name"] == zname]
        print(f"\n=== Processing {zname} ({len(sub)} plans) ===")
        if args.local_zips_dir:
            zpath = Path(args.local_zips_dir) / zname
            if not zpath.exists():
                raise FileNotFoundError(f"Expected local zip at {zpath}")
        else:
            from huggingface_hub import hf_hub_download
            # Download directly into tmp_dir without duplicating inside ~/.cache/huggingface
            hf_cache = tmp_dir / "_hf_cache"
            zpath = Path(
                hf_hub_download(
                    repo_id=args.repo_id,
                    filename=zname,
                    repo_type="dataset",
                    local_dir=str(tmp_dir),
                    cache_dir=str(hf_cache),
                )
            )
            if hf_cache.exists():
                shutil.rmtree(hf_cache, ignore_errors=True)

        process_zip(zpath, sub, out, ctx, args.workers, man_path, fail_path)

        if not args.local_zips_dir and not args.keep_zips:
            # Resolve symlink target if any, delete zip + HF temp cache to reclaim ~18-22 GB immediately
            real_p = zpath.resolve()
            for p_del in {zpath, real_p}:
                if p_del.exists():
                    p_del.unlink()
            for cdir in (tmp_dir / ".cache", tmp_dir / "_hf_cache"):
                if cdir.exists():
                    shutil.rmtree(cdir, ignore_errors=True)
            print(f"  deleted {zname} to free disk (free now: {bc.human(shutil.disk_usage(tmp_dir).free)})")

    man = pd.read_csv(man_path)
    man = man.drop_duplicates(subset=["id"], keep="last")
    man.to_csv(man_path, index=False)
    print("\n=== Final Cache Summary ===")
    print(man.groupby("split").size())
    print(f"Total cached size: {bc.human(int(man.bytes.sum()))} across {len(man)} plans -> {out}")


if __name__ == "__main__":
    main()
