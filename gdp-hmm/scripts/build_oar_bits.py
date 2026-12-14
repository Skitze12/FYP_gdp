#!/usr/bin/env python
"""Build a lightweight lossless uint32 overlapping OAR bitmask sidecar (``oar_bits/<id>.npz``) from raw GDP-HMM .npz files.

Why:
  The compact cache (scripts/build_cache.py) stores only a single uint8 ``oar_idx = max(oar_idx, idx)`` per voxel,
  which erases overlapping OARs and helper rings — most severely in Lung Cohort 1 (RTOG 0617), where ``PTV_Ring.3-2``
  (lowest index 10) is overwritten by every OAR and ``Body_Ring0-3`` (highest index 19) overwrites the outer 3 cm of
  Total Lung-GTV, Heart, and SpinalCord.

  This script packs ALL 30 overlapping binary OAR/ring masks into a single zlib-compressed ``uint32`` bitmask
  (bit k-1 = organ index k in 1..30; bit 31 is always 0 -> exact int32 parity on CPU/GPU) using the exact same
  ``crop_pad(arr, iso, crop, fill=0)`` geometry as scripts/build_cache.py. Total disk for all 3,231 plans is only
  ~250-400 MB (no need to rebuild your 13.4 GB or 1.7 GB caches!).

  Supports incremental / streaming execution (skips already-written plans), so on Colab FREE CPU you can download,
  process, and delete one raw zip at a time while keeping peak disk usage < 45 GB.

Example:
  python scripts/build_oar_bits.py --raw-dir /content/raw_chunk --out-dir /content/oar_bits_all --crop 128 128 208
"""
import argparse
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_cache import HAN_OAR_DICT, LUNG_OAR_DICT, cid_of, crop_pad, load_npz_case, pids, site_name


def pack_plan_oar_bits_from_dict(d: dict, cid: str, site: float, crop: tuple, obj_dict: dict):
    """Return (oar_bits_uint32[D,H,W], n_multi_vox, n_any_vox) from a loaded raw GDP-HMM dict."""
    raw_pid, _ = pids(cid)
    iso = np.asarray(d["isocenter"], float)
    oar_dict = HAN_OAR_DICT if site_name(site) == "HaN" else LUNG_OAR_DICT
    need = obj_dict.get(raw_pid, list(oar_dict))

    bits = np.zeros(tuple(crop), dtype=np.uint32)
    count = np.zeros(tuple(crop), dtype=np.uint8)
    for name, idx in oar_dict.items():
        if name in need and name in d:
            m = crop_pad(d[name], iso, crop, fill=0) > 0.5
            bit_val = np.uint32(1 << (int(idx) - 1))
            bits[m] |= bit_val
            count[m] += 1
    return bits, int((count >= 2).sum()), int((count >= 1).sum())


def pack_plan_oar_bits(npz_path: str, site: float, crop: tuple, obj_dict: dict):
    """Return (oar_bits_uint32[D,H,W], n_multi_vox, n_any_vox) using exact build_cache crop geometry."""
    d = load_npz_case(npz_path)
    return pack_plan_oar_bits_from_dict(d, cid_of(npz_path), site, crop, obj_dict)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=None, help="Directory containing unzipped raw GDP-HMM .npz files (searched recursively)")
    ap.add_argument("--zip-file", default=None, help="Stream directly from a raw GDP-HMM .zip archive without extracting to disk!")
    ap.add_argument("--out-dir", required=True, help="Output directory for <id>.npz uint32 oar_bits sidecars")
    ap.add_argument("--csv", default="meta_files/meta_data.csv", help="Metadata CSV providing site & split")
    ap.add_argument("--obj-dict", default="meta_files/Pat_Obj_DICT.json", help="Pat_Obj_DICT.json path")
    ap.add_argument("--crop", type=int, nargs=3, default=[128, 128, 208], help="Exact cache crop size D H W")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker threads")
    ap.add_argument("--broken-dir", default=None, help="Optional update_for_broken_item directory (overrides raw-dir files)")
    ap.add_argument("--overwrite", action="store_true", help="Recompute even if <out-dir>/<id>.npz already exists")
    args = ap.parse_args()
    if not args.raw_dir and not args.zip_file:
        ap.error("Provide either --raw-dir or --zip-file")

    res = lambda p: str(p if Path(p).exists() else ROOT / p)
    df = pd.read_csv(res(args.csv))
    with open(res(args.obj_dict)) as f:
        obj_dict = json.load(f)

    # Index available raw .npz files (from --zip-file and/or --raw-dir; --broken-dir overrides win!)
    by_name = {}
    if args.zip_file:
        with zipfile.ZipFile(args.zip_file, "r") as zf:
            for info in zf.infolist():
                if info.filename.endswith(".npz") and not info.is_dir():
                    fn = Path(info.filename.replace("\\", "/")).name
                    by_name[fn] = ("zip", args.zip_file, info.filename)
    if args.raw_dir and os.path.isdir(args.raw_dir):
        for root, _, files in os.walk(args.raw_dir):
            for fn in files:
                if fn.endswith(".npz"):
                    by_name[fn] = ("file", os.path.join(root, fn), None)
    if args.broken_dir and os.path.isdir(args.broken_dir):
        for root, _, files in os.walk(args.broken_dir):
            for fn in files:
                if fn.endswith(".npz"):
                    by_name[fn] = ("file", os.path.join(root, fn), None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    crop = tuple(int(v) for v in args.crop)

    tasks = []
    skipped = 0
    for r in df.itertuples():
        fn = Path(str(r.npz_path).replace("\\", "/")).name
        if fn not in by_name:
            continue
        cid = fn[:-4]
        out_p = out_dir / f"{cid}.npz"
        if out_p.exists() and not args.overwrite:
            skipped += 1
            continue
        tasks.append((cid, by_name[fn], float(r.site), out_p))

    print(f"Found {len(by_name)} raw .npz files -> {len(tasks)} to pack, {skipped} already done.", flush=True)
    if not tasks:
        return

    t0 = time.time()
    n_ok, n_fail = 0, 0
    total_bytes = 0
    ov_stats = {"HaN": [0, 0], "Lung": [0, 0]}

    def _job(item):
        cid, src, site, out_p = item
        try:
            kind, path, member = src
            if kind == "zip":
                with zipfile.ZipFile(path, "r") as zf:
                    raw_bytes = zf.read(member)
                with np.load(io.BytesIO(raw_bytes), allow_pickle=True) as z:
                    d = z["arr_0"].item()
                bits, n_multi, n_any = pack_plan_oar_bits_from_dict(d, cid, site, crop, obj_dict)
            else:
                bits, n_multi, n_any = pack_plan_oar_bits(path, site, crop, obj_dict)
            tmp = out_p.with_name(out_p.name + ".tmp.npz")
            np.savez_compressed(tmp, oar_bits=bits)
            tmp.replace(out_p)
            return cid, site_name(site), out_p.stat().st_size, n_multi, n_any, None
        except Exception as e:
            return cid, site_name(site), 0, 0, 0, repr(e)[:200]

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        for cid, sname, nbytes, n_multi, n_any, err in ex.map(_job, tasks):
            if err:
                n_fail += 1
                print(f"  [FAIL] {cid}: {err}", flush=True)
                continue
            n_ok += 1
            total_bytes += nbytes
            ov_stats[sname][0] += n_multi
            ov_stats[sname][1] += n_any
            if n_ok % 50 == 0 or n_ok == len(tasks):
                pct = 100.0 * n_multi / max(n_any, 1)
                print(
                    f"  [{n_ok:4d}/{len(tasks)}] {cid:>32s} ({sname}) {nbytes/1e3:6.1f} KB | "
                    f"overlap={pct:4.1f}% | total={total_bytes/1e6:6.1f} MB | {time.time()-t0:.0f}s",
                    flush=True,
                )

    print(f"\nDone: {n_ok} packed ({total_bytes/1e6:.1f} MB, {n_fail} failed, {time.time()-t0:.1f}s)")
    for sname, (nm, na) in ov_stats.items():
        if na > 0:
            print(f"  [{sname:4s}] Restored multi-OAR overlapping voxels: {100.0 * nm / na:.2f}% of all OAR voxels!")


if __name__ == "__main__":
    main()
