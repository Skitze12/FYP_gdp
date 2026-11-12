#!/usr/bin/env python
"""Add the signed distance to the PTV as an extra input channel (data.extra_channels: [dist_ptv]) to an existing cache.

    python scripts/add_dist_channel.py --cache cache/c128x128x208 --workers 4

For every plan in manifest.csv it reads `lvl_struct` (PTV level per voxel; > 0 inside a PTV) and writes <cache>/dist/<id>.npy, float16, shape = the crop:
    distance (voxels) to the nearest PTV voxel outside the PTV, minus the distance to the nearest non-PTV voxel inside it   (negative inside the PTV),
    clipped to +-30 voxels and divided by 30, so the channel lies in [-1, 1].
Distances are in voxel units (the cache keeps the original grid; if the voxel size differs between plans, say so before you rely on this).
A plan without any PTV voxel in the crop gets +1 everywhere. Resumable: existing files are skipped. Needs numpy, pandas, scipy only.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

CLIP = 30.0


def signed_distance(ptv):
    if not ptv.any():
        return np.ones(ptv.shape, np.float16)
    d_out = distance_transform_edt(~ptv)             # > 0 outside the PTV, 0 on it
    d_in = distance_transform_edt(ptv)               # > 0 inside the PTV, 0 outside
    return (np.clip(d_out - d_in, -CLIP, CLIP) / CLIP).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/c128x128x208")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="recompute existing files")
    a = ap.parse_args()
    root = Path(a.cache)
    out = root / "dist"
    out.mkdir(exist_ok=True)
    man = pd.read_csv(root / "manifest.csv")
    todo = [(r.id, r.relpath) for r in man.itertuples(index=False) if a.force or not (out / f"{r.id}.npy").exists()]
    print(f"{len(man)} plans in the manifest, {len(todo)} to do, writing to {out}")
    t0 = time.time()

    def job(item):
        pid, rel = item
        with np.load(root / rel) as z:
            ptv = z["lvl_struct"] > 0
        d = signed_distance(ptv)
        tmp = out / f"{pid}.npy.tmp"
        with open(tmp, "wb") as f:
            np.save(f, d)
        tmp.replace(out / f"{pid}.npy")
        return pid

    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for pid in ex.map(job, todo):
            done += 1
            if done % 100 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}  ({(time.time() - t0) / done:.2f} s per plan per thread-pool, {time.time() - t0:.0f}s total)")
    print("done")


if __name__ == "__main__":
    main()
