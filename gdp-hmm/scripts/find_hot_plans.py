#!/usr/bin/env python
"""List plans whose maximum dose exceeds a multiple of the high prescription, from the compact cache (numpy / pandas only).

    python scripts/find_hot_plans.py --cache cache/c128x128x208 --ratio 1.2 --out reports/hot_plans.csv

Reads only the `label_cgy` array of each plan (dose in 0.01 Gy). Prints the hot plans per split and cohort, and a ready-to-paste `exclude_train_ids` list
containing the TRAIN ones only (validation plans are never excluded: they define the metric; report scores with and without them instead).
The maximum is taken over the cached crop, which holds the whole body region around the isocentre.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache/c128x128x208")
ap.add_argument("--ratio", type=float, default=1.2, help="hot = max dose > ratio x rx_high")
ap.add_argument("--out", default="reports/hot_plans.csv")
a = ap.parse_args()

root = Path(a.cache)
man = pd.read_csv(root / "manifest.csv")
rows, t0 = [], time.time()
for i, r in enumerate(man.itertuples(index=False)):
    with np.load(root / r.relpath) as z:
        mx = float(z["label_cgy"].max()) / 100.0
    rows.append(dict(id=r.id, split=r.split, cohort=r.cohort, site=r.site, rx_high=float(r.rx_high), max_gy=round(mx, 2), ratio=round(mx / float(r.rx_high), 3)))
    if (i + 1) % 200 == 0:
        print(f"  {i + 1}/{len(man)} plans ({time.time() - t0:.0f}s)")
df = pd.DataFrame(rows).sort_values("ratio", ascending=False)
hot = df[df.ratio > a.ratio]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(a.out, index=False)
print(f"\n{len(hot)} of {len(df)} plans have max dose > {a.ratio} x rx_high (all plans written to {a.out})")
print(hot.groupby(["split", "cohort"]).size().rename("n").to_string() if len(hot) else "none")
print("\nhot plans:\n" + hot.head(40).to_string(index=False))
tr = hot[hot.split == "train"]
print("\npaste into configs/data/gdp_hmm_cached.yaml (or a new experiment file) to drop the hot TRAIN plans:")
print("  exclude_train_ids: " + str(list(tr.id)).replace("'", '"'))
va = hot[hot.split == "valid"]
print(f"\nvalidation hot plans (keep them; report scores with and without): {list(va.id)}")
