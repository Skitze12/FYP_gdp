"""Point meta_data.csv at your local copy of the .npz files.

  python scripts/prepare_data.py --data-root /big/disk/gdp_hmm_npz

Reads meta_files/meta_data.csv (copied from the baseline repo), finds each `npz_path` file under
--data-root (matching on `parent_dir/name.npz`, then on the bare file name), writes
meta_files/meta_data_local.csv and prints split / site counts plus any file it could not find.
"""
import argparse
import os
from collections import Counter

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--csv", default="meta_files/meta_data.csv")
    ap.add_argument("--out", default="meta_files/meta_data_local.csv")
    args = ap.parse_args()

    by_two, by_name = {}, {}
    for root, _, files in os.walk(args.data_root):
        for f in files:
            if f.endswith(".npz"):
                full = os.path.join(root, f)
                by_two.setdefault(os.path.join(os.path.basename(root), f), full)
                by_name.setdefault(f, full)
    print(f"indexed {len(by_name)} npz files under {args.data_root}")

    df = pd.read_csv(args.csv)
    new, missing = [], []
    for p in df["npz_path"]:
        p = str(p)
        key2 = os.path.join(os.path.basename(os.path.dirname(p)), os.path.basename(p))
        hit = by_two.get(key2) or by_name.get(os.path.basename(p))
        if hit is None:
            missing.append(p)
            new.append(p)
        else:
            new.append(hit)
    df["npz_path"] = new
    df.to_csv(args.out, index=False)

    print(f"wrote {args.out} ({len(df)} rows)")
    for col in ("dev_split", "site", "cohort"):
        if col in df.columns:
            print(f"{col}: {dict(Counter(df[col]))}")
    if missing:
        print(f"WARNING: {len(missing)} files not found, e.g. {missing[:3]}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
