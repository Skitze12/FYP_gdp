"""Gather every runs/*/eval_*/summary.json into one table (ablations + third-party comparison).

  python scripts/collect_results.py                 # prints, writes runs/results.csv
  python scripts/collect_results.py --sort dose_score
"""
import argparse
import glob
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--sort", default="dose_score")
    args = ap.parse_args()

    rows = []
    for path in glob.glob(os.path.join(args.runs, "*", "eval_*", "summary.json")):
        with open(path) as f:
            r = json.load(f)
        r["run"] = os.path.basename(os.path.dirname(os.path.dirname(path)))
        r["eval_dir"] = os.path.basename(os.path.dirname(path))
        rows.append(r)
    if not rows:
        raise SystemExit("no summary.json files found - run test.py first")
    df = pd.DataFrame(rows)
    if args.sort in df.columns:
        df = df.sort_values(args.sort)
    cols = ["run", "eval_dir", "model", "n_cases"] + [c for c in df.columns if c not in ("run", "eval_dir", "model", "n_cases", "ckpt", "split")]
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(os.path.join(args.runs, "results.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
