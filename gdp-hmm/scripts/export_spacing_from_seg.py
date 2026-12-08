#!/usr/bin/env python
"""Export a ~50 KB ``pid -> [dz, dy, dx]`` (mm) JSON sidecar for CBNO-3D v3 (P4 PhySpec) WITHOUT rebuilding c128x128x208!

Reads spacing from EITHER:
  1. Your already-built ``cpn_ct_seg`` segmentation cache (``seg_128x128x192/manifest.csv`` or ``*.npz``), OR
  2. Raw GDP-HMM ``.npz`` files / HuggingFace zips (``d['spacing']`` or ``d['voxel_size']``).

Also prints a per-cohort & per-site spacing variance report (min / mean / std / max of dz, dy, dx) so you know
immediately whether Cohort-5 scanner spacing shift is significant before burning GPU hours on ``V3_p4_phys``.

Examples:
    # From cpn_ct_seg cache on Kaggle (runs in <3 seconds!)
    python scripts/export_spacing_from_seg.py --seg-dir /kaggle/input/seg-128x128x192 --out /kaggle/working/gdp_hmm_spacing.json

    # Cross-referenced with FYP_gdp manifest for per-cohort breakdown:
    python scripts/export_spacing_from_seg.py --seg-dir /kaggle/input/seg-128x128x192 \
        --dose-manifest /kaggle/working/c128x128x208/manifest.csv --out /kaggle/working/gdp_hmm_spacing.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _extract_from_manifest(csv_path: Path):
    df = pd.read_csv(csv_path)
    out = {}
    pid_col = next((c for c in ("pid", "patient_id", "id", "case_id") if c in df.columns), None)
    if pid_col is None:
        return out

    # Support either 3 scalar columns (sp_z/dz/spacing_z, ...) or a single list/string 'spacing' column
    triples = [
        ("spacing_z", "spacing_y", "spacing_x"),
        ("sp_z", "sp_y", "sp_x"),
        ("dz", "dy", "dx"),
        ("sz", "sy", "sx"),
        ("ori_spacing_z", "ori_spacing_y", "ori_spacing_x"),
    ]
    found_cols = next((t for t in triples if all(c in df.columns for c in t)), None)
    for _, row in df.iterrows():
        raw_id = str(row[pid_col])
        pid = raw_id.split("+")[0]
        sp = None
        if found_cols is not None:
            sp = [float(row[found_cols[0]]), float(row[found_cols[1]]), float(row[found_cols[2]])]
        elif "spacing" in df.columns and pd.notna(row["spacing"]):
            val = row["spacing"]
            if isinstance(val, str):
                cleaned = val.replace("[", "").replace("]", "").replace("(", "").replace(")", "").replace(",", " ")
                parts = [float(x) for x in cleaned.split() if x]
                if len(parts) == 3:
                    sp = parts
        if sp is not None and all(np.isfinite(sp)) and all(v > 0 for v in sp):
            out[pid] = [round(v, 4) for v in sp]
            out[raw_id] = [round(v, 4) for v in sp]
    return out


def _extract_from_npz_dir(root: Path):
    out = {}
    for p in sorted(root.rglob("*.npz")):
        try:
            with np.load(p, allow_pickle=True) as z:
                sp = None
                for key in ("spacing", "ori_spacing", "voxel_size", "voxel_spacing"):
                    if key in z.files:
                        arr = np.asarray(z[key], dtype=np.float64).reshape(-1)
                        if arr.size == 3:
                            sp = arr.tolist()
                            break
                if sp is None and "arr_0" in z.files:
                    d = z["arr_0"].item()
                    if isinstance(d, dict):
                        for key in ("spacing", "ori_spacing", "voxel_size", "voxel_spacing"):
                            if key in d:
                                arr = np.asarray(d[key], dtype=np.float64).reshape(-1)
                                if arr.size == 3:
                                    sp = arr.tolist()
                                    break
                if sp is not None and all(np.isfinite(sp)) and all(v > 0 for v in sp):
                    stem = p.stem
                    pid = stem.split("+")[0]
                    vals = [round(float(v), 4) for v in sp]
                    out[pid] = vals
                    out[stem] = vals
        except Exception:
            continue
    return out


def _print_report(sp_map: dict, dose_manifest: Path = None):
    if not sp_map:
        print("[export_spacing] WARNING: extracted 0 spacing entries!")
        return
    if dose_manifest is not None and dose_manifest.exists():
        df = pd.read_csv(dose_manifest)
        pids = df["pid"].astype(str) if "pid" in df.columns else df["id"].astype(str).str.split("+").str[0]
        rows = []
        for idx, row in df.iterrows():
            sp = sp_map.get(str(row["id"]), sp_map.get(pids.iloc[idx]))
            if sp is not None:
                rows.append(dict(cohort=int(row["cohort"]), site=int(round(float(row["site"]))), dz=sp[0], dy=sp[1], dx=sp[2]))
        if rows:
            rdf = pd.DataFrame(rows)
            print(f"[export_spacing] Matched {len(rdf)}/{len(df)} dose plans.")
            print("\nPer-Cohort Spacing Summary (mm):")
            print(rdf.groupby(["site", "cohort"])[["dz", "dy", "dx"]].agg(["count", "min", "mean", "std", "max"]).round(3))
            return
    arr = np.asarray(list(sp_map.values()), dtype=np.float64)
    print(f"[export_spacing] Total unique keys: {len(sp_map)}")
    for i, ax in enumerate(("dz", "dy", "dx")):
        print(f"  {ax}: min={arr[:, i].min():.3f}  mean={arr[:, i].mean():.3f}  std={arr[:, i].std():.3f}  max={arr[:, i].max():.3f} mm")


def main():
    ap = argparse.ArgumentParser(description="Export pid -> [dz, dy, dx] mm spacing JSON for CBNO-3D v3 (P4 PhySpec)")
    ap.add_argument("--seg-dir", required=True, help="Directory with cpn_ct_seg cache (manifest.csv or *.npz) or raw npz files")
    ap.add_argument("--dose-manifest", default=None, help="Optional FYP_gdp manifest.csv for per-cohort variance diagnostic")
    ap.add_argument("--out", required=True, help="Output JSON path (e.g. /kaggle/working/gdp_hmm_spacing.json)")
    args = ap.parse_args()

    seg_dir = Path(args.seg_dir)
    sp_map = {}
    for cand in ("manifest.csv", "metadata.csv", "meta.csv"):
        mp = seg_dir / cand
        if mp.exists():
            sp_map.update(_extract_from_manifest(mp))
    if not sp_map:
        sp_map.update(_extract_from_npz_dir(seg_dir))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(sp_map, f, indent=2, sort_keys=True)
    print(f"[export_spacing] Wrote {len(sp_map)} entries to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    _print_report(sp_map, Path(args.dose_manifest) if args.dose_manifest else None)


if __name__ == "__main__":
    main()
