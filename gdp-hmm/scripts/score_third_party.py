#!/usr/bin/env python
"""Score predictions of third-party GDP-HMM solutions (numpy / pandas only; no torch).

Every released solution writes one file per plan, `<plan id>_pred.npy`: the predicted dose in Gy on the ORIGINAL grid (see their inference.py).
This tool scores such a folder against the reference dose and answers the questions we still have about the official metric by computing the
plausible definitions side by side:

    reference dose   raw   = dose * dose_scale
                     norm  = raw * (prescription / D97 of PTV_High)        (the baseline's training normalisation)
    voxel mask       body    every body voxel
                     ref5    body and reference dose > 5 Gy
                     pred5   body and predicted dose > 5 Gy
                     either5 body and (reference or prediction) > 5 Gy

    -> 8 numbers per plan (`mae_<reference>_<mask>`). With `--published X` the definition closest to the published number is highlighted.
    -> with `--crop z y x` the error of the ref5 mask is split into "inside the crop" and "outside the crop" (what a fixed-crop model loses).

Subcommands
    prepare   write a plan list (csv) with absolute forward-slash paths of the WITH-DOSE files, optionally one chunk of it
    score     score one prediction folder (optionally deleting each file after scoring: predictions are ~24 MB per plan in float64)
    ensemble  score several prediction folders and their average, plus how correlated the per-plan errors are

Examples (project root):
    python scripts/score_third_party.py prepare --meta meta_files/meta_data_local.csv --split test --chunk-size 20 --chunk 0 --out third_party/participants_solutions/Top1_ID2695_Yasin/train_test_code/meta_files/meta_data_infer_local.csv
    python scripts/score_third_party.py score --pred-dir <folder with *_pred.npy> --name top1 --crop 96 128 144 --out reports/top1_single --delete
    python scripts/score_third_party.py ensemble --pred-dirs preds_top1 preds_top3 --names top1 top3 --out reports/ens_top1_top3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Published MAE (Gy) on the official validation set (356 plans = our dev_split 'test'), as re-evaluated in the DiffKT3D paper (arXiv 2605.09622, Table 1).
# Top1's number may be an ensemble with the organizers' baseline (see its tech report).
PUBLISHED = {"top1": 2.03, "top2": 2.18, "top3": 2.05, "top4": 2.15, "top5": 2.25, "top6": 2.19, "baseline": 2.54}
VARIANTS = [f"mae_{r}_{m}" for r in ("raw", "norm") for m in ("body", "ref5", "pred5", "either5")]


def norm_path(p):
    return str(p).replace("\\", "/")


def cid_of(p):
    return Path(norm_path(p)).name.replace(".npz", "").replace("_pred.npy", "")


def pids(cid):
    raw = cid.split("+")[0]
    return raw, (f"{raw:0>3}" if len(str(raw)) < 3 else raw)


def load_npz_case(path):
    with np.load(path, allow_pickle=True) as z:
        return z["arr_0"].item()


def ptv_entries(PTV, pid_pad):
    out = []
    for l in ("PTV_High", "PTV_Mid", "PTV_Low"):
        e = PTV.get(pid_pad, {}).get(l)
        if e:
            out.append((l, e["OPTName"], e.get("StructName", e["OPTName"]), float(e["PDose"])))
    return out


def crop_box(shape, iso, size):
    lo = [max(int(round(float(c))) - s // 2, 0) for c, s in zip(iso, size)]
    hi = [min(l + s, n) for l, s, n in zip(lo, size, shape)]
    box = np.zeros(shape, bool)
    box[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return box


def reference(d, PTV, cid):
    """-> dict of reference doses {'raw': ..., 'norm': ...} (Gy, original grid) and the D97 normalisation factor."""
    raw = d["dose"].astype(np.float32) * float(d.get("dose_scale", 1.0))
    out = {"raw": raw}; nscale = np.nan
    high = next((e for e in ptv_entries(PTV, pids(cid)[1]) if e[0] == "PTV_High"), None)
    if high is not None and high[1] in d and np.asarray(d[high[1]]).any():
        nscale = high[3] / (float(np.percentile(raw[np.asarray(d[high[1]]).astype(bool)], 3)) + 1e-5)
        out["norm"] = raw * np.float32(nscale)
    return out, nscale


def plan_metrics(pred, d, PTV, cid, crop=None, variants=None):
    body = np.asarray(d["Body"]) > 0.5
    refs, nscale = reference(d, PTV, cid)
    row = dict(norm_scale=nscale, pred_max=float(pred.max()), body_vox=int(body.sum()))
    box = crop_box(pred.shape, np.asarray(d["isocenter"], float), crop) if crop else None
    for rn, ref in refs.items():
        err = np.abs(pred - ref)
        m5 = body & (ref > 5)
        masks = {"body": body, "ref5": m5, "pred5": body & (pred > 5), "either5": body & ((ref > 5) | (pred > 5))}
        for mn, m in masks.items():
            n = int(m.sum())
            row[f"mae_{rn}_{mn}"] = float(err[m].sum() / n) if n else np.nan
        n5 = max(int(m5.sum()), 1)
        row[f"n_ref5_{rn}"] = n5; row[f"ref_max_{rn}"] = float(ref.max())
        if box is not None:
            row[f"outside_crop_{rn}_ref5"] = float(err[m5 & ~box].sum() / n5)     # part of the ref5 MAE caused by voxels outside the crop
    return row


def load_meta(path, split):
    meta = pd.read_csv(path)
    meta["cid"] = meta.npz_path.map(cid_of)
    meta = meta[meta.dev_split == split].copy()
    meta["pid"] = meta.cid.map(lambda c: pids(c)[0])
    meta["site_name"] = meta.site.map(lambda s: "HaN" if float(s) < 1.5 else "Lung")
    meta["technique"] = meta.isVMAT.map(lambda v: "VMAT" if str(v).lower() in ("1", "true", "1.0") else "IMRT") if "isVMAT" in meta else "?"
    return meta.set_index("cid")


def boot_ci(per_patient, n_boot=3000, seed=0):
    v = np.asarray(per_patient, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    bs = np.random.default_rng(seed).choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def resolve_npz(row, raw_root):
    p = Path(norm_path(row.npz_path))
    if raw_root:
        p = Path(raw_root) / p.name
    return p


def cmd_prepare(a):
    meta = pd.read_csv(a.meta); meta = meta[meta.dev_split == a.split].copy()
    if meta.empty:
        sys.exit(f"no rows with dev_split == '{a.split}' in {a.meta}")
    meta["npz_path"] = meta.npz_path.map(lambda p: (Path(norm_path(p)) if Path(norm_path(p)).is_absolute() else Path.cwd() / norm_path(p)).resolve().as_posix())
    missing = [p for p in meta.npz_path if not Path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} files do not exist, e.g. {missing[:2]}")
    nodose = [p for p in meta.npz_path if "nodose" in p.lower()]
    if nodose:
        print(f"WARNING: {len(nodose)} paths point to a *nodose* folder; scoring needs the with-dose files")
    d = load_npz_case(meta.npz_path.iloc[0])
    print("first file has a dose array:", "dose" in d, "| parent folders:", {k: int(v) for k, v in meta.npz_path.map(lambda p: Path(p).parent.name).value_counts().items()})
    if a.chunk_size:
        meta = meta.iloc[a.chunk * a.chunk_size:(a.chunk + 1) * a.chunk_size]
        print(f"chunk {a.chunk} of size {a.chunk_size}: {len(meta)} plans")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    meta.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(meta)} plans, {meta.npz_path.map(lambda p: pids(cid_of(p))[0]).nunique()} patients) - forward-slash absolute paths, dev_split='{a.split}'")


def summarize(df, meta, variant, published, label):
    print(f"\n=== {label}: {len(df)} plans ===")
    means = {v: df[v].mean() for v in VARIANTS if v in df}
    tbl = pd.DataFrame({"plan-mean MAE (Gy)": means})
    if published is not None:
        tbl["|diff to published|"] = (tbl.iloc[:, 0] - published).abs()
    print(tbl.round(4).to_string())
    if published is not None and len(tbl):
        best = tbl["|diff to published|"].idxmin()
        print(f"closest to the published {published}: {best} ({tbl.loc[best].iloc[0]:.3f} Gy); if no variant is close, the model, the weights or the plan list differ from the published run")
        variant = variant or best
    variant = variant or "mae_norm_ref5"
    j = df.join(meta[["pid", "site_name", "technique", "cohort"]], on="id", rsuffix="_m")
    m, lo, hi = boot_ci(j.groupby("pid")[variant].mean())
    print(f"\n{variant}: {m:.3f} Gy  (95% CI over patients {lo:.3f} - {hi:.3f}; {j.pid.nunique()} patients)")
    for by in ("site_name", "technique", "cohort"):
        print(f"by {by}:", {str(k): f"{v:.3f} (n={n})" for (k, v), n in zip(j.groupby(by)[variant].mean().items(), j.groupby(by)[variant].size().values)})
    for rn in ("raw", "norm"):
        col, tot = f"outside_crop_{rn}_ref5", f"mae_{rn}_ref5"
        if col in df and tot in df and df[tot].mean() > 0:
            print(f"[{rn}] share of the ref5 error caused by voxels OUTSIDE the crop (predicted as 0): {df[col].mean():.3f} Gy of {df[tot].mean():.3f} Gy ({100 * df[col].mean() / df[tot].mean():.0f}%)")
    return variant


def cmd_score(a):
    with open(a.ptv_dict) as f:
        PTV = json.load(f)
    meta = load_meta(a.meta, a.split); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.pred_dir).glob("*_pred.npy"))[: a.limit or None]
    if not files:
        sys.exit(f"no *_pred.npy files in {a.pred_dir}")
    published = a.published if a.published is not None else next((v for k, v in PUBLISHED.items() if a.name and a.name.lower().startswith(k)), None)
    crop = tuple(a.crop) if a.crop and any(a.crop) else None
    rows, errs, t0 = [], [], time.time()
    for k, f in enumerate(files, start=1):
        cid = cid_of(f)
        try:
            if cid not in meta.index:
                raise KeyError(f"{cid} is not in the '{a.split}' split of {a.meta}")
            d = load_npz_case(resolve_npz(meta.loc[cid], a.raw_root))
            if "dose" not in d:
                raise KeyError("npz has no dose (use the with-dose folder, not valid_nodose)")
            pred = np.load(f).astype(np.float32)
            if pred.shape != d["Body"].shape:
                raise ValueError(f"shape {pred.shape} != reference {d['Body'].shape}")
            r = plan_metrics(pred, d, PTV, cid, crop); r["id"] = cid; rows.append(r)
            if a.delete:
                f.unlink()
        except Exception as e:
            errs.append(dict(id=cid, error=repr(e)[:200])); print(f"  FAILED {cid}: {e!r}"[:200])
        if k % 25 == 0 or k == len(files):
            print(f"  scored {k}/{len(files)} ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("nothing could be scored")
    df.to_csv(out / "per_plan.csv", index=False)
    if errs:
        pd.DataFrame(errs).to_csv(out / "failures.csv", index=False)
    v = summarize(df, meta, a.variant, published, a.name or Path(a.pred_dir).name)
    print(f"\nper-plan table: {out / 'per_plan.csv'}")


def cmd_ensemble(a):
    with open(a.ptv_dict) as f:
        PTV = json.load(f)
    meta = load_meta(a.meta, a.split); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dirs = [Path(p) for p in a.pred_dirs]; names = a.names or [d.name for d in dirs]
    w = np.asarray(a.weights if a.weights else [1.0] * len(dirs), float); w = w / w.sum()
    ids = sorted(set.intersection(*[{cid_of(f) for f in d.glob("*_pred.npy")} for d in dirs]))[: a.limit or None]
    if not ids:
        sys.exit("no plan has predictions in all folders")
    crop = tuple(a.crop) if a.crop and any(a.crop) else None
    rows = []
    for k, cid in enumerate(ids, start=1):
        d = load_npz_case(resolve_npz(meta.loc[cid], a.raw_root)); preds = [np.load(p / f"{cid}_pred.npy").astype(np.float32) for p in dirs]
        r = dict(id=cid)
        for nme, pr in zip(names + ["ENSEMBLE"], preds + [sum(wi * pi for wi, pi in zip(w, preds))]):
            m = plan_metrics(pr, d, PTV, cid, crop)
            for v in a.variants:
                r[f"{nme}:{v}"] = m[v]
        rows.append(r)
        if a.delete:
            for p in dirs: (p / f"{cid}_pred.npy").unlink()
        if k % 10 == 0 or k == len(ids):
            print(f"  {k}/{len(ids)}")
    df = pd.DataFrame(rows); df.to_csv(out / "per_plan_ensemble.csv", index=False)
    for v in a.variants:
        print(f"\n=== {v}: plan-mean MAE (Gy) over {len(df)} plans ===")
        means = {n: df[f"{n}:{v}"].mean() for n in names + ["ENSEMBLE"]}
        print(pd.Series(means).round(4).to_string())
        best = min(means[n] for n in names)
        print(f"ensemble gain over the best single model: {best - means['ENSEMBLE']:+.4f} Gy")
        print("Spearman correlation of per-plan errors between models (high = same plans are hard for everyone):")
        print(df[[f"{n}:{v}" for n in names]].rename(columns=lambda c: c.split(":")[0]).corr(method="spearman").round(2).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--meta", default="meta_files/meta_data_local.csv"); common.add_argument("--ptv-dict", default="meta_files/PTV_DICT.json")
    common.add_argument("--split", default="test", help="dev_split value (the official validation set is 'test')"); common.add_argument("--raw-root", default=None, help="folder with the with-dose npz files (overrides the paths in --meta)")
    common.add_argument("--crop", type=int, nargs=3, default=[0, 0, 0], help="crop z y x used by the model (0 0 0 = unknown): splits the error into inside / outside the crop"); common.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("prepare"); p.add_argument("--meta", default="meta_files/meta_data_local.csv"); p.add_argument("--split", default="test"); p.add_argument("--out", required=True)
    p.add_argument("--chunk-size", type=int, default=0); p.add_argument("--chunk", type=int, default=0); p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("score", parents=[common]); p.add_argument("--pred-dir", required=True); p.add_argument("--out", required=True); p.add_argument("--name", default=None)
    p.add_argument("--published", type=float, default=None); p.add_argument("--variant", default=None, help="metric variant to break down, e.g. mae_norm_ref5"); p.add_argument("--delete", action="store_true"); p.set_defaults(fn=cmd_score)
    p = sub.add_parser("ensemble", parents=[common]); p.add_argument("--pred-dirs", nargs="+", required=True); p.add_argument("--names", nargs="+"); p.add_argument("--weights", nargs="+", type=float)
    p.add_argument("--out", required=True); p.add_argument("--variants", nargs="+", default=["mae_norm_ref5", "mae_raw_ref5"]); p.add_argument("--delete", action="store_true"); p.set_defaults(fn=cmd_ensemble)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
