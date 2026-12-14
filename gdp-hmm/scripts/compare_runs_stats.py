"""Paired statistical evaluation & Medical Physics table builder (Wilcoxon signed-rank + Benjamini-Hochberg FDR).

Implements the exact statistical protocol of Abdulkadir et al. (Med Phys 2026, Sec 2.4-2.5):
  - Cohort summaries as Mean +/- SD and Median [IQR], overall and stratified by site (HaN vs Lung).
  - Zero-centered two-sided Wilcoxon signed-rank tests + BH-FDR for signed clinical indices
    (delta_hi, delta_ci100, delta_ci50, delta_d003cc_gy, delta_ptv_d95_pct).
  - Paired run-vs-run two-sided Wilcoxon signed-rank tests + BH-FDR (q < 0.05) + mean Delta MAE.

Usage:
  # Single-run Medical Physics summary (overall + HaN/Lung + zero-centered endpoint tests):
  python scripts/compare_runs_stats.py --cand runs/fyp2_cbno3d_v2_s0/eval_valid_best_flip_hw/metrics.csv \
      --manifest /content/c128x128x208/manifest.csv

  # Paired comparison of one or more candidates against a reference run:
  python scripts/compare_runs_stats.py \
      --ref  runs/fyp2_baseline1_s0/eval_valid_best/metrics.csv \
      --cand runs/fyp2_cbno3d_v2_s0/eval_valid_best/metrics.csv \
             runs/fyp2_cbno3d_v2_s0/eval_valid_best_flip_hw/metrics.csv \
      --labels cbno_v2 cbno_v2_tta --manifest /content/c128x128x208/manifest.csv --json out_stats.json
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def wilcoxon_signed_rank_pvalue(diff: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank test p-value (uses scipy if available, else exact tie-corrected normal approx)."""
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    d = d[np.abs(d) > 1e-12]
    n = d.size
    if n == 0:
        return 1.0
    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        p = float(res.pvalue)
        return p if math.isfinite(p) else 1.0
    except Exception:  # noqa: BLE001
        pass

    abs_d = np.abs(d)
    order = np.argsort(abs_d, kind="mergesort")
    sa = abs_d[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sa[j] == sa[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_r
        t = j - i
        if t > 1:
            tie_corr += t * (t * t - 1.0)
        i = j
    inv = np.empty(n, dtype=np.float64)
    inv[order] = ranks

    w_plus = float(inv[d > 0.0].sum())
    mean_w = n * (n + 1.0) / 4.0
    var_w = (n * (n + 1.0) * (2.0 * n + 1.0) - 0.5 * tie_corr) / 24.0
    if var_w <= 1e-12:
        return 1.0
    # Continuity correction
    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    return float(min(1.0, max(0.0, 2.0 * _norm_sf(max(z, 0.0)))))


def benjamini_hochberg(p_values) -> list:
    """Benjamini-Hochberg FDR adjusted q-values preserving input order (NaN stays NaN)."""
    p = np.asarray(p_values, dtype=np.float64)
    q = np.full(p.shape, np.nan, dtype=np.float64)
    finite_idx = np.flatnonzero(np.isfinite(p))
    m = finite_idx.size
    if m == 0:
        return q.tolist()
    pf = p[finite_idx]
    order = np.argsort(pf)
    ranked = pf[order]
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for k in range(m - 1, -1, -1):
        val = ranked[k] * m / float(k + 1)
        running_min = min(running_min, val)
        adj[k] = min(1.0, max(0.0, running_min))
    q_finite = np.empty(m, dtype=np.float64)
    q_finite[order] = adj
    q[finite_idx] = q_finite
    return q.tolist()


def _attach_site(df: pd.DataFrame, manifest_path: str = None) -> pd.DataFrame:
    df = df.copy()
    if manifest_path and os.path.isfile(manifest_path):
        man = pd.read_csv(manifest_path)
        if "id" in man.columns and "site" in man.columns:
            site_map = {str(r.id): ("HaN" if float(r.site) < 1.5 else "Lung") for r in man.itertuples()}
            df["site_name"] = df["id"].astype(str).map(site_map).fillna("Unknown")
        if "id" in man.columns and "cohort" in man.columns:
            coh_map = {str(r.id): int(round(float(r.cohort))) for r in man.itertuples()}
            df["cohort"] = df["id"].astype(str).map(coh_map)
            df["cohort_group"] = df["cohort"].map(
                lambda c: "Cohort5_OOD" if (pd.notna(c) and int(c) == 5) else ("Cohorts1_4_ID" if pd.notna(c) else "Unknown")
            )
        if "site_name" in df.columns:
            return df
    # Fallback heuristic from plan id string if manifest not supplied
    def _guess(cid):
        s = str(cid).lower()
        if "lung" in s:
            return "Lung"
        if "han" in s or "hn" in s:
            return "HaN"
        return "All"

    df["site_name"] = df["id"].map(_guess)
    return df


def _summarize_group(sub: pd.DataFrame, metrics: list) -> dict:
    s_dict = {"n": int(len(sub))}
    for m in metrics:
        if m not in sub.columns:
            continue
        vals = sub[m].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            s_dict[m] = {
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            }
    return s_dict


def summarize_single(df: pd.DataFrame, metrics: list) -> dict:
    summary = {"n_total": int(len(df)), "overall": {}, "by_site": {}, "by_cohort_group": {}, "by_cohort": {}}
    delta_cols = [m for m in metrics if m.startswith("delta_")]

    for m in metrics:
        if m not in df.columns:
            continue
        vals = df[m].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        q25, med, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        row = {
            "n": int(vals.size),
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
            "median": float(med),
            "iqr": float(q75 - q25),
            "abs_mean": float(np.abs(vals).mean()),
        }
        if m in delta_cols:
            row["p_zero"] = wilcoxon_signed_rank_pvalue(vals)
        summary["overall"][m] = row

    # BH-FDR across the zero-centered clinical endpoint family
    tested = [m for m in delta_cols if m in summary["overall"]]
    if tested:
        qs = benjamini_hochberg([summary["overall"][m]["p_zero"] for m in tested])
        for m, qv in zip(tested, qs):
            summary["overall"][m]["q_zero"] = float(qv)

    for s in ("HaN", "Lung"):
        if "site_name" in df.columns and (df["site_name"] == s).any():
            summary["by_site"][s] = _summarize_group(df[df["site_name"] == s], metrics)

    if "cohort_group" in df.columns:
        for cg in ("Cohorts1_4_ID", "Cohort5_OOD"):
            if (df["cohort_group"] == cg).any():
                summary["by_cohort_group"][cg] = _summarize_group(df[df["cohort_group"] == cg], metrics)

    if "cohort" in df.columns:
        for c in sorted(int(v) for v in df["cohort"].dropna().unique()):
            summary["by_cohort"][f"C{c}"] = _summarize_group(df[df["cohort"] == c], metrics)

    return summary


def compare_paired(ref_df: pd.DataFrame, cand_dfs: list, labels: list, metrics: list) -> list:
    rows = []
    for label, cdf in zip(labels, cand_dfs):
        merged = pd.merge(ref_df, cdf, on="id", suffixes=("_ref", "_cand"), how="inner")
        for m in metrics:
            cr, cc = f"{m}_ref", f"{m}_cand"
            if cr not in merged.columns or cc not in merged.columns:
                continue
            vr = merged[cr].to_numpy(dtype=np.float64)
            vc = merged[cc].to_numpy(dtype=np.float64)
            ok = np.isfinite(vr) & np.isfinite(vc)
            vr, vc = vr[ok], vc[ok]
            if vr.size == 0:
                continue
            diff = vc - vr
            rows.append(
                {
                    "candidate": label,
                    "metric": m,
                    "n_paired": int(vr.size),
                    "ref_mean": float(vr.mean()),
                    "ref_sd": float(vr.std(ddof=1)) if vr.size > 1 else 0.0,
                    "cand_mean": float(vc.mean()),
                    "cand_sd": float(vc.std(ddof=1)) if vc.size > 1 else 0.0,
                    "delta_mean": float(diff.mean()),
                    "p_wilcoxon": wilcoxon_signed_rank_pvalue(diff),
                }
            )
    if rows:
        # BH-FDR within each metric family across candidates
        by_metric = {}
        for idx, r in enumerate(rows):
            by_metric.setdefault(r["metric"], []).append(idx)
        for idxs in by_metric.values():
            qs = benjamini_hochberg([rows[i]["p_wilcoxon"] for i in idxs])
            for i, qv in zip(idxs, qs):
                rows[i]["q_fdr"] = float(qv)
                rows[i]["sig_q05"] = bool(qv < 0.05)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Paired Wilcoxon + BH-FDR stats across GDP-HMM test.py metrics.csv files.")
    ap.add_argument("--ref", default=None, help="Optional reference run metrics.csv for paired comparisons")
    ap.add_argument("--cand", nargs="+", required=True, help="One or more candidate metrics.csv paths")
    ap.add_argument("--labels", nargs="*", default=None, help="Optional short labels matching --cand")
    ap.add_argument("--manifest", default=None, help="Optional cache manifest.csv for HaN vs Lung stratification")
    ap.add_argument("--metrics", nargs="*", default=None, help="Subset of metric columns to analyze (default: all numeric)")
    ap.add_argument("--json", dest="out_json", default=None, help="Optional path to save full JSON summary")
    args = ap.parse_args()

    labels = args.labels if args.labels and len(args.labels) == len(args.cand) else [
        os.path.basename(os.path.dirname(os.path.abspath(p))) or p for p in args.cand
    ]
    cand_dfs = [_attach_site(pd.read_csv(p), args.manifest) for p in args.cand]
    skip = {"id", "site_name", "cohort", "cohort_group"}
    metrics = args.metrics or [c for c in cand_dfs[0].columns if c not in skip and pd.api.types.is_numeric_dtype(cand_dfs[0][c])]

    report = {"singles": {}, "paired": []}
    for label, cdf in zip(labels, cand_dfs):
        s = summarize_single(cdf, metrics)
        report["singles"][label] = s
        print(f"\n=== {label} (N={s['n_total']}) ===")
        for m, st in s["overall"].items():
            extra = f" | p_zero={st['p_zero']:.4g} q={st['q_zero']:.4g}" if "q_zero" in st else ""
            print(f"  {m:22s}: {st['mean']:+.4f} +/- {st['sd']:.4f}  (med {st['median']:+.4f}, IQR {st['iqr']:.4f}){extra}")
        for site, sd in s["by_site"].items():
            parts = [f"{m}={sd[m]['mean']:.4f}+/-{sd[m]['sd']:.4f}" for m in ("dose_score_official", "dose_score") if m in sd]
            if parts:
                print(f"  [{site:4s} N={sd['n']:3d}] " + " | ".join(parts))
        for cg, cd in s["by_cohort_group"].items():
            parts = [
                f"{m}={cd[m]['mean']:.4f}+/-{cd[m]['sd']:.4f}"
                for m in ("dose_score_official", "dose_score", "unc_auroc", "unc_mean_m5")
                if m in cd
            ]
            if parts:
                print(f"  [{cg:13s} N={cd['n']:3d}] " + " | ".join(parts))
        if s["by_cohort"]:
            c_parts = [
                f"{ck}(N={cv['n']})={cv['dose_score_official']['mean']:.3f}"
                for ck, cv in s["by_cohort"].items()
                if "dose_score_official" in cv
            ]
            if c_parts:
                print("  [By Cohort] " + " | ".join(c_parts))

    if args.ref:
        ref_df = _attach_site(pd.read_csv(args.ref), args.manifest)
        paired = compare_paired(ref_df, cand_dfs, labels, metrics)
        report["paired"] = paired
        print(f"\n=== Paired Wilcoxon + BH-FDR vs {args.ref} ===")
        print(f"{'Candidate':22s} {'Metric':20s} {'Ref':>15s} {'Cand':>15s} {'Delta':>9s} {'p':>9s} {'q(FDR)':>9s}")
        for r in paired:
            star = "*" if r.get("sig_q05") else ""
            print(
                f"{r['candidate']:22s} {r['metric']:20s} "
                f"{r['ref_mean']:7.4f}+/-{r['ref_sd']:6.4f} {r['cand_mean']:7.4f}+/-{r['cand_sd']:6.4f} "
                f"{r['delta_mean']:+9.4f} {r['p_wilcoxon']:9.3g} {r['q_fdr']:8.3g}{star}"
            )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved stats JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
