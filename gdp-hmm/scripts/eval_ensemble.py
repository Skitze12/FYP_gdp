"""Multi-model weighted 3D dose ensemble evaluator with Flip TTA, calibrated epistemic+aleatoric uncertainty,
clinical DVH endpoints, and zero-overhead 2-model weight sweep.

Supports heterogeneous architectures & preprocessing seamlessly (e.g., 43-ch CBNO-3D v3 Physics + 10-ch CBNO-3D v2
+ 10-ch 3D U-Net `baseline1`), automatically sharing CPU disk reads when preprocessing matches and falling back to
exact patient-ID lookup when preprocessing differs. Writes `metrics.csv` and `summary.json` 100% compatible with
`scripts/compare_runs_stats.py`.

Examples:
  # 2-model ensemble with 4-view axial flip TTA, clinical DVH metrics, and free 11-point weight sweep:
  python scripts/eval_ensemble.py \
      --runs /content/runs/fyp2_cbno3d_v3_phys_s0 /content/runs/fyp2_cbno3d_v2_s0 \
      --weights 0.75 0.25 --tta flip_hw --clinical --sweep \
      --opts data.cache_dir=/content/c128x128x208

  # Flagship cross-family ensemble (CBNO-3D v3 Physics + 3D U-Net baseline1):
  python scripts/eval_ensemble.py \
      --runs /content/runs/fyp2_cbno3d_v3_phys_s0 /content/runs/fyp2_baseline1_s0 \
      --weights 0.70 0.30 --tta flip_hw --clinical --sweep \
      --opts data.cache_dir=/content/c128x128x208
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import build_dataset
from src.engine.checkpoint import load_checkpoint
from src.engine.evaluator import _forward_with_tta, _parse_tta_views, save_prediction
from src.metrics import METRICS
from src.metrics.dose_score import calibrate_semicircle_std_gy
from src.models import build_model
from src.utils.config import load_config
from src.utils.torch_utils import to_device


CLINICAL_METRICS = ("delta_hi", "delta_ci100", "delta_ci50", "delta_d003cc_gy", "delta_ptv_d95_pct")
UNC_METRICS = ("unc_auroc", "unc_spearman", "unc_mean_m5", "unc_p95_m5")


def _load_weights(model, ck):
    """Load checkpoint state_dict across arbitrary wrapper nesting (ModelWithHead -> PhysicsRayPrior3D -> OneHotOAR -> net)."""
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    cur = model
    while cur is not None:
        try:
            cur.load_state_dict(sd)
            return
        except RuntimeError:
            cur = getattr(cur, "net", None)
    raise RuntimeError("Checkpoint does not match model (tried full wrapper chain)")


def _data_sig(cfg):
    """CPU-side dataset signature. Note: oar_mode 'ordinal' & 'onehot' produce identical CPU tensors (OneHotOAR runs on GPU)."""
    d = cfg.data
    keys = (
        "name",
        "cache_dir",
        "size",
        "in_channels",
        "in_size",
        "out_size",
        "beam_norm",
        "ptv_channel_scale",
        "prompt_mode",
        "prompt_n_ptv",
        "ct_pad",
        "ct_density",
        "norm_oar",
        "use_oar_bits",
        "oar_bits_dir",
        "extra_channels",
        "spacing_json",
        "default_spacing",
        "sites",
        "splits",
    )
    oar_cpu = "binary" if str(d.get("oar_mode", "ordinal")).lower() == "binary" else "ordinal_or_onehot"
    return tuple((k, repr(d.get(k))) for k in keys) + (("oar_cpu", oar_cpu),)


def _build_id_index(ds):
    """Map patient/plan id -> dataset index with zero disk I/O on cached datasets."""
    if hasattr(ds, "man") and "id" in ds.man.columns:
        return {str(cid): i for i, cid in enumerate(ds.man["id"].tolist())}
    return {str(ds[i]["id"]): i for i in range(len(ds))}


def _collate_single(sample):
    """Wrap a single dataset sample dict into a batch-size-1 dict matching PyTorch default_collate."""
    out = {}
    for k, v in sample.items():
        if torch.is_tensor(v):
            out[k] = v.unsqueeze(0)
        elif isinstance(v, (str, bytes)):
            out[k] = [v]
        elif isinstance(v, (int, float, np.number)):
            out[k] = torch.tensor([v])
        else:
            out[k] = [v]
    return out


def _resolve_amp(amp_arg, cfg, device):
    mode = str(cfg.train.get("amp", "none") if amp_arg == "auto" else amp_arg).lower()
    if device.type != "cuda":
        return "none"
    if mode == "bf16" and not torch.cuda.is_bf16_supported():
        return "fp16"
    return mode


@torch.no_grad()
def evaluate_ensemble(
    runs,
    weights=None,
    ckpts=None,
    split="valid",
    tta="none",
    clinical=False,
    sweep=False,
    amp="auto",
    opts=None,
    limit=None,
    save_dir=None,
    device=None,
    verbose=True,
):
    """Run weighted ensemble evaluation over ``runs`` and return ``{'summary': ..., 'cases': [...]}``."""
    opts = list(opts or [])
    n_models = len(runs)
    if n_models < 1:
        raise ValueError("Provide at least 1 run directory in --runs")

    if weights is None or len(weights) == 0:
        w_arr = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    else:
        if len(weights) != n_models:
            raise ValueError(f"--weights count ({len(weights)}) must match --runs count ({n_models})")
        w_arr = np.asarray(weights, dtype=np.float64)
        if np.any(w_arr < 0.0) or w_arr.sum() <= 0.0:
            raise ValueError(f"--weights must be non-negative with positive sum, got {weights}")
        w_arr = w_arr / w_arr.sum()

    if ckpts is None or len(ckpts) == 0:
        ckpt_specs = ["best"] * n_models
    elif len(ckpts) == 1:
        ckpt_specs = [ckpts[0]] * n_models
    elif len(ckpts) == n_models:
        ckpt_specs = list(ckpts)
    else:
        raise ValueError(f"--ckpts count ({len(ckpts)}) must be 1 or match --runs count ({n_models})")

    cfgs = [load_config(os.path.join(r, "config.yaml"), opts) for r in runs]
    if device is None:
        want = str(cfgs[0].get("device", "cuda"))
        device = torch.device(want if (want != "cuda" or torch.cuda.is_available()) else "cpu")

    # Build primary dataset + loader (batch_size=1 keeps VRAM minimal even for multi-model 4-view TTA)
    ds0 = build_dataset(cfgs[0], split)
    sig0 = _data_sig(cfgs[0])
    nw = int(cfgs[0].data.get("num_workers", 0))
    loader0 = DataLoader(
        ds0,
        batch_size=1,
        shuffle=False,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    models, amps, divs, gammas, extra_ds, ckpt_names = [], [], [], [], [], []
    in_ch0 = int(ds0[0]["data"].shape[0])
    for k, (rdir, cfg_k, ck_spec) in enumerate(zip(runs, cfgs, ckpt_specs)):
        if k == 0 or _data_sig(cfg_k) == sig0:
            ds_k, id_map_k = None, None
            in_ch_k = in_ch0
        else:
            ds_k = build_dataset(cfg_k, split)
            id_map_k = _build_id_index(ds_k)
            in_ch_k = int(ds_k[0]["data"].shape[0])
            if verbose:
                print(f"[ensemble] Member {k} ({os.path.basename(rdir)}) uses distinct preprocessing -> aligned by exact patient id.")
        extra_ds.append((ds_k, id_map_k))

        m_k = build_model(cfg_k, in_ch_k).to(device).eval()
        ck_name = ck_spec
        if ck_spec != "none":
            ck_path = {"best": os.path.join(rdir, "best.pt"), "last": os.path.join(rdir, "last.pt")}.get(ck_spec, ck_spec)
            _load_weights(m_k, load_checkpoint(ck_path))
            ck_name = os.path.splitext(os.path.basename(ck_path))[0]
            if verbose:
                print(f"[ensemble] Member {k} (w={w_arr[k]:.3f}): loaded {ck_path} ({cfg_k.model.name})")
        models.append(m_k)
        ckpt_names.append(ck_name)
        amps.append(_resolve_amp(amp, cfg_k, device))
        divs.append(float(cfg_k.data.get("dose_div_factor", 10.0)))
        mparams = (cfg_k.get("model", {}) or {}).get("params", {}) or {}
        gammas.append(float(((cfg_k.get("val", {}) or {}).get("uncertainty", {}) or {}).get("gamma", mparams.get("unc_gamma", 5.0))))

    views = _parse_tta_views(tta)
    div0 = divs[0]

    # Build metric list: always start with dose_score_official & dose_score, plus uncertainty & optional clinical DVH
    metric_names = ["dose_score_official", "dose_score"]
    for m in list(cfgs[0].val.get("metrics", [])):
        if m not in metric_names:
            metric_names.append(m)
    has_unc_member = any(bool((c.get("model", {}) or {}).get("params", {}).get("use_semicircle_unc", False)) for c in cfgs)
    if n_models >= 2 or has_unc_member:
        for m in UNC_METRICS:
            if m not in metric_names:
                metric_names.append(m)
    if clinical:
        for m in CLINICAL_METRICS:
            if m not in metric_names:
                metric_names.append(m)
    metric_fns = {n: METRICS.get(n) for n in metric_names}
    m_off_fn = METRICS.get("dose_score_official")
    m_leg_fn = METRICS.get("dose_score")

    do_sweep = bool(sweep and n_models == 2)
    sweep_ws = [round(0.1 * i, 1) for i in range(11)] if do_sweep else []
    sweep_off = {w: [] for w in sweep_ws}
    sweep_leg = {w: [] for w in sweep_ws}
    member_off = [[] for _ in range(n_models)]
    member_leg = [[] for _ in range(n_models)]

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    cases = []
    t0 = time.time()
    n_total = min(len(loader0), int(limit)) if limit is not None else len(loader0)

    for idx, batch0 in enumerate(loader0):
        if limit is not None and idx >= int(limit):
            break
        cid = str(batch0["id"][0])
        batch0_dev = to_device(batch0, device)

        preds_gy = []
        alea_var_gy2_sum = None
        alea_w_sum = 0.0

        for k in range(n_models):
            ds_k, id_map_k = extra_ds[k]
            if ds_k is None:
                b_in = batch0_dev
            else:
                if cid not in id_map_k:
                    raise KeyError(f"Case id '{cid}' present in run 0 split '{split}' but missing in run {k}!")
                b_in = to_device(_collate_single(ds_k[id_map_k[cid]]), device)

            out_k = _forward_with_tta(models[k], b_in, device, amps[k], views)
            pred_k_net = out_k["pred"].float()
            pred_k_gy = pred_k_net * divs[k]
            preds_gy.append(pred_k_gy)

            # Sanity-check individual member score during the same pass (zero extra forward!)
            p_k_in0 = pred_k_gy / div0
            member_off[k].append(float(m_off_fn(p_k_in0, batch0_dev, cfgs[0])[0].item()))
            member_leg[k].append(float(m_leg_fn(p_k_in0, batch0_dev, cfgs[0])[0].item()))

            # Accumulate aleatoric variance in Gy^2 (supports both direct Laplacian unc_sigma & Semicircle unc_map)
            if out_k.get("unc_sigma") is not None:
                sig_k = out_k["unc_sigma"].float().clamp_min(0.0) * divs[k]
                v_k = sig_k.square() * float(w_arr[k])
                alea_var_gy2_sum = v_k if alea_var_gy2_sum is None else (alea_var_gy2_sum + v_k)
                alea_w_sum += float(w_arr[k])
            elif out_k.get("unc_map") is not None:
                sig_k = calibrate_semicircle_std_gy(out_k["unc_map"], pred_k_net, gamma=gammas[k], div=divs[k])
                v_k = sig_k.square() * float(w_arr[k])
                alea_var_gy2_sum = v_k if alea_var_gy2_sum is None else (alea_var_gy2_sum + v_k)
                alea_w_sum += float(w_arr[k])
            del out_k, pred_k_net

        # Weighted mean prediction in physical Gy -> convert back to run-0 network units for METRICS
        pred_ens_gy = torch.zeros_like(preds_gy[0])
        for k in range(n_models):
            pred_ens_gy = pred_ens_gy + float(w_arr[k]) * preds_gy[k]
        pred_ens = pred_ens_gy / div0

        # Total physical dose std in Gy: sqrt(epistemic_var + mean_aleatoric_var)
        total_var_gy2 = None
        if n_models >= 2:
            epi_var = torch.zeros_like(pred_ens_gy)
            for k in range(n_models):
                epi_var = epi_var + float(w_arr[k]) * (preds_gy[k] - pred_ens_gy).square()
            total_var_gy2 = epi_var
        if alea_var_gy2_sum is not None and alea_w_sum > 0.0:
            alea_mean = alea_var_gy2_sum / alea_w_sum
            total_var_gy2 = alea_mean if total_var_gy2 is None else (total_var_gy2 + alea_mean)

        out_ens = {"pred": pred_ens}
        if total_var_gy2 is not None:
            out_ens["unc_std_gy"] = torch.sqrt(total_var_gy2.clamp_min(0.0))

        batch_eval = {**batch0_dev, "_out": out_ens}
        row = {"id": cid}
        for n, fn in metric_fns.items():
            row[n] = float(fn(pred_ens, batch_eval, cfgs[0]).detach().cpu()[0].item())
        cases.append(row)

        if do_sweep:
            for w0 in sweep_ws:
                p_sw = (w0 * preds_gy[0] + (1.0 - w0) * preds_gy[1]) / div0
                sweep_off[w0].append(float(m_off_fn(p_sw, batch0_dev, cfgs[0])[0].item()))
                sweep_leg[w0].append(float(m_leg_fn(p_sw, batch0_dev, cfgs[0])[0].item()))

        if save_dir:
            save_prediction(save_dir, cid, pred_ens[0, 0], batch0_dev, 0, cfgs[0])
            if "unc_std_gy" in out_ens:
                np.save(
                    os.path.join(save_dir, f"{cid}_unc.npy"),
                    out_ens["unc_std_gy"][0, 0].detach().float().cpu().numpy().astype(np.float16),
                )

        if verbose and ((idx + 1) % 25 == 0 or (idx + 1) == n_total):
            elapsed = time.time() - t0
            cur_off = float(np.mean([c["dose_score_official"] for c in cases]))
            print(f"[ensemble] {idx + 1:3d}/{n_total} | running dose_score_official={cur_off:.4f} Gy | {elapsed:.1f}s", flush=True)

    mean_metrics = {}
    if cases:
        for n in metric_names:
            arr = np.asarray([c[n] for c in cases], dtype=np.float64)
            fin = arr[np.isfinite(arr)]
            mean_metrics[n] = float(fin.mean()) if fin.size else float("nan")

    members_summary = []
    for k in range(n_models):
        members_summary.append(
            {
                "run": runs[k],
                "model": cfgs[k].model.name,
                "ckpt": ckpt_names[k],
                "weight": float(w_arr[k]),
                "dose_score_official": float(np.mean(member_off[k])) if member_off[k] else float("nan"),
                "dose_score": float(np.mean(member_leg[k])) if member_leg[k] else float("nan"),
            }
        )

    sweep_table = []
    if do_sweep:
        for w0 in sweep_ws:
            sweep_table.append(
                {
                    "w0": float(w0),
                    "w1": round(1.0 - float(w0), 1),
                    "dose_score_official": float(np.mean(sweep_off[w0])),
                    "dose_score": float(np.mean(sweep_leg[w0])),
                }
            )
        if verbose:
            best_sw = min(sweep_table, key=lambda r: r["dose_score_official"])
            print("\n=== 2-Model Weight Sweep (w0 * member0 + w1 * member1) ===")
            print(f"{'w0':>5s} {'w1':>5s} | {'dose_score_official':>19s} | {'dose_score':>10s}")
            for r in sweep_table:
                mark = "  <-- best" if r is best_sw else ""
                print(f"{r['w0']:5.1f} {r['w1']:5.1f} | {r['dose_score_official']:19.4f} | {r['dose_score']:10.4f}{mark}")

    summary = {
        "ensemble": True,
        "runs": list(runs),
        "models": [c.model.name for c in cfgs],
        "ckpts": ckpt_names,
        "weights": [float(w) for w in w_arr.tolist()],
        "split": split,
        "tta": str(tta),
        "n_cases": len(cases),
        **mean_metrics,
        "members": members_summary,
    }
    if sweep_table:
        summary["weight_sweep"] = sweep_table
    return {"summary": summary, "cases": cases}


def main():
    ap = argparse.ArgumentParser(description="Weighted multi-model ensemble evaluator for GDP-HMM runs.")
    ap.add_argument("--runs", nargs="+", required=True, help="Two or more run directories containing config.yaml & checkpoints")
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="Ensemble weights (auto-normalized; default equal)")
    ap.add_argument("--ckpts", nargs="*", default=None, help="Checkpoint spec: single value (e.g. best) or one per run")
    ap.add_argument("--split", default="valid", help="Dataset split: valid | test")
    ap.add_argument("--tta", default="none", help="Axial flip TTA mode: none | flip_w | flip_h | flip_hw2 | flip_hw")
    ap.add_argument("--amp", default="auto", help="AMP mode: auto | bf16 | fp16 | none")
    ap.add_argument("--clinical", action="store_true", help="Include Medical Physics clinical DVH plan-quality metrics")
    ap.add_argument("--sweep", action="store_true", help="For 2-model ensembles, also compute free 0.0..1.0 weight sweep")
    ap.add_argument("--save-preds", action="store_true", help="Export original-grid <id>_pred.npy & <id>_unc.npy (in Gy)")
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only the first N plans")
    ap.add_argument("--out", default=None, help="Output directory for metrics.csv and summary.json")
    ap.add_argument("--opts", nargs="*", default=[], help="Config overrides applied to every run (e.g. data.cache_dir=...)")
    args = ap.parse_args()

    tta_suffix = f"_{args.tta}" if str(args.tta).lower() not in ("none", "false", "") else ""
    if args.out:
        out_dir = args.out
    else:
        tag = "__".join(os.path.basename(os.path.normpath(r)) for r in args.runs)
        parent = os.path.dirname(os.path.normpath(args.runs[0])) or "runs"
        out_dir = os.path.join(parent, f"ens_{tag}_{args.split}{tta_suffix}")
    os.makedirs(out_dir, exist_ok=True)

    res = evaluate_ensemble(
        runs=args.runs,
        weights=args.weights,
        ckpts=args.ckpts,
        split=args.split,
        tta=args.tta,
        clinical=args.clinical,
        sweep=args.sweep,
        amp=args.amp,
        opts=args.opts,
        limit=args.limit,
        save_dir=os.path.join(out_dir, "preds") if args.save_preds else None,
        verbose=True,
    )

    pd.DataFrame(res["cases"]).to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(res["summary"], f, indent=2)
    print(f"\nSaved ensemble results -> {out_dir}")
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
