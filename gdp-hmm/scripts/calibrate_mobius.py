#!/usr/bin/env python
"""Mod 4 Deployment Utility: Few-shot Invertible Mobius Dose-Style / Pareto Calibration on a Frozen CBNO-3D Model.

Fits 1 global scalar ``delta_t`` (or per-OAR ``delta_t_m``) on ``--calib-n`` (e.g., 5-10) local hospital plans
WITHOUT modifying a single backbone weight, then evaluates Official Metric-1 MAE on the remaining held-out plans.

Guarantees exact zero-shift identity at ``delta_t = 0`` and exact invertibility ``M_{-a}(M_a(Psi)) == Psi``.

Example:
    python scripts/calibrate_mobius.py --run /kaggle/working/runs/fyp2_cbno3d_v2_s0 \
        --cache /kaggle/working/c128x128x208 --split valid --calib-n 10 --steps 80
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import build_dataset, build_loader
from src.engine.checkpoint import load_checkpoint
from src.losses.official_and_spectral import OfficialMetric1Loss
from src.metrics.dose_score import dose_score_official
from src.models import build_model
from src.models.cbno3d_v3 import MobiusDoseCalibrator
from src.utils.config import load_config
from src.utils.torch_utils import autocast_ctx, to_device
from test import load_weights


@torch.no_grad()
def _collect_preds(model, loader, device, amp, limit=None):
    model.eval()
    items = []
    for i, batch in enumerate(loader):
        if limit is not None and i >= int(limit):
            break
        b_dev = to_device(batch, device)
        with autocast_ctx(device, amp):
            out = model(b_dev)
        pred = out["pred"].float().cpu()
        items.append({
            "id": batch["id"][0],
            "pred": pred,
            "label": batch["label"].float().cpu(),
            "body": batch["body"].float().cpu(),
            "oar_idx": batch["oar_idx"].cpu() if "oar_idx" in batch else None,
        })
    return items


def main():
    ap = argparse.ArgumentParser(description="Few-shot Mobius dose-style calibration (Mod 4)")
    ap.add_argument("--run", required=True, help="Trained run dir containing config.yaml + best.pt")
    ap.add_argument("--ckpt", default="best", help="best | last | path")
    ap.add_argument("--cache", default=None, help="Override data.cache_dir")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--calib-n", type=int, default=10, help="Number of few-shot calibration plans (default: 10)")
    ap.add_argument("--per-oar", action="store_true", help="Fit per-OAR delta_t_m in addition to global scalar delta_t")
    ap.add_argument("--gamma", type=float, default=5.0)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    opts = [f"data.cache_dir={args.cache}"] if args.cache else []
    cfg = load_config(os.path.join(args.run, "config.yaml"), opts)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_dataset(cfg, args.split)
    loader = build_loader(cfg, args.split, ds)
    model = build_model(cfg, int(ds[0]["data"].shape[0])).to(device)
    ckpt_path = {"best": os.path.join(args.run, "best.pt"), "last": os.path.join(args.run, "last.pt")}.get(args.ckpt, args.ckpt)
    load_weights(model, load_checkpoint(ckpt_path))

    items = _collect_preds(model, loader, device, amp=cfg.train.get("amp", "none"), limit=args.limit)
    if len(items) <= args.calib_n:
        raise ValueError(f"Need more than calib_n={args.calib_n} plans, got {len(items)}")

    calib_items = items[: args.calib_n]
    eval_items = items[args.calib_n :]
    calibrator = MobiusDoseCalibrator(gamma=args.gamma, n_structures=30 if args.per_oar else 0).to(device)
    loss_fn = OfficialMetric1Loss(threshold=0.5).to(device)
    opt = torch.optim.Adam(calibrator.parameters(), lr=args.lr)

    for _ in range(args.steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for it in calib_items:
            p = it["pred"].to(device)
            y = it["label"].to(device)
            b = it["body"].to(device)
            s = it["oar_idx"].to(device) if (args.per_oar and it["oar_idx"] is not None) else None
            p_cal = calibrator(p, struct_idx=s) * (b > 0.5).float()
            tot = tot + loss_fn(p_cal, y, {"body": b})
        (tot / len(calib_items)).backward()
        opt.step()

    def _eval(subset):
        raw_s, cal_s = [], []
        with torch.no_grad():
            for it in subset:
                p = it["pred"].to(device)
                y = it["label"].to(device)
                b = it["body"].to(device)
                s = it["oar_idx"].to(device) if (args.per_oar and it["oar_idx"] is not None) else None
                p_cal = calibrator(p, struct_idx=s) * (b > 0.5).float()
                raw_s.append(float(dose_score_official(p, {"label": y, "body": b}, cfg).item()))
                cal_s.append(float(dose_score_official(p_cal, {"label": y, "body": b}, cfg).item()))
        return float(np.mean(raw_s)), float(np.mean(cal_s))

    cal_before, cal_after = _eval(calib_items)
    ev_before, ev_after = _eval(eval_items)
    summary = {
        "calib_n": len(calib_items),
        "eval_n": len(eval_items),
        "per_oar": bool(args.per_oar),
        "delta_t_global": float(calibrator.delta_t.item()),
        "calib_official_before_gy": round(cal_before, 4),
        "calib_official_after_gy": round(cal_after, 4),
        "eval_official_before_gy": round(ev_before, 4),
        "eval_official_after_gy": round(ev_after, 4),
        "eval_delta_gy": round(ev_after - ev_before, 4),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
