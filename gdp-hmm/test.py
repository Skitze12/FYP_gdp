"""Evaluate any trained run - or any third-party adapter - with the same data pipeline and metrics.

  python test.py --run runs/unet3d_l1                     # best.pt, split 'valid'
  python test.py --run runs/unet3d_l1 --ckpt last --split valid --save-preds
  python test.py --config configs/experiments/eval_top1.yaml --ckpt none   # adapter loads its own weights
"""
import argparse
import json
import os

import pandas as pd
import torch

from src.data import build_dataset, build_loader
from src.engine.checkpoint import load_checkpoint
from src.engine.evaluator import evaluate
from src.models import build_model
from src.utils.config import load_config


def load_weights(model, ck):
    """Accepts our checkpoints ({'model': ...}) and raw state_dicts such as the organizers' last_model.pth
    (tries the full wrapper, then the wrapped network, then a network nested inside the wrapper)."""
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    inner = getattr(model, "net", None)
    for target in (model, inner, getattr(inner, "net", None)):
        if target is None:
            continue
        try:
            target.load_state_dict(sd)
            return
        except RuntimeError:
            continue
    raise RuntimeError("checkpoint does not match the model (tried wrapper, net and net.net)")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="run dir produced by train.py (uses its config.yaml)")
    g.add_argument("--config", help="a config file (for adapters / models without a run dir)")
    ap.add_argument("--ckpt", default="best", help="best | last | none | path")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N batches")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tta", default=None, help="axial flip TTA mode: none | flip_w | flip_h | flip_hw2 | flip_hw")
    ap.add_argument(
        "--clinical",
        action="store_true",
        help="append Medical Physics clinical plan-quality metrics (delta_hi, delta_ci100, delta_ci50, delta_d003cc_gy, delta_ptv_d95_pct)",
    )
    args = ap.parse_args()

    if args.run:
        cfg, run_dir = load_config(os.path.join(args.run, "config.yaml"), args.opts), args.run
    else:
        cfg = load_config(args.config, args.opts)
        name = cfg.get("exp_name") or os.path.splitext(os.path.basename(args.config))[0]
        run_dir = os.path.join(cfg.get("output_root", "runs"), name)

    want = str(cfg.get("device", "cuda"))
    device = torch.device(want if (want != "cuda" or torch.cuda.is_available()) else "cpu")

    ds = build_dataset(cfg, args.split)
    loader = build_loader(cfg, args.split, ds)
    model = build_model(cfg, int(ds[0]["data"].shape[0])).to(device)

    ck_name = args.ckpt
    if args.ckpt != "none":
        path = {"best": os.path.join(run_dir, "best.pt"), "last": os.path.join(run_dir, "last.pt")}.get(args.ckpt, args.ckpt)
        load_weights(model, load_checkpoint(path))
        ck_name = os.path.splitext(os.path.basename(path))[0]
        print(f"loaded {path}")

    tta_mode = args.tta if args.tta is not None else (cfg.get("val", {}) or {}).get("tta", "none")
    suffix = f"_{tta_mode}" if str(tta_mode).lower() not in ("none", "false", "") else ""
    out_dir = args.out or os.path.join(run_dir, f"eval_{args.split}_{ck_name}{suffix}")
    os.makedirs(out_dir, exist_ok=True)
    metrics = list(cfg.val.get("metrics", [cfg.val.get("metric", "dose_score")]))
    if args.clinical:
        for m in ("delta_hi", "delta_ci100", "delta_ci50", "delta_d003cc_gy", "delta_ptv_d95_pct"):
            if m not in metrics:
                metrics.append(m)
    res = evaluate(
        model,
        loader,
        cfg,
        device,
        metrics,
        amp=cfg.train.get("amp", "none"),
        limit_batches=args.limit,
        save_dir=os.path.join(out_dir, "preds") if args.save_preds else None,
        tta=tta_mode,
    )

    pd.DataFrame(res["cases"]).to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    summary = {"model": cfg.model.name, "run": run_dir, "ckpt": ck_name, "split": args.split,
               "tta": str(tta_mode), "n_cases": len(res["cases"]), **res["mean"]}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
