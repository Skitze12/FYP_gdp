"""Train any registered model.

  python train.py configs/experiments/unet3d_l1.yaml
  python train.py configs/experiments/unet3d_l1.yaml --resume            # continue from runs/<exp>/last.pt
  python train.py configs/experiments/unet3d_l1.yaml --resume path/to/last.pt
  python train.py configs/experiments/unet3d_l1.yaml --opts train.lr=3e-4 model.params.base_channels=24
  python train.py configs/experiments/unet3d_l1.yaml --debug             # 4 patients, 2 epochs, 2 batches
"""
import argparse
import os

from src.engine.checkpoint import find_resume
from src.engine.trainer import Trainer
from src.utils.config import load_config

DEBUG_OPTS = ["data.debug_n=4", "train.epochs=2", "train.limit_batches=2", "val.limit_batches=2", "data.num_workers=0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--resume", nargs="?", const="auto", default=None, help="'auto' (default when given without value) or a checkpoint path")
    ap.add_argument("--opts", nargs="*", default=[], help="overrides: key.sub=value ...")
    ap.add_argument("--exp-name", default=None)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--force", action="store_true", help="start fresh even if the run dir already has a last.pt")
    args = ap.parse_args()

    opts = (DEBUG_OPTS if args.debug else []) + list(args.opts)
    cfg = load_config(args.config, opts)
    name = args.exp_name or cfg.get("exp_name") or os.path.splitext(os.path.basename(args.config))[0]
    if args.debug:
        name += "_debug"
    cfg.exp_name = name
    run_dir = os.path.join(cfg.get("output_root", "runs"), name)

    ckpt = find_resume(run_dir, args.resume)
    if ckpt is None and os.path.isfile(os.path.join(run_dir, "last.pt")) and not args.force:
        raise SystemExit(f"{run_dir}/last.pt exists. Use --resume to continue, --force to overwrite, or another --exp-name.")

    Trainer(cfg, run_dir, resume=ckpt).fit()


if __name__ == "__main__":
    main()
