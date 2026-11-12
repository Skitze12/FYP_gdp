#!/usr/bin/env bash
# Train + evaluate several experiment configs one after another (safe to re-run: resumes unfinished runs).
#   scripts/run_ablation.sh configs/experiments/unet3d_l1.yaml configs/experiments/abl_*.yaml
set -euo pipefail
for cfg in "$@"; do
  name="$(basename "${cfg%.yaml}")"
  python train.py "$cfg" --resume
  python test.py --run "runs/$name" --ckpt best
done
python scripts/collect_results.py
