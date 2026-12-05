#!/usr/bin/env python
"""Kaggle 1x/2x T4 training launcher for FYP-2 GDP-HMM experiments (CBNO-3D, HCF-UNet3D, HCF-MedNeXt3D, baseline1).

Supports:
  - Automatic GPU detection (fp16 on Turing T4, bf16 on Ampere+)
  - Resuming cleanly across Kaggle 12-hour sessions (auto-detects existing last.pt or --resume-from)
  - Running TWO independent arms in parallel across Kaggle's 2x T4 GPUs (cuda:0 and cuda:1)!

Examples inside a Kaggle notebook cell:
    # Single-GPU smoke check (40 plans, 1 epoch, ~30s)
    !python scripts/kaggle_run.py --cache /kaggle/input/gdp-hmm-cache-128 \
        --exp cbno3d_smoke:configs/experiments/fyp2/cbno3d_128_kaggle_t4.yaml \
        --smoke

    # Dual-T4 parallel training (runs CBNO-3D on GPU 0 and baseline1 on GPU 1 simultaneously!)
    !python scripts/kaggle_run.py --cache /kaggle/input/gdp-hmm-cache-128 \
        --out /kaggle/working/runs --max-epochs 10 --seed 0 \
        --exp fyp2_cbno3d_s0:configs/experiments/fyp2/cbno3d_128_kaggle_t4.yaml \
        --exp fyp2_baseline1_s0:configs/experiments/fyp2/baseline1.yaml
"""
import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def detect_amp():
    if not torch.cuda.is_available():
        return "none"
    major, _ = torch.cuda.get_device_capability(0)
    return "bf16" if (major >= 8 and torch.cuda.is_bf16_supported()) else "fp16"


def _stream_prefixed(pipe, prefix):
    try:
        for line in iter(pipe.readline, ""):
            if not line:
                break
            sys.stdout.write(f"{prefix} {line}")
            sys.stdout.flush()
    finally:
        pipe.close()


def build_cmd(exp_name, cfg_path, args, amp_mode, ddp_world=1):
    run_dir = Path(args.out) / exp_name
    if ddp_world > 1:
        launcher = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", f"--nproc_per_node={ddp_world}",
            str(ROOT / "train.py"),
        ]
        accum = max(1, 2 // ddp_world)  # 2x T4 * bs=1 * accum=1 => exact effective batch size 2!
    else:
        launcher = [sys.executable, str(ROOT / "train.py")]
        accum = 2
    cmd = launcher + [
        str(cfg_path),
        "--exp-name", exp_name,
        "--opts",
        f"output_root={args.out}",
        f"seed={args.seed}",
        f"data.cache_dir={args.cache}",
        f"data.num_workers={args.workers}",
        f"train.amp={amp_mode}",
        "train.batch_size=1",
        f"train.accum_steps={accum}",
    ]
    if args.epochs is not None:
        cmd.append(f"train.epochs={args.epochs}")
    if args.max_epochs is not None:
        cmd.append(f"train.max_epochs_this_run={args.max_epochs}")
    if args.smoke:
        cmd += ["data.debug_n=40", "train.epochs=1", "train.limit_batches=10"]
    for extra in args.extra_opts:
        cmd.append(extra)

    # Auto-resume from existing checkpoint in output_root or --resume-root
    ckpt = run_dir / "last.pt"
    if not ckpt.exists() and args.resume_root:
        alt = Path(args.resume_root) / exp_name / "last.pt"
        if alt.exists():
            ckpt = alt
    if ckpt.exists() and not args.smoke:
        cmd += ["--resume", str(ckpt)]
    return cmd


def main():
    p = argparse.ArgumentParser(description="Kaggle 1x/2x T4 launcher for FYP-2 GDP-HMM runs")
    p.add_argument("--cache", required=True, help="Path to cached dataset (e.g. /kaggle/input/gdp-hmm-cache-128)")
    p.add_argument("--out", default="/kaggle/working/runs", help="Output runs directory")
    p.add_argument("--resume-root", default=None, help="Optional previous Kaggle dataset dir holding <exp>/last.pt")
    p.add_argument("--exp", action="append", required=True, help="exp_name:config_path (pass up to 2 for parallel 2x T4)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None, help="Override total train.epochs")
    p.add_argument("--max-epochs", type=int, default=10, help="Epochs to run this Kaggle session (default: 10)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--amp", default="auto", choices=("auto", "fp16", "bf16", "none"))
    p.add_argument("--ddp", action="store_true", help="Train a single --exp across ALL detected GPUs via DDP (2x faster!)")
    p.add_argument("--smoke", action="store_true", help="40-plan 10-batch 1-epoch preflight check")
    p.add_argument("--extra-opts", nargs="*", default=[], help="Extra key=val overrides")
    args = p.parse_args()

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    amp_mode = detect_amp() if args.amp == "auto" else args.amp
    print(f"[kaggle_run] GPUs detected: {n_gpus} | AMP: {amp_mode} | DDP: {args.ddp} | Cache: {args.cache}")
    for i in range(n_gpus):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")

    jobs = []
    for spec in args.exp:
        if ":" not in spec:
            raise ValueError(f"--exp must be 'exp_name:config_path', got '{spec}'")
        name, cfg = spec.split(":", 1)
        jobs.append((name, cfg))

    os.makedirs(args.out, exist_ok=True)
    if args.ddp and n_gpus >= 2:
        for name, cfg in jobs:
            cmd = build_cmd(name, cfg, args, amp_mode, ddp_world=n_gpus)
            print(f"[kaggle_run] Launching DDP ({n_gpus} GPUs): $ {' '.join(cmd)}")
            rc = subprocess.call(cmd, cwd=ROOT)
            if rc != 0:
                sys.exit(rc)
    elif len(jobs) > 1 and n_gpus >= len(jobs):
        print(f"[kaggle_run] Launching {len(jobs)} jobs in PARALLEL across {n_gpus} GPUs...")
        procs = []
        threads = []
        for idx, (name, cfg) in enumerate(jobs):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(idx)
            env["PYTHONUNBUFFERED"] = "1"
            cmd = build_cmd(name, cfg, args, amp_mode)
            print(f"  [GPU {idx}] $ {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            t = threading.Thread(target=_stream_prefixed, args=(proc.stdout, f"[GPU{idx}|{name}]"), daemon=True)
            t.start()
            procs.append((name, proc))
            threads.append(t)
        codes = {name: proc.wait() for name, proc in procs}
        for t in threads:
            t.join(timeout=2.0)
        print("[kaggle_run] Parallel exit codes:", codes)
        if any(c != 0 for c in codes.values()):
            sys.exit(1)
    else:
        for name, cfg in jobs:
            cmd = build_cmd(name, cfg, args, amp_mode)
            print(f"  $ {' '.join(cmd)}")
            rc = subprocess.call(cmd, cwd=ROOT)
            if rc != 0:
                sys.exit(rc)


if __name__ == "__main__":
    main()
