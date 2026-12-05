#!/usr/bin/env python
"""15-second CUDA speed & VRAM micro-profiler for CBNO-3D v1 and CBNO-3D v2 on Kaggle T4 (128x128x208, fp16).

Runs each checkpoint_mode in an isolated subprocess so an OOM in one mode never leaks GPU VRAM into the next.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.losses.official_and_spectral import ComplexFFTLoss, OfficialMetric1Loss
from src.models.cbno3d import CBNO3D
from src.models.cbno3d_v2 import CBNO3Dv2
from src.utils.torch_utils import count_params


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _build(model_name: str, mode: str, args):
    if model_name == "cbno3d_v2":
        return CBNO3Dv2(
            in_channels=10,
            c_global=args.c_global,
            c_mid=args.c_mid,
            c_fine=args.c_fine,
            n_global_layers=args.n_global,
            n_mid_layers=args.n_mid,
            n_fine_steps=args.n_fine_v2,
            groups_global=2,
            groups_mid=1,
            groups_fine=1,
            use_channel_mix=True,
            use_coherent_primary=True,
            checkpoint_mode=mode,
        )
    return CBNO3D(
        in_channels=10,
        c_scat=args.c_scat,
        c_fine=args.c_fine,
        n_born_layers=args.n_born,
        n_fine_steps=args.n_fine,
        groups=1,
        use_checkpoint=(mode != "none"),
        checkpoint_mode=mode,
    )


def _bench_single(model_name: str, mode: str, args, iters: int = 3):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    bs = int(args.bs)
    x = torch.randn((bs, 10, 128, 128, 208), device=dev)
    cond = torch.tensor([[1.0, 1.0, 0.0]] * bs, device=dev)
    body = torch.ones((bs, 1, 128, 128, 208), device=dev)
    tgt = torch.rand((bs, 1, 128, 128, 208), device=dev) * 5.0

    m = _build(model_name, mode, args).to(dev)
    n_params = count_params(m) / 1e6
    fft_loss = ComplexFFTLoss().to(dev)
    m1_loss = OfficialMetric1Loss().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4)
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" else None

    def _step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            out = m({"data": x, "cond": cond})
        loss = m1_loss(out["pred"], tgt, {"body": body}) + 0.15 * fft_loss(out["pred"], tgt, {"body": body})
        if "pred_mid" in out:
            loss = loss + 0.20 * m1_loss(out["pred_mid"], tgt, {"body": body})
        if "pred_global" in out:
            loss = loss + 0.10 * m1_loss(out["pred_global"], tgt, {"body": body})
        if "pred_scat" in out:
            loss = loss + 0.25 * m1_loss(out["pred_scat"], tgt, {"body": body})
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

    # Warmup (cuDNN benchmark + one-time Triton compile)
    for _ in range(2):
        _step()
    sync()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    times = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        _step()
        sync()
        times.append(time.perf_counter() - t0)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
    avg_s = sum(times) / len(times)
    per_plan_s = avg_s / bs
    est_1gpu = per_plan_s * 2727 / 60.0
    est_2gpu = est_1gpu * 0.54  # ~1.85x scaling with 2x T4 DDP
    print(f"\n=== {model_name} ({n_params:.2f}M) | bs={bs} | checkpoint_mode={mode} ===")
    print(
        f"Step: {avg_s:.3f} s/step ({per_plan_s:.3f} s/plan)  |  1x T4: ~{est_1gpu:.1f} min/ep  |  "
        f"2x T4 DDP: ~{est_2gpu:.1f} min/ep  |  Peak VRAM: {peak_gb:.2f} GB"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cbno3d_v2", choices=("cbno3d", "cbno3d_v2"))
    p.add_argument("--modes", nargs="+", default=None)
    p.add_argument("--single-mode", default=None)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--c-global", type=int, default=64)
    p.add_argument("--c-mid", type=int, default=24)
    p.add_argument("--c-scat", type=int, default=32)
    p.add_argument("--c-fine", type=int, default=8)
    p.add_argument("--n-global", type=int, default=4)
    p.add_argument("--n-mid", type=int, default=2)
    p.add_argument("--n-fine-v2", type=int, default=1)
    p.add_argument("--n-born", type=int, default=6)
    p.add_argument("--n-fine", type=int, default=2)
    args = p.parse_args()

    if args.single_mode is not None:
        try:
            _bench_single(args.model, args.single_mode, args)
        except torch.OutOfMemoryError as e:
            print(f"\n=== {args.model} | bs={args.bs} | checkpoint_mode={args.single_mode} === OOM: {e}")
        return

    modes = args.modes or (["fine", "mid", "none"] if args.model == "cbno3d_v2" else ["all", "half", "fine"])
    for mode in modes:
        cmd = [
            sys.executable, __file__,
            "--model", args.model,
            "--single-mode", mode,
            "--bs", str(args.bs),
            "--c-global", str(args.c_global),
            "--c-mid", str(args.c_mid),
            "--c-scat", str(args.c_scat),
            "--c-fine", str(args.c_fine),
            "--n-global", str(args.n_global),
            "--n-mid", str(args.n_mid),
            "--n-fine-v2", str(args.n_fine_v2),
            "--n-born", str(args.n_born),
            "--n-fine", str(args.n_fine),
        ]
        subprocess.call(cmd)


if __name__ == "__main__":
    main()
