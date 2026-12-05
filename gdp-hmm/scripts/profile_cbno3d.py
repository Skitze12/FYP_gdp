#!/usr/bin/env python
"""15-second CUDA speed & VRAM micro-profiler for CBNO-3D on Kaggle T4 (128x128x208, fp16).

Runs each checkpoint_mode in an isolated subprocess so an OOM in one mode never leaks GPU VRAM into the next.
Also prints a sub-layer forward+backward breakdown (FFT vs DWConv3d vs FFN vs ComplexFFTLoss).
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
from src.models.cbno3d import CBNO3D, _active_amp_dtype, _complex_conv_pair, _inverse_preconditioner
from src.models._utils import crop_to, pad_to_multiple


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_single(mode: str, c_scat: int, c_fine: int, n_born: int, n_fine: int, iters: int = 3):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    x = torch.randn((1, 10, 128, 128, 208), device=dev)
    cond = torch.tensor([[1.0, 1.0, 0.0]], device=dev)
    body = torch.ones((1, 1, 128, 128, 208), device=dev)
    tgt = torch.rand((1, 1, 128, 128, 208), device=dev) * 5.0

    m = CBNO3D(
        in_channels=10,
        c_scat=c_scat,
        c_fine=c_fine,
        n_born_layers=n_born,
        n_fine_steps=n_fine,
        groups=1,
        use_checkpoint=(mode != "none"),
        checkpoint_mode=mode,
    ).to(dev)
    fft_loss = ComplexFFTLoss().to(dev)
    m1_loss = OfficialMetric1Loss().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" else None

    # Warmup (cuDNN benchmark)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            out = m({"data": x, "cond": cond})
        loss = m1_loss(out["pred"], tgt, {"body": body}) + 0.15 * fft_loss(out["pred"], tgt, {"body": body})
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
    sync()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    times = []
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        sync()
        t0 = time.perf_counter()
        with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            out = m({"data": x, "cond": cond})
        loss = m1_loss(out["pred"], tgt, {"body": body}) + 0.15 * fft_loss(out["pred"], tgt, {"body": body})
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        sync()
        times.append(time.perf_counter() - t0)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
    avg_s = sum(times) / len(times)
    est_min = avg_s * 2727 / 60.0
    print(f"\n=== checkpoint_mode={mode} (c_scat={c_scat}, c_fine={c_fine}, born={n_born}, fine={n_fine}) ===")
    print(f"Step time: {avg_s:.3f} s/batch  |  Est. 1 epoch (2727): {est_min:.1f} min  |  Peak VRAM: {peak_gb:.2f} GB")

    # Isolated sub-op fwd+bwd micro-benchmark on 1 Born layer + 1 Fine step + FFT loss
    if mode == "all":
        print("\n--- Sub-op Forward+Backward Timing (fp16 AMP, isolated) ---")
        conv_dtype = torch.float16 if dev.type == "cuda" else None

        def _time_op(label, fn):
            fn()
            sync()
            t0 = time.perf_counter()
            for _ in range(3):
                fn()
            sync()
            ms = (time.perf_counter() - t0) * 1000.0 / 3.0
            print(f"  {label:30s}: {ms:7.1f} ms")

        zr_s = torch.randn((1, c_scat, 64, 64, 112), device=dev, requires_grad=True)
        zi_s = torch.randn((1, c_scat, 64, 64, 112), device=dev, requires_grad=True)
        zr_f = torch.randn((1, c_fine, 128, 128, 224), device=dev, requires_grad=True)
        zi_f = torch.randn((1, c_fine, 128, 128, 224), device=dev, requires_grad=True)
        layer0 = m.born_layers[0]
        fine0 = m.fine_steps[0]

        def _op_prop():
            m.zero_grad(set_to_none=True)
            y = layer0.propagator(torch.complex(zr_s, zi_s), cond)
            y.real.sum().backward()

        def _op_born_dw():
            m.zero_grad(set_to_none=True)
            yr, yi = layer0.local_dw.forward_ri(zr_s, zi_s, conv_dtype=conv_dtype)
            (yr.sum() + yi.sum()).backward()

        def _op_born_ffn():
            m.zero_grad(set_to_none=True)
            yr, yi = layer0.ffn.forward_ri(zr_s, zi_s, conv_dtype=conv_dtype)
            (yr.sum() + yi.sum()).backward()

        def _op_fine_dw():
            m.zero_grad(set_to_none=True)
            yr, yi = fine0.dw.forward_ri(zr_f, zi_f, conv_dtype=conv_dtype)
            (yr.sum() + yi.sum()).backward()

        def _op_fine_ffn():
            m.zero_grad(set_to_none=True)
            yr, yi = fine0.ffn.forward_ri(zr_f, zi_f, conv_dtype=conv_dtype)
            (yr.sum() + yi.sum()).backward()

        def _op_fftloss():
            p = torch.randn((1, 1, 128, 128, 208), device=dev, requires_grad=True)
            l = fft_loss(p, tgt, {"body": body})
            l.backward()

        _time_op("1x Born Propagator (FFT+sym)", _op_prop)
        _time_op("1x Born ComplexDWConv3d (/2)", _op_born_dw)
        _time_op("1x Born ComplexFFN3d (/2)", _op_born_ffn)
        _time_op("1x Fine ComplexDWConv3d (/1)", _op_fine_dw)
        _time_op("1x Fine ComplexFFN3d (/1)", _op_fine_ffn)
        _time_op("1x ComplexFFTLoss (128x128x208)", _op_fftloss)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["all", "half", "fine"])
    p.add_argument("--single-mode", default=None)
    p.add_argument("--c-scat", type=int, default=32)
    p.add_argument("--c-fine", type=int, default=8)
    p.add_argument("--n-born", type=int, default=6)
    p.add_argument("--n-fine", type=int, default=2)
    args = p.parse_args()

    if args.single_mode is not None:
        try:
            _bench_single(args.single_mode, args.c_scat, args.c_fine, args.n_born, args.n_fine)
        except torch.OutOfMemoryError as e:
            print(f"\n=== checkpoint_mode={args.single_mode} === OOM: {e}")
        return

    for mode in args.modes:
        cmd = [
            sys.executable, __file__,
            "--single-mode", mode,
            "--c-scat", str(args.c_scat),
            "--c-fine", str(args.c_fine),
            "--n-born", str(args.n_born),
            "--n-fine", str(args.n_fine),
        ]
        subprocess.call(cmd)


if __name__ == "__main__":
    main()
