#!/usr/bin/env python
"""10-second CUDA speed & VRAM micro-profiler for CBNO-3D on Kaggle T4 (128x128x208, fp16)."""
import argparse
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


def bench(checkpoint_mode: str, c_scat: int, c_fine: int, n_born: int, n_fine: int, iters: int = 3):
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
        use_checkpoint=(checkpoint_mode != "none"),
        checkpoint_mode=checkpoint_mode,
    ).to(dev)
    fft_loss = ComplexFFTLoss().to(dev)
    m1_loss = OfficialMetric1Loss().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" else None

    # Warmup (lets cuDNN benchmark pick fastest kernels)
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

    # Timed full train steps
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

    # Stage breakdown (1 step)
    opt.zero_grad(set_to_none=True)
    parts = {}
    with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
        conv_dtype = _active_amp_dtype(dev.type)
        sync(); t0 = time.perf_counter()
        x_pad, orig = pad_to_multiple(x, 32)
        (vr_f, vi_f), (vr_s, vi_s) = m.potential_enc(x_pad)
        s_fine, s_scat = m.source_enc(x_pad)
        sync(); parts["1_enc_fwd"] = time.perf_counter() - t0

        with torch.autocast(dev.type, enabled=False):
            t0 = time.perf_counter()
            phi_src = m.init_prop(s_scat, cond)
            sync(); parts["2_init_prop"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            phi = phi_src
            for idx, layer in enumerate(m.born_layers):
                phi = m._run_born(idx, layer, phi, vr_s, vi_s, phi_src, cond, conv_dtype)
            sync(); parts["3_born_fwd"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            eps_out = (torch.nn.functional.softplus(m.log_eps_out) + 0.1).view(1, -1, 1, 1, 1)
            psi_scat = _inverse_preconditioner(phi, vr_s, vi_s, eps_out)
            lr_s, li_s = _complex_conv_pair(m.lift_r, m.lift_i, psi_scat.real, psi_scat.imag, conv_dtype=conv_dtype)
            up_ri = torch.nn.functional.interpolate(
                torch.cat([lr_s, li_s], dim=0), size=x_pad.shape[-3:], mode="trilinear", align_corners=False
            )
            lr, li = up_ri.chunk(2, dim=0)
            psi_fine = torch.complex(lr + s_fine.real, li + s_fine.imag)
            sync(); parts["4_lift_fwd"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            for step in m.fine_steps:
                psi_fine = m._run_fine(step, psi_fine, vr_f, vi_f, conv_dtype)
            sync(); parts["5_fine_fwd"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            pred = crop_to(m.readout(psi_fine, conv_dtype=conv_dtype), orig)
            sync(); parts["6_readout_fwd"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    loss = m1_loss(pred, tgt, {"body": body}) + 0.15 * fft_loss(pred, tgt, {"body": body})
    sync(); parts["7_loss_fwd"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    loss.backward()
    sync(); parts["8_backward"] = time.perf_counter() - t0

    avg_s = sum(times) / len(times)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
    est_min = avg_s * 2727 / 60.0
    print(f"\n=== checkpoint_mode={checkpoint_mode} (c_scat={c_scat}, c_fine={c_fine}, born={n_born}, fine={n_fine}) ===")
    print(f"Step time: {avg_s:.3f} s/batch  |  Est. 1 epoch (2727 batches): {est_min:.1f} min  |  Peak VRAM: {peak_gb:.2f} GB")
    tot = sum(parts.values())
    for k, v in parts.items():
        print(f"  {k:14s}: {v*1000:7.1f} ms ({100*v/tot:5.1f}%)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["fine", "half", "all"])
    p.add_argument("--c-scat", type=int, default=32)
    p.add_argument("--c-fine", type=int, default=8)
    p.add_argument("--n-born", type=int, default=6)
    p.add_argument("--n-fine", type=int, default=2)
    args = p.parse_args()
    for mode in args.modes:
        try:
            bench(mode, args.c_scat, args.c_fine, args.n_born, args.n_fine)
        except torch.OutOfMemoryError as e:
            print(f"\n=== checkpoint_mode={mode} === OOM: {e}")


if __name__ == "__main__":
    main()
