#!/usr/bin/env python
"""10-second Tesla T4 diagnostic: finds exact ms of forward vs backward for every CBNO-3D stage & 1x1x1 kernel."""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.losses.official_and_spectral import ComplexFFTLoss, OfficialMetric1Loss
from src.models.cbno3d import CBNO3D, _active_amp_dtype, _complex_pointwise_pair
from src.models._utils import crop_to, pad_to_multiple


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timeit(fn, iters=5):
    fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main():
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")

    # 1. Benchmark 1x1x1 projection methods (forward vs backward) on Fine (C=8->16, N=3.67M) & Born (C=32->64, N=458k)
    print("\n=== 1. Pointwise 1x1x1 Linear Forward vs Backward (fp16) ===")
    for name, B, Cin, Cout, D, H, W in [
        ("Born (/2)", 2, 32, 64, 64, 64, 112),
        ("Fine (/1)", 2, 8, 16, 128, 128, 224),
    ]:
        N = D * H * W
        print(f"\n  [{name}: B={B}, {Cin}->{Cout}, N={N:,}]")
        x5 = torch.randn((B, Cin, D, H, W), device=dev, dtype=torch.float16, requires_grad=True)
        w5 = torch.randn((Cout, Cin, 1, 1, 1), device=dev, dtype=torch.float16, requires_grad=True)
        x3 = x5.detach().reshape(B, Cin, N).requires_grad_(True)
        w2 = w5.detach().reshape(Cout, Cin).requires_grad_(True)
        w3 = w5.detach().reshape(Cout, Cin, 1).requires_grad_(True)
        x_t = torch.randn((B * N, Cin), device=dev, dtype=torch.float16, requires_grad=True)
        gy5 = torch.randn((B, Cout, D, H, W), device=dev, dtype=torch.float16)
        gy3 = gy5.reshape(B, Cout, N)
        gy_t = torch.randn((B * N, Cout), device=dev, dtype=torch.float16)

        for label, fn_f, fn_fb in [
            ("F.conv3d(fp16)",
             lambda: F.conv3d(x5, w5),
             lambda: (x5.grad is not None and x5.grad.zero_(), w5.grad is not None and w5.grad.zero_(), F.conv3d(x5, w5).backward(gy5))),
            ("F.conv1d(fp16)",
             lambda: F.conv1d(x3, w3),
             lambda: (x3.grad is not None and x3.grad.zero_(), w3.grad is not None and w3.grad.zero_(), F.conv1d(x3, w3).backward(gy3))),
            ("matmul(W, x3)",
             lambda: torch.matmul(w2, x3),
             lambda: (x3.grad is not None and x3.grad.zero_(), w2.grad is not None and w2.grad.zero_(), torch.matmul(w2, x3).backward(gy3))),
            ("F.linear(x_t, W) [N,C]",
             lambda: F.linear(x_t, w2),
             lambda: (x_t.grad is not None and x_t.grad.zero_(), w2.grad is not None and w2.grad.zero_(), F.linear(x_t, w2).backward(gy_t))),
        ]:
            tf = timeit(fn_f, iters=5)
            tfb = timeit(fn_fb, iters=5)
            print(f"    {label:24s}: fwd={tf:6.1f} ms | bwd={tfb - tf:6.1f} ms | total={tfb:6.1f} ms")

    # 2. Break down ComplexFFN3d forward vs backward on Fine (/1) and Born (/2)
    print("\n=== 2. ComplexFFN3d Sub-op Breakdown (fwd vs bwd, fp16) ===")
    m = CBNO3D(in_channels=10, c_scat=32, c_fine=8, n_born_layers=6, n_fine_steps=2, groups=1, checkpoint_mode="all").to(dev)
    for label, ffn, shape in [
        ("Born FFN (/2, C=32)", m.born_layers[0].ffn, (1, 32, 64, 64, 112)),
        ("Fine FFN (/1, C=8) ", m.fine_steps[0].ffn, (1, 8, 128, 128, 224)),
    ]:
        zr = torch.randn(shape, device=dev, requires_grad=True)
        zi = torch.randn(shape, device=dev, requires_grad=True)
        print(f"\n  [{label}]")

        def _norm(bwd=False):
            m.zero_grad(set_to_none=True); zr.grad = zi.grad = None
            a, b = ffn.norm.forward_ri(zr, zi, out_dtype=torch.float16)
            if bwd: (a.float().sum() + b.float().sum()).backward()

        nr0, ni0 = ffn.norm.forward_ri(zr.detach(), zi.detach(), out_dtype=torch.float16)
        nr0 = nr0.detach().requires_grad_(True); ni0 = ni0.detach().requires_grad_(True)
        def _lin1(bwd=False):
            m.zero_grad(set_to_none=True); nr0.grad = ni0.grad = None
            a, b = ffn.lin1.forward_ri(nr0, ni0, conv_dtype=torch.float16, out_fp32=False)
            if bwd: (a.float().sum() + b.float().sum()).backward()

        hr0, hi0 = ffn.lin1.forward_ri(nr0.detach(), ni0.detach(), conv_dtype=torch.float16, out_fp32=False)
        hr0 = hr0.detach().requires_grad_(True); hi0 = hi0.detach().requires_grad_(True)
        def _act(bwd=False):
            m.zero_grad(set_to_none=True); hr0.grad = hi0.grad = None
            a, b = ffn.act.forward_ri(hr0, hi0)
            if bwd: (a.float().sum() + b.float().sum()).backward()

        def _lin2(bwd=False):
            m.zero_grad(set_to_none=True); hr0.grad = hi0.grad = None
            a, b = ffn.lin2.forward_ri(hr0, hi0, conv_dtype=torch.float16, out_fp32=True)
            if bwd: (a.sum() + b.sum()).backward()

        for sub, fn in [("ComplexRMSNorm", _norm), ("lin1 (C->2C)", _lin1), ("ModSiLU (fp16)", _act), ("lin2 (2C->C)", _lin2)]:
            tf = timeit(lambda f=fn: f(False), iters=4)
            tfb = timeit(lambda f=fn: f(True), iters=4)
            print(f"    {sub:18s}: fwd={tf:6.1f} ms | bwd={tfb - tf:6.1f} ms | total={tfb:6.1f} ms")

    # 3. Full CBNO-3D stage-by-stage forward + total backward (checkpoint_mode=all)
    print("\n=== 3. Full CBNO-3D Stage Timing (checkpoint_mode=all) ===")
    x = torch.randn((1, 10, 128, 128, 208), device=dev)
    cond = torch.tensor([[1.0, 1.0, 0.0]], device=dev)
    body = torch.ones((1, 1, 128, 128, 208), device=dev)
    tgt = torch.rand((1, 1, 128, 128, 208), device=dev) * 5.0
    fft_loss = ComplexFFTLoss().to(dev)
    m1_loss = OfficialMetric1Loss().to(dev)

    # Warmup
    with torch.autocast("cuda", dtype=torch.float16):
        o = m({"data": x, "cond": cond})
    (m1_loss(o["pred"], tgt, {"body": body}) + 0.15 * fft_loss(o["pred"], tgt, {"body": body})).backward()
    m.zero_grad(set_to_none=True)
    sync()

    p = {}
    with torch.autocast("cuda", dtype=torch.float16):
        cd = _active_amp_dtype("cuda")
        sync(); t0 = time.perf_counter()
        x_pad, orig = pad_to_multiple(x, 32)
        (vr_f, vi_f), (vr_s, vi_s) = m.potential_enc(x_pad)
        s_fine, s_scat = m.source_enc(x_pad)
        sync(); p["1_enc_fwd"] = time.perf_counter() - t0

        with torch.autocast("cuda", enabled=False):
            t0 = time.perf_counter()
            phi_src = m.init_prop(s_scat, cond)
            sync(); p["2_init_prop_fwd"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            sr, si = phi_src.real, phi_src.imag
            pr, pi = sr, si
            for idx, layer in enumerate(m.born_layers):
                pr, pi = m._run_born(idx, layer, pr, pi, vr_s, vi_s, sr, si, cond, cd)
            sync(); p["3_born6_fwd"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            eps_out = (F.softplus(m.log_eps_out) + 0.1).view(1, -1, 1, 1, 1)
            vip = vi_s + eps_out
            inv_den = (vr_s.square() + vip.square()).reciprocal()
            ps_r = (pr * vr_s + pi * vip) * inv_den
            ps_i = (pi * vr_s - pr * vip) * inv_den
            lr_s, li_s = _complex_pointwise_pair(m.lift_r, m.lift_i, ps_r, ps_i, conv_dtype=cd, out_fp32=True)
            up_ri = F.interpolate(torch.cat([lr_s, li_s], dim=0), size=x_pad.shape[-3:], mode="trilinear", align_corners=False)
            lr, li = up_ri.chunk(2, dim=0)
            pf_r, pf_i = lr + s_fine.real, li + s_fine.imag
            sync(); p["4_lift_fwd"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            for step in m.fine_steps:
                pf_r, pf_i = m._run_fine(step, pf_r, pf_i, vr_f, vi_f, cd)
            sync(); p["5_fine2_fwd"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            pred = crop_to(m.readout.forward_ri(pf_r, pf_i, conv_dtype=cd), orig)
            pred_s = crop_to(F.interpolate(m.scat_readout.forward_ri(ps_r, ps_i, conv_dtype=cd), size=x_pad.shape[-3:], mode="trilinear", align_corners=False), orig)
            sync(); p["6_readout_fwd"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    loss = m1_loss(pred, tgt, {"body": body}) + 0.15 * fft_loss(pred, tgt, {"body": body}) + 0.25 * m1_loss(pred_s, tgt, {"body": body})
    sync(); p["7_loss_fwd"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    loss.backward()
    sync(); p["8_full_bwd"] = time.perf_counter() - t0

    tot = sum(p.values())
    for k, v in p.items():
        print(f"  {k:16s}: {v*1000:7.1f} ms ({100*v/tot:5.1f}%)")
    print(f"  {'TOTAL':16s}: {tot*1000:7.1f} ms")


if __name__ == "__main__":
    main()
