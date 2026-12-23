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

from src.losses.official_and_spectral import (
    ClinicalDVHQuantileLoss,
    ComplexFFTLoss,
    ComplexIsodosePhasorLoss,
    GEUDMomentLoss,
    MadelungGaugeLoss,
    OfficialMetric1Loss,
    SemicircleUncertaintyLoss,
    UCLAEdgeGradientLoss,
    UCLAMaskedWeightedL1Loss,
)
from src.models.cbno3d import CBNO3D
from src.models.cbno3d_v2 import CBNO3Dv2
from src.models.cbno3d_v3 import CBNO3Dv3
from src.models.cbno3d_v4 import CBNO3Dv4
from src.models.cbno3d_v5 import CBNO3Dv5
from src.models.head import OneHotOAR
from src.models.physics_prior import PhysicsRayPrior3D
from src.utils.torch_utils import count_params


V3_PRESETS = {
    "anchor": {},
    "p3_probe": {"use_semicircle_unc": True, "detach_unc_backbone": True, "deep_supervision": False},
    "p3_joint": {"use_semicircle_unc": True},
    "p4_phys": {"use_physical_spacing": True},
    "p4_neumann": {"boundary_mode": "neumann", "boundary_pad": 4},
    "p4_pml": {"boundary_mode": "pml", "boundary_pad": 4},
    "p2_graph": {"phasor_mode": "structure_graph", "phasor_dim": 32},
    "p2_voxel": {"phasor_mode": "voxel", "phasor_dim": 32},
    "p1_mobius": {"use_mobius_res": True, "use_se_potential": True},
    "full": {
        "use_semicircle_unc": True,
        "use_physical_spacing": True,
        "boundary_mode": "pml",
        "boundary_pad": 4,
        "phasor_mode": "structure_graph",
        "phasor_dim": 32,
        "use_se_potential": True,
    },
    "finetune": {
        "use_semicircle_unc": True,
        "use_physical_spacing": False,
        "boundary_mode": "pml",
        "boundary_pad": 4,
        "phasor_mode": "structure_graph",
        "phasor_dim": 32,
        "use_se_potential": True,
    },
    "finetune_cpml": {
        "use_semicircle_unc": True,
        "use_physical_spacing": False,
        "boundary_mode": "pml",
        "boundary_pad": 4,
        "phasor_mode": "structure_graph",
        "phasor_dim": 32,
        "use_se_potential": True,
        "return_born_psi": True,
    },
    "finetune_cpml_phys": {
        "use_semicircle_unc": True,
        "use_physical_spacing": False,
        "boundary_mode": "pml",
        "boundary_pad": 4,
        "phasor_mode": "structure_graph",
        "phasor_dim": 32,
        "use_se_potential": True,
        "return_born_psi": True,
    },
}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _build(model_name: str, mode: str, args):
    if model_name == "cbno3d_v5":
        extra = 33
        n_phys = 7
        m = CBNO3Dv5(
            in_channels=10 + extra + n_phys,
            anat_channels=5 + extra,
            body_channel=3 + extra,
            beam_channel=5 + extra,
            ray_channel=10 + extra + 1,
            phys_start_ch=10 + extra,
            n_phys_channels=n_phys,
            c_global=80,
            c_mid=32,
            c_fine=16,
            n_global_layers=4,
            n_mid_layers=3,
            n_fine_steps=2,
            groups_global=1,
            groups_mid=1,
            groups_fine=1,
            fine_kernel_size=3,
            fine_expand=2,
            mid_local_kernel=3,
            mid_channel_mix=True,
            use_channel_mix=True,
            use_coherent_primary=True,
            boundary_mode="neumann",
            boundary_pad=4,
            phasor_mode="open_set_graph",
            phasor_dim=32,
            has_open_set_roles=True,
            use_se_potential=True,
            use_robust_stem=True,
            use_pareto=True,
            pareto_dim=4,
            pareto_drop_prob=0.70,
            use_fine_phys_skip=True,
            use_serial_clearance=True,
            return_born_psi=True,
            use_unc_head=False,
            checkpoint_mode=mode,
        )
        m = OneHotOAR(m, n_classes=30, open_set_roles=True, oar_id_dropout=0.08)
        m = PhysicsRayPrior3D(m, add_distance_channels=True)
        return m
    if model_name == "cbno3d_v4":
        extra = 33  # 30 lossless binary OARs + 4 open-set roles - 1
        n_phys = 4
        m = CBNO3Dv4(
            in_channels=10 + extra + n_phys,
            anat_channels=5 + extra,
            body_channel=3 + extra,
            beam_channel=5 + extra,
            ray_channel=10 + extra + 1,
            c_global=80,
            c_mid=32,
            c_fine=16,
            n_global_layers=4,
            n_mid_layers=3,
            n_fine_steps=2,
            groups_global=1,
            groups_mid=1,
            groups_fine=1,
            fine_kernel_size=3,
            fine_expand=2,
            mid_local_kernel=3,
            mid_channel_mix=True,
            use_channel_mix=True,
            use_coherent_primary=True,
            boundary_mode="pml",
            boundary_pad=4,
            phasor_mode="open_set_graph",
            phasor_dim=32,
            has_open_set_roles=True,
            use_se_potential=True,
            use_robust_stem=True,
            return_born_psi=True,
            use_unc_head=False,
            checkpoint_mode=mode,
        )
        m = OneHotOAR(m, n_classes=30, open_set_roles=True, oar_id_dropout=0.15)
        m = PhysicsRayPrior3D(m)
        return m
    if model_name == "cbno3d_v3":
        preset_kw = dict(V3_PRESETS[args.v3_preset])
        use_onehot = args.v3_preset in ("finetune", "finetune_cpml", "finetune_cpml_phys")
        use_phys = args.v3_preset == "finetune_cpml_phys"
        extra = 29 if use_onehot else 0
        n_phys = 4 if use_phys else 0
        m = CBNO3Dv3(
            in_channels=10 + extra + n_phys,
            anat_channels=5 + extra,
            body_channel=3 + extra,
            beam_channel=5 + extra,
            ray_channel=(10 + extra + 1) if use_phys else None,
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
            **preset_kw,
        )
        if args.v3_preset == "p3_probe":
            for name, p in m.named_parameters():
                p.requires_grad_(name.startswith("unc_head."))
        if use_onehot:
            m = OneHotOAR(m, n_classes=30)
        if use_phys:
            m = PhysicsRayPrior3D(m)
        return m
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
    spacing = torch.tensor([[2.5, 2.0, 2.0]] * bs, device=dev)
    body = torch.ones((bs, 1, 128, 128, 208), device=dev)
    ptv_lvl = torch.randint(0, 4, (bs, 128, 128, 208), device=dev, dtype=torch.uint8)
    oar_idx = torch.randint(0, 25, (bs, 128, 128, 208), device=dev, dtype=torch.uint8)
    oar_bits = torch.randint(0, 1 << 20, (bs, 128, 128, 208), device=dev, dtype=torch.int32)
    tgt = torch.rand((bs, 1, 128, 128, 208), device=dev) * 5.0

    m = _build(model_name, mode, args).to(dev)
    n_params = count_params(m) / 1e6
    fft_loss = ComplexFFTLoss().to(dev)
    m1_loss = OfficialMetric1Loss().to(dev)
    geud_loss = GEUDMomentLoss(moments=(1, 2, 10) if model_name in ("cbno3d_v4", "cbno3d_v5") else (1, 2, 6)).to(dev)
    dvh_loss = ClinicalDVHQuantileLoss().to(dev)
    unc_loss = SemicircleUncertaintyLoss().to(dev)
    ucla_loss = UCLAEdgeGradientLoss().to(dev)
    mwl1_loss = UCLAMaskedWeightedL1Loss().to(dev)
    cpml_loss = ComplexIsodosePhasorLoss().to(dev)
    mad_loss = MadelungGaugeLoss().to(dev)
    opt_params = [p for p in m.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(opt_params, lr=4e-4, fused=(dev.type == "cuda"))
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(opt_params, lr=4e-4)
    amp_mode = str(args.amp).lower()
    amp_dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
    use_amp = (dev.type == "cuda") and (amp_mode in ("fp16", "bf16"))
    scaler = torch.amp.GradScaler("cuda") if (dev.type == "cuda" and amp_mode == "fp16") else None
    batch = {"data": x, "cond": cond, "spacing": spacing, "body": body, "ptv_lvl": ptv_lvl, "oar_idx": oar_idx}
    if model_name in ("cbno3d_v4", "cbno3d_v5"):
        batch["oar_bits"] = oar_bits
    if model_name == "cbno3d_v5":
        batch["label"] = tgt

    def _step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            out = m(batch)
        if model_name == "cbno3d_v5":
            loss = (
                m1_loss(out["pred"], tgt, batch)
                + 0.60 * mwl1_loss(out["pred"], tgt, batch)
                + 0.05 * geud_loss(out["pred"], tgt, batch)
                + 0.08 * dvh_loss(out["pred"], tgt, batch)
                + 8.00 * ucla_loss(out["pred"], tgt, batch)
                + 0.25 * cpml_loss(out["pred"], tgt, batch)
                + 0.02 * mad_loss(out["born_psi"], tgt, batch)
                + 0.20 * m1_loss(out["pred_mid"], tgt, batch)
                + 0.10 * m1_loss(out["pred_global"], tgt, batch)
            )
        elif model_name == "cbno3d_v4":
            loss = (
                m1_loss(out["pred"], tgt, batch)
                + 0.60 * mwl1_loss(out["pred"], tgt, batch)
                + 0.06 * geud_loss(out["pred"], tgt, batch)
                + 1.00 * ucla_loss(out["pred"], tgt, batch)
                + 0.25 * cpml_loss(out["pred"], tgt, batch)
                + 0.02 * mad_loss(out["born_psi"], tgt, batch)
                + 0.20 * m1_loss(out["pred_mid"], tgt, batch)
                + 0.10 * m1_loss(out["pred_global"], tgt, batch)
            )
        elif model_name == "cbno3d_v3" and args.v3_preset == "p3_probe":
            loss = unc_loss(out["unc_psi"], tgt, batch)
        elif model_name == "cbno3d_v3" and args.v3_preset in ("finetune_cpml", "finetune_cpml_phys"):
            loss = (
                m1_loss(out["pred"], tgt, batch)
                + 0.05 * geud_loss(out["pred"], tgt, batch)
                + 0.35 * cpml_loss(out["pred"], tgt, batch)
                + 0.02 * mad_loss(out["born_psi"], tgt, batch)
                + 0.20 * m1_loss(out["pred_mid"], tgt, batch)
                + 0.10 * m1_loss(out["pred_global"], tgt, batch)
                + 0.05 * unc_loss(out["unc_psi"], tgt, batch)
            )
        elif model_name == "cbno3d_v3" and args.v3_preset == "finetune":
            loss = (
                m1_loss(out["pred"], tgt, batch)
                + 0.05 * geud_loss(out["pred"], tgt, batch)
                + 1.00 * ucla_loss(out["pred"], tgt, batch)
                + 0.15 * fft_loss(out["pred"], tgt, batch)
                + 0.20 * m1_loss(out["pred_mid"], tgt, batch)
                + 0.10 * m1_loss(out["pred_global"], tgt, batch)
                + 0.05 * unc_loss(out["unc_psi"], tgt, batch)
            )
        else:
            loss = (
                m1_loss(out["pred"], tgt, batch)
                + 0.15 * fft_loss(out["pred"], tgt, batch)
                + 0.05 * geud_loss(out["pred"], tgt, batch)
            )
            if "pred_mid" in out:
                loss = loss + 0.20 * m1_loss(out["pred_mid"], tgt, batch)
            if "pred_global" in out:
                loss = loss + 0.10 * m1_loss(out["pred_global"], tgt, batch)
            if "pred_scat" in out:
                loss = loss + 0.25 * m1_loss(out["pred_scat"], tgt, batch)
            if "unc_psi" in out:
                loss = loss + 0.05 * unc_loss(out["unc_psi"], tgt, batch)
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
    tag = f"{model_name}[{args.v3_preset}]" if model_name == "cbno3d_v3" else model_name
    print(f"\n=== {tag} ({n_params:.3f}M trainable) | bs={bs} | amp={amp_mode} | checkpoint_mode={mode} ===")
    print(
        f"Step: {avg_s:.3f} s/step ({per_plan_s:.3f} s/plan)  |  1x GPU: ~{est_1gpu:.1f} min/ep  |  "
        f"2x DDP: ~{est_2gpu:.1f} min/ep  |  Peak VRAM: {peak_gb:.2f} GB"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="cbno3d_v2", choices=("cbno3d", "cbno3d_v2", "cbno3d_v3", "cbno3d_v4", "cbno3d_v5"))
    p.add_argument("--v3-preset", default="full", choices=tuple(V3_PRESETS.keys()))
    p.add_argument("--amp", default="fp16", choices=("fp16", "bf16", "none"))
    p.add_argument("--modes", nargs="+", default=None)
    p.add_argument("--single-mode", default=None)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--c-global", type=int, default=64)
    p.add_argument("--c-mid", type=int, default=24)
    p.add_argument("--c-fine", type=int, default=8)
    p.add_argument("--c-scat", type=int, default=32)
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
            print(f"\n=== {args.model} | bs={args.bs} | amp={args.amp} | checkpoint_mode={args.single_mode} === OOM: {e}")
        return

    modes = args.modes or (["fine", "mid", "none"] if args.model in ("cbno3d_v2", "cbno3d_v3", "cbno3d_v4", "cbno3d_v5") else ["all", "half", "fine"])
    for mode in modes:
        cmd = [
            sys.executable, __file__,
            "--model", args.model,
            "--v3-preset", args.v3_preset,
            "--amp", args.amp,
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
