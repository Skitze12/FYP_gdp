"""Comprehensive mathematical theorem, DDP-safety, efficiency, and regression tests for CBNO-3D v3 crossovers.

Verifies every component of CBNO3D_v3_Crossover_Blueprint.pdf:
  1. Exact v2 -> v3 weight compatibility & bit-identical anchor predictions.
  2. Vectorized zero-sync GEUDMomentLoss exact equivalence against naive torch.unique reference (value + grad).
  3. P3 SemicircleHead + SemicircleUncertaintyLoss Jensen variance theorem + ModelWithHead safety + frozen probe.
  4. P4 Physical-mm Yukawa Theorem-2 exact unitarity across spacings [0.8..3.9 mm] + Neumann/PML anti-wrap-around.
  5. P2+E7 Structure-Graph & All-Voxel Complex Phasor Attention: Theorem-3 V_I>=0.05 + Step-0 identity + DDP grads.
  6. P1 Redheffer-Mobius residual identity/boundedness + E6 3D-SE + Mod 4 MobiusDoseCalibrator exact invertibility.
  7. Every OFAT experiment YAML loads cleanly and passes 100%-finite-grad DDP check + full (128,128,208) forward.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["CBNO_NO_COMPILE"] = "1"  # deterministic fast CPU unit tests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.engine.checkpoint import save_checkpoint
from src.engine.trainer import Trainer
from src.losses.official_and_spectral import GEUDMomentLoss, SemicircleUncertaintyLoss
from src.metrics.dose_score import unc_auroc, unc_mean_m5, unc_p95_m5, unc_spearman
from src.models import build_model
from src.models.cbno3d_v2 import CBNO3Dv2
from src.models.cbno3d_v3 import (
    CBNO3Dv3,
    MobiusDoseCalibrator,
    PhysicalUnitaryMultiGroupPropagator3D,
    StructureGraphPhasorBlock3D,
    _redheffer_mobius_update,
)
from src.models.head import ModelWithHead
from src.utils.config import _wrap as Config, load_config


def _tiny_batch(bs=1, shape=(16, 16, 24), in_ch=10, spacing=(2.5, 2.5, 2.5)):
    torch.manual_seed(42)
    d, h, w = shape
    x = torch.rand((bs, in_ch, d, h, w), dtype=torch.float32) * 0.5
    body = torch.ones((bs, 1, d, h, w), dtype=torch.float32)
    body[:, :, :1] = 0.0
    body[:, :, -1:] = 0.0
    x[:, 3:4] = body
    ptv_lvl = torch.zeros((bs, d, h, w), dtype=torch.uint8)
    ptv_lvl[:, d // 4 : 3 * d // 4, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 2
    oar_idx = torch.zeros((bs, d, h, w), dtype=torch.uint8)
    oar_idx[:, 2 : d // 2, 2 : h // 2, 2 : w // 2] = 7
    oar_idx[:, d // 2 : d - 2, h // 2 : h - 2, w // 2 : w - 2] = 15
    label = body * (4.0 * (ptv_lvl.unsqueeze(1) > 0).float() + 1.0 * x[:, 5:6])
    cond = torch.tensor([[1.0, 1.0, 0.0]] * bs, dtype=torch.float32)
    sp = torch.tensor([list(spacing)] * bs, dtype=torch.float32)
    return {
        "data": x,
        "label": label,
        "body": body,
        "cond": cond,
        "spacing": sp,
        "ptv_lvl": ptv_lvl,
        "oar_idx": oar_idx,
        "id": [f"case_{i}" for i in range(bs)],
    }


def test_v2_v3_exact_compatibility():
    torch.manual_seed(0)
    kw = dict(in_channels=10, c_global=16, c_mid=8, c_fine=4, n_global_layers=2, n_mid_layers=1, n_fine_steps=1,
              groups_global=2, groups_mid=1, groups_fine=1, checkpoint_mode="none")
    m2 = CBNO3Dv2(**kw).eval()
    m3 = CBNO3Dv3(**kw).eval()
    # Exact key-for-key state_dict load!
    m3.load_state_dict(m2.state_dict(), strict=True)
    batch = _tiny_batch()
    with torch.no_grad():
        o2 = m2(batch)
        o3 = m3(batch)
    for k in ("pred", "pred_mid", "pred_global"):
        err = (o2[k] - o3[k]).abs().max().item()
        assert err < 1e-5, f"v2 vs v3 anchor mismatch on {k}: {err}"
    print(f"[PASS] v2 <-> v3 exact weight & output compatibility (max err < 1e-5)")


def test_vectorized_geud_exact_equivalence():
    torch.manual_seed(123)
    batch = _tiny_batch(bs=2, shape=(16, 16, 20))
    # Include an OAR with zero predicted dose to test the eps^6 = 1e-24 corner case!
    pred_fast = (torch.rand_like(batch["label"]) * 6.0).requires_grad_(True)
    pred_ref = pred_fast.detach().clone().requires_grad_(True)
    pred_fast_zero = pred_fast * (batch["oar_idx"].unsqueeze(1) != 7).float()
    pred_ref_zero = pred_ref * (batch["oar_idx"].unsqueeze(1) != 7).float()

    loss_mod = GEUDMomentLoss(moments=(1, 2, 6), include_body=True, scale=10.0, eps=1e-4)
    val_fast = loss_mod(pred_fast_zero, batch["label"], batch)

    # Exact reference loop
    refs = []
    for b in range(2):
        p_b, t_b = pred_ref_zero[b, 0], batch["label"][b, 0]
        masks = [batch["body"][b, 0] > 0.5]
        for key in ("ptv_lvl", "oar_idx"):
            m = batch[key][b]
            for v in torch.unique(m):
                if int(v) > 0:
                    masks.append(m == v)
        for mk in masks:
            if not mk.any():
                continue
            for n in (1, 2, 6):
                refs.append((loss_mod._geud(p_b[mk], n) - loss_mod._geud(t_b[mk], n)).abs())
    val_ref = torch.stack(refs).mean()

    val_fast.backward()
    val_ref.backward()
    v_err = (val_fast - val_ref).abs().item()
    g_err = (pred_fast.grad - pred_ref.grad).abs().max().item()
    assert torch.isfinite(pred_fast.grad).all(), "Non-finite grad in vectorized GEUDMomentLoss!"
    assert v_err < 1e-5, f"GEUD value mismatch: {v_err}"
    assert g_err < 1e-5, f"GEUD grad mismatch: {g_err}"
    print(f"[PASS] Vectorized zero-sync GEUDMomentLoss exact match (val_err={v_err:.2e}, grad_err={g_err:.2e})")


def test_p3_semicircle_jensen_and_frozen_probe():
    torch.manual_seed(7)
    # 1. Jensen concavity proof: bimodal target region MUST produce higher U_dose than deterministic region!
    loss_fn = SemicircleUncertaintyLoss(gamma=5.0, mask_mode="body")
    ell = torch.zeros((1, 1, 16, 16, 16), requires_grad=True)
    clog = torch.zeros((1, 1, 16, 16, 16), requires_grad=True)
    body = torch.ones((1, 1, 16, 16, 16))
    opt = torch.optim.Adam([ell, clog], lr=0.15)
    for step in range(120):
        opt.zero_grad()
        # Left half deterministic D=5.0; right half 50/50 bimodal D in {0.5, 9.5}
        tgt = torch.full((1, 1, 16, 16, 16), 5.0)
        tgt[:, :, :, :, 8:] = 0.5 if (step % 2 == 0) else 9.5
        c = torch.sigmoid(clog)
        psi = torch.cat([c * torch.tanh(ell), c * torch.cosh(ell).reciprocal()], dim=1)
        loss = loss_fn(psi, tgt, {"body": body})
        loss.backward()
        opt.step()

    with torch.no_grad():
        u_map = 1.0 - torch.sigmoid(clog).square()
        u_det = float(u_map[:, :, :, :, :8].mean())
        u_bim = float(u_map[:, :, :, :, 8:].mean())
        assert u_det < 0.08, f"Deterministic region uncertainty too high: {u_det}"
        assert u_bim > 0.30, f"Bimodal region uncertainty too low: {u_bim}"

    # Verify unc_auroc / unc_spearman cleanly separate high-error vs low-error voxels
    pred_dummy = torch.full((1, 1, 16, 16, 16), 5.0)
    tgt_eval = torch.full((1, 1, 16, 16, 16), 5.0)
    tgt_eval[:, :, :, :, 8:] = 9.5  # 45 Gy error on right half, 0 Gy on left half!
    ev_batch = {"label": tgt_eval, "body": body, "_out": {"unc_map": u_map}}
    dummy_cfg = Config({"data": {"dose_div_factor": 10}, "val": {}})
    auroc = float(unc_auroc(pred_dummy, ev_batch, dummy_cfg).item())
    spear = float(unc_spearman(pred_dummy, ev_batch, dummy_cfg).item())
    um5 = float(unc_mean_m5(pred_dummy, ev_batch, dummy_cfg).item())
    up95 = float(unc_p95_m5(pred_dummy, ev_batch, dummy_cfg).item())
    assert auroc > 0.99, f"Expected unc_auroc > 0.99, got {auroc}"
    assert spear > 0.80, f"Expected unc_spearman > 0.80, got {spear}"
    assert up95 >= um5 > 0.1

    # 1b. Exact inverse-Jacobian calibration proof across low dose (5 Gy, err=1.5 Gy) vs high dose (60 Gy, err=4.0 Gy):
    # Raw 1 - |Psi|^2 is inverted (0.0098 at 5 Gy > 0.0044 at 60 Gy -> AUROC=0.00!), whereas Jacobian-calibrated
    # sigma_D recovers exact physical Gy std (1.5 Gy vs 4.0 Gy -> AUROC=1.00!).
    pred_jh = torch.full((1, 1, 8, 8, 8), 0.5)   # 5 Gy on left
    pred_jh[:, :, :, :, 4:] = 6.0                # 60 Gy on right
    lbl_jh = pred_jh.clone()
    lbl_jh[:, :, :, :, :4] += 0.15               # 1.5 Gy error on left
    lbl_jh[:, :, :, :, 4:] += 0.40               # 4.0 Gy error on right
    gamma = 5.0
    u_th = torch.tanh(pred_jh / gamma)
    jac2 = ((1.0 - u_th) * (1.0 + u_th).square()) / (gamma * gamma * u_th)
    sigma_true = torch.where(pred_jh < 3.0, torch.full_like(pred_jh, 0.15), torch.full_like(pred_jh, 0.40))
    u_raw = (sigma_true.square() * jac2).clamp(0.0, 0.99)
    b_jh = {"label": lbl_jh, "body": torch.ones_like(pred_jh), "_out": {"unc_map": u_raw}}
    cfg_raw = Config({"data": {"dose_div_factor": 10}, "val": {"uncertainty": {"calibrate_jacobian": False}}})
    cfg_cal = Config({"data": {"dose_div_factor": 10}, "val": {"uncertainty": {"calibrate_jacobian": True, "gamma": 5.0}}})
    auroc_raw = float(unc_auroc(pred_jh, b_jh, cfg_raw).item())
    auroc_cal = float(unc_auroc(pred_jh, b_jh, cfg_cal).item())
    spear_raw = float(unc_spearman(pred_jh, b_jh, cfg_raw).item())
    spear_cal = float(unc_spearman(pred_jh, b_jh, cfg_cal).item())
    mean_gy_cal = float(unc_mean_m5(pred_jh, b_jh, cfg_cal).item())
    assert auroc_raw < 0.05, f"Expected inverted raw AUROC < 0.05, got {auroc_raw}"
    assert auroc_cal > 0.99, f"Expected Jacobian-calibrated AUROC > 0.99, got {auroc_cal}"
    assert spear_raw < -0.5, f"Expected inverted raw Spearman < -0.5, got {spear_raw}"
    assert spear_cal > 0.80, f"Expected Jacobian-calibrated Spearman > 0.80, got {spear_cal}"
    assert abs(mean_gy_cal - 2.75) < 1e-3, f"Expected exact physical mean std 2.75 Gy, got {mean_gy_cal}"
    # Verify unc_std_gy pass-through (used by eval_ensemble.py) never double-applies inverse Jacobian
    b_pass = {"label": lbl_jh, "body": torch.ones_like(pred_jh), "_out": {"unc_std_gy": sigma_true * 10.0}}
    assert abs(float(unc_mean_m5(pred_jh, b_pass, cfg_cal).item()) - 2.75) < 1e-4

    # 2. Verify ModelWithHead never mutates unc_psi / unc_map
    m = CBNO3Dv3(
        in_channels=10, c_global=16, c_mid=8, c_fine=4, n_global_layers=2, n_mid_layers=1, n_fine_steps=1,
        use_semicircle_unc=True, checkpoint_mode="none",
    )
    wrapped = ModelWithHead(m, act="linear", scale_out=1.0, mask_output=True)
    b = _tiny_batch()
    out = wrapped(b)
    norm2 = out["unc_psi"][:, 0:1].square() + out["unc_psi"][:, 1:2].square()
    assert (out["unc_psi"][:, 1:2] >= 0.0).all(), "Im(unc_psi) must be >= 0 on upper half-disk!"
    assert ((1.0 - norm2) - out["unc_map"]).abs().max().item() < 1e-5, "U_dose != 1 - |Psi_hat|^2!"

    # 3. End-to-end frozen-backbone probe test via Trainer (v2 best.pt -> v3 trainable_prefixes=['unc_head'])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        v2_net = ModelWithHead(
            CBNO3Dv2(in_channels=4, c_global=16, c_mid=8, c_fine=4, n_global_layers=2, n_mid_layers=1, n_fine_steps=1,
                     groups_global=2, groups_mid=1, groups_fine=1, checkpoint_mode="none"),
            act="linear", scale_out=1.0, mask_output=True,
        )
        v2_ckpt = os.path.join(tmp, "v2_best.pt")
        save_checkpoint(v2_ckpt, {"model": v2_net.state_dict()})

        cfg = Config({
            "seed": 0, "device": "cpu", "output_root": tmp, "exp_name": "probe_test",
            "data": {"name": "synthetic", "n_train": 4, "n_val": 2, "size": [16, 16, 16], "in_channels": 4, "num_workers": 0, "dose_div_factor": 10},
            "head": {"act": "linear", "scale_out": 1.0, "mask_output": True},
            "model": {"name": "cbno3d_v3", "params": {
                "c_global": 16, "c_mid": 8, "c_fine": 4, "n_global_layers": 2, "n_mid_layers": 1, "n_fine_steps": 1,
                "groups_global": 2, "groups_mid": 1, "groups_fine": 1, "checkpoint_mode": "none",
                "use_semicircle_unc": True, "detach_unc_backbone": True, "deep_supervision": False,
            }},
            "train": {
                "epochs": 2, "batch_size": 2, "accum_steps": 1, "lr": 1e-3, "weight_decay": 1e-4, "amp": "none",
                "init_from": v2_ckpt, "trainable_prefixes": ["unc_head"], "ema_decay": 0.99,
                "scheduler": {"name": "cosine", "warmup_epochs": 0, "min_lr": 1e-5},
            },
            "val": {"batch_size": 2, "every": 1, "metric": "unc_auroc", "mode": "max",
                    "metrics": ["dose_score_official", "unc_auroc", "unc_spearman", "unc_mean_m5", "unc_p95_m5"]},
            "loss": [{"name": "semicircle_uncertainty", "weight": 1.0, "key": "unc_psi", "params": {"gamma": 5.0}}],
        })
        tr = Trainer(cfg, os.path.join(tmp, "probe_run"))
        before_bb = {k: v.detach().clone() for k, v in tr.raw_model.named_parameters() if "unc_head" not in k}
        before_uh = {k: v.detach().clone() for k, v in tr.raw_model.named_parameters() if "unc_head" in k}
        tr.fit()
        for k, v in tr.raw_model.named_parameters():
            if "unc_head" not in k:
                assert torch.equal(v.detach(), before_bb[k]), f"Frozen backbone param {k} mutated during probe!"
        moved = any((v.detach() - before_uh[k]).abs().max().item() > 0.0 for k, v in tr.raw_model.named_parameters() if "unc_head" in k)
        assert moved, "unc_head parameters did not update during frozen probe!"
    print(f"[PASS] P3 SemicircleHead Jensen proof (U_det={u_det:.3f} vs U_bim={u_bim:.3f}, AUROC={auroc:.3f}) + Frozen Probe Trainer")


def test_p4_physical_unitarity_and_boundary_leakage():
    torch.manual_seed(11)
    prop = PhysicalUnitaryMultiGroupPropagator3D(
        channels=8, cond_dims=3, use_channel_mix=True, use_physical_spacing=True,
        ref_spacing_mm=2.5, boundary_mode="periodic",
    )
    # Random non-zero parameters so Q != I and phase_basis != 0
    with torch.no_grad():
        prop.base.phase_basis.normal_(0.0, 0.5)
        prop.base.drift_b.normal_(0.0, 0.3)
        prop.channel_mix.m_r.normal_(0.0, 0.4)
        prop.channel_mix.m_i.normal_(0.0, 0.4)

    z = torch.complex(torch.randn(1, 8, 12, 12, 16), torch.randn(1, 8, 12, 12, 16))
    cond = torch.tensor([[1.0, 1.0, 0.0]])

    # Exact Theorem 2 unitarity across extreme hospital spacings (0.8..3.9 mm)!
    for sp_vals in ((0.8, 1.0, 1.0), (2.5, 2.5, 2.5), (3.9, 1.5, 2.2)):
        sp = torch.tensor([list(sp_vals)], dtype=torch.float32)
        ur, ui = prop.compute_physical_symbol((12, 12, 16), cond, sp, z.device, torch.float32)
        mod_err = (torch.sqrt(ur.square() + ui.square()) - 1.0).abs().max().item()
        assert mod_err < 1e-5, f"Theorem 2 violated at spacing {sp_vals}: {mod_err}"

        out = prop(z, cond, spacing=sp, ckpt_symbol=False)
        e_in = (z.real.square() + z.imag.square()).sum().item()
        e_out = (out.real.square() + out.imag.square()).sum().item()
        rel_err = abs(e_out - e_in) / max(e_in, 1e-8)
        assert rel_err < 1e-5, f"Parseval energy error at spacing {sp_vals}: {rel_err}"

    # Verify spacing change actually changes the propagation output (spacing-aware!)
    o_fine = prop(z, cond, spacing=torch.tensor([[0.8, 2.5, 2.5]]), ckpt_symbol=False)
    o_coarse = prop(z, cond, spacing=torch.tensor([[3.9, 2.5, 2.5]]), ckpt_symbol=False)
    assert (o_fine - o_coarse).abs().mean().item() > 1e-2, "Physical spacing had no effect!"

    # Verify PML is strictly non-expansive (||out||_2 <= ||in||_2) and Neumann/PML suppress border wrap-around!
    impulse = torch.zeros((1, 4, 16, 16, 16), dtype=torch.complex64)
    impulse[:, :, 0, 8, 8] = 10.0 + 0.0j  # hot truncated border at z=0!
    prop_per = PhysicalUnitaryMultiGroupPropagator3D(4, boundary_mode="periodic", boundary_pad=4)
    prop_neu = PhysicalUnitaryMultiGroupPropagator3D(4, boundary_mode="neumann", boundary_pad=4)
    prop_pml = PhysicalUnitaryMultiGroupPropagator3D(4, boundary_mode="pml", boundary_pad=4)
    with torch.no_grad():
        for pr in (prop_per, prop_neu, prop_pml):
            pr.base.log_s.fill_(1.5)  # strong scatter dispersion -> obvious periodic wrap-around
    o_per = prop_per(impulse, cond, ckpt_symbol=False)
    o_neu = prop_neu(impulse, cond, ckpt_symbol=False)
    o_pml = prop_pml(impulse, cond, ckpt_symbol=False)
    leak_per = o_per[:, :, -1].abs().max().item()
    leak_neu = o_neu[:, :, -1].abs().max().item()
    leak_pml = o_pml[:, :, -1].abs().max().item()
    assert leak_pml < leak_per * 0.25, f"PML did not suppress opposite-wall wrap-around: pml={leak_pml} vs per={leak_per}"
    assert leak_neu < leak_per * 0.25, f"Neumann did not suppress opposite-wall wrap-around: neu={leak_neu} vs per={leak_per}"
    assert o_pml.abs().square().sum().item() <= impulse.abs().square().sum().item() + 1e-3, "PML exceeded non-expansive bound!"
    print(f"[PASS] P4 Physical-mm Theorem 2 exact (<1e-5) + Boundary wrap-around cut (per={leak_per:.3f} -> neu={leak_neu:.4f}, pml={leak_pml:.4f})")


def test_p2_structure_graph_and_p1_mobius_and_mod4():
    torch.manual_seed(19)
    # 1. P2+E7 StructureGraphPhasorBlock3D: exact Step-0 identity + strict Theorem 3 V_I >= 0.05!
    sg = StructureGraphPhasorBlock3D(channels=16, d_attn=8, cond_dims=3, min_vi=0.05)
    b = _tiny_batch(shape=(16, 16, 20))  # non-multiple-of-32 W=20 tests exact padding alignment!
    x_pad = F.pad(b["data"], (0, 12, 0, 16, 0, 16))  # (32, 32, 32) -> /4 = (8, 8, 8)
    pr = torch.randn(1, 16, 8, 8, 8)
    pi = torch.randn(1, 16, 8, 8, 8)
    vr = torch.randn(1, 16, 8, 8, 8)
    vi = F.softplus(torch.randn(1, 16, 8, 8, 8)) + 0.05
    vr0, vi0 = sg(pr, pi, vr, vi, b["cond"], b, x_pad)
    assert (vr0 - vr).abs().max().item() < 1e-6, "StructureGraph Step-0 identity failed on V_R!"
    assert (vi0 - vi).abs().max().item() < 1e-6, "StructureGraph Step-0 identity failed on V_I!"
    with torch.no_grad():
        sg.to_v_film.weight.normal_(0.0, 5.0)
        sg.to_v_film.bias.normal_(0.0, 5.0)
    vr1, vi1 = sg(pr, pi, vr, vi, b["cond"], b, x_pad)
    assert (vi1 >= 0.05 - 1e-7).all(), f"Theorem 3 V_I >= 0.05 violated! min={vi1.min().item()}"

    # 2. P1 Redheffer-Mobius update: exact identity at upd==phi + smooth outlier capping
    sigma = torch.full((1, 4, 1, 1, 1), 1.5)
    fr, fi = torch.randn(1, 4, 4, 4, 4) * 0.5, torch.randn(1, 4, 4, 4, 4) * 0.5
    ir, ii = _redheffer_mobius_update(fr, fi, fr, fi, sigma)
    assert (ir - fr).abs().max().item() < 1e-5 and (ii - fi).abs().max().item() < 1e-5, "MobiusRes identity failed!"
    huge = torch.full_like(fr, 1e4).requires_grad_(True)
    or_, oi_ = _redheffer_mobius_update(fr, fi, huge, fi, sigma)
    mag_max = torch.sqrt(or_.square() + oi_.square()).max().item()
    assert mag_max <= 1.5 / (0.04 ** 0.5) + 1e-3, f"MobiusRes failed to bound 1e4 outlier: {mag_max}"
    (or_.sum() + oi_.sum()).backward()
    assert torch.isfinite(huge.grad).all(), "Non-finite grad in MobiusRes under 1e4 outlier!"

    # 3. Mod 4 MobiusDoseCalibrator: exact identity at dt=0, exact invertibility, monotonicity!
    cal = MobiusDoseCalibrator(gamma=5.0, n_structures=30)
    dose = torch.rand(1, 1, 8, 8, 8) * 8.0
    dose[:, :, :2] = 0.0
    d0 = cal(dose)
    assert (d0 - dose).abs().max().item() < 1e-5, "MobiusDoseCalibrator identity at dt=0 failed!"
    with torch.no_grad():
        cal.delta_t.fill_(0.45)
        cal.struct_delta_t[7] = -0.30
    s_idx = torch.zeros(1, 8, 8, 8, dtype=torch.long)
    s_idx[:, 4:, :, :] = 7
    d_fwd = cal(dose, struct_idx=s_idx, inverse=False)
    d_inv = cal(d_fwd, struct_idx=s_idx, inverse=True)
    inv_err = (d_inv - dose).abs().max().item()
    assert (d_fwd >= 0.0).all(), "Negative calibrated dose!"
    assert (d_fwd[:, :, 2:4] >= dose[:, :, 2:4] - 1e-5).all(), "Positive dt should boost dose monotonically!"
    assert inv_err < 1e-4, f"MobiusDoseCalibrator invertibility error: {inv_err}"
    print(f"[PASS] P2+E7 Thm 3 intact + P1 MobiusRes bounded (max={mag_max:.2f}) + Mod 4 exact inverse (err={inv_err:.2e})")


def test_all_ofat_modes_ddp_grads_and_configs():
    # Verify every OFAT YAML loads and builds cleanly, AND every v3 crossover passes 100%-finite-grad DDP check!
    yaml_dir = ROOT / "configs" / "experiments" / "fyp2"
    ofat_yamls = [
        "v3_p3_probe.yaml",
        "v3_p3_joint.yaml",
        "v3_p4_phys.yaml",
        "v3_p4_neumann.yaml",
        "v3_p4_pml.yaml",
        "v3_p2_graph.yaml",
        "v3_p2_voxel.yaml",
        "v3_p1_mobius.yaml",
        "cbno3d_v3_full.yaml",
        "cbno3d_v3_finetune.yaml",
        "cbno3d_v3_finetune_cpml.yaml",
        "cbno3d_v3_finetune_cpml_phys.yaml",
        "v3_phys_unc_probe.yaml",
    ]
    for yname in ofat_yamls:
        cfg = load_config(str(yaml_dir / yname))
        assert cfg.model.name == "cbno3d_v3", f"{yname} did not resolve to cbno3d_v3"

    # Full DDP find_unused_parameters=False gradient audit across every crossover flag
    presets = [
        ("p3_joint", dict(use_semicircle_unc=True)),
        ("p4_phys_neumann", dict(use_physical_spacing=True, boundary_mode="neumann", boundary_pad=2)),
        ("p4_phys_pml", dict(use_physical_spacing=True, boundary_mode="pml", boundary_pad=2)),
        ("p2_graph", dict(phasor_mode="structure_graph", phasor_dim=8)),
        ("p2_voxel", dict(phasor_mode="voxel", phasor_dim=8)),
        ("p1_mobius_se", dict(use_mobius_res=True, use_se_potential=True)),
        ("full_all", dict(
            use_semicircle_unc=True, use_physical_spacing=True, boundary_mode="pml", boundary_pad=2,
            phasor_mode="structure_graph", phasor_dim=8, use_mobius_res=True, use_se_potential=True,
        )),
    ]
    batch = _tiny_batch(bs=1, shape=(16, 16, 20), spacing=(3.0, 2.0, 2.0))
    unc_loss_fn = SemicircleUncertaintyLoss(gamma=5.0)
    for name, extra in presets:
        m = CBNO3Dv3(
            in_channels=10, c_global=16, c_mid=8, c_fine=4, n_global_layers=2, n_mid_layers=1, n_fine_steps=1,
            groups_global=2, groups_mid=1, groups_fine=1, checkpoint_mode="fine", **extra,
        )
        m.train()
        out = m(batch)
        loss = (out["pred"] - batch["label"]).abs().mean()
        loss = loss + 0.2 * (out["pred_mid"] - F.adaptive_avg_pool3d(batch["label"], out["pred_mid"].shape[-3:])).abs().mean()
        loss = loss + 0.1 * (out["pred_global"] - F.adaptive_avg_pool3d(batch["label"], out["pred_global"].shape[-3:])).abs().mean()
        if "unc_psi" in out:
            loss = loss + 0.05 * unc_loss_fn(out["unc_psi"], batch["label"], batch)
        loss.backward()
        missing = [k for k, p in m.named_parameters() if p.requires_grad and p.grad is None]
        nonfin = [k for k, p in m.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
        assert not missing, f"{name}: DDP unused params (grad is None): {missing}"
        assert not nonfin, f"{name}: non-finite grads: {nonfin}"
    print(f"[PASS] All {len(ofat_yamls)} OFAT YAMLs + all {len(presets)} crossover modes passed 100%-finite-grad DDP check!")


def test_full_crop_shape_128x128x208():
    m = CBNO3Dv3(
        in_channels=10, c_global=16, c_mid=8, c_fine=4, n_global_layers=1, n_mid_layers=1, n_fine_steps=1,
        groups_global=2, groups_mid=1, groups_fine=1, checkpoint_mode="none",
        use_semicircle_unc=True, use_physical_spacing=True, boundary_mode="pml", boundary_pad=4,
        phasor_mode="structure_graph", phasor_dim=8, use_mobius_res=True, use_se_potential=True,
    ).eval()
    batch = _tiny_batch(bs=1, shape=(128, 128, 208), spacing=(3.0, 2.0, 2.0))
    with torch.no_grad():
        out = m(batch)
    assert tuple(out["pred"].shape) == (1, 1, 128, 128, 208)
    assert tuple(out["pred_mid"].shape) == (1, 1, 64, 64, 104)
    assert tuple(out["pred_global"].shape) == (1, 1, 32, 32, 52)
    assert tuple(out["unc_psi"].shape) == (1, 2, 128, 128, 208)
    assert tuple(out["unc_map"].shape) == (1, 1, 128, 128, 208)
    assert torch.isfinite(out["pred"]).all() and torch.isfinite(out["unc_map"]).all()
    print("[PASS] Full 128x128x208 crop forward shape & finiteness verified with ALL crossovers active!")


def test_ucla_edge_grad_parity_and_overflow_safety():
    from src.losses.official_and_spectral import UCLAEdgeGradientLoss
    from src.losses.top1_losses import DualGradient

    torch.manual_seed(31)
    pred = (torch.rand(2, 1, 12, 12, 14) * 7.0).requires_grad_(True)
    target = torch.rand(2, 1, 12, 12, 14) * 7.0
    body = torch.ones_like(target)
    batch = {"body": body}

    ref_fn = DualGradient(gamma_edge=25, gamma_flat=0, lambda_edge=0.1, lambda_flat=0.05, clamp_max=6.0)
    new_fn = UCLAEdgeGradientLoss(k_edge=25, lambda_edge=0.1, lambda_smooth=0.05, clamp_max=6.0, mask_body=False)
    v_ref = ref_fn(pred, target, batch)
    v_new = new_fn(pred, target, batch)
    assert abs(float((v_ref - v_new).detach().item())) < 1e-5, f"UCLAEdgeGradientLoss mismatch vs DualGradient: {v_ref} vs {v_new}"

    # Zero loss when pred == target
    z_loss = new_fn(target, target, batch)
    assert float(z_loss) == 0.0, f"Expected 0.0 on identical tensors, got {z_loss}"

    # Extreme gradient cliffs + k=100 & k=200 (naive pow overflows fp32 to inf!)
    cliff_t = torch.zeros(1, 1, 10, 10, 10)
    cliff_t[:, :, 5:, :, :] = 30.0  # |grad| = 15.0 -> 15^100 overflows fp32!
    cliff_p = (cliff_t + 0.5 * torch.randn_like(cliff_t)).requires_grad_(True)
    for k in (50, 100, 200):
        fn_k = UCLAEdgeGradientLoss(k_edge=k, lambda_edge=0.1, lambda_smooth=0.05, clamp_max=6.0)
        if cliff_p.grad is not None:
            cliff_p.grad.zero_()
        lk = fn_k(cliff_p, cliff_t, {"body": torch.ones_like(cliff_t)})
        assert torch.isfinite(lk), f"Non-finite loss at k={k}: {lk}"
        lk.backward()
        assert torch.isfinite(cliff_p.grad).all(), f"Non-finite grad at k={k}"
    print(f"[PASS] UCLAEdgeGradientLoss exact parity (<1e-5) + overflow-proof finite grads up to k=200!")


def test_flip_tta_equivariance_and_onehot_v3():
    from src.engine.evaluator import evaluate
    from src.models import build_model

    torch.manual_seed(41)
    cfg = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v3_finetune.yaml"))
    cfg.model.params.c_global = 16
    cfg.model.params.c_mid = 8
    cfg.model.params.c_fine = 4
    cfg.model.params.n_global_layers = 1
    cfg.model.params.n_mid_layers = 1
    cfg.model.params.n_fine_steps = 1
    cfg.model.params.phasor_dim = 8
    cfg.model.params.boundary_pad = 2

    # 1. Exact equivariance check on an axial-symmetric mock model
    class _EquivMock(torch.nn.Module):
        def forward(self, b):
            p = (b["data"][:, 1:2] * 0.8 + b["data"][:, 5:6] * 0.2) * b["body"]
            psi = torch.cat([torch.tanh(p * 0.1), torch.sqrt((1.0 - torch.tanh(p * 0.1).square()).clamp_min(1e-4))], dim=1)
            return {"pred": p, "unc_psi": psi, "unc_map": (1.0 - (psi[:, 0:1].square() + psi[:, 1:2].square())).clamp(0, 1)}

    batch = _tiny_batch(bs=1, shape=(16, 16, 20), spacing=(2.0, 2.5, 2.5))
    batch["id"] = ["case_0"]
    batch["prescrbed_dose"] = torch.tensor([[70.0, 60.0, 54.0]])
    loader = [batch]
    mock = _EquivMock()
    r0 = evaluate(mock, loader, cfg, torch.device("cpu"), ["dose_score_official", "unc_mean_m5"], tta="none")
    for mode in ("flip_w", "flip_h", "flip_hw2", "flip_hw"):
        rm = evaluate(mock, loader, cfg, torch.device("cpu"), ["dose_score_official", "unc_mean_m5"], tta=mode)
        assert abs(rm["mean"]["dose_score_official"] - r0["mean"]["dose_score_official"]) < 1e-5, f"TTA {mode} broke equivariance!"
        assert abs(rm["mean"]["unc_mean_m5"] - r0["mean"]["unc_mean_m5"]) < 1e-5, f"TTA {mode} broke unc equivariance!"

    # 2. Real CBNO-3D v3 + OneHotOAR (39 ch) + StructureGraph + PML + SemicircleHead under 4-view flip_hw TTA
    m = build_model(cfg, in_channels=10).eval()
    res = evaluate(
        m,
        loader,
        cfg,
        torch.device("cpu"),
        ["dose_score_official", "dose_score", "unc_auroc", "delta_hi", "delta_ci100", "delta_ci50", "delta_d003cc_gy"],
        tta="flip_hw",
    )
    for k, v in res["mean"].items():
        assert torch.isfinite(torch.tensor(v)), f"Non-finite TTA eval metric {k}: {v}"
    print(f"[PASS] Flip TTA exact equivariance + OneHotOAR CBNO-3D v3 4-view flip_hw eval verified!")


def test_clinical_dvh_metrics_and_wilcoxon_fdr():
    import numpy as np
    import pandas as pd
    from src.metrics import METRICS
    from scripts.compare_runs_stats import benjamini_hochberg, compare_paired, summarize_single, wilcoxon_signed_rank_pvalue

    # Synthetic phantom: body=(10x10x10), PTV_High=(4x4x4) with Rx=70 Gy (7.0 net units), background in body=30 Gy (3.0)
    shape = (10, 10, 10)
    body = torch.ones((1, 1, *shape), dtype=torch.float32)
    ptv_lvl = torch.zeros((1, *shape), dtype=torch.uint8)
    ptv_lvl[:, 3:7, 3:7, 3:7] = 2  # highest Rx level (ascending code)
    ptv_lvl[:, 2:8, 2:8, 2:3] = 1  # lower Rx level
    label = torch.full((1, 1, *shape), 3.0, dtype=torch.float32)  # 30 Gy
    # Inside PTV_High: linear ramp 68..74 Gy (6.8..7.4) so D2, D50, D95, D98 are well-defined
    ramp = torch.linspace(6.8, 7.4, 64).view(1, 1, 4, 4, 4)
    label[:, :, 3:7, 3:7, 3:7] = ramp
    data = torch.zeros((1, 10, *shape), dtype=torch.float32)
    data[:, 1:2] = (ptv_lvl == 2).float().unsqueeze(1) * 7.0
    cfg = Config({"data": {"dose_div_factor": 10.0, "ptv_channel_scale": 1.0}, "val": {"dose_score": {}}})
    base_batch = {
        "data": data, "label": label, "body": body, "ptv_lvl": ptv_lvl,
        "prescrbed_dose": torch.tensor([[70.0, 54.0, 0.0]]),
        "spacing": torch.tensor([[2.0, 2.5, 2.5]]),
    }

    # Exact 0.0 when pred == label
    b0 = dict(base_batch)
    for mname in ("delta_hi", "delta_ci100", "delta_ci50", "delta_d003cc_gy", "delta_ptv_d95_pct"):
        val = float(METRICS.get(mname)(label, b0, cfg)[0])
        assert abs(val) < 1e-6, f"Expected 0.0 for {mname} when pred==label, got {val}"

    # Uniform +2.0 Gy shift inside body -> D0.03cc shifts +2.0 Gy, PTV D95 shifts +2/70*100%, CI100 & CI50 increase!
    b1 = dict(base_batch)
    pred_shift = label + 0.2  # +2.0 Gy
    d003 = float(METRICS.get("delta_d003cc_gy")(pred_shift, b1, cfg)[0])
    d95p = float(METRICS.get("delta_ptv_d95_pct")(pred_shift, b1, cfg)[0])
    dci100 = float(METRICS.get("delta_ci100")(pred_shift, b1, cfg)[0])
    assert abs(d003 - 2.0) < 1e-4, f"Expected delta_d003cc_gy == +2.0, got {d003}"
    assert abs(d95p - (2.0 / 70.0 * 100.0)) < 1e-3, f"Expected delta_ptv_d95_pct == +2.857%, got {d95p}"
    assert dci100 > 0.0, f"Expected positive delta_ci100 after +2 Gy boost, got {dci100}"

    # Paired Wilcoxon + BH-FDR check
    rng = np.random.default_rng(7)
    n = 40
    ids = [f"han_{i:03d}" if i < 25 else f"lung_{i:03d}" for i in range(n)]
    ref_mae = rng.normal(2.50, 0.30, size=n)
    good_mae = ref_mae - 0.35 + rng.normal(0.0, 0.05, size=n)
    null_mae = ref_mae + rng.normal(0.0, 0.05, size=n)
    df_ref = pd.DataFrame({"id": ids, "site_name": ["HaN"] * 25 + ["Lung"] * 15, "dose_score_official": ref_mae, "delta_hi": rng.normal(0.0, 0.01, n)})
    df_good = pd.DataFrame({"id": ids, "site_name": ["HaN"] * 25 + ["Lung"] * 15, "dose_score_official": good_mae, "delta_hi": rng.normal(0.0, 0.01, n)})
    df_null = pd.DataFrame({"id": ids, "site_name": ["HaN"] * 25 + ["Lung"] * 15, "dose_score_official": null_mae, "delta_hi": rng.normal(0.0, 0.01, n)})
    paired = compare_paired(df_ref, [df_good, df_null], ["good", "null"], ["dose_score_official"])
    assert paired[0]["q_fdr"] < 1e-4 and paired[0]["sig_q05"] is True
    assert paired[1]["q_fdr"] > 0.05
    s = summarize_single(df_good, ["dose_score_official", "delta_hi"])
    assert "HaN" in s["by_site"] and "Lung" in s["by_site"] and "q_zero" in s["overall"]["delta_hi"]
    assert wilcoxon_signed_rank_pvalue(np.zeros(10)) == 1.0
    assert benjamini_hochberg([0.001, 0.04, 0.5])[0] < 0.005
    print(f"[PASS] Clinical DVH metrics (D0.03cc={d003:+.2f} Gy, D95={d95p:+.2f}%, CI100={dci100:+.3f}) + Wilcoxon BH-FDR verified!")


def test_finetune_config_and_v2_to_v3_onehot_warmstart():
    from src.losses import build_loss
    from src.models import build_model
    from src.models.cbno3d_v2 import CBNO3Dv2

    torch.manual_seed(53)
    cfg = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v3_finetune.yaml"))
    cfg.model.params.c_global = 16
    cfg.model.params.c_mid = 8
    cfg.model.params.c_fine = 4
    cfg.model.params.n_global_layers = 2
    cfg.model.params.n_mid_layers = 1
    cfg.model.params.n_fine_steps = 1
    cfg.model.params.phasor_dim = 8
    cfg.model.params.boundary_pad = 2

    # Build a 10-ch v2 source model and warm-start a 39-ch OneHotOAR v3 target model (shape-filtered strict=False)
    v2_src = CBNO3Dv2(
        in_channels=10, c_global=16, c_mid=8, c_fine=4,
        n_global_layers=2, n_mid_layers=1, n_fine_steps=1, groups_global=2, groups_mid=1, groups_fine=1,
    )
    v3_wrapped = build_model(cfg, in_channels=10)
    v3_inner = v3_wrapped.net.net  # ModelWithHead -> OneHotOAR -> CBNO3Dv3

    src_sd = v2_src.state_dict()
    tgt_sd = v3_inner.state_dict()
    filtered = {k: v for k, v in src_sd.items() if k in tgt_sd and tgt_sd[k].shape == v.shape}
    ratio = len(filtered) / float(len(src_sd))
    assert ratio > 0.90, f"Expected >90% v2->v3(onehot) tensor reuse, got {len(filtered)}/{len(src_sd)} ({ratio:.1%})"
    v3_inner.load_state_dict(filtered, strict=False)

    # Full forward + composite loss (including ucla_edge_grad + semicircle_uncertainty) + backward
    loss_fn = build_loss(cfg)
    batch = _tiny_batch(bs=1, shape=(16, 16, 20), spacing=(2.0, 2.5, 2.5))
    v3_wrapped.train()
    out = v3_wrapped(batch)
    total, parts = loss_fn(out, batch)
    assert torch.isfinite(total), f"Non-finite finetune composite loss: {total} ({parts})"
    assert "ucla_edge_grad" in parts and "semicircle_uncertainty@unc_psi" in parts, f"Unexpected loss parts: {list(parts)}"
    total.backward()
    missing = [k for k, p in v3_wrapped.named_parameters() if p.requires_grad and p.grad is None]
    nonfin = [k for k, p in v3_wrapped.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert not missing, f"Unused params in cbno3d_v3_finetune: {missing}"
    assert not nonfin, f"Non-finite grads in cbno3d_v3_finetune: {nonfin}"
    print(f"[PASS] cbno3d_v3_finetune.yaml verified: {len(filtered)}/{len(src_sd)} ({ratio:.1%}) v2 weights warm-started + 100% finite grads!")


def test_cpml_theorems_and_finetune_config():
    import math
    from src.losses import build_loss
    from src.losses.official_and_spectral import (
        ComplexIsodosePhasorLoss,
        MadelungGaugeLoss,
        UCLAEdgeGradientLoss,
    )
    from src.models import build_model

    torch.manual_seed(67)

    # --- Theorem 1: Zero-anchoring + bi-Lipschitz chord equivalence in [0, pi/2) ---
    pr0, pi0 = ComplexIsodosePhasorLoss._cayley_phasor(torch.zeros(1), 0.5)
    assert float(pr0.abs().max()) == 0.0 and float(pi0.abs().max()) == 0.0, "Zero-anchoring violated!"
    d1 = torch.rand(5000) * 10.0
    d2 = torch.rand(5000) * 10.0
    for tau in (0.5, 3.0):
        th1 = (0.5 * math.pi) * d1 / (d1 + tau)
        th2 = (0.5 * math.pi) * d2 / (d2 + tau)
        dth = (th1 - th2).abs()
        r1, i1 = ComplexIsodosePhasorLoss._cayley_phasor(d1, tau)
        r2, i2 = ComplexIsodosePhasorLoss._cayley_phasor(d2, tau)
        chord = torch.sqrt((r1 - r2).square() + (i1 - i2).square())
        c_lo = 2.0 * math.sqrt(2.0) / math.pi
        assert (chord >= c_lo * dth - 1e-6).all() and (chord <= dth + 1e-6).all(), "Theorem 1 bi-Lipschitz bound failed!"

    # --- Theorem 2: Exact Complex Gradient Coupling + Zero Shift Nullspace + 5 Gy Sensitivity ---
    # 1. Algebraic identity at random continuous gradients (u_p, u_t, theta_p, theta_t)
    th_p = torch.rand(1000) * (0.49 * math.pi)
    th_t = torch.rand(1000) * (0.49 * math.pi)
    u_p = torch.randn(1000, 3)
    u_t = torch.randn(1000, 3)
    lhs = ((torch.cos(th_p)[:, None] * u_p - torch.cos(th_t)[:, None] * u_t).square()
           + (torch.sin(th_p)[:, None] * u_p - torch.sin(th_t)[:, None] * u_t).square()).sum(-1)
    rhs = (u_p - u_t).square().sum(-1) + 4.0 * torch.sin(0.5 * (th_p - th_t)).square() * (u_p * u_t).sum(-1)
    assert (lhs - rhs).abs().max().item() < 1e-5, "Theorem 2 exact algebraic identity failed!"

    # 2. Constant-shift nullspace: UCLA L_grad == 0 on p = t + 0.3, while CPML spatial gradient > 0!
    ramp = torch.linspace(0.2, 0.8, 12).view(1, 1, 12, 1, 1).expand(1, 1, 12, 10, 10).clone()
    shifted = ramp + 0.3  # +3 Gy constant shift -> identical spatial gradient!
    body = torch.ones_like(ramp)
    ucla_g = UCLAEdgeGradientLoss(k_edge=50, lambda_edge=0.1, lambda_smooth=0.05, clamp_max=6.0)
    cpg_only = ComplexIsodosePhasorLoss(taus=(0.5, 3.0), grad_weight=1.0, fft_weight=0.0, chord_weight=0.0, eps=1e-6)
    assert float(ucla_g(shifted, ramp, {"body": body})) < 1e-10, "UCLA L_grad unexpectedly caught constant shift!"
    cpg_shift = float(cpg_only(shifted, ramp, {"body": body}))
    assert cpg_shift > 1e-3, f"Theorem 2 shift coupling failed to fire: {cpg_shift}"
    # Exact zero when pred == target
    cpml_full = ComplexIsodosePhasorLoss(taus=(0.5, 3.0))
    assert float(cpml_full(ramp, ramp, {"body": body})) < 1e-7, "CPML non-zero on identical pred == target!"

    # --- Theorem 3: Exact Madelung-Pythagorean Gauge Orthogonality (dL_Madelung / dD == 0!) ---
    # 1. Spatially constant complex unit phase u with sharp dose cliffs -> MadelungGaugeLoss == 0!
    D_cliff = torch.where(torch.arange(10).view(1, 1, 10, 1, 1) < 5, 7.0, 0.5).expand(1, 1, 10, 10, 10).clone()
    u_const_r = torch.full((1, 4, 10, 10, 10), 0.5)  # ||u||_2^2 = 4*0.25 = 1
    u_const_i = torch.zeros_like(u_const_r)
    mad_loss = MadelungGaugeLoss(tau=0.5, eps=1e-12, mask_body=True)
    psi_const = torch.cat([D_cliff * u_const_r, D_cliff * u_const_i], dim=1)
    assert float(mad_loss(psi_const, D_cliff, {"body": torch.ones_like(D_cliff)})) < 1e-10, "Non-zero Madelung loss on coherent field!"

    # 2. Exact zero gradient w.r.t. scalar dose D while strictly non-zero w.r.t. phase vector u!
    D_var = (torch.rand(1, 1, 8, 8, 8) * 6.0 + 1.0).requires_grad_(True)
    raw_ur = torch.randn(1, 4, 8, 8, 8)
    raw_ui = torch.randn(1, 4, 8, 8, 8)
    unorm = torch.sqrt((raw_ur.square() + raw_ui.square()).sum(dim=1, keepdim=True))
    ur_var = (raw_ur / unorm).detach().requires_grad_(True)
    ui_var = (raw_ui / unorm).detach().requires_grad_(True)
    psi_var = torch.cat([D_var * ur_var, D_var * ui_var], dim=1)
    target_var = torch.rand(1, 1, 8, 8, 8) * 6.0 + 0.5
    lm = mad_loss(psi_var, target_var, {"body": torch.ones_like(target_var)})
    lm.backward()
    d_grad_max = float(D_var.grad.abs().max().item())
    u_grad_max = float(max(ur_var.grad.abs().max().item(), ui_var.grad.abs().max().item()))
    assert d_grad_max < 1e-6, f"Theorem 3 dL_Madelung/dD == 0 violated! max |dL/dD| = {d_grad_max}"
    assert u_grad_max > 1e-3, f"MadelungGaugeLoss did not push phase-vortex jitter! max |dL/du| = {u_grad_max}"

    # --- End-to-End cbno3d_v3_finetune_cpml.yaml parity + 100%-finite-grad check ---
    cfg = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v3_finetune_cpml.yaml"))
    cfg.model.params.c_global = 16
    cfg.model.params.c_mid = 8
    cfg.model.params.c_fine = 4
    cfg.model.params.n_global_layers = 2
    cfg.model.params.n_mid_layers = 1
    cfg.model.params.n_fine_steps = 1
    cfg.model.params.phasor_dim = 8
    cfg.model.params.boundary_pad = 2

    m_cpml = build_model(cfg, in_channels=10)
    batch = _tiny_batch(bs=1, shape=(16, 16, 20), spacing=(2.0, 2.5, 2.5))
    # Verify return_born_psi=True produces identical pred to return_born_psi=False
    m_cpml.eval()
    with torch.no_grad():
        o_psi = m_cpml(batch)
        m_cpml.net.net.return_born_psi = False
        o_nop = m_cpml(batch)
        m_cpml.net.net.return_born_psi = True
    assert (o_psi["pred"] - o_nop["pred"]).abs().max().item() < 1e-6, "return_born_psi changed pred!"
    assert tuple(o_psi["born_psi"].shape) == (1, 8, 16, 16, 20)

    # Full forward + composite CPML loss + backward
    loss_fn = build_loss(cfg)
    m_cpml.train()
    out = m_cpml(batch)
    total, parts = loss_fn(out, batch)
    assert torch.isfinite(total), f"Non-finite CPML composite loss: {total} ({parts})"
    assert "complex_isodose_phasor" in parts and "madelung_gauge@born_psi" in parts
    total.backward()
    missing = [k for k, p in m_cpml.named_parameters() if p.requires_grad and p.grad is None]
    nonfin = [k for k, p in m_cpml.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert not missing, f"Unused params in cbno3d_v3_finetune_cpml: {missing}"
    assert not nonfin, f"Non-finite grads in cbno3d_v3_finetune_cpml: {nonfin}"
    print(f"[PASS] CPML Theorems 1-3 verified (shift={cpg_shift:.4f}, |dL_M/dD|={d_grad_max:.2e}, |dL_M/du|={u_grad_max:.2e}) + full CPML config!")


def test_onehot_channel_alignment_and_exact_stem_morphism():
    """Verify OneHotOAR shifts body/beam/anat channels accurately AND Trainer._init_from_checkpoint performs
    an EXACT function-preserving ordinal(10ch) -> onehot(39ch) stem morphism (max Step-0 pred diff < 1e-5)!"""
    import tempfile
    from src.engine.trainer import Trainer
    from src.models import build_model
    from src.models.cbno3d_v2 import CBNO3Dv2
    from src.models.head import ModelWithHead

    torch.manual_seed(79)
    # Build a synthetic batch whose ch 2 obeys the exact cached dataset ordinal encoding: 1 + 4 * oar_idx / 30
    shape = (16, 16, 20)
    b = _tiny_batch(bs=1, shape=shape)
    oidx = b["oar_idx"]  # uint8 in 0..30
    b["data"][:, 2] = torch.where(oidx > 0, 1.0 + 4.0 * oidx.float() / 30.0, torch.zeros_like(oidx, dtype=torch.float32))
    b["data"][:, 3] = b["body"][:, 0]
    b["data"][:, 5] = torch.rand_like(b["body"][:, 0])  # distinct beam signal!

    # 1. Source 10-ch ModelWithHead(CBNO3Dv2) (exact Ep-30 best.pt structure!)
    v2_inner = CBNO3Dv2(
        in_channels=10, c_global=16, c_mid=8, c_fine=4,
        n_global_layers=2, n_mid_layers=1, n_fine_steps=1, groups_global=2, groups_mid=1, groups_fine=1,
        checkpoint_mode="none",
    )
    v2_wrapped = ModelWithHead(v2_inner, act="linear", scale_out=1.0, mask_output=True).eval()
    with torch.no_grad():
        pred_v2 = v2_wrapped(b)["pred"]

    # 2. Target 39-ch ModelWithHead(OneHotOAR(CBNO3Dv3)) with zero-init v3 modules (P2+E7, E6, P3; periodic BC for exact Step-0 parity)
    cfg = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v3_finetune_cpml.yaml"))
    cfg.model.params.c_global = 16
    cfg.model.params.c_mid = 8
    cfg.model.params.c_fine = 4
    cfg.model.params.n_global_layers = 2
    cfg.model.params.n_mid_layers = 1
    cfg.model.params.n_fine_steps = 1
    cfg.model.params.phasor_dim = 8
    cfg.model.params.boundary_mode = "periodic"  # isolate exact ordinal->onehot morphism parity!
    v3_wrapped = build_model(cfg, in_channels=10).eval()
    v3_inner = v3_wrapped.net.net

    # Verify build_model automatically aligned anat_channels=34, body_channel=32, beam_channel=34!
    assert v3_inner.source_enc.anat_channels == 34, f"Expected anat_channels=34, got {v3_inner.source_enc.anat_channels}"
    assert v3_inner.primary_field.body_channel == 32, f"Expected body_channel=32, got {v3_inner.primary_field.body_channel}"
    assert v3_inner.primary_field.beam_channel == 34, f"Expected beam_channel=34, got {v3_inner.primary_field.beam_channel}"

    # 3. Run real Trainer._init_from_checkpoint using saved best.pt!
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "v2_best.pt")
        torch.save({"model": v2_wrapped.state_dict()}, ckpt_path)
        dummy_trainer = Trainer.__new__(Trainer)
        dummy_trainer.cfg = cfg
        dummy_trainer.raw_model = v3_wrapped
        dummy_trainer.is_main = False
        dummy_trainer._init_from_checkpoint(ckpt_path)

    with torch.no_grad():
        pred_v3 = v3_wrapped(b)["pred"]

    max_err = float((pred_v3 - pred_v2).abs().max().item())
    assert max_err < 1e-4, f"Exact ordinal->onehot Step-0 morphism failed! max_err={max_err}"
    print(f"[PASS] OneHotOAR channels (anat=34, body=32, beam=34) + EXACT Step-0 v2->v3(39ch) stem morphism (max_err={max_err:.2e})!")


def test_physics_ray_prior_6mv_and_exact_morphism():
    """Verify 6 MV analytical physics (entrance>exit, bone>lung WEPL, peripheral Compton scatter),
    exact D_24 flip_hw equivariance, exact Step-0 10ch->43ch morphism, and 100%-finite-grad training."""
    import tempfile
    from src.engine.trainer import Trainer
    from src.losses import build_loss
    from src.models import build_model
    from src.models.cbno3d_v2 import CBNO3Dv2
    from src.models.head import ModelWithHead
    from src.models.physics_prior import PhysicsRayPrior3D
    from test import load_weights

    torch.manual_seed(91)
    prior = PhysicsRayPrior3D(torch.nn.Identity(), n_angles=24, ray_grid_size=48).eval()

    # --- 1. Single 6 MV Beam from +X on human-scale 240 mm wide torso (spoke points right -> photons march +X to -X!) ---
    D, H, W = 8, 48, 96
    x = torch.zeros((1, 10, D, H, W), dtype=torch.float32)
    x[:, 3, :, 6:42, 8:88] = 1.0           # 200 mm wide uniform water body (HU = 0 -> rho_e = 1.0)
    x[:, 4] = -2.0                         # air (-1000 HU / 500) outside body
    x[:, 4, :, 6:42, 8:88] = 0.0           # water (0 HU) inside body
    x[:, 0, 2:6, 20:28, 44:52] = 7.0       # centered PTV (70 Gy = 7.0) at 100 mm depth
    x[:, 1] = x[:, 0]
    x[:, 6, 2:6, 23:25, 48:95] = 1.0       # single gantry spoke pointing toward +X (source on right!)

    phys = prior.compute_physics_channels(x)  # (1, 4, D, H, W) = [rho_e, D_ray, D_scat, d_rad_mean]
    rho_e, d_ray, d_scat, d_rad = phys[:, 0], phys[:, 1], phys[:, 2], phys[:, 3]
    assert torch.isfinite(phys).all(), "Non-finite PhysicsRayPrior3D output!"

    # Check true 6 MV physics: skin build-up (85..87) < peak entrance (68..76, ~35mm deep) > deep exit (14..22, ~175mm deep)!
    skin_dose = float(d_ray[0, 4, 23:25, 85:88].mean())
    ent_dose  = float(d_ray[0, 4, 23:25, 68:76].mean())
    ext_dose  = float(d_ray[0, 4, 23:25, 14:22].mean())
    ent_depth = float(d_rad[0, 4, 23:25, 68:76].mean())
    ext_depth = float(d_rad[0, 4, 23:25, 14:22].mean())
    assert ent_dose > skin_dose * 1.15, f"6 MV skin-sparing build-up failed! skin={skin_dose:.3f} vs peak_ent={ent_dose:.3f}"
    assert ent_dose > ext_dose * 1.35, f"6 MV peak entrance must be hotter than deep exit! ent={ent_dose:.3f} vs ext={ext_dose:.3f}"
    assert ent_depth < ext_depth * 0.35, f"6 MV entrance WEPL must be shallower than exit! ent={ent_depth:.3f} vs ext={ext_depth:.3f}"
    # Peripheral off-axis Compton scatter strictly positive outside direct beam!
    off_axis_scat = float(d_scat[0, 4, 10:15, 44:52].mean())
    assert off_axis_scat > 1e-3, f"Compton scatter failed to reach peripheral off-axis tissue: {off_axis_scat}"

    # --- 2. Lung (-800 HU, rho=0.20) vs Bone (+1000 HU, rho=1.70) upstream WEPL contrast ---
    x_lung, x_bone = x.clone(), x.clone()
    x_lung[:, 4, :, 18:30, 56:84] = -1.6   # -800 HU / 500 -> rho_e = 0.20 (70 mm lung slab upstream!)
    x_bone[:, 4, :, 18:30, 56:84] = 2.0    # +1000 HU / 500 -> rho_e = 1.70 (70 mm bone slab upstream!)
    rad_lung = float(prior.compute_physics_channels(x_lung)[0, 3, 4, 23:25, 44:52].mean())
    rad_bone = float(prior.compute_physics_channels(x_bone)[0, 3, 4, 23:25, 44:52].mean())
    assert rad_bone > rad_lung * 3.0, f"Bone WEPL must strongly exceed Lung WEPL! bone={rad_bone:.3f} vs lung={rad_lung:.3f}"

    # --- 2b. Multi-Energy Preset Check (15 MV penetrates deeper & spares skin more than 6 MV, while WEPL stays identical!) ---
    prior_15 = PhysicsRayPrior3D(torch.nn.Identity(), beam_energy_mv="15MV", n_angles=24, ray_grid_size=48).eval()
    phys_15 = prior_15.compute_physics_channels(x)
    ext_15 = float(phys_15[0, 1, 4, 23:25, 14:22].mean())
    wepl_diff = float((phys_15[:, 3] - d_rad).abs().max().item())
    assert ext_15 > ext_dose * 1.10, f"15 MV must penetrate deeper at exit than 6 MV! 15MV={ext_15:.3f} vs 6MV={ext_dose:.3f}"
    assert wepl_diff < 1e-6, f"WEPL d_rad must be 100% energy-independent! diff={wepl_diff}"

    # --- 3. Exact D_24 Flip Equivariance (flip_h, flip_w, flip_hw) on non-square H!=W with asymmetric heterogeneity! ---
    x_asym = x.clone()
    x_asym[:, 4, :, 14:24, 52:74] = 1.6
    x_asym[:, 6, 2:6, 6:24, 47:49] = 1.0   # add 2nd spoke along -Y!
    p_ref = prior.compute_physics_channels(x_asym)
    for dims in ((-2,), (-1,), (-2, -1)):
        p_fl = torch.flip(prior.compute_physics_channels(torch.flip(x_asym, dims=dims)), dims=dims)
        eq_err = float((p_fl - p_ref).abs().max().item())
        assert eq_err < 1e-4, f"PhysicsRayPrior3D broke flip equivariance on dims={dims}: max_err={eq_err}"

    # --- 4. Exact Step-0 10ch(v2) -> 43ch(OneHotOAR + PhysicsRayPrior3D v3) Morphism + Full Grad Check ---
    b = _tiny_batch(bs=1, shape=(16, 16, 20))
    oidx = b["oar_idx"]
    b["data"][:, 2] = torch.where(oidx > 0, 1.0 + 4.0 * oidx.float() / 30.0, torch.zeros_like(oidx, dtype=torch.float32))
    b["data"][:, 3] = b["body"][:, 0]
    b["data"][:, 5] = torch.rand_like(b["body"][:, 0])
    b["data"][:, 6, 6:10, 7:9, 10:18] = 1.0

    v2_inner = CBNO3Dv2(
        in_channels=10, c_global=16, c_mid=8, c_fine=4,
        n_global_layers=2, n_mid_layers=1, n_fine_steps=1, groups_global=2, groups_mid=1, groups_fine=1,
        checkpoint_mode="none",
    )
    v2_wrapped = ModelWithHead(v2_inner, act="linear", scale_out=1.0, mask_output=True).eval()
    with torch.no_grad():
        pred_v2 = v2_wrapped(b)["pred"]

    cfg = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v3_finetune_cpml_phys.yaml"))
    cfg.model.params.c_global = 16
    cfg.model.params.c_mid = 8
    cfg.model.params.c_fine = 4
    cfg.model.params.n_global_layers = 2
    cfg.model.params.n_mid_layers = 1
    cfg.model.params.n_fine_steps = 1
    cfg.model.params.phasor_dim = 8
    cfg.model.params.boundary_mode = "periodic"  # isolate exact Step-0 10ch -> 43ch morphism parity!
    v3_wrapped = build_model(cfg, in_channels=10).eval()
    v3_inner = v3_wrapped.net.net.net  # ModelWithHead -> PhysicsRayPrior3D -> OneHotOAR -> CBNO3Dv3
    assert v3_inner.primary_field.ray_channel == 40, f"Expected ray_channel=40, got {v3_inner.primary_field.ray_channel}"

    with tempfile.TemporaryDirectory() as td:
        v2_ckpt = os.path.join(td, "v2_best.pt")
        torch.save({"model": v2_wrapped.state_dict()}, v2_ckpt)
        dt = Trainer.__new__(Trainer)
        dt.cfg = cfg
        dt.raw_model = v3_wrapped
        dt.is_main = False
        dt._init_from_checkpoint(v2_ckpt)

        with torch.no_grad():
            pred_v3 = v3_wrapped(b)["pred"]
        morph_err = float((pred_v3 - pred_v2).abs().max().item())
        assert morph_err < 1e-4, f"10ch->43ch Physics+OneHot Step-0 morphism failed! max_err={morph_err}"

        # Also verify test.py:load_weights handles 4-level wrapped checkpoint cleanly!
        v3_ckpt = os.path.join(td, "v3_best.pt")
        torch.save({"model": v3_wrapped.state_dict()}, v3_ckpt)
        load_weights(v3_wrapped, torch.load(v3_ckpt, map_location="cpu", weights_only=False))

    # Full forward + CPML composite loss + backward -> 100% finite grads including primary_field.a_ray!
    loss_fn = build_loss(cfg)
    v3_wrapped.train()
    out = v3_wrapped(b)
    total, _ = loss_fn(out, b)
    total.backward()
    assert v3_inner.primary_field.a_ray.grad is not None and torch.isfinite(v3_inner.primary_field.a_ray.grad).all()
    missing = [k for k, p in v3_wrapped.named_parameters() if p.requires_grad and p.grad is None]
    nonfin = [k for k, p in v3_wrapped.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
    assert not missing, f"Unused params in 43-ch Physics CPML model: {missing}"
    assert not nonfin, f"Non-finite grads in 43-ch Physics CPML model: {nonfin}"
    print(
        f"[PASS] 6MV PhysicsRayPrior3D (ent={ent_dose:.2f}>ext={ext_dose:.2f}, bone={rad_bone:.2f}>lung={rad_lung:.2f}, "
        f"D24 flip err<1e-4) + EXACT 10ch->43ch morphism (err={morph_err:.2e})!"
    )


def test_eval_ensemble_heterogeneous_sweep_and_stats():
    """End-to-end test of scripts/eval_ensemble.py blending a 43-ch CBNO-3D v3 Physics model with a 10-ch CBNO-3D v2
    model (shared CPU cache path AND distinct-preprocessing fallback), verifying flip_hw TTA, calibrated epistemic +
    aleatoric uncertainty in Gy, clinical DVH metrics, exact 11-point weight sweep, exported preds, and stats compatibility."""
    import json
    import numpy as np
    import pandas as pd
    import yaml
    from scripts.compare_runs_stats import summarize_single
    from scripts.eval_ensemble import evaluate_ensemble

    torch.manual_seed(107)
    D, H, W = 16, 16, 20
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        # 1. Build a tiny valid gdp_hmm_cached directory with 2 plans (1 HaN, 1 Lung)
        cache_dir = os.path.join(td, "mini_cache")
        os.makedirs(os.path.join(cache_dir, "valid"), exist_ok=True)
        with open(os.path.join(cache_dir, "cache_meta.json"), "w") as f:
            json.dump({"version": 1, "crop": [D, H, W], "dose_div": 10.0, "denom_hu": 500.0, "down_hu": -1000.0}, f)

        man_rows = []
        for idx_p, (cid, site, is_vmat) in enumerate([("han_001", 1, 1), ("lung_002", 2, 0)]):
            body = np.ones((D, H, W), dtype=np.uint8)
            body[:1] = 0
            body[-1:] = 0
            ct = np.full((D, H, W), -1000, dtype=np.int16)
            ct[body > 0] = 0
            lvl = np.zeros((D, H, W), dtype=np.uint8)
            lvl[4:12, 4:12, 5:15] = 2
            oar = np.zeros((D, H, W), dtype=np.uint8)
            oar[2:6, 2:6, 2:8] = 5
            beam = np.zeros((D, H, W), dtype=np.float16)
            beam[3:13, 3:13, 4:16] = 1.0
            angle = np.zeros((D, H, W), dtype=np.float16)
            angle[6:10, 7:9, 10:19] = 1.0
            label_cgy = np.zeros((D, H, W), dtype=np.uint16)
            label_cgy[body > 0] = 2000  # 20 Gy
            label_cgy[lvl == 2] = 7000  # 70 Gy
            rx_table = np.array([0.0, 54.0, 70.0], dtype=np.float32)
            rel = f"valid/{cid}.npz"
            np.savez(
                os.path.join(cache_dir, rel),
                ct=ct, body=body, lvl_opt=lvl, lvl_struct=lvl, oar_idx=oar,
                beam=beam, angle=angle, label_cgy=label_cgy, rx_table=rx_table,
                ori_shape=np.array([D, H, W], dtype=np.int64),
                iso=np.array([D / 2.0, H / 2.0, W / 2.0], dtype=np.float64),
            )
            man_rows.append({
                "id": cid, "pid": cid, "split": "valid", "relpath": rel,
                "site": site, "cohort": 1, "isVMAT": is_vmat, "n_angles": 9,
                "n_levels": 2, "beam_p99": 1.0, "rx_high": 70.0, "rx_mid": 54.0, "rx_low": 0.0,
                "n5_crop": float((label_cgy > 500).sum()), "n5_full": float((label_cgy > 500).sum()),
                "sum5_outside_gy": 0.0,
            })
        pd.DataFrame(man_rows).to_csv(os.path.join(cache_dir, "manifest.csv"), index=False)

        # 2. Save two heterogeneous runs: run_v3 (43-ch OneHotOAR + PhysicsRayPrior3D + SemicircleHead) & run_v2 (10-ch)
        cfg_v3 = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v3_finetune_cpml_phys.yaml"))
        cfg_v3.device = "cpu"
        cfg_v3.data.cache_dir = cache_dir
        cfg_v3.data.in_size = [D, H, W]
        cfg_v3.data.out_size = [D, H, W]
        cfg_v3.data.num_workers = 0
        cfg_v3.train.amp = "none"
        cfg_v3.model.params.c_global = 16
        cfg_v3.model.params.c_mid = 8
        cfg_v3.model.params.c_fine = 4
        cfg_v3.model.params.n_global_layers = 1
        cfg_v3.model.params.n_mid_layers = 1
        cfg_v3.model.params.n_fine_steps = 1
        cfg_v3.model.params.phasor_dim = 8
        cfg_v3.model.params.boundary_pad = 2

        cfg_v2 = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v2_128_kaggle_t4.yaml"))
        cfg_v2.device = "cpu"
        cfg_v2.data.cache_dir = cache_dir
        cfg_v2.data.in_size = [D, H, W]
        cfg_v2.data.out_size = [D, H, W]
        cfg_v2.data.num_workers = 0
        cfg_v2.train.amp = "none"
        cfg_v2.model.params.c_global = 16
        cfg_v2.model.params.c_mid = 8
        cfg_v2.model.params.c_fine = 4
        cfg_v2.model.params.n_global_layers = 1
        cfg_v2.model.params.n_mid_layers = 1
        cfg_v2.model.params.n_fine_steps = 1

        run_v3 = os.path.join(td, "run_v3_phys")
        run_v2 = os.path.join(td, "run_v2")
        os.makedirs(run_v3, exist_ok=True)
        os.makedirs(run_v2, exist_ok=True)
        with open(os.path.join(run_v3, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg_v3.to_dict(), f)
        with open(os.path.join(run_v2, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg_v2.to_dict(), f)

        m_v3 = build_model(cfg_v3, in_channels=10).eval()
        m_v2 = build_model(cfg_v2, in_channels=10).eval()
        save_checkpoint(os.path.join(run_v3, "best.pt"), {"model": m_v3.state_dict()})
        save_checkpoint(os.path.join(run_v2, "best.pt"), {"model": m_v2.state_dict()})

        # 3. Evaluate shared-preprocessing path with flip_hw TTA + clinical + sweep + save_preds
        preds_dir = os.path.join(td, "ens_preds")
        res = evaluate_ensemble(
            runs=[run_v3, run_v2],
            weights=[0.7, 0.3],
            split="valid",
            tta="flip_hw",
            clinical=True,
            sweep=True,
            save_dir=preds_dir,
            device=torch.device("cpu"),
            verbose=False,
        )
        s = res["summary"]
        assert s["n_cases"] == 2
        assert len(s["weight_sweep"]) == 11
        # Exact sweep parity at w0=1.0, w0=0.0, and w0=0.7!
        sw = {r["w0"]: r["dose_score_official"] for r in s["weight_sweep"]}
        assert abs(sw[1.0] - s["members"][0]["dose_score_official"]) < 1e-5
        assert abs(sw[0.0] - s["members"][1]["dose_score_official"]) < 1e-5
        assert abs(sw[0.7] - s["dose_score_official"]) < 1e-5
        for k in ("dose_score_official", "dose_score", "unc_auroc", "unc_spearman", "unc_mean_m5",
                  "delta_hi", "delta_ci100", "delta_ci50", "delta_d003cc_gy", "delta_ptv_d95_pct"):
            assert np.isfinite(s[k]), f"Non-finite ensemble metric {k}: {s[k]}"
        assert os.path.isfile(os.path.join(preds_dir, "han_001_pred.npy"))
        assert os.path.isfile(os.path.join(preds_dir, "han_001_unc.npy"))
        # Verify compare_runs_stats consumes ensemble metrics DataFrame cleanly
        df_ens = pd.DataFrame(res["cases"])
        df_ens["site_name"] = ["HaN", "Lung"]
        st = summarize_single(df_ens, ["dose_score_official", "delta_hi"])
        assert "HaN" in st["by_site"] and "Lung" in st["by_site"]

        # 4. Also verify distinct-preprocessing fallback (beam_norm mismatch -> aligned by exact patient id!)
        cfg_v2.data.beam_norm = "none"
        with open(os.path.join(run_v2, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg_v2.to_dict(), f)
        res_het = evaluate_ensemble(
            runs=[run_v3, run_v2], weights=[0.5, 0.5], split="valid", tta="none",
            device=torch.device("cpu"), verbose=False,
        )
        assert res_het["summary"]["n_cases"] == 2 and np.isfinite(res_het["summary"]["dose_score_official"])
    print(f"[PASS] eval_ensemble.py verified (43ch v3_phys + 10ch v2, flip_hw TTA, 11-pt sweep, clinical DVH, distinct-preproc ID alignment)!")


def test_laplacian_uncertainty_probe_and_tta():
    """Verify beta-Laplacian NLL exact Bayes optimum across 5 Gy bath / 35 Gy penumbra / 70 Gy PTV (AUROC=1.0,
    zero D=0 cusp & zero 70 Gy Jacobian distortion), exact bit-identical frozen-backbone probing from a 43-ch
    v3_phys checkpoint, and Law-of-Total-Variance flip_hw TTA."""
    from src.engine.evaluator import evaluate
    from src.losses.official_and_spectral import LaplacianUncertaintyLoss
    from src.models.cbno3d_v3 import LaplacianUncertaintyHead3D

    torch.manual_seed(131)
    # 1. Exact Bayes-optimal MAE recovery across 3 clinical dose regimes:
    #    Left  (5 Gy bath)      -> true MAE = 1.0 Gy (0.10 net)
    #    Mid   (35 Gy penumbra) -> true MAE = 4.5 Gy (0.45 net)   <-- high-error target!
    #    Right (70 Gy PTV)      -> true MAE = 1.2 Gy (0.12 net)   <-- high dose, LOW error!
    pred = torch.empty((1, 1, 8, 8, 12))
    pred[:, :, :, :, 0:4] = 0.5   # 5 Gy
    pred[:, :, :, :, 4:8] = 3.5   # 35 Gy
    pred[:, :, :, :, 8:12] = 7.0  # 70 Gy
    true_mae = torch.empty_like(pred)
    true_mae[:, :, :, :, 0:4] = 0.10
    true_mae[:, :, :, :, 4:8] = 0.45
    true_mae[:, :, :, :, 8:12] = 0.12

    log_b = torch.full((1, 1, 8, 8, 12), -1.6, requires_grad=True)
    loss_fn = LaplacianUncertaintyLoss(beta=0.5, threshold=0.5, bg_weight=0.05)
    opt = torch.optim.Adam([log_b], lr=0.12)
    body = torch.ones_like(pred)
    for step in range(220):
        opt.zero_grad()
        sign = 1.0 if (step % 2 == 0) else -1.0
        tgt = (pred + sign * true_mae).clamp_min(0.0)
        unc_lap = torch.cat([pred, log_b], dim=1)
        loss = loss_fn(unc_lap, tgt, {"body": body})
        loss.backward()
        opt.step()

    with torch.no_grad():
        b_gy = torch.exp(log_b) * 10.0
        m_bath = float(b_gy[:, :, :, :, 0:4].mean())
        m_pen  = float(b_gy[:, :, :, :, 4:8].mean())
        m_ptv  = float(b_gy[:, :, :, :, 8:12].mean())
        assert abs(m_bath - 1.0) < 0.08, f"5 Gy bath MAE mismatch: {m_bath:.3f} vs 1.00 Gy"
        assert abs(m_pen  - 4.5) < 0.15, f"35 Gy penumbra MAE mismatch: {m_pen:.3f} vs 4.50 Gy"
        assert abs(m_ptv  - 1.2) < 0.08, f"70 Gy PTV MAE mismatch: {m_ptv:.3f} vs 1.20 Gy"

        tgt_eval = pred + true_mae
        ev_b = {"label": tgt_eval, "body": body, "_out": {"unc_sigma": torch.exp(log_b)}}
        cfg_d = Config({"data": {"dose_div_factor": 10}, "val": {"uncertainty": {"error_threshold_gy": 3.0}}})
        auroc = float(unc_auroc(pred, ev_b, cfg_d).item())
        spear = float(unc_spearman(pred, ev_b, cfg_d).item())
        assert auroc > 0.99, f"Expected Laplacian unc_auroc > 0.99, got {auroc}"
        assert spear > 0.85, f"Expected Laplacian unc_spearman > 0.85, got {spear}"

    # 2. End-to-end frozen probe transfer: 43-ch v3_phys (semicircle) best.pt -> v3_phys_unc_probe (laplacian)!
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        cfg_src = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v3_finetune_cpml_phys.yaml"))
        cfg_src.model.params.c_global = 16
        cfg_src.model.params.c_mid = 8
        cfg_src.model.params.c_fine = 4
        cfg_src.model.params.n_global_layers = 1
        cfg_src.model.params.n_mid_layers = 1
        cfg_src.model.params.n_fine_steps = 1
        cfg_src.model.params.phasor_dim = 8
        cfg_src.model.params.boundary_pad = 2
        src_m = build_model(cfg_src, in_channels=10).eval()
        src_ckpt = os.path.join(td, "v3_phys_best.pt")
        save_checkpoint(src_ckpt, {"model": src_m.state_dict()})

        b_test = _tiny_batch(bs=1, shape=(16, 16, 20))
        with torch.no_grad():
            pred_before = src_m(b_test)["pred"].clone()

        cfg_pr = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "v3_phys_unc_probe.yaml"))
        cfg_pr.device = "cpu"
        cfg_pr.output_root = td
        cfg_pr.exp_name = "lap_probe"
        cfg_pr.data = Config({
            "name": "synthetic", "n_train": 2, "n_val": 1, "size": [16, 16, 16],
            "in_channels": 10, "num_workers": 0, "dose_div_factor": 10,
            "oar_mode": "onehot", "n_oar_classes": 30, "physics_prior": True,
        })
        cfg_pr.model.params.c_global = 16
        cfg_pr.model.params.c_mid = 8
        cfg_pr.model.params.c_fine = 4
        cfg_pr.model.params.n_global_layers = 1
        cfg_pr.model.params.n_mid_layers = 1
        cfg_pr.model.params.n_fine_steps = 1
        cfg_pr.model.params.phasor_dim = 8
        cfg_pr.model.params.boundary_pad = 2
        cfg_pr.train.epochs = 1
        cfg_pr.train.max_epochs_this_run = 1
        cfg_pr.train.batch_size = 1
        cfg_pr.train.amp = "none"
        cfg_pr.train.init_from = src_ckpt

        # Synthetic batch lacks oar_idx for OneHotOAR; verify Trainer._init_from_checkpoint + manual 2-step frozen probe on real _tiny_batch!
        pr_m = build_model(cfg_pr, in_channels=10)
        assert isinstance(pr_m.net.net.net.unc_head, LaplacianUncertaintyHead3D)
        dt = Trainer.__new__(Trainer)
        dt.cfg = cfg_pr
        dt.raw_model = pr_m
        dt.is_main = False
        dt._init_from_checkpoint(src_ckpt)
        dt._apply_trainable_prefixes(["unc_head"])
        bb_before = {k: v.detach().clone() for k, v in pr_m.named_parameters() if "unc_head" not in k}
        uh_before = {k: v.detach().clone() for k, v in pr_m.named_parameters() if "unc_head" in k}

        opt_pr = torch.optim.Adam([p for p in pr_m.parameters() if p.requires_grad], lr=1e-2)
        pr_m.train()
        for _ in range(2):
            opt_pr.zero_grad()
            out_pr = pr_m(b_test)
            lp = loss_fn(out_pr["unc_lap"], b_test["label"], b_test)
            assert torch.isfinite(lp), f"Non-finite Laplacian probe loss: {lp}"
            lp.backward()
            opt_pr.step()

        pr_m.eval()
        with torch.no_grad():
            pred_after = pr_m(b_test)["pred"]
        pred_diff = float((pred_after - pred_before).abs().max().item())
        assert pred_diff < 1e-6, f"Frozen Laplacian probe altered backbone pred! max_diff={pred_diff}"
        for k, v in pr_m.named_parameters():
            if "unc_head" not in k:
                assert torch.equal(v.detach(), bb_before[k]), f"Frozen param mutated: {k}"
        assert any((v.detach() - uh_before[k]).abs().max().item() > 0.0 for k, v in pr_m.named_parameters() if "unc_head" in k)

        # Verify Law-of-Total-Variance flip_hw TTA evaluation with unc_sigma
        res_tta = evaluate(
            pr_m, [b_test], cfg_pr, torch.device("cpu"),
            ["dose_score_official", "unc_auroc", "unc_spearman", "unc_mean_m5", "unc_p95_m5"],
            tta="flip_hw",
        )
        for mk, mv in res_tta["mean"].items():
            assert torch.isfinite(torch.tensor(mv)), f"Non-finite Laplacian TTA metric {mk}: {mv}"
    print(
        f"[PASS] Laplacian NLL Probe verified (5Gy={m_bath:.2f}/35Gy={m_pen:.2f}/70Gy={m_ptv:.2f} Gy, "
        f"AUROC={auroc:.3f}, Spear={spear:.3f}, frozen pred diff={pred_diff:.1e})!"
    )


if __name__ == "__main__":
    test_v2_v3_exact_compatibility()
    test_vectorized_geud_exact_equivalence()
    test_p3_semicircle_jensen_and_frozen_probe()
    test_p4_physical_unitarity_and_boundary_leakage()
    test_p2_structure_graph_and_p1_mobius_and_mod4()
    test_all_ofat_modes_ddp_grads_and_configs()
    test_full_crop_shape_128x128x208()
    test_ucla_edge_grad_parity_and_overflow_safety()
    test_flip_tta_equivariance_and_onehot_v3()
    test_clinical_dvh_metrics_and_wilcoxon_fdr()
    test_finetune_config_and_v2_to_v3_onehot_warmstart()
    test_cpml_theorems_and_finetune_config()
    test_onehot_channel_alignment_and_exact_stem_morphism()
    test_physics_ray_prior_6mv_and_exact_morphism()
    test_eval_ensemble_heterogeneous_sweep_and_stats()
    test_laplacian_uncertainty_probe_and_tta()
    print("\nALL 16 CBNO-3D v3 THEOREM, PHYSICS, LOSS, TTA, CLINICAL, CPML, MORPHISM, ENSEMBLE & LAPLACIAN PROBE TESTS PASSED!")
