import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.preclinical_verify import (
    _clear_oar_bit_in_batch,
    _extract_oar_mask_from_batch,
    _make_synthetic_avoid_sphere,
    compute_3d_gamma_pass_rate,
    compute_deliverability_metrics,
    run_gate3_quality_audit,
)
from src.models.cbno3d_v4 import CBNO3Dv4
from src.models.head import OneHotOAR


def test_gamma_3d_exact_properties():
    torch.manual_seed(0)
    d, h, w = 24, 24, 24
    body = torch.ones((1, 1, d, h, w), dtype=torch.bool)
    zz, yy, xx = torch.meshgrid(
        torch.arange(d, dtype=torch.float32),
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    # Steep spherical target dose: 70 Gy inside r <= 5 vox, decaying outside
    r = torch.sqrt((zz - 12.0) ** 2 + (yy - 12.0) ** 2 + (xx - 12.0) ** 2)
    gt = (70.0 * torch.sigmoid(2.5 * (5.0 - r))).view(1, 1, d, h, w)

    # 1. Identical volumes -> 100% pass, mean_gamma == 0
    g_id = compute_3d_gamma_pass_rate(gt, gt, body, spacing_mm=(2.5, 2.5, 2.5), dd_pct=2.0, dta_mm=2.0)
    assert abs(g_id["pass_rate_pct"] - 100.0) < 1e-6, f"Expected 100%, got {g_id}"
    assert g_id["mean_gamma"] < 1e-6

    # 2. Pure +2.5% global dose shift -> passes 3%/3mm (100%), fails 2%/2mm on flat plateau
    dmax = float(gt.max().item())
    pred_shift_d = gt + 0.025 * dmax
    g33 = compute_3d_gamma_pass_rate(pred_shift_d, gt, body, spacing_mm=(2.5, 2.5, 2.5), dd_pct=3.0, dta_mm=3.0)
    g22 = compute_3d_gamma_pass_rate(pred_shift_d, gt, body, spacing_mm=(2.5, 2.5, 2.5), dd_pct=2.0, dta_mm=2.0)
    assert g33["pass_rate_pct"] > 99.9, f"Expected ~100% at 3%/3mm, got {g33}"
    assert g22["pass_rate_pct"] < 60.0, f"Expected <60% at 2%/2mm, got {g22}"
    assert abs(g22["p95_gamma"] - 1.25) < 1e-3, f"Flat plateau gamma must equal 2.5/2.0=1.25, got {g22}"

    # 3. Pure 1-voxel (2.5 mm) spatial shift -> passes 3%/3mm (2.5mm <= 3mm!), drops at 2%/2mm (2.5mm > 2mm!)
    pred_shift_x = torch.roll(gt, shifts=1, dims=-1)
    gx33 = compute_3d_gamma_pass_rate(pred_shift_x, gt, body, spacing_mm=(2.5, 2.5, 2.5), dd_pct=3.0, dta_mm=3.0)
    gx22 = compute_3d_gamma_pass_rate(pred_shift_x, gt, body, spacing_mm=(2.5, 2.5, 2.5), dd_pct=2.0, dta_mm=2.0)
    assert gx33["pass_rate_pct"] > 99.0, f"2.5mm shift must pass 3%/3mm, got {gx33}"
    assert gx22["pass_rate_pct"] < gx33["pass_rate_pct"] - 5.0, f"2.5mm shift must drop at 2%/2mm: {gx22} vs {gx33}"
    print("[PASS] test_gamma_3d_exact_properties:", gx33["pass_rate_pct"], "vs", gx22["pass_rate_pct"])


def test_deliverability_metrics_linear_ramp():
    d, h, w = 16, 16, 16
    body = torch.zeros((1, 1, d, h, w), dtype=torch.bool)
    body[:, :, 2:-2, 2:-2, 2:-2] = True
    xx = torch.arange(w, dtype=torch.float32).view(1, 1, 1, 1, w).expand(1, 1, d, h, w)
    # 2.5 mm voxel spacing, slope = 5.0 Gy/voxel -> exactly 2.0 Gy/mm!
    vol = (5.0 * xx) * body.float()
    res = compute_deliverability_metrics(vol, vol, body, spacing_mm=(2.5, 2.5, 2.5))
    assert res["n_negative_vox"] == 0
    assert res["outside_body_max_gy"] == 0.0
    assert abs(res["tv_ratio"] - 1.0) < 1e-5
    assert abs(res["pred_grad_p95_gymm"] - 2.0) < 0.05, f"Expected ~2.0 Gy/mm, got {res}"
    print("[PASS] test_deliverability_metrics_linear_ramp:", res["pred_grad_p95_gymm"], "Gy/mm")


def test_gate1_bit_clear_and_zeroshot_forward():
    d, h, w = 32, 32, 32
    x = torch.randn(1, 10, d, h, w)
    body = torch.ones(1, 1, d, h, w)
    ptv_lvl = torch.zeros(1, 1, d, h, w, dtype=torch.long)
    ptv_lvl[:, :, 12:18, 12:18, 12:18] = 1
    oar_bits = torch.zeros(1, 1, d, h, w, dtype=torch.int32)
    # Place overlapping SpinalCord_05 (bit 29) and ParotidCon (bit 21)
    oar_bits[:, :, 6:10, 6:10, 6:10] |= (1 << 29) | (1 << 21)

    batch = {
        "data": x,
        "body": body,
        "ptv_lvl": ptv_lvl,
        "oar_bits": oar_bits,
        "oar_idx": torch.full((1, 1, d, h, w), 30, dtype=torch.long),
        "cond": torch.tensor([[1.0, 1.0, 0.0]]),
        "spacing_mm": torch.tensor([[2.5, 2.5, 2.5]]),
    }

    omask = _extract_oar_mask_from_batch(batch, 29)
    assert int(omask.sum().item()) == 64

    b_blind = _clear_oar_bit_in_batch(batch, 29)
    assert int(_extract_oar_mask_from_batch(b_blind, 29).sum().item()) == 0
    assert int(_extract_oar_mask_from_batch(b_blind, 21).sum().item()) == 64  # overlapping bit preserved!

    # Synthetic avoid sphere placement
    pred_base = torch.full((1, 1, d, h, w), 25.0)
    sphere = _make_synthetic_avoid_sphere(pred_base, body > 0.5, ptv_lvl, oar_bits, False, (2.5, 2.5, 2.5), radius_mm=8.0)
    assert sphere is not None and int(sphere.sum().item()) >= 15

    # End-to-end forward through OneHotOAR + tiny CBNO3Dv4 with custom_oar_masks
    core = CBNO3Dv4(
        in_channels=10 - 1 + 30 + 4,
        c_global=16,
        c_mid=8,
        c_fine=4,
        n_global_layers=1,
        n_mid_layers=1,
        n_fine_steps=1,
        phasor_mode="open_set_graph",
        phasor_dim=8,
        has_open_set_roles=True,
        use_unc_head=True,
        unc_mode="laplacian",
        unc_hidden=8,
    )
    wrapped = OneHotOAR(core, n_classes=30, channel=2, open_set_roles=True).eval()
    b_zs = dict(b_blind)
    b_zs["custom_oar_masks"] = omask.float()
    b_zs["custom_oar_role_ids"] = torch.tensor([0], dtype=torch.long)
    with torch.no_grad():
        o_blind = wrapped(b_blind)
        o_zs = wrapped(b_zs)
    assert o_zs["pred"].shape == (1, 1, d, h, w)
    assert o_zs["unc_sigma"].shape == (1, 1, d, h, w)
    assert float((o_zs["pred"] - o_blind["pred"]).abs().max().item()) > 1e-6, "Zero-shot role must affect prediction!"
    print("[PASS] test_gate1_bit_clear_and_zeroshot_forward")


def test_gate3_quality_audit():
    with tempfile.TemporaryDirectory() as td:
        m_csv = os.path.join(td, "metrics.csv")
        man_csv = os.path.join(td, "manifest.csv")
        rows_m, rows_man = [], []
        for i in range(20):
            cid = f"case_{i}"
            rows_m.append(
                {
                    "id": cid,
                    "dose_score_official": 1.6 + 0.08 * i,
                    "delta_ptv_d95_pct": 0.5 + 0.1 * (i % 5),
                    "delta_hi": -0.02,
                    "delta_ci100": -0.01,
                    "delta_d003cc_gy": -1.1,
                    "unc_auroc": 0.77,
                    "unc_mean_m5": 1.5 + 0.07 * i,
                }
            )
            rows_man.append({"id": cid, "site": 1 if i < 10 else 2, "cohort": 5 if i < 5 else 1, "isVMAT": i % 2})
        pd.DataFrame(rows_m).to_csv(m_csv, index=False)
        pd.DataFrame(rows_man).to_csv(man_csv, index=False)
        rep = run_gate3_quality_audit(m_csv, man_csv)
        assert rep["overall"]["n"] == 20
        assert rep["overall"]["plan_level_unc_mae_spearman"] > 0.99
        assert "HaN_C5_OOD" in rep["by_site_cohort"]
        print("[PASS] test_gate3_quality_audit:", rep["overall"]["mae_mean"])


if __name__ == "__main__":
    test_gamma_3d_exact_properties()
    test_deliverability_metrics_linear_ramp()
    test_gate1_bit_clear_and_zeroshot_forward()
    test_gate3_quality_audit()
    print("\nALL PRE-CLINICAL VERIFICATION TESTS PASSED!")
