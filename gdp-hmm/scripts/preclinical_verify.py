#!/usr/bin/env python
"""Pre-Clinical Verification Suite for Institutional Radiotherapy Deployment (Gates 1, 3, 4).

Validates Pure-CBNO (CBNO-3D v4 + v3) before downstream TPS dose-mimicking:

  Gate 1 — Open-Set Zero-Shot New-Organ Sparing Audit (CBNO-3D v4):
    1A. Leave-One-Organ-Out (LOOO) on real clinical OARs (SpinalCord, Brainstem, Parotid, Heart, Esophagus):
        Compares [Known Organ ID] vs [Blind / Deleted] vs [Zero-Shot Open-Set Role API only] using
        ``batch['custom_oar_masks']`` + ``batch['custom_oar_role_ids']`` (known ID bit strictly zeroed!).
    1B. Synthetic Brand-New Avoidance Contour Stress Test (e.g., simulated Pacemaker / Avoidance Zone):
        Places a 10 mm radius sphere in the 15-35 Gy beam path outside PTVs & existing serial OARs,
        measuring zero-shot sparing (Delta D_mean, Delta D_max) and PTV D95% preservation.

  Gate 3 — Multi-Cohort Clinical Plan Quality & Uncertainty Calibration Audit (test356, N=356):
    Audits locked test356 metrics across HaN (Cohorts 1-4 ID vs Cohort 5 OOD), Lung (0617 vs LUNG1),
    and IMRT vs VMAT: clinical pass rates (MAE, |Delta PTV D95%|, |Delta HI|, |Delta CI100|, |Delta D0.03cc|),
    voxel-level unc_auroc quantiles, and plan-level Spearman correlation(predicted unc, true MAE).

  Gate 4 — Physical TPS Deliverability & AAPM TG-218 3D Gamma QA Audit (Pure-CBNO 4.96M):
    1. Exact sub-voxel (2x trilinear, ~1.25 mm) 3D Gamma Index pass rates at 3%/3mm and 2%/2mm
       (global normalization to max(GT) inside body, evaluated for GT >= 10% max(GT)).
    2. Physical 3D penumbra gradient bounds |grad D| (Gy/mm): p95, p99, max vs clinical TPS ground truth,
       plus MLC penumbra excess rate (>1.25x plan max GT gradient).
    3. Total Variation regularity ratio TV(pred)/TV(gt), exact Born non-negativity (min >= 0), and
       zero outside-body leakage check.

Usage:
  python scripts/preclinical_verify.py \\
      --v4-run /content/runs/fyp2_cbno3d_v4_polish_unc_s0 \\
      --v3-run /content/runs/fyp2_cbno3d_v3_phys_unc_s0 \\
      --weights 0.6 0.4 \\
      --cache-dir /content/c128x128x208_test356 \\
      --split test \\
      --bench-dir /content/runs/final_benchmark_test356 \\
      --out /content/runs/preclinical_verification
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from scripts.compare_runs_stats import benjamini_hochberg, wilcoxon_signed_rank_pvalue
from scripts.eval_ensemble import _build_id_index, _collate_single, _data_sig, _load_weights, _resolve_amp
from src.data import build_dataset
from src.engine.checkpoint import load_checkpoint
from src.engine.evaluator import _forward_with_tta, _parse_tta_views
from src.metrics.dose_score import _fast_spearman
from src.models import build_model
from src.utils.config import load_config
from src.utils.torch_utils import to_device


# Exact 0-based OAR bit indices (bit = idx - 1, verified against scripts/build_cache.py & src/models/head.py)
# role_id: 0 = Serial Critical, 1 = Parallel Mean, 2 = Avoid Ring
GATE1_ORGANS = {
    "HaN": [
        ("SpinalCord_05", 29, 0),
        ("BrainStem_03", 11, 0),
        ("Mandible-PTV", 19, 0),
        ("ParotidCon-PTV", 21, 1),
    ],
    "Lung": [
        ("SpinalCord", 11, 0),
        ("Heart", 12, 1),
        ("Esophagus", 14, 1),
    ],
}


def _d003cc_gy(vals_gy: torch.Tensor, vox_cc: float) -> float:
    """Clinical near-max D0.03cc (mean of top ceil(0.03 / vox_cc) voxels, matches src/metrics/dose_score.py)."""
    n = int(vals_gy.numel())
    if n == 0:
        return float("nan")
    k = max(1, min(n, int(math.ceil(0.03 / max(float(vox_cc), 1e-6)))))
    if k == 1:
        return float(vals_gy.max().item())
    return float(torch.topk(vals_gy, k, largest=True, sorted=False).values.mean().item())


def _ptv_d95_gy(dose_gy: torch.Tensor, ptv_mask: torch.Tensor) -> float:
    """D95 (5th percentile dose in Gy) of high-dose PTV."""
    vals = dose_gy[ptv_mask]
    if vals.numel() < 10:
        return float("nan")
    return float(torch.quantile(vals.float(), 0.05).item())


def _voxel_spacing_mm(batch, cfg) -> tuple:
    sp = batch.get("spacing_mm") if isinstance(batch, dict) else None
    if torch.is_tensor(sp) and sp.numel() >= 3:
        vals = sp.reshape(-1)[:3].detach().cpu().tolist()
        return tuple(max(float(v), 0.1) for v in vals)
    d = cfg.data.get("default_spacing", [2.5, 2.5, 2.5])
    return tuple(max(float(v), 0.1) for v in d[:3])


def _extract_oar_mask_from_batch(batch, bit: int) -> torch.Tensor:
    """Return bool tensor (1, 1, D, H, W) for 0-based OAR bit from oar_bits (or oar_idx fallback)."""
    if "oar_bits" in batch and batch["oar_bits"] is not None:
        bits = batch["oar_bits"].to(dtype=torch.int32)
        if bits.ndim == 4:
            bits = bits.unsqueeze(1)
        return (bits & (1 << int(bit))) != 0
    idx = batch["oar_idx"].to(dtype=torch.long)
    if idx.ndim == 4:
        idx = idx.unsqueeze(1)
    return idx == (int(bit) + 1)


def _clear_oar_bit_in_batch(batch, bit: int) -> dict:
    """Return shallow-copied batch with 0-based OAR bit strictly cleared from oar_bits & oar_idx."""
    b = dict(batch)
    mask_clear = ~int(1 << int(bit))
    if "oar_bits" in b and b["oar_bits"] is not None:
        b["oar_bits"] = b["oar_bits"].to(dtype=torch.int32) & mask_clear
    if "oar_idx" in b and b["oar_idx"] is not None:
        oid = b["oar_idx"].clone()
        oid[oid == (int(bit) + 1)] = 0
        b["oar_idx"] = oid
    return b


def _make_synthetic_avoid_sphere(
    pred_base_gy: torch.Tensor,
    body_mask: torch.Tensor,
    ptv_lvl: torch.Tensor,
    oar_bits: torch.Tensor,
    is_lung: bool,
    spacing_mm: tuple,
    radius_mm: float = 10.0,
) -> torch.Tensor:
    """Place a deterministic 10 mm-radius unseen avoidance sphere in the 15-35 Gy beam path outside PTV & serial OARs."""
    from src.models.head import HAN_SERIAL_MASK, LUNG_SERIAL_MASK

    d, h, w = pred_base_gy.shape[-3:]
    dev = pred_base_gy.device
    serial_m = LUNG_SERIAL_MASK if is_lung else HAN_SERIAL_MASK
    existing_serial = ((oar_bits.to(torch.int32) & serial_m) != 0) if oar_bits is not None else torch.zeros_like(body_mask)
    cand = body_mask & (ptv_lvl == 0) & (~existing_serial) & (pred_base_gy >= 15.0) & (pred_base_gy <= 35.0)
    if int(cand.sum().item()) < 50:
        cand = body_mask & (ptv_lvl == 0) & (pred_base_gy >= 10.0) & (pred_base_gy <= 40.0)
    idx_nz = torch.nonzero(cand[0, 0], as_tuple=False)
    if idx_nz.shape[0] == 0:
        return None
    # Pick candidate voxel closest to 25 Gy (deterministic, clinically realistic beam-path location)
    vals = pred_base_gy[0, 0][idx_nz[:, 0], idx_nz[:, 1], idx_nz[:, 2]]
    best_i = int(torch.argmin((vals - 25.0).abs()).item())
    cz, cy, cx = [int(v) for v in idx_nz[best_i].tolist()]

    sz, sy, sx = spacing_mm
    zz = (torch.arange(d, device=dev, dtype=torch.float32) - cz) * sz
    yy = (torch.arange(h, device=dev, dtype=torch.float32) - cy) * sy
    xx = (torch.arange(w, device=dev, dtype=torch.float32) - cx) * sx
    dist2 = zz[:, None, None].square() + yy[None, :, None].square() + xx[None, None, :].square()
    sphere = (dist2 <= (radius_mm * radius_mm)).view(1, 1, d, h, w) & body_mask & (ptv_lvl == 0)
    if int(sphere.sum().item()) < 15:
        return None
    return sphere


def compute_3d_gamma_pass_rate(
    pred_gy: torch.Tensor,
    gt_gy: torch.Tensor,
    body_mask: torch.Tensor,
    spacing_mm: tuple = (2.5, 2.5, 2.5),
    dd_pct: float = 3.0,
    dta_mm: float = 3.0,
    low_dose_thr_pct: float = 10.0,
    upsample_factor: int = 2,
) -> dict:
    """Exact AAPM TG-218 global 3D Gamma Index pass rate with sub-voxel trilinear reference upsampling.

    Evaluates all body voxels where ``GT >= (low_dose_thr_pct / 100) * max(GT in body)``.
    Global dose-difference tolerance is ``delta_D = (dd_pct / 100) * max(GT in body)``.
    To avoid discrete-grid bias on 2.5 mm voxels (especially for 2%/2mm and 3%/3mm), the reference
    dose is trilinearly upsampled by ``upsample_factor`` inside the tight ROI bounding box around
    the evaluated mask, yielding exact ~1.25 mm sub-voxel Distance-to-Agreement (DTA) search.
    """
    p = pred_gy.detach().float()
    t = gt_gy.detach().float()
    b = body_mask.detach().bool()
    if p.ndim == 5:
        p, t, b = p[0, 0], t[0, 0], b[0, 0]

    gt_body = t[b]
    if gt_body.numel() == 0:
        return {"pass_rate_pct": float("nan"), "mean_gamma": float("nan"), "n_eval": 0}
    d_max = float(gt_body.max().item())
    if d_max <= 1e-4:
        return {"pass_rate_pct": float("nan"), "mean_gamma": float("nan"), "n_eval": 0}

    dd_gy = (float(dd_pct) / 100.0) * d_max
    thr_gy = (float(low_dose_thr_pct) / 100.0) * d_max
    eval_mask = b & (t >= thr_gy)
    n_eval = int(eval_mask.sum().item())
    if n_eval == 0:
        return {"pass_rate_pct": float("nan"), "mean_gamma": float("nan"), "n_eval": 0}

    # Tight bounding box around eval_mask padded by search radius (cuts memory & compute by ~10x)
    nz = torch.nonzero(eval_mask, as_tuple=False)
    sz, sy, sx = [float(v) for v in spacing_mm]
    pad_vox = [int(math.ceil(dta_mm / s)) + 1 for s in (sz, sy, sx)]
    shape = t.shape
    lo = [max(0, int(nz[:, ax].min().item()) - pad_vox[ax]) for ax in range(3)]
    hi = [min(shape[ax], int(nz[:, ax].max().item()) + pad_vox[ax] + 1) for ax in range(3)]

    p_roi = p[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    t_roi = t[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    m_roi = eval_mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]

    # Exact zero-shift gamma^2 on native eval coordinates
    ev_coords = torch.nonzero(m_roi, as_tuple=False)  # (N, 3)
    p_ev = p_roi[ev_coords[:, 0], ev_coords[:, 1], ev_coords[:, 2]]
    t_ev = t_roi[ev_coords[:, 0], ev_coords[:, 1], ev_coords[:, 2]]
    g2_min = ((p_ev - t_ev) / dd_gy).square()

    # Sub-voxel reference grid (upsample_factor x along each axis; align_corners=True preserves exact native coords!)
    uf = max(1, int(upsample_factor))
    if uf > 1:
        up_size = tuple((s - 1) * uf + 1 for s in t_roi.shape)
        t_up = F.interpolate(t_roi[None, None], size=up_size, mode="trilinear", align_corners=True)[0, 0]
        sp_up = (sz / uf, sy / uf, sx / uf)
    else:
        t_up = t_roi
        sp_up = (sz, sy, sx)

    # Only voxels with zero-shift gamma^2 > 1.0 need DTA search to decide pass/fail!
    # For exact mean_gamma we search all voxels within r <= 1.25 * dta_mm, OR fast exact search over all eval voxels
    # within r <= dta_mm (guaranteed exact for pass_rate_pct and accurate for mean_gamma <= 1.0).
    up_shape = t_up.shape
    cz0 = ev_coords[:, 0] * uf
    cy0 = ev_coords[:, 1] * uf
    cx0 = ev_coords[:, 2] * uf

    rz = int(math.floor(dta_mm / sp_up[0]))
    ry = int(math.floor(dta_mm / sp_up[1]))
    rx = int(math.floor(dta_mm / sp_up[2]))
    dta2 = float(dta_mm) * float(dta_mm)
    inv_dd2 = 1.0 / (dd_gy * dd_gy)

    # Build sphere offsets sorted by ascending spatial penalty (prunes early on remaining failing voxels!)
    offsets = []
    for dz in range(-rz, rz + 1):
        for dy in range(-ry, ry + 1):
            for dx in range(-rx, rx + 1):
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                r2_norm = ((dz * sp_up[0]) ** 2 + (dy * sp_up[1]) ** 2 + (dx * sp_up[2]) ** 2) / dta2
                if r2_norm <= 1.0 + 1e-6:
                    offsets.append((r2_norm, dz, dy, dx))
    offsets.sort(key=lambda x: x[0])

    # Active-set search: only check voxels whose current g2_min > r2_norm (cannot improve otherwise — mathematically exact!)
    for r2_norm, dz, dy, dx in offsets:
        active = g2_min > r2_norm
        if not bool(active.any().item()):
            break
        zz = (cz0[active] + dz).clamp(0, up_shape[0] - 1)
        yy = (cy0[active] + dy).clamp(0, up_shape[1] - 1)
        xx = (cx0[active] + dx).clamp(0, up_shape[2] - 1)
        diff = p_ev[active] - t_up[zz, yy, xx]
        cand_g2 = diff.square() * inv_dd2 + r2_norm
        g2_min[active] = torch.minimum(g2_min[active], cand_g2)

    gamma = torch.sqrt(g2_min.clamp_min(0.0))
    pass_rate = float((gamma <= 1.0).float().mean().item() * 100.0)
    return {
        "pass_rate_pct": pass_rate,
        "mean_gamma": float(gamma.mean().item()),
        "p95_gamma": float(torch.quantile(gamma, 0.95).item()),
        "n_eval": n_eval,
    }


def compute_deliverability_metrics(pred_gy: torch.Tensor, gt_gy: torch.Tensor, body_mask: torch.Tensor, spacing_mm=(2.5, 2.5, 2.5)) -> dict:
    """Compute physical 3D penumbra gradient bounds (Gy/mm), TV ratio, Born non-negativity & outside-body leakage."""
    p = pred_gy.detach().float()
    t = gt_gy.detach().float()
    b = body_mask.detach().bool()
    if p.ndim == 5:
        p, t, b = p[0, 0], t[0, 0], b[0, 0]

    sz, sy, sx = [max(float(v), 0.1) for v in spacing_mm]

    def _grad_mag_gy_mm(vol: torch.Tensor) -> torch.Tensor:
        gz = torch.zeros_like(vol)
        gy = torch.zeros_like(vol)
        gx = torch.zeros_like(vol)
        gz[1:-1] = (vol[2:] - vol[:-2]) / (2.0 * sz)
        gy[:, 1:-1] = (vol[:, 2:] - vol[:, :-2]) / (2.0 * sy)
        gx[:, :, 1:-1] = (vol[:, :, 2:] - vol[:, :, :-2]) / (2.0 * sx)
        return torch.sqrt(gz.square() + gy.square() + gx.square() + 1e-12)

    # Evaluate physical interior gradients strictly where all 6 central-diff neighbors lie inside body
    # (prevents masked body-to-air skin cliffs from distorting tissue penumbra gradient statistics!)
    b_int = b.clone()
    b_int[0] = False; b_int[-1] = False
    b_int[:, 0] = False; b_int[:, -1] = False
    b_int[:, :, 0] = False; b_int[:, :, -1] = False
    b_int[1:-1, 1:-1, 1:-1] &= (
        b[:-2, 1:-1, 1:-1] & b[2:, 1:-1, 1:-1]
        & b[1:-1, :-2, 1:-1] & b[1:-1, 2:, 1:-1]
        & b[1:-1, 1:-1, :-2] & b[1:-1, 1:-1, 2:]
    )
    eval_b = b_int if bool(b_int.any().item()) else b

    gp = _grad_mag_gy_mm(p)[eval_b]
    gt = _grad_mag_gy_mm(t)[eval_b]
    if gp.numel() == 0:
        return {}

    gt_max = float(gt.max().item())
    tv_pred = float(gp.sum().item())
    tv_gt = float(gt.sum().item())
    outside = ~b
    out_max = float(p[outside].max().item()) if bool(outside.any().item()) else 0.0

    return {
        "min_dose_gy": float(p.min().item()),
        "n_negative_vox": int((p < -1e-6).sum().item()),
        "outside_body_max_gy": out_max,
        "pred_grad_p95_gymm": float(torch.quantile(gp, 0.95).item()),
        "gt_grad_p95_gymm": float(torch.quantile(gt, 0.95).item()),
        "pred_grad_p99_gymm": float(torch.quantile(gp, 0.99).item()),
        "gt_grad_p99_gymm": float(torch.quantile(gt, 0.99).item()),
        "pred_grad_max_gymm": float(gp.max().item()),
        "gt_grad_max_gymm": gt_max,
        "penumbra_excess_125_pct": float((gp > (1.25 * max(gt_max, 1e-4))).float().mean().item() * 100.0),
        "tv_ratio": tv_pred / max(tv_gt, 1e-6),
    }


def _select_stratified_indices(ds, max_n: int) -> list:
    """Deterministically select up to max_n indices balanced across (site, cohort)."""
    n = len(ds)
    if max_n is None or max_n <= 0 or max_n >= n:
        return list(range(n))
    if not hasattr(ds, "man"):
        return np.linspace(0, n - 1, max_n, dtype=int).tolist()
    man = ds.man.copy()
    man["_idx"] = np.arange(len(man))
    groups = [g["_idx"].tolist() for _, g in man.groupby(["site", "cohort"], sort=True)]
    picked = []
    pos = [0] * len(groups)
    while len(picked) < max_n:
        progressed = False
        for gi, g in enumerate(groups):
            if pos[gi] < len(g) and len(picked) < max_n:
                picked.append(int(g[pos[gi]]))
                pos[gi] += 1
                progressed = True
        if not progressed:
            break
    return sorted(picked)


@torch.no_grad()
def run_gate1_open_set(model, cfg, ds, device, amp, views, n_per_site: int = 20, verbose: bool = True) -> dict:
    """Gate 1: Leave-One-Organ-Out (1A) + Synthetic Unseen Avoidance Contour (1B) on CBNO-3D v4."""
    div = float(cfg.data.get("dose_div_factor", 10.0))
    man = ds.man if hasattr(ds, "man") else None
    site_indices = {"HaN": [], "Lung": []}
    for i in range(len(ds)):
        s_val = float(man.iloc[i]["site"]) if man is not None else 1.0
        site_indices["HaN" if s_val < 1.5 else "Lung"].append(i)

    looo_rows = []
    synth_rows = []

    for site, idxs in site_indices.items():
        chosen = idxs[: max(1, int(n_per_site))] if n_per_site > 0 else idxs
        is_lung = site == "Lung"
        organs = GATE1_ORGANS[site]
        if verbose:
            print(f"\n[Gate 1] Auditing {site} ({len(chosen)} plans, {len(organs)} held-out organs + synthetic avoidance)...", flush=True)

        for count_i, ds_idx in enumerate(chosen, 1):
            batch = to_device(_collate_single(ds[ds_idx]), device)
            cid = str(batch["id"][0])
            sp_mm = _voxel_spacing_mm(batch, cfg)
            vox_cc = (sp_mm[0] * sp_mm[1] * sp_mm[2]) / 1000.0
            body = batch["body"] > 0.5
            gt_gy = batch["label"].float() * div
            ptv_lvl = batch["ptv_lvl"].unsqueeze(1) if batch["ptv_lvl"].ndim == 4 else batch["ptv_lvl"]
            ptv_hi = ptv_lvl == int(ptv_lvl.max().item()) if int(ptv_lvl.max().item()) > 0 else torch.zeros_like(body)

            # 1. Baseline (Known Organ IDs)
            pred_known_gy = _forward_with_tta(model, batch, device, amp, views)["pred"].float() * div
            d95_known = _ptv_d95_gy(pred_known_gy, ptv_hi)

            # 1A. Leave-One-Organ-Out
            for org_name, bit, role_id in organs:
                omask = _extract_oar_mask_from_batch(batch, bit) & body
                n_vox = int(omask.sum().item())
                if n_vox < 30:
                    continue
                gt_org = gt_gy[omask]
                if float(gt_org.mean().item()) < 2.0:
                    continue

                b_blind = _clear_oar_bit_in_batch(batch, bit)
                pred_blind_gy = _forward_with_tta(model, b_blind, device, amp, views)["pred"].float() * div

                b_zs = dict(b_blind)
                b_zs["custom_oar_masks"] = omask.to(dtype=torch.float32)
                b_zs["custom_oar_role_ids"] = torch.tensor([role_id], device=device, dtype=torch.long)
                pred_zs_gy = _forward_with_tta(model, b_zs, device, amp, views)["pred"].float() * div

                pk, pb, pz = pred_known_gy[omask], pred_blind_gy[omask], pred_zs_gy[omask]
                looo_rows.append(
                    {
                        "id": cid,
                        "site": site,
                        "organ": org_name,
                        "bit": bit,
                        "role_id": role_id,
                        "n_vox": n_vox,
                        "gt_dmean_gy": float(gt_org.mean().item()),
                        "known_dmean_gy": float(pk.mean().item()),
                        "blind_dmean_gy": float(pb.mean().item()),
                        "zeroshot_dmean_gy": float(pz.mean().item()),
                        "known_d003cc_gy": _d003cc_gy(pk, vox_cc),
                        "blind_d003cc_gy": _d003cc_gy(pb, vox_cc),
                        "zeroshot_d003cc_gy": _d003cc_gy(pz, vox_cc),
                        "known_mae_gy": float((pk - gt_org).abs().mean().item()),
                        "blind_mae_gy": float((pb - gt_org).abs().mean().item()),
                        "zeroshot_mae_gy": float((pz - gt_org).abs().mean().item()),
                        "delta_zs_minus_blind_dmean": float(pz.mean().item() - pb.mean().item()),
                        "delta_zs_minus_blind_d003cc": _d003cc_gy(pz, vox_cc) - _d003cc_gy(pb, vox_cc),
                        "delta_zs_minus_blind_mae": float((pz - gt_org).abs().mean().item() - (pb - gt_org).abs().mean().item()),
                    }
                )

            # 1B. Synthetic Brand-New Avoidance Contour (10 mm sphere in 15-35 Gy beam path, role=0 Serial)
            oar_bits = batch.get("oar_bits")
            if oar_bits is not None and oar_bits.ndim == 4:
                oar_bits = oar_bits.unsqueeze(1)
            sphere = _make_synthetic_avoid_sphere(pred_known_gy, body, ptv_lvl, oar_bits, is_lung, sp_mm, radius_mm=10.0)
            if sphere is not None:
                b_syn = dict(batch)
                b_syn["custom_oar_masks"] = sphere.to(dtype=torch.float32)
                b_syn["custom_oar_role_ids"] = torch.tensor([0], device=device, dtype=torch.long)  # Serial Critical
                pred_syn_gy = _forward_with_tta(model, b_syn, device, amp, views)["pred"].float() * div
                d95_syn = _ptv_d95_gy(pred_syn_gy, ptv_hi)
                base_s, syn_s = pred_known_gy[sphere], pred_syn_gy[sphere]
                synth_rows.append(
                    {
                        "id": cid,
                        "site": site,
                        "n_vox": int(sphere.sum().item()),
                        "base_dmean_gy": float(base_s.mean().item()),
                        "avoid_dmean_gy": float(syn_s.mean().item()),
                        "delta_dmean_gy": float(syn_s.mean().item() - base_s.mean().item()),
                        "base_dmax_gy": float(base_s.max().item()),
                        "avoid_dmax_gy": float(syn_s.max().item()),
                        "delta_dmax_gy": float(syn_s.max().item() - base_s.max().item()),
                        "delta_ptv_d95_pct": float(100.0 * (d95_syn - d95_known) / max(d95_known, 1e-4)) if math.isfinite(d95_known) else float("nan"),
                    }
                )

            if verbose and (count_i % 10 == 0 or count_i == len(chosen)):
                print(f"  [Gate 1:{site}] {count_i}/{len(chosen)} plans audited", flush=True)

    # Summarize Gate 1A per organ + overall
    looo_df = pd.DataFrame(looo_rows)
    looo_summary = {}
    if not looo_df.empty:
        p_vals = []
        keys = []
        for (site, org), g in looo_df.groupby(["site", "organ"], sort=True):
            k = f"{site}/{org}"
            keys.append(k)
            d_dmean = g["delta_zs_minus_blind_dmean"].to_numpy(dtype=np.float64)
            d_dmax = g["delta_zs_minus_blind_d003cc"].to_numpy(dtype=np.float64)
            d_mae = g["delta_zs_minus_blind_mae"].to_numpy(dtype=np.float64)
            gap_blind_known = float((g["blind_mae_gy"] - g["known_mae_gy"]).mean())
            gap_recovered = float((g["blind_mae_gy"] - g["zeroshot_mae_gy"]).mean())
            p_dmean = wilcoxon_signed_rank_pvalue(d_dmean)
            p_vals.append(p_dmean)
            looo_summary[k] = {
                "n": int(len(g)),
                "role": "Serial" if int(g["role_id"].iloc[0]) == 0 else "Parallel",
                "known_dmean_gy": float(g["known_dmean_gy"].mean()),
                "blind_dmean_gy": float(g["blind_dmean_gy"].mean()),
                "zeroshot_dmean_gy": float(g["zeroshot_dmean_gy"].mean()),
                "delta_zs_vs_blind_dmean_gy": float(d_dmean.mean()),
                "delta_zs_vs_blind_d003cc_gy": float(d_dmax.mean()),
                "known_mae_gy": float(g["known_mae_gy"].mean()),
                "blind_mae_gy": float(g["blind_mae_gy"].mean()),
                "zeroshot_mae_gy": float(g["zeroshot_mae_gy"].mean()),
                "delta_zs_vs_blind_mae_gy": float(d_mae.mean()),
                "mae_gap_recovery_pct": float(100.0 * gap_recovered / gap_blind_known) if abs(gap_blind_known) > 1e-4 else float("nan"),
                "pct_spared_vs_blind": float((d_dmean < 0.0).mean() * 100.0),
                "p_wilcoxon_dmean": p_dmean,
            }
        qs = benjamini_hochberg(p_vals)
        for k, qv in zip(keys, qs):
            looo_summary[k]["q_fdr_dmean"] = float(qv)

    synth_df = pd.DataFrame(synth_rows)
    synth_summary = {}
    if not synth_df.empty:
        dm = synth_df["delta_dmean_gy"].to_numpy(dtype=np.float64)
        dx = synth_df["delta_dmax_gy"].to_numpy(dtype=np.float64)
        dp = synth_df["delta_ptv_d95_pct"].dropna().to_numpy(dtype=np.float64)
        synth_summary = {
            "n_plans": int(len(synth_df)),
            "base_dmean_gy": float(synth_df["base_dmean_gy"].mean()),
            "avoid_dmean_gy": float(synth_df["avoid_dmean_gy"].mean()),
            "delta_dmean_gy": float(dm.mean()),
            "delta_dmax_gy": float(dx.mean()),
            "pct_plans_spared": float((dm < 0.0).mean() * 100.0),
            "p_wilcoxon_dmean": wilcoxon_signed_rank_pvalue(dm),
            "mean_abs_delta_ptv_d95_pct": float(np.abs(dp).mean()) if dp.size else float("nan"),
            "max_abs_delta_ptv_d95_pct": float(np.abs(dp).max()) if dp.size else float("nan"),
        }

    return {
        "looo_summary": looo_summary,
        "synth_summary": synth_summary,
        "looo_rows": looo_rows,
        "synth_rows": synth_rows,
    }


def run_gate3_quality_audit(metrics_csv: str, manifest_csv: str) -> dict:
    """Gate 3: Multi-cohort clinical plan quality pass rates, dispersion & uncertainty reliability audit."""
    df = pd.read_csv(metrics_csv)
    man = pd.read_csv(manifest_csv)
    meta_cols = [c for c in ("id", "site", "cohort", "isVMAT") if c in man.columns]
    m = pd.merge(df, man[meta_cols].drop_duplicates("id"), on="id", how="left")
    m["site_name"] = np.where(m["site"].astype(float) < 1.5, "HaN", "Lung")
    m["cohort_int"] = m["cohort"].astype(float).round().astype(int)
    m["modality"] = np.where(m["isVMAT"].astype(float) > 0.5, "VMAT", "IMRT") if "isVMAT" in m.columns else "All"

    def _audit_slice(sub: pd.DataFrame) -> dict:
        out = {"n": int(len(sub))}
        if len(sub) == 0:
            return out
        mae = sub["dose_score_official"].to_numpy(dtype=np.float64)
        out["mae_mean"] = float(mae.mean())
        out["mae_sd"] = float(mae.std(ddof=1)) if mae.size > 1 else 0.0
        out["mae_median"] = float(np.median(mae))
        out["mae_p90"] = float(np.quantile(mae, 0.90))
        out["pct_mae_lt_2.0"] = float((mae < 2.0).mean() * 100.0)
        out["pct_mae_lt_2.5"] = float((mae < 2.5).mean() * 100.0)
        out["pct_mae_lt_3.0"] = float((mae < 3.0).mean() * 100.0)

        for col, thr, key in [
            ("delta_ptv_d95_pct", 2.0, "pct_abs_ptv_d95_lt_2pct"),
            ("delta_ptv_d95_pct", 3.0, "pct_abs_ptv_d95_lt_3pct"),
            ("delta_hi", 0.05, "pct_abs_hi_lt_0.05"),
            ("delta_ci100", 0.10, "pct_abs_ci100_lt_0.10"),
            ("delta_d003cc_gy", 3.0, "pct_abs_d003cc_lt_3gy"),
        ]:
            if col in sub.columns:
                v = sub[col].to_numpy(dtype=np.float64)
                v = v[np.isfinite(v)]
                if v.size:
                    out[key] = float((np.abs(v) < thr).mean() * 100.0)

        if "unc_auroc" in sub.columns:
            au = sub["unc_auroc"].dropna().to_numpy(dtype=np.float64)
            if au.size:
                out["unc_auroc_mean"] = float(au.mean())
                out["unc_auroc_p10"] = float(np.quantile(au, 0.10))
                out["unc_auroc_p90"] = float(np.quantile(au, 0.90))
        if "unc_mean_m5" in sub.columns:
            u_plan = sub["unc_mean_m5"].to_numpy(dtype=np.float64)
            ok = np.isfinite(u_plan) & np.isfinite(mae)
            if ok.sum() >= 5:
                out["plan_level_unc_mae_spearman"] = _fast_spearman(u_plan[ok], mae[ok])
        return out

    report = {
        "overall": _audit_slice(m),
        "by_site": {s: _audit_slice(m[m["site_name"] == s]) for s in ("HaN", "Lung")},
        "by_site_cohort": {},
        "by_site_modality": {},
    }
    for (s, c), g in m.groupby(["site_name", "cohort_int"], sort=True):
        tag = f"{s}_C{c}" + ("_OOD" if (s == "HaN" and c == 5) else "")
        report["by_site_cohort"][tag] = _audit_slice(g)
    if "isVMAT" in m.columns:
        for (s, mod), g in m.groupby(["site_name", "modality"], sort=True):
            report["by_site_modality"][f"{s}_{mod}"] = _audit_slice(g)
    return report


@torch.no_grad()
def run_gate4_deliverability(
    models, cfgs, weights, amps, divs, ds0, extra_ds, device, views, max_n: int = 60, verbose: bool = True
) -> dict:
    """Gate 4: Exact AAPM TG-218 3D Gamma QA (3%/3mm & 2%/2mm) + Physical 3D Penumbra Deliverability Audit."""
    idxs = _select_stratified_indices(ds0, max_n)
    rows = []
    t0 = time.time()
    n_models = len(models)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = w_arr / w_arr.sum()

    for k_i, ds_idx in enumerate(idxs, 1):
        batch0 = to_device(_collate_single(ds0[ds_idx]), device)
        cid = str(batch0["id"][0])
        sp_mm = _voxel_spacing_mm(batch0, cfgs[0])
        body = batch0["body"] > 0.5
        gt_gy = batch0["label"].float() * divs[0]

        pred_ens_gy = None
        for m_i in range(n_models):
            ds_m, id_map_m = extra_ds[m_i]
            if ds_m is None:
                b_in = batch0
            else:
                b_in = to_device(_collate_single(ds_m[id_map_m[cid]]), device)
            p_gy = _forward_with_tta(models[m_i], b_in, device, amps[m_i], views)["pred"].float() * divs[m_i]
            pred_ens_gy = (float(w_arr[m_i]) * p_gy) if pred_ens_gy is None else (pred_ens_gy + float(w_arr[m_i]) * p_gy)

        g33 = compute_3d_gamma_pass_rate(pred_ens_gy, gt_gy, body, spacing_mm=sp_mm, dd_pct=3.0, dta_mm=3.0, upsample_factor=2)
        g22 = compute_3d_gamma_pass_rate(pred_ens_gy, gt_gy, body, spacing_mm=sp_mm, dd_pct=2.0, dta_mm=2.0, upsample_factor=2)
        deliv = compute_deliverability_metrics(pred_ens_gy, gt_gy, body, spacing_mm=sp_mm)

        site_s = "HaN" if (hasattr(ds0, "man") and float(ds0.man.iloc[ds_idx]["site"]) < 1.5) else "Lung"
        coh_i = int(round(float(ds0.man.iloc[ds_idx]["cohort"]))) if hasattr(ds0, "man") else -1
        rows.append(
            {
                "id": cid,
                "site": site_s,
                "cohort": coh_i,
                "gamma_3pct_3mm_pct": g33["pass_rate_pct"],
                "gamma_3pct_3mm_mean": g33["mean_gamma"],
                "gamma_2pct_2mm_pct": g22["pass_rate_pct"],
                "gamma_2pct_2mm_mean": g22["mean_gamma"],
                **deliv,
            }
        )
        if verbose and (k_i % 15 == 0 or k_i == len(idxs)):
            elapsed = time.time() - t0
            cur_g33 = float(np.nanmean([r["gamma_3pct_3mm_pct"] for r in rows]))
            cur_g22 = float(np.nanmean([r["gamma_2pct_2mm_pct"] for r in rows]))
            print(f"  [Gate 4] {k_i:3d}/{len(idxs)} | Gamma 3%/3mm={cur_g33:.2f}% | 2%/2mm={cur_g22:.2f}% | {elapsed:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    def _agg(sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {}
        return {
            "n": int(len(sub)),
            "gamma_3pct_3mm_mean_pct": float(sub["gamma_3pct_3mm_pct"].mean()),
            "gamma_3pct_3mm_sd_pct": float(sub["gamma_3pct_3mm_pct"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "gamma_3pct_3mm_median_pct": float(sub["gamma_3pct_3mm_pct"].median()),
            "pct_plans_gamma33_ge_90": float((sub["gamma_3pct_3mm_pct"] >= 90.0).mean() * 100.0),
            "pct_plans_gamma33_ge_95": float((sub["gamma_3pct_3mm_pct"] >= 95.0).mean() * 100.0),
            "gamma_2pct_2mm_mean_pct": float(sub["gamma_2pct_2mm_pct"].mean()),
            "gamma_2pct_2mm_median_pct": float(sub["gamma_2pct_2mm_pct"].median()),
            "pred_grad_p95_gymm": float(sub["pred_grad_p95_gymm"].mean()),
            "gt_grad_p95_gymm": float(sub["gt_grad_p95_gymm"].mean()),
            "pred_grad_p99_gymm": float(sub["pred_grad_p99_gymm"].mean()),
            "gt_grad_p99_gymm": float(sub["gt_grad_p99_gymm"].mean()),
            "pred_grad_max_gymm": float(sub["pred_grad_max_gymm"].mean()),
            "gt_grad_max_gymm": float(sub["gt_grad_max_gymm"].mean()),
            "penumbra_excess_125_pct": float(sub["penumbra_excess_125_pct"].mean()),
            "tv_ratio_mean": float(sub["tv_ratio"].mean()),
            "tv_ratio_sd": float(sub["tv_ratio"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "total_negative_voxels": int(sub["n_negative_vox"].sum()),
            "max_outside_body_gy": float(sub["outside_body_max_gy"].max()),
        }

    return {
        "overall": _agg(df),
        "by_site": {s: _agg(df[df["site"] == s]) for s in ("HaN", "Lung")},
        "rows": rows,
    }


def _print_report(report: dict):
    print("\n" + "=" * 78)
    print("PRE-CLINICAL VERIFICATION SUMMARY (GATES 1, 3, 4)")
    print("=" * 78)

    g1 = report.get("gate1_open_set", {})
    if g1.get("looo_summary"):
        print("\n--- GATE 1A: Leave-One-Organ-Out Zero-Shot Open-Set Sparing (v4_polish_unc) ---")
        print(f"{'Organ':22s} {'Role':8s} {'N':>3s} | {'Known':>6s} {'Blind':>6s} {'ZeroSh':>6s} | {'dDmean':>7s} {'dD003':>7s} {'dMAE':>7s} {'q(FDR)':>8s}")
        for k, s in g1["looo_summary"].items():
            star = "*" if s.get("q_fdr_dmean", 1.0) < 0.05 else ""
            print(
                f"{k:22s} {s['role']:8s} {s['n']:3d} | "
                f"{s['known_dmean_gy']:6.2f} {s['blind_dmean_gy']:6.2f} {s['zeroshot_dmean_gy']:6.2f} | "
                f"{s['delta_zs_vs_blind_dmean_gy']:+7.2f} {s['delta_zs_vs_blind_d003cc_gy']:+7.2f} "
                f"{s['delta_zs_vs_blind_mae_gy']:+7.2f} {s.get('q_fdr_dmean', 1.0):7.3g}{star}"
            )
    if g1.get("synth_summary"):
        ss = g1["synth_summary"]
        print(
            f"\n--- GATE 1B: Synthetic Unseen Avoidance Sphere (10mm, Serial Role, N={ss['n_plans']}) ---\n"
            f"  Avoid Zone Dmean: {ss['base_dmean_gy']:.2f} -> {ss['avoid_dmean_gy']:.2f} Gy "
            f"(Delta={ss['delta_dmean_gy']:+.2f} Gy, Dmax Delta={ss['delta_dmax_gy']:+.2f} Gy, "
            f"spared={ss['pct_plans_spared']:.1f}%, p={ss['p_wilcoxon_dmean']:.3g})\n"
            f"  PTV Coverage Impact: mean |Delta PTV D95%| = {ss['mean_abs_delta_ptv_d95_pct']:.3f}% "
            f"(max = {ss['max_abs_delta_ptv_d95_pct']:.3f}%)"
        )

    g3 = report.get("gate3_quality_audit", {})
    if g3.get("overall"):
        print("\n--- GATE 3: Multi-Cohort Clinical Quality & Uncertainty Calibration (test356) ---")
        for lbl, d in [("OVERALL", g3["overall"]), *[(f"Site:{k}", v) for k, v in g3["by_site"].items()],
                       *[(k, v) for k, v in g3["by_site_cohort"].items()]]:
            if not d:
                continue
            sp_s = f" | plan_unc_rho={d['plan_level_unc_mae_spearman']:+.3f}" if "plan_level_unc_mae_spearman" in d else ""
            au_s = f" | AUROC={d['unc_auroc_mean']:.3f}" if "unc_auroc_mean" in d else ""
            print(
                f"  {lbl:14s} (N={d['n']:3d}): MAE={d['mae_mean']:.3f}+/-{d['mae_sd']:.3f} "
                f"(<2Gy:{d['pct_mae_lt_2.0']:4.1f}%, <2.5Gy:{d['pct_mae_lt_2.5']:4.1f}%) | "
                f"|dD95|<2%:{d.get('pct_abs_ptv_d95_lt_2pct', float('nan')):4.1f}% | "
                f"|dHI|<0.05:{d.get('pct_abs_hi_lt_0.05', float('nan')):4.1f}%{au_s}{sp_s}"
            )

    g4 = report.get("gate4_deliverability", {})
    if g4.get("overall"):
        print("\n--- GATE 4: AAPM TG-218 3D Gamma QA & Physical TPS Deliverability ---")
        for lbl, d in [("OVERALL", g4["overall"]), *[(f"Site:{k}", v) for k, v in g4["by_site"].items()]]:
            if not d:
                continue
            print(
                f"  {lbl:10s} (N={d['n']:3d}): Gamma 3%/3mm={d['gamma_3pct_3mm_mean_pct']:.2f}% (med {d['gamma_3pct_3mm_median_pct']:.2f}%, >=90%:{d['pct_plans_gamma33_ge_90']:.1f}%) | "
                f"2%/2mm={d['gamma_2pct_2mm_mean_pct']:.2f}%\n"
                f"             |grad D| p99: pred={d['pred_grad_p99_gymm']:.2f} vs GT={d['gt_grad_p99_gymm']:.2f} Gy/mm | "
                f"max: pred={d['pred_grad_max_gymm']:.2f} vs GT={d['gt_grad_max_gymm']:.2f} Gy/mm | "
                f"excess(>1.25xGT)={d['penumbra_excess_125_pct']:.4f}%\n"
                f"             TV ratio={d['tv_ratio_mean']:.3f}+/-{d['tv_ratio_sd']:.3f} | "
                f"neg_vox={d['total_negative_voxels']} | outside_body_max={d['max_outside_body_gy']:.4f} Gy"
            )
    print("=" * 78)


def main():
    ap = argparse.ArgumentParser(description="Pre-Clinical Verification Suite (Gates 1, 3, 4) for Pure-CBNO.")
    ap.add_argument("--v4-run", required=True, help="Path to CBNO-3D v4 run dir (e.g. fyp2_cbno3d_v4_polish_unc_s0)")
    ap.add_argument("--v3-run", default=None, help="Optional CBNO-3D v3 partner run dir for Gate 4 Pure-CBNO ensemble")
    ap.add_argument("--weights", nargs="*", type=float, default=[0.6, 0.4], help="Ensemble weights [w_v4, w_v3]")
    ap.add_argument("--cache-dir", required=True, help="Cache dir (e.g. /content/c128x128x208_test356)")
    ap.add_argument("--split", default="test", help="Dataset split: test | valid")
    ap.add_argument("--bench-dir", default=None, help="Benchmark dir containing ens_pure_cbno_4.96M/metrics.csv for Gate 3")
    ap.add_argument("--metrics-csv", default=None, help="Explicit metrics.csv override for Gate 3")
    ap.add_argument("--tta", default="flip_hw", help="TTA mode for Gate 4 (and Gate 1 if --gate1-tta not set)")
    ap.add_argument("--gate1-tta", default="none", help="TTA mode for Gate 1 perturbation tests (default: none for speed)")
    ap.add_argument("--gate1-n", type=int, default=20, help="Plans per site for Gate 1 (20 HaN + 20 Lung = 40 plans)")
    ap.add_argument("--gate4-n", type=int, default=60, help="Stratified plans for Gate 4 (set 0 for ALL plans)")
    ap.add_argument("--out", default="runs/preclinical_verification", help="Output directory for JSON/CSVs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    opts = [f"data.cache_dir={args.cache_dir}", "data.num_workers=2"]

    runs = [args.v4_run] + ([args.v3_run] if args.v3_run else [])
    cfgs = [load_config(os.path.join(r, "config.yaml"), opts) for r in runs]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds0 = build_dataset(cfgs[0], args.split)
    sig0 = _data_sig(cfgs[0])
    in_ch0 = int(ds0[0]["data"].shape[0])

    models, amps, divs, extra_ds = [], [], [], []
    for k, (rdir, cfg_k) in enumerate(zip(runs, cfgs)):
        if k == 0 or _data_sig(cfg_k) == sig0:
            ds_k, id_map_k, in_ch_k = None, None, in_ch0
        else:
            ds_k = build_dataset(cfg_k, args.split)
            id_map_k = _build_id_index(ds_k)
            in_ch_k = int(ds_k[0]["data"].shape[0])
        extra_ds.append((ds_k, id_map_k))
        m_k = build_model(cfg_k, in_ch_k).to(device).eval()
        _load_weights(m_k, load_checkpoint(os.path.join(rdir, "best.pt")))
        models.append(m_k)
        amps.append(_resolve_amp("auto", cfg_k, device))
        divs.append(float(cfg_k.data.get("dose_div_factor", 10.0)))
        print(f"[Loaded] Member {k}: {rdir}/best.pt ({cfg_k.model.name}, amp={amps[-1]})", flush=True)

    report = {"runs": runs, "weights": args.weights[: len(runs)], "split": args.split, "cache_dir": args.cache_dir}

    # Gate 1 (Open-Set Zero-Shot on CBNO-3D v4)
    g1 = run_gate1_open_set(
        models[0], cfgs[0], ds0, device, amps[0],
        views=_parse_tta_views(args.gate1_tta),
        n_per_site=args.gate1_n,
        verbose=True,
    )
    report["gate1_open_set"] = {"looo_summary": g1["looo_summary"], "synth_summary": g1["synth_summary"]}
    if g1["looo_rows"]:
        pd.DataFrame(g1["looo_rows"]).to_csv(os.path.join(args.out, "gate1_looo.csv"), index=False)
    if g1["synth_rows"]:
        pd.DataFrame(g1["synth_rows"]).to_csv(os.path.join(args.out, "gate1_synthetic_avoid.csv"), index=False)

    # Gate 3 (Clinical Plan Quality Audit on locked metrics.csv)
    m_csv = args.metrics_csv
    if not m_csv and args.bench_dir:
        for cand in ("ens_pure_cbno_4.96M/metrics.csv", "cbno3d_v4_polish_unc/metrics.csv"):
            p = os.path.join(args.bench_dir, cand)
            if os.path.isfile(p):
                m_csv = p
                break
    manifest_csv = os.path.join(args.cache_dir, "manifest.csv")
    if m_csv and os.path.isfile(m_csv) and os.path.isfile(manifest_csv):
        report["gate3_quality_audit"] = run_gate3_quality_audit(m_csv, manifest_csv)
        report["gate3_source_csv"] = m_csv

    # Gate 4 (TG-218 3D Gamma QA + Physical Deliverability on Pure-CBNO)
    g4 = run_gate4_deliverability(
        models, cfgs, args.weights[: len(runs)], amps, divs, ds0, extra_ds, device,
        views=_parse_tta_views(args.tta),
        max_n=(None if args.gate4_n <= 0 else args.gate4_n),
        verbose=True,
    )
    report["gate4_deliverability"] = {"overall": g4["overall"], "by_site": g4["by_site"]}
    if g4["rows"]:
        pd.DataFrame(g4["rows"]).to_csv(os.path.join(args.out, "gate4_deliverability.csv"), index=False)

    out_json = os.path.join(args.out, "preclinical_summary.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    _print_report(report)
    print(f"\nSaved full Pre-Clinical Verification outputs -> {args.out}")


if __name__ == "__main__":
    main()
