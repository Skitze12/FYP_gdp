"""Comprehensive verification suite for Beat-UCLA Stage 1 + Stage 2 (CBNO-3D v4, lossless oar_bits, Open-Set Roles,
hybrid UCLA+CPML losses, n=10 lossless gEUD, dynamic unseen-organ graph tokens, frozen Laplacian probe, and configs)."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["CBNO_NO_COMPILE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from scripts.build_oar_bits import pack_plan_oar_bits
from src.engine.checkpoint import save_checkpoint
from src.engine.evaluator import evaluate
from src.engine.trainer import Trainer
from src.losses import build_loss
from src.losses.official_and_spectral import GEUDMomentLoss, LaplacianUncertaintyLoss, UCLAEdgeGradientLoss, UCLAMaskedWeightedL1Loss
from src.models import build_model
from src.models.cbno3d_v4 import CBNO3Dv4, OpenSetStructureGraphPhasorBlock3D, RobustMultiScaleStem3D
from src.models.head import OneHotOAR
from src.utils.config import _wrap as Config, load_config
from src.utils.torch_utils import count_params


def _tiny_v4_batch(bs=1, shape=(16, 16, 20), is_lung=True):
    torch.manual_seed(2026)
    d, h, w = shape
    x = torch.rand((bs, 10, d, h, w), dtype=torch.float32) * 0.5
    body = torch.ones((bs, 1, d, h, w), dtype=torch.float32)
    body[:, :, :1] = 0.0
    body[:, :, -1:] = 0.0
    x[:, 3:4] = body
    x[:, 4:5] = torch.where(body > 0.5, torch.zeros_like(body), torch.full_like(body, -2.0))
    x[:, 6, d // 3 : 2 * d // 3, h // 2 - 1 : h // 2 + 1, w // 2 : w - 1] = 1.0
    ptv_lvl = torch.zeros((bs, d, h, w), dtype=torch.uint8)
    ptv_lvl[:, d // 4 : 3 * d // 4, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 2
    x[:, 0:1] = (ptv_lvl.unsqueeze(1) > 0).float() * 6.0
    x[:, 1:2] = x[:, 0:1]

    # Create genuine OVERLAPPING Lung OARs (PTV_Ring=10, Lung=11, Heart=13, LAD=14, Body_Ring=19)
    oar_bits = torch.zeros((bs, d, h, w), dtype=torch.int32)
    oar_bits[:, 2:12, 2:12, 2:14] |= (1 << 9)   # idx 10: PTV_Ring.3-2 (Avoid Ring)
    oar_bits[:, 2:14, 2:14, 2:16] |= (1 << 10)  # idx 11: Total Lung-GTV (Parallel)
    oar_bits[:, 4:10, 4:10, 4:12] |= (1 << 12)  # idx 13: Heart (Parallel)
    oar_bits[:, 5:8, 5:8, 5:10]   |= (1 << 13)  # idx 14: LAD (Serial)
    oar_bits[:, 2:14, 2:6, 2:16]  |= (1 << 18)  # idx 19: Body_Ring0-3 (Avoid Ring)
    # Single-winner oar_idx (simulating lossy compact cache)
    oar_idx = torch.zeros((bs, d, h, w), dtype=torch.uint8)
    for k in (10, 11, 13, 14, 19):
        m = ((oar_bits >> (k - 1)) & 1) > 0
        oar_idx = torch.where(m, torch.full_like(oar_idx, k), oar_idx)

    label = body * (4.0 * (ptv_lvl.unsqueeze(1) > 0).float() + 1.5 * x[:, 5:6])
    cond = torch.tensor([[1.0, 0.0, 1.0]] * bs if is_lung else [[1.0, 1.0, 0.0]] * bs, dtype=torch.float32)
    return {
        "data": x,
        "label": label,
        "body": body,
        "cond": cond,
        "spacing": torch.tensor([[2.0, 2.5, 2.5]] * bs, dtype=torch.float32),
        "ptv_lvl": ptv_lvl,
        "oar_idx": oar_idx,
        "oar_bits": oar_bits,
        "prescrbed_dose": torch.tensor([[60.0, 0.0, 0.0]] * bs, dtype=torch.float32),
        "id": [f"lung_0617_{i}" for i in range(bs)],
    }


def test_oar_bits_lossless_overlap_and_open_set_roles():
    """Verify lossless 30-bit overlapping unpacking, site-aware biological roles, OAR-ID dropout, and unseen organs."""
    class _PassThrough(torch.nn.Module):
        def forward(self, b):
            return {"data": b["data"]}

    b = _tiny_v4_batch(bs=1, shape=(16, 16, 20), is_lung=True)
    mod = OneHotOAR(_PassThrough(), n_classes=30, open_set_roles=True, oar_id_dropout=1.0)
    mod.eval()
    out = mod(b)["data"]
    assert out.shape == (1, 10 + 33, 16, 16, 20), f"Expected 43 ch (10+33), got {out.shape}"

    # At voxel (6, 5, 6), ALL 5 Lung structures overlap: idx 10, 11, 13, 14, 19!
    # Check ALL 5 channels are simultaneously 1.0 (0% erasure!)
    for idx_oar in (10, 11, 13, 14, 19):
        ch = 2 + (idx_oar - 1)
        val = float(out[0, ch, 6, 5, 6])
        assert val == 1.0, f"Overlapping OAR idx {idx_oar} erased at (6,5,6)! got {val}"
    # Check universal biological roles at (6, 5, 6): ch 32=serial(LAD), 33=parallel(Lung+Heart), 34=ring(PTV_Ring+Body_Ring), 35=overlap=5*0.25=1.25
    assert float(out[0, 32, 6, 5, 6]) == 1.0, "Serial role missing for LAD!"
    assert float(out[0, 33, 6, 5, 6]) == 1.0, "Parallel role missing for Heart+Lung!"
    assert float(out[0, 34, 6, 5, 6]) == 1.0, "Avoid-ring role missing for PTV_Ring+Body_Ring!"
    assert abs(float(out[0, 35, 6, 5, 6]) - 1.25) < 1e-6, f"Expected overlap_cnt=1.25, got {float(out[0, 35, 6, 5, 6])}"

    # During training with oar_id_dropout=1.0: all 30 ID channels zeroed, all 4 universal biological-role channels KEPT!
    mod.train()
    out_drop = mod(b)["data"]
    assert float(out_drop[:, 2:32].abs().max()) == 0.0, "OAR-ID dropout=1.0 failed to zero specific OAR IDs!"
    assert float(out_drop[0, 32, 6, 5, 6]) == 1.0 and float(out_drop[0, 33, 6, 5, 6]) == 1.0
    assert float(out_drop[0, 34, 6, 5, 6]) == 1.0 and abs(float(out_drop[0, 35, 6, 5, 6]) - 1.25) < 1e-6

    # Deployment-time brand-new hospital organ (e.g. Pacemaker in custom_oar_roles[:, 0]) on a previously empty voxel (14, 14, 17)!
    mod.eval()
    b_new = dict(b)
    custom_roles = torch.zeros((1, 3, 16, 16, 20), dtype=torch.float32)
    custom_roles[:, 0, 14, 14, 17] = 1.0  # Brand-new serial organ (Pacemaker)!
    b_new["custom_oar_roles"] = custom_roles
    out_new = mod(b_new)["data"]
    assert float(out_new[0, 2:32, 14, 14, 17].sum()) == 0.0  # No fixed ID slot
    assert float(out_new[0, 32, 14, 14, 17]) == 1.0, "Unseen Pacemaker failed to activate serial_critical role!"
    assert abs(float(out_new[0, 35, 14, 14, 17]) - 0.25) < 1e-6

    # Also test unified hospital API: passing ONLY custom_oar_masks + custom_oar_role_ids auto-populates OneHotOAR roles!
    b_uni = dict(b)
    b_uni["custom_oar_masks"] = torch.zeros((1, 2, 16, 16, 20), dtype=torch.float32)
    b_uni["custom_oar_masks"][:, 0, 14, 14, 17] = 1.0  # Unseen Pacemaker (Serial=0)
    b_uni["custom_oar_masks"][:, 1, 14, 14, 18] = 1.0  # Unseen Kidney (Parallel=1)
    b_uni["custom_oar_role_ids"] = torch.tensor([0, 1])
    out_uni = mod(b_uni)["data"]
    assert float(out_uni[0, 32, 14, 14, 17]) == 1.0 and float(out_uni[0, 33, 14, 14, 18]) == 1.0
    assert abs(float(out_uni[0, 35, 14, 14, 17]) - 0.25) < 1e-6

    # Also test OpenSetStructureGraphPhasorBlock3D with dynamic unseen hospital contours (M = 37 -> 39!)
    sg = OpenSetStructureGraphPhasorBlock3D(channels=16, d_attn=8, cond_dims=3, min_vi=0.05, body_channel=36)
    x_pad = F.pad(out_new, (0, 12, 0, 16, 0, 16))  # (32, 32, 32) -> /4 = (8, 8, 8)
    pr, pi = torch.randn(1, 16, 8, 8, 8), torch.randn(1, 16, 8, 8, 8)
    vr = torch.randn(1, 16, 8, 8, 8)
    vi = F.softplus(torch.randn(1, 16, 8, 8, 8)) + 0.05
    b_new["custom_oar_masks"] = torch.zeros((1, 2, 16, 16, 20))
    b_new["custom_oar_masks"][:, 0, 12:15, 12:15, 15:18] = 1.0  # Pacemaker (serial)
    b_new["custom_oar_masks"][:, 1, 2:5, 12:15, 2:5] = 1.0      # Custom Kidney/Liver (parallel)
    b_new["custom_oar_role_ids"] = torch.tensor([0, 1])
    vr0, vi0 = sg(pr, pi, vr, vi, b_new["cond"], b_new, x_pad)
    assert (vr0 - vr).abs().max().item() < 1e-6 and (vi0 - vi).abs().max().item() < 1e-6, "Step-0 identity violated!"
    with torch.no_grad():
        sg.to_v_film.weight.normal_(0.0, 3.0)
        sg.to_v_film.bias.normal_(0.0, 3.0)
    vr1, vi1 = sg(pr, pi, vr, vi, b_new["cond"], b_new, x_pad)
    assert (vi1 >= 0.05 - 1e-7).all(), f"Theorem 3 violated on open-set dynamic tokens! min={vi1.min().item()}"
    print("[PASS] Lossless 30-bit overlapping OARs + site-aware Open-Set Roles + OAR-ID dropout + dynamic unseen-organ graph!")


def test_lossless_oar_bits_geud_n10_and_ucla_mw_l1():
    """Verify exact UCLA mwL1 + lossless overlapping oar_bits GEUDMomentLoss at n=(1, 2, 10) with zero-dose safety."""
    torch.manual_seed(17)
    b = _tiny_v4_batch(bs=2, shape=(12, 12, 16), is_lung=True)
    pred = (torch.rand_like(b["label"]) * 6.0).requires_grad_(True)
    pred_ref = pred.detach().clone().requires_grad_(True)
    # Zero out Heart entirely to stress-test n=10 fp32 underflow immunity!
    heart_mask = (((b["oar_bits"] >> 12) & 1) == 0).unsqueeze(1).float()
    p_z = pred * heart_mask
    p_z_ref = pred_ref * heart_mask

    # 1. Exact UCLA mwL1 check
    mw = UCLAMaskedWeightedL1Loss()
    v_mw = mw(p_z, b["label"], b)
    assert float(mw(b["label"], b["label"], b)) == 0.0
    t_pos = b["label"].clamp_min(0.0) * b["body"]
    w_ref = t_pos / t_pos.flatten(1).amax(dim=1).clamp_min(1e-6).view(-1, 1, 1, 1, 1)
    v_mw_ref = ((w_ref * (p_z_ref - b["label"]).abs()).flatten(1).sum(1) / b["body"].flatten(1).sum(1)).mean()
    assert abs(float((v_mw - v_mw_ref).detach())) < 1e-6

    # 2. Exact overlapping oar_bits gEUD (1, 2, 10) vs brute-force per-bit-plane reference loop!
    gm = GEUDMomentLoss(moments=(1, 2, 10), include_body=True, scale=10.0, eps=1e-4)
    v_fast = gm(p_z, b["label"], b)
    refs = []
    for i in range(2):
        pi, ti = p_z_ref[i, 0], b["label"][i, 0]
        masks = [b["body"][i, 0] > 0.5]
        for v in torch.unique(b["ptv_lvl"][i]):
            if int(v) > 0:
                masks.append(b["ptv_lvl"][i] == v)
        for bit in range(30):
            mk = ((b["oar_bits"][i] >> bit) & 1) > 0
            if mk.any():
                masks.append(mk)
        for mk in masks:
            for n in (1, 2, 10):
                refs.append((gm._geud(pi[mk], n) - gm._geud(ti[mk], n)).abs())
    v_ref = torch.stack(refs).mean()

    v_fast.backward()
    v_ref.backward()
    val_err = float((v_fast - v_ref).abs().item())
    grad_err = float((pred.grad - pred_ref.grad).abs().max().item())
    assert torch.isfinite(pred.grad).all(), "Non-finite grad in n=10 lossless oar_bits gEUD!"
    assert val_err < 1e-5, f"Lossless oar_bits gEUD value mismatch: {val_err}"
    assert grad_err < 1e-5, f"Lossless oar_bits gEUD grad mismatch: {grad_err}"

    # 3. Verify UCLAEdgeGradientLoss(grad_scale=10.0) activates k=50 cliff weighting on realistic Gy/10 steep edges (0.4 -> 4 Gy/vox)!
    t_cliff = torch.zeros((1, 1, 8, 8, 8))
    t_cliff[:, :, :, :, 4:] = 0.8  # 8 Gy step -> central diff = 0.4 in Gy/10 (4.0 Gy/vox!)
    p_cliff = torch.zeros_like(t_cliff, requires_grad=True)
    l_unscaled = UCLAEdgeGradientLoss(k_edge=50, lambda_edge=0.1, lambda_smooth=0.05, clamp_max=6.0, grad_scale=1.0)(p_cliff, t_cliff)
    l_scaled = UCLAEdgeGradientLoss(k_edge=50, lambda_edge=0.1, lambda_smooth=0.05, clamp_max=6.0, grad_scale=10.0)(p_cliff, t_cliff)
    # Unscaled 0.4^50 == 0 (only 0.05 smooth active), scaled (4.0)^50 clamped to 6.0 -> (0.05 + 0.60)/0.05 = 13.0x boost!
    ratio = float((l_scaled / l_unscaled.clamp_min(1e-12)).item())
    assert 12.5 < ratio < 13.5, f"Expected exact 13.0x Gy-unit cliff activation ratio, got {ratio:.2f}x"
    l_scaled.backward()
    assert torch.isfinite(p_cliff.grad).all()
    print(f"[PASS] UCLAMaskedWeightedL1Loss + Lossless oar_bits gEUD(1,2,10) (val={val_err:.2e}) + UCLAEdgeGrad Gy-scale ({ratio:.1f}x cliff boost)!")


def test_cbno3d_v4_ddp_grads_flip_tta_and_frozen_probe():
    """Verify full 47-ch CBNO-3D v4 channel alignment, 100%-finite DDP grads, flip_hw TTA, and frozen Laplacian probe."""
    torch.manual_seed(33)
    cfg = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v4_phys_hybrid.yaml"))
    # Measure exact full-scale parameter count before shrinking for fast CPU grad audit
    full_m = build_model(cfg, in_channels=10)
    full_params = count_params(full_m) / 1e6
    inner_full = full_m.net.net.net  # ModelWithHead -> PhysicsRayPrior3D -> OneHotOAR -> CBNO3Dv4
    assert inner_full.source_enc.anat_channels == 38, f"Expected anat=38, got {inner_full.source_enc.anat_channels}"
    assert inner_full.primary_field.body_channel == 36, f"Expected body=36, got {inner_full.primary_field.body_channel}"
    assert inner_full.primary_field.beam_channel == 38, f"Expected beam=38, got {inner_full.primary_field.beam_channel}"
    assert inner_full.primary_field.ray_channel == 44, f"Expected ray=44, got {inner_full.primary_field.ray_channel}"
    assert isinstance(inner_full.potential_enc.fine_net, RobustMultiScaleStem3D), "Expected 3-branch RobustMultiScaleStem3D!"
    assert 2.5 < full_params < 6.0, f"Unexpected CBNO-3D v4 param count: {full_params:.2f}M"
    del full_m

    # Shrunk widths for fast CPU DDP & probe verification
    cfg.model.params.c_global = 16
    cfg.model.params.c_mid = 8
    cfg.model.params.c_fine = 4
    cfg.model.params.n_global_layers = 2
    cfg.model.params.n_mid_layers = 2
    cfg.model.params.n_fine_steps = 2
    cfg.model.params.phasor_dim = 8
    cfg.model.params.boundary_pad = 2

    loss_fn = build_loss(cfg)
    b = _tiny_v4_batch(bs=1, shape=(16, 16, 20), is_lung=True)

    for ckpt_mode in ("fine", "mid"):
        cfg.model.params.checkpoint_mode = ckpt_mode
        m = build_model(cfg, in_channels=10)
        m.train()
        out = m(b)
        total, parts = loss_fn(out, b)
        assert torch.isfinite(total), f"Non-finite v4 hybrid loss ({ckpt_mode}): {total} ({parts})"
        for req in ("official_metric1", "ucla_mw_l1", "geud_moment", "ucla_edge_grad", "complex_isodose_phasor", "madelung_gauge@born_psi"):
            assert req in parts, f"Missing hybrid loss part {req}: {list(parts)}"
        total.backward()
        missing = [k for k, p in m.named_parameters() if p.requires_grad and p.grad is None]
        nonfin = [k for k, p in m.named_parameters() if p.requires_grad and not torch.isfinite(p.grad).all()]
        assert not missing, f"DDP unused params in cbno3d_v4 ({ckpt_mode}): {missing}"
        assert not nonfin, f"Non-finite grads in cbno3d_v4 ({ckpt_mode}): {nonfin}"

    # Verify flip_hw TTA with oar_bits + custom_oar_roles + custom_oar_masks
    m.eval()
    b_eval = dict(b)
    b_eval["custom_oar_roles"] = torch.zeros((1, 3, 16, 16, 20))
    b_eval["custom_oar_roles"][:, 0, 12:14, 12:14, 14:17] = 1.0
    b_eval["custom_oar_masks"] = b_eval["custom_oar_roles"][:, 0:1]
    res_tta = evaluate(m, [b_eval], cfg, torch.device("cpu"), ["dose_score_official", "dose_score", "delta_hi"], tta="flip_hw")
    assert all(np.isfinite(v) for v in res_tta["mean"].values())

    # Verify bit-identical frozen Laplacian uncertainty probe transfer (v4 hybrid -> v4 unc probe)!
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        src_ckpt = os.path.join(td, "v4_best.pt")
        save_checkpoint(src_ckpt, {"model": m.state_dict()})
        with torch.no_grad():
            pred_before = m(b)["pred"].clone()

        cfg_p = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v4_unc_probe.yaml"))
        cfg_p.model.params.c_global = 16
        cfg_p.model.params.c_mid = 8
        cfg_p.model.params.c_fine = 4
        cfg_p.model.params.n_global_layers = 2
        cfg_p.model.params.n_mid_layers = 2
        cfg_p.model.params.n_fine_steps = 2
        cfg_p.model.params.phasor_dim = 8
        cfg_p.model.params.boundary_pad = 2
        pm = build_model(cfg_p, in_channels=10)
        dt = Trainer.__new__(Trainer)
        dt.cfg = cfg_p
        dt.raw_model = pm
        dt.is_main = False
        dt._init_from_checkpoint(src_ckpt)
        dt._apply_trainable_prefixes(["unc_head"])
        lap_loss = LaplacianUncertaintyLoss(beta=0.5)
        opt = torch.optim.Adam([p for p in pm.parameters() if p.requires_grad], lr=1e-2)
        pm.train()
        for _ in range(2):
            opt.zero_grad()
            o_p = pm(b)
            l_p = lap_loss(o_p["unc_lap"], b["label"], b)
            l_p.backward()
            opt.step()
        pm.eval()
        with torch.no_grad():
            pred_after = pm(b)["pred"]
        diff = float((pred_after - pred_before).abs().max().item())
        assert diff < 1e-6, f"Frozen v4 probe changed pred! diff={diff}"
    print(f"[PASS] CBNO-3D v4 ({full_params:.2f}M full, 47ch aligned) 100%-finite DDP grads + flip_hw TTA + frozen probe (diff={diff:.1e})!")


def test_build_oar_bits_packer_and_all_new_configs():
    """Verify build_oar_bits.pack_plan_oar_bits preserves overlapping Lung OARs & all new Beat-UCLA YAMLs load."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        D, H, W = 16, 16, 20
        raw = {
            "img": np.zeros((D, H, W), dtype=np.float32),
            "isocenter": np.array([D / 2.0, H / 2.0, W / 2.0]),
            "PTV_Ring.3-2": np.zeros((D, H, W), dtype=np.uint8),
            "Total Lung-GTV": np.zeros((D, H, W), dtype=np.uint8),
            "Heart": np.zeros((D, H, W), dtype=np.uint8),
            "LAD": np.zeros((D, H, W), dtype=np.uint8),
            "Body_Ring0-3": np.zeros((D, H, W), dtype=np.uint8),
        }
        raw["PTV_Ring.3-2"][4:10, 4:10, 4:12] = 1
        raw["Total Lung-GTV"][2:14, 2:14, 2:16] = 1
        raw["Heart"][5:9, 5:9, 5:10] = 1
        raw["LAD"][6:8, 6:8, 6:9] = 1
        raw["Body_Ring0-3"][2:14, 2:8, 2:16] = 1
        p_npz = os.path.join(td, "0617-999999+imrt+MOS_1.npz")
        np.savez(p_npz, arr_0=np.array(raw, dtype=object))

        obj = {"0617-999999": ["PTV_Ring.3-2", "Total Lung-GTV", "Heart", "LAD", "Body_Ring0-3"]}
        bits, n_multi, n_any = pack_plan_oar_bits(p_npz, site=2.0, crop=(D, H, W), obj_dict=obj)
        assert bits.dtype == np.uint32 and bits.shape == (D, H, W)
        assert n_multi > 0 and n_any >= n_multi
        # At (6, 6, 7), ALL 5 Lung structures overlap -> all 5 bits (9, 10, 12, 13, 18) MUST be set!
        v = int(bits[6, 6, 7])
        for bit in (9, 10, 12, 13, 18):
            assert (v >> bit) & 1 == 1, f"Bit {bit} missing at overlap voxel!"

    for yname in ("cbno3d_v4_phys_hybrid.yaml", "cbno3d_v4_unc_probe.yaml", "phys_mednext_m_k5.yaml"):
        c = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / yname))
        assert c.data.use_oar_bits is True and c.data.open_set_roles is True and c.data.physics_prior is True

    # Full 128x128x208 shape & finiteness check on CBNO-3D v4
    cfg = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v4_phys_hybrid.yaml"))
    cfg.model.params.c_global = 16
    cfg.model.params.c_mid = 8
    cfg.model.params.c_fine = 4
    cfg.model.params.n_global_layers = 1
    cfg.model.params.n_mid_layers = 1
    cfg.model.params.n_fine_steps = 1
    cfg.model.params.phasor_dim = 8
    m128 = build_model(cfg, in_channels=10).eval()
    b128 = _tiny_v4_batch(bs=1, shape=(128, 128, 208), is_lung=True)
    with torch.no_grad():
        o128 = m128(b128)
    assert tuple(o128["pred"].shape) == (1, 1, 128, 128, 208)
    assert tuple(o128["pred_mid"].shape) == (1, 1, 64, 64, 104)
    assert tuple(o128["pred_global"].shape) == (1, 1, 32, 32, 52)
    assert torch.isfinite(o128["pred"]).all()
    print("[PASS] build_oar_bits.py exact overlap packer + all 3 Beat-UCLA YAMLs + full 128x128x208 v4 forward verified!")


if __name__ == "__main__":
    test_oar_bits_lossless_overlap_and_open_set_roles()
    test_lossless_oar_bits_geud_n10_and_ucla_mw_l1()
    test_cbno3d_v4_ddp_grads_flip_tta_and_frozen_probe()
    test_build_oar_bits_packer_and_all_new_configs()
    print("\nALL 4 BEAT-UCLA STAGE 1+2 (CBNO-3D v4, LOSSLESS OAR_BITS, OPEN-SET ROLES & HYBRID LOSS) TESTS PASSED!")
