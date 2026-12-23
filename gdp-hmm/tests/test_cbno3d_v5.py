import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.losses import build_loss
from src.losses.official_and_spectral import ClinicalDVHQuantileLoss
from src.models import build_model
from src.models.cbno3d_v5 import CBNO3Dv5, ParetoPotentialFiLM3D
from src.models.physics_prior import PhysicsRayPrior3D
from src.utils.config import load_config
from src.utils.torch_utils import count_params


def test_exact_gpu_3d_edt_thin_ptv_and_flip_equivariance():
    torch.manual_seed(0)
    prior = PhysicsRayPrior3D(torch.nn.Identity(), add_distance_channels=True)
    d, h, w = 10, 12, 14
    sp = (2.0, 2.5, 3.0)
    seed = torch.zeros((1, d, h, w), dtype=torch.bool)
    seed[0, 3, 5, 7] = True
    seed[0, 7, 9, 2] = True

    edt = prior._exact_edt_3d_mm(seed, sp, chunk=4)[0]
    zz, yy, xx = torch.meshgrid(
        torch.arange(d, dtype=torch.float32) * sp[0],
        torch.arange(h, dtype=torch.float32) * sp[1],
        torch.arange(w, dtype=torch.float32) * sp[2],
        indexing="ij",
    )
    d1 = torch.sqrt((zz - 3 * sp[0]).square() + (yy - 5 * sp[1]).square() + (xx - 7 * sp[2]).square())
    d2 = torch.sqrt((zz - 7 * sp[0]).square() + (yy - 9 * sp[1]).square() + (xx - 2 * sp[2]).square())
    ref = torch.minimum(d1, d2)
    max_err = float((edt - ref).abs().max().item())
    assert max_err < 1e-5, f"3D EDT mismatch: max_err={max_err}"

    # Verify thin 1-voxel high-Rx boost PTV is preserved (NOT erased by area downsampling!)
    x = torch.zeros((1, 10, 32, 32, 32), dtype=torch.float32)
    x[:, 0, 12:20, 12:20, 12:20] = 5.0  # Lower-Rx PTV
    x[:, 0, 15, 15, 15] = 7.0           # Single-voxel thin high-Rx boost!
    x[:, 3, 4:28, 4:28, 4:28] = 1.0     # Body
    x[:, 4] = 0.1
    x[:, 6, 15, :, 16] = 1.0
    p_orig = prior.compute_physics_channels(x)
    assert p_orig.shape == (1, 7, 32, 32, 32)
    assert float(p_orig[0, 4, 15, 15, 15].item()) > 0.85, f"Thin boost PTV erased in d_ptv_high: {p_orig[0, 4, 15, 15, 15].item()}"

    # Exact flip_hw equivariance on all 3 distance channels
    p_flip = torch.flip(prior.compute_physics_channels(torch.flip(x, dims=(-2, -1))), dims=(-2, -1))
    eq_err = float((p_orig[:, 4:7] - p_flip[:, 4:7]).abs().max().item())
    assert eq_err < 1e-4, f"Distance channels flip_hw equivariance error={eq_err}"
    print(f"[PASS] test_exact_gpu_3d_edt_thin_ptv_and_flip_equivariance (edt_err={max_err:.2e}, boost={p_orig[0,4,15,15,15]:.3f}, flip_err={eq_err:.2e})")


def test_pareto_film_cfg_identity_and_theorem3():
    film = ParetoPotentialFiLM3D(pareto_dim=4, c_fine=4, c_mid=8, c_global=16, min_vi=0.05)
    # Give non-zero weights simulating a fully trained model
    with torch.no_grad():
        for p in film.parameters():
            p.uniform_(-2.0, 2.0)

    vr_f, vi_f = torch.randn(2, 4, 8, 8, 8), torch.rand(2, 4, 8, 8, 8) + 0.05
    vr_m, vi_m = torch.randn(2, 8, 4, 4, 4), torch.rand(2, 8, 4, 4, 4) + 0.05
    vr_g, vi_g = torch.randn(2, 16, 2, 2, 2), torch.rand(2, 16, 2, 2, 2) + 0.05

    # 1. When is_cond == 0 ([0, 0, 0, 0]), MUST be exact mathematical identity even with large trained weights!
    p_zero = torch.zeros((2, 4))
    out0 = film(p_zero, vr_f, vi_f, vr_m, vi_m, vr_g, vi_g)
    for a, b in zip(out0, (vr_f, vi_f, vr_m, vi_m, vr_g, vi_g)):
        assert float((a - b).abs().max().item()) < 1e-6, "ParetoFiLM failed exact identity when is_cond==0!"

    # 2. Under extreme active Pareto sliders (is_cond == 1), Theorem 3 (V_I >= min_vi=0.05) MUST hold strictly!
    p_ext = torch.tensor([[2.5, -2.5, 2.5, 1.0], [-2.5, 2.5, -2.5, 1.0]])
    of_r, of_i, om_r, om_i, og_r, og_i = film(p_ext, vr_f, vi_f, vr_m, vi_m, vr_g, vi_g)
    assert float(of_i.min().item()) >= 0.05 - 1e-6
    assert float(om_i.min().item()) >= 0.05 - 1e-6
    assert float(og_i.min().item()) >= 0.05 - 1e-6
    assert float((of_r - vr_f).abs().max().item()) > 1e-2, "Active Pareto slider had no effect on V_R!"
    print("[PASS] test_pareto_film_cfg_identity_and_theorem3")


def test_clinical_dvh_quantile_loss():
    torch.manual_seed(1)
    d, h, w = 24, 24, 24
    loss_fn = ClinicalDVHQuantileLoss()
    tgt = torch.rand((1, 1, d, h, w)) * 5.0
    ptv_lvl = torch.zeros((1, d, h, w), dtype=torch.uint8)
    ptv_lvl[:, 8:16, 8:16, 8:16] = 2
    ptv_lvl[:, 6:18, 6:18, 6:18] = torch.where(ptv_lvl[:, 6:18, 6:18, 6:18] == 0, torch.tensor(1, dtype=torch.uint8), ptv_lvl[:, 6:18, 6:18, 6:18])
    oar_bits = torch.zeros((1, d, h, w), dtype=torch.int32)
    oar_bits[:, 2:7, 2:7, 2:7] |= (1 << 29) | (1 << 21)  # Overlapping SpinalCord (serial) + Parotid (parallel)
    batch = {"ptv_lvl": ptv_lvl, "oar_bits": oar_bits, "cond": torch.tensor([[1.0, 1.0, 0.0]])}

    l0 = loss_fn(tgt, tgt, batch)
    assert float(l0.item()) < 1e-6, f"Expected 0.0 when pred==tgt, got {l0.item()}"

    pred = (tgt + 0.3 * torch.randn_like(tgt)).clamp_min(0.0).requires_grad_(True)
    l1 = loss_fn(pred, tgt, batch)
    assert float(l1.item()) > 0.05
    l1.backward()
    assert torch.isfinite(pred.grad).all()
    assert float(pred.grad[:, :, 8:16, 8:16, 8:16].abs().sum().item()) > 0.0
    assert float(pred.grad[:, :, 2:7, 2:7, 2:7].abs().sum().item()) > 0.0
    print(f"[PASS] test_clinical_dvh_quantile_loss (l0={l0.item():.2e}, l1={l1.item():.4f})")


def test_cbno3d_v5_zero_leakage_dserial_pareto_and_backward():
    torch.manual_seed(2)
    cfg = load_config("configs/experiments/fyp2/cbno3d_v5_pareto.yaml")
    m_full = build_model(cfg, 10)
    n_full_m = count_params(m_full) / 1e6
    assert 3.0 <= n_full_m <= 3.5, f"Expected ~3.12M params, got {n_full_m:.2f}M"

    cfg_small = load_config(
        "configs/experiments/fyp2/cbno3d_v5_pareto.yaml",
        ["model.params.c_global=16", "model.params.c_mid=8", "model.params.c_fine=4",
         "model.params.n_global_layers=1", "model.params.n_mid_layers=1", "model.params.n_fine_steps=1",
         "model.params.phasor_dim=8", "model.params.pareto_drop_prob=0.0", "model.params.checkpoint_mode=none"],
    )
    model = build_model(cfg_small, 10)
    loss_fn = build_loss(cfg_small)

    d, h, w = 32, 32, 32
    x = torch.zeros((1, 10, d, h, w))
    x[:, 0, 12:18, 12:18, 12:18] = 6.0
    x[:, 3, 4:28, 4:28, 4:28] = 1.0
    x[:, 4] = 0.05
    x[:, 6, 15, :, 16] = 1.0
    body = x[:, 3:4].clone()
    ptv_lvl = torch.zeros((1, d, h, w), dtype=torch.uint8)
    ptv_lvl[:, 12:18, 12:18, 12:18] = 1
    oar_bits = torch.zeros((1, d, h, w), dtype=torch.int32)
    oar_bits[:, 10:15, 10:15, 10:15] |= (1 << 29) | (1 << 21)
    lbl_a = (x[:, 0:1] * 0.9 + 0.5) * body
    lbl_b = (x[:, 0:1] * 0.2 + 3.0) * body

    batch_a = {
        "data": x, "body": body, "ptv_lvl": ptv_lvl, "oar_bits": oar_bits,
        "oar_idx": torch.zeros((1, d, h, w), dtype=torch.uint8),
        "cond": torch.tensor([[1.0, 1.0, 0.0]]),
        "spacing": torch.tensor([[2.5, 2.5, 2.5]]),
        "label": lbl_a,
    }
    batch_b = {**batch_a, "label": lbl_b}

    # 1. STRICT ZERO-LEAKAGE CHECK in eval(): wildly different labels MUST produce bit-identical output!
    model.eval()
    with torch.no_grad():
        pa = model(batch_a)["pred"]
        pb = model(batch_b)["pred"]
    assert float((pa - pb).abs().max().item()) == 0.0, "DATA LEAKAGE DETECTED in eval()!"
    assert float(pa.min().item()) >= 0.0

    # 2. Training forward (pareto active -> updates site-0 EMA buffers!) + full 10-term backward
    core = model.net.net.net  # ModelWithHead -> PhysicsRayPrior3D -> OneHotOAR -> CBNO3Dv5
    ema_before = core._pareto_mean.clone()
    model.train()
    out = model(batch_a)
    assert not torch.equal(core._pareto_mean, ema_before), "Site-aware Pareto EMA buffers did not update during active train!"
    loss, _ = loss_fn(out, batch_a)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # 3. 3-D clinician slider auto-activates is_cond=1 & steers smoothly; [0,0,0] stays identical to neutral!
    model.eval()
    with torch.no_grad():
        core.pareto_film.net[-1].weight.fill_(0.25)
        core.fine_phys_skip.weight.fill_(0.15)
        p_none = model(batch_a)["pred"]
        p_zero = model({**batch_a, "pareto_pref": torch.tensor([[0.0, 0.0, 0.0]])})["pred"]
        p_spare = model({**batch_a, "pareto_pref": torch.tensor([[1.5, 0.0, 0.0]])})["pred"]
    assert float((p_none - p_zero).abs().max().item()) == 0.0, "3-D [0,0,0] must equal neutral!"
    assert float((p_spare - p_none).abs().max().item()) > 1e-4, "3-D Pareto slider had no effect!"
    assert float(p_spare.min().item()) >= 0.0

    # 4. Dynamic zero-shot custom Serial organ updates d_serial clearance channel in fine_phys_skip!
    custom_m = torch.zeros((1, 1, d, h, w))
    custom_m[:, :, 20:24, 20:24, 20:24] = 1.0
    with torch.no_grad():
        p_cust = model({**batch_a, "custom_oar_masks": custom_m, "custom_oar_role_ids": torch.tensor([0])})["pred"]
    assert float((p_cust - p_none).abs().max().item()) > 1e-4, "Zero-shot custom_oar_masks + d_serial had no effect!"

    # 5. Frozen Laplacian uncertainty probe builds & outputs calibrated unc_sigma
    cfg_unc = load_config(
        "configs/experiments/fyp2/cbno3d_v5_unc_probe.yaml",
        ["model.params.c_global=16", "model.params.c_mid=8", "model.params.c_fine=4",
         "model.params.n_global_layers=1", "model.params.n_mid_layers=1", "model.params.n_fine_steps=1",
         "model.params.phasor_dim=8"],
    )
    m_unc = build_model(cfg_unc, 10).eval()
    with torch.no_grad():
        o_unc = m_unc(batch_a)
    assert o_unc["unc_sigma"].shape == (1, 1, d, h, w) and o_unc["unc_lap"].shape == (1, 2, d, h, w)
    print(f"[PASS] test_cbno3d_v5_zero_leakage_dserial_pareto_and_backward (full_params={n_full_m:.2f}M, loss={loss.item():.4f})")


if __name__ == "__main__":
    test_exact_gpu_3d_edt_thin_ptv_and_flip_equivariance()
    test_pareto_film_cfg_identity_and_theorem3()
    test_clinical_dvh_quantile_loss()
    test_cbno3d_v5_zero_leakage_dserial_pareto_and_backward()
    print("\nALL AUDITED CBNO-3D v5-PARETO TESTS PASSED!")
