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


def test_exact_gpu_3d_edt_and_flip_equivariance():
    torch.manual_seed(0)
    prior = PhysicsRayPrior3D(torch.nn.Identity(), add_distance_channels=True)
    d, h, w = 10, 12, 14
    sp = (2.0, 2.5, 3.0)
    seed = torch.zeros((1, d, h, w), dtype=torch.bool)
    seed[0, 3, 5, 7] = True
    seed[0, 7, 9, 2] = True

    edt = prior._exact_edt_3d_mm(seed, sp, chunk=4)[0]
    # Brute-force reference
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

    # Check 7-channel flip_hw equivariance
    x = torch.zeros((1, 10, 32, 32, 32), dtype=torch.float32)
    x[:, 0, 12:18, 10:16, 14:20] = 6.0  # PTV high
    x[:, 3, 4:28, 4:28, 4:28] = 1.0     # Body
    x[:, 4] = 0.1                        # CT tissue
    x[:, 6, 15, :, 16] = 1.0             # Angle spoke
    p_orig = prior.compute_physics_channels(x)
    assert p_orig.shape == (1, 7, 32, 32, 32)
    assert float(p_orig[:, 4:7].min().item()) >= -1e-6 and float(p_orig[:, 4:7].max().item()) <= 1.0 + 1e-6
    p_flip = torch.flip(prior.compute_physics_channels(torch.flip(x, dims=(-2, -1))), dims=(-2, -1))
    eq_err = float((p_orig[:, 4:7] - p_flip[:, 4:7]).abs().max().item())
    assert eq_err < 1e-4, f"Distance channels flip_hw equivariance error={eq_err}"
    print(f"[PASS] test_exact_gpu_3d_edt_and_flip_equivariance (edt_err={max_err:.2e}, flip_err={eq_err:.2e})")


def test_clinical_dvh_quantile_loss():
    torch.manual_seed(1)
    d, h, w = 24, 24, 24
    loss_fn = ClinicalDVHQuantileLoss()
    tgt = torch.rand((1, 1, d, h, w)) * 5.0
    ptv_lvl = torch.zeros((1, d, h, w), dtype=torch.uint8)
    ptv_lvl[:, 8:16, 8:16, 8:16] = 2
    ptv_lvl[:, 6:18, 6:18, 6:18] = torch.where(ptv_lvl[:, 6:18, 6:18, 6:18] == 0, torch.tensor(1, dtype=torch.uint8), ptv_lvl[:, 6:18, 6:18, 6:18])
    oar_bits = torch.zeros((1, d, h, w), dtype=torch.int32)
    oar_bits[:, 2:7, 2:7, 2:7] |= (1 << 29) | (1 << 21)  # Overlapping SpinalCord + Parotid
    batch = {"ptv_lvl": ptv_lvl, "oar_bits": oar_bits, "cond": torch.tensor([[1.0, 1.0, 0.0]])}

    # Exact zero when pred == target
    l0 = loss_fn(tgt, tgt, batch)
    assert float(l0.item()) < 1e-6, f"Expected 0.0 when pred==tgt, got {l0.item()}"

    # Finite gradients when pred != target
    pred = (tgt + 0.3 * torch.randn_like(tgt)).clamp_min(0.0).requires_grad_(True)
    l1 = loss_fn(pred, tgt, batch)
    assert float(l1.item()) > 0.05
    l1.backward()
    assert torch.isfinite(pred.grad).all()
    assert float(pred.grad[:, :, 8:16, 8:16, 8:16].abs().sum().item()) > 0.0
    assert float(pred.grad[:, :, 2:7, 2:7, 2:7].abs().sum().item()) > 0.0
    print(f"[PASS] test_clinical_dvh_quantile_loss (l0={l0.item():.2e}, l1={l1.item():.4f})")


def test_cbno3d_v5_zero_leakage_pareto_and_backward():
    torch.manual_seed(2)
    cfg = load_config("configs/experiments/fyp2/cbno3d_v5_pareto.yaml")
    # Verify full production parameter count first (~3.1-3.3M!)
    m_full = build_model(cfg, 10)
    n_full_m = count_params(m_full) / 1e6
    assert 2.8 <= n_full_m <= 3.8, f"Expected ~3.2M params, got {n_full_m:.2f}M"

    # Build tiny fast variant for CPU forward/backward verification
    cfg_small = load_config(
        "configs/experiments/fyp2/cbno3d_v5_pareto.yaml",
        ["model.params.c_global=16", "model.params.c_mid=8", "model.params.c_fine=4",
         "model.params.n_global_layers=1", "model.params.n_mid_layers=1", "model.params.n_fine_steps=1",
         "model.params.phasor_dim=8", "model.params.checkpoint_mode=none"],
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
    oar_bits[:, 6:10, 6:10, 6:10] |= (1 << 29) | (1 << 21)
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

    # 1. STRICT ZERO-LEAKAGE CHECK in eval(): drastically different label MUST yield bit-identical pred!
    model.eval()
    with torch.no_grad():
        pa = model(batch_a)["pred"]
        pb = model(batch_b)["pred"]
    leak_diff = float((pa - pb).abs().max().item())
    assert leak_diff == 0.0, f"DATA LEAKAGE DETECTED in eval(): diff={leak_diff}"
    assert float(pa.min().item()) >= 0.0, "Born non-negativity violated!"

    # 2. Training forward + full 10-term hybrid loss backward
    model.train()
    out = model(batch_a)
    assert "pred" in out and "born_psi" in out and "pred_mid" in out and "pred_global" in out
    loss, parts = loss_fn(out, batch_a)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    grads_ok = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert grads_ok, "Non-finite gradients in CBNO3Dv5!"

    # 3. Active Pareto steering + Theorem 1/3 preservation after 1 optimizer step
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    opt.step()
    model.eval()
    # Explicitly perturb ParetoPotentialFiLM3D final weight to simulate trained steering response
    core = model.net.net.net  # ModelWithHead -> PhysicsRayPrior3D -> OneHotOAR -> CBNO3Dv5
    with torch.no_grad():
        core.pareto_film.net[-1].weight.fill_(0.25)
    with torch.no_grad():
        p_neut = model({**batch_a, "pareto_pref": torch.tensor([[0.0, 0.0, 0.0]])})["pred"]
        p_spare = model({**batch_a, "pareto_pref": torch.tensor([[1.5, 0.0, 0.0]])})["pred"]
    assert float(p_spare.min().item()) >= 0.0, "Born non-negativity violated under Pareto steering!"
    assert float((p_spare - p_neut).abs().max().item()) > 1e-4, "Pareto slider had no effect!"

    # 4. Frozen Laplacian uncertainty probe config builds cleanly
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
    print(f"[PASS] test_cbno3d_v5_zero_leakage_pareto_and_backward (full_params={n_full_m:.2f}M, loss={loss.item():.4f}, leak={leak_diff})")


if __name__ == "__main__":
    test_exact_gpu_3d_edt_and_flip_equivariance()
    test_clinical_dvh_quantile_loss()
    test_cbno3d_v5_zero_leakage_pareto_and_backward()
    print("\nALL CBNO-3D v5-PARETO TESTS PASSED!")
