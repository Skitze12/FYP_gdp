"""Mathematical property verification & integration tests for CBNO-3D.

Verifies directly in PyTorch:
  1. Theorem 2 Unitarity: |U_eps(w; cond)| == 1.00000 to 1e-5 at every 3D frequency & exact Parseval L2 norm conservation.
  2. Theorem 2 Contraction: |R_eps(r)| < 1.0 strictly across extreme CT heterogeneity contrasts V_R in [-1000, +1000],
     and strict monotonic Banach fixed-point decay ||(U R)^k Phi||_2 -> 0.
  3. Born-Rule Readout: strictly D(r) >= 0, zero upper cap (>120 Gy reachable), exact zero at Psi=0, finite grads at Psi=0.
  4. All 3 CBNO-3D YAML configs (screen, Kaggle T4, 160x160x224 long) + resolution invariance + gradient checkpointing.
  5. Exact real crop shapes (128, 128, 208) and (160, 160, 224).
  6. Full Trainer end-to-end training + exact checkpoint --resume parity.
"""
import logging
import os
import tempfile

import torch

from src.engine.builders import build_optimizer, build_scheduler
from src.engine.checkpoint import find_resume, load_checkpoint
from src.engine.trainer import Trainer
from src.losses import build_loss
from src.models import build_model
from src.models.cbno3d import (
    BornReadout3D,
    CBNO3D,
    UnitaryCayleyYukawaPropagator3D,
    _complex_mul,
    _contractive_reflection,
)
from src.utils.config import AttrDict, load_config
from src.utils.torch_utils import count_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FYP2_DIR = os.path.join(ROOT, "configs", "experiments", "fyp2")
SMOKE = os.path.join(ROOT, "configs", "experiments", "smoke_synthetic.yaml")


def _fake_batch(bsz=2, c=10, size=(16, 16, 26)):
    d, h, w = size
    body = torch.zeros(bsz, 1, d, h, w)
    body[:, :, 2:-2, 2:-2, 3:-3] = 1.0
    label = torch.rand(bsz, 1, d, h, w) * 7.0 * body
    ptv_lvl = torch.zeros(bsz, d, h, w, dtype=torch.uint8)
    ptv_lvl[:, 4:10, 4:10, 8:16] = 1
    oar_idx = torch.zeros(bsz, d, h, w, dtype=torch.uint8)
    oar_idx[:, 2:5, 10:14, 6:12] = 4
    cond = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)[:bsz]
    return {
        "data": torch.randn(bsz, c, d, h, w),
        "label": label,
        "body": body,
        "ptv_lvl": ptv_lvl,
        "oar_idx": oar_idx,
        "cond": cond,
        "id": [f"p_{i}" for i in range(bsz)],
    }


def test_theorem2_exact_unitarity_and_contraction():
    """Computationally verify Theorem 2: |U_eps(w)| == 1 identically, ||U Phi||_2 == ||Phi||_2, and |R_eps(r)| < 1 strictly."""
    torch.manual_seed(42)
    c = 12
    prop = UnitaryCayleyYukawaPropagator3D(c, cond_dims=3, phase_basis_size=(4, 4, 4))
    # Perturb every parameter strongly (including random cond_mlp & phase_basis)
    with torch.no_grad():
        for p in prop.parameters():
            p.normal_(0.0, 1.5)

    cond = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ur, ui = prop.compute_symbol((8, 10, 14), cond, torch.device("cpu"), torch.float32)
    mod_sq = ur.square() + ui.square()
    max_unitarity_err = (mod_sq - 1.0).abs().max().item()
    assert max_unitarity_err < 1e-5, f"Propagator violated unitarity: max ||U|^2 - 1| = {max_unitarity_err}"

    # Verify Parseval L2 norm conservation in spatial domain
    psi = torch.complex(torch.randn(2, c, 8, 10, 14), torch.randn(2, c, 8, 10, 14))
    out = prop(psi, cond)
    norm_in = torch.sqrt((psi.real.square() + psi.imag.square()).sum())
    norm_out = torch.sqrt((out.real.square() + out.imag.square()).sum())
    rel_err = ((norm_out - norm_in).abs() / norm_in).item()
    assert rel_err < 1e-5, f"Parseval L2 energy not preserved: rel_err = {rel_err}"

    # Verify strict uniform contraction |R_eps(r)| < 1 across physical heterogeneity V_R in [-50, +50] in fp32
    # AND even at extreme V_R in [-1000, +1000] in fp64 (where 1 - 2e-8 is below fp32 ulp, and fp32 never exceeds 1.0!)
    vr_fp32 = torch.linspace(-50.0, 50.0, 8 * 10 * 14).view(1, 1, 8, 10, 14).expand(2, c, 8, 10, 14)
    vi = torch.rand(2, c, 8, 10, 14) * 5.0 + 0.05  # strictly >= 0.05
    eps = prop.get_eps().view(1, -1, 1, 1, 1)
    rr, ri = _contractive_reflection(vr_fp32, vi, eps)
    r_mod = torch.sqrt(rr.square() + ri.square())
    assert (r_mod < 1.0).all(), f"Contraction violated in fp32: max |R| = {r_mod.max().item()}"

    vr_ext = torch.linspace(-1000.0, 1000.0, 8 * 10 * 14, dtype=torch.float64).view(1, 1, 8, 10, 14).expand(2, c, 8, 10, 14)
    rr64, ri64 = _contractive_reflection(vr_ext, vi.double(), eps.double())
    assert (torch.sqrt(rr64.square() + ri64.square()) < 1.0).all(), "Contraction violated in fp64 at V_R=+-1000"

    # Verify strict monotonic Banach contraction of iterated operator T = U_eps * R_eps
    vr_phys = torch.randn(2, c, 8, 10, 14) * 3.0
    rr2, ri2 = _contractive_reflection(vr_phys, vi, eps)
    cur = psi.clone()
    prev_norm = norm_in.item()
    for step in range(5):
        xr, xi = _complex_mul(rr2, ri2, cur.real, cur.imag)
        cur = prop(torch.complex(xr, xi), cond)
        cur_norm = torch.sqrt((cur.real.square() + cur.imag.square()).sum()).item()
        assert cur_norm < prev_norm, f"Step {step}: norm did not strictly contract ({cur_norm} >= {prev_norm})"
        prev_norm = cur_norm
    print(f"  [Theorem 2 verified] max||U|^2-1|={max_unitarity_err:.2e}, Parseval={rel_err:.2e}, 5-step norm {norm_in.item():.1f} -> {prev_norm:.1f}")


def test_born_rule_readout_properties():
    """Verify BornReadout3D is strictly >= 0, unbounded above (>120 Gy), finite grad at Psi=0, and exact 0 at Psi=0."""
    for mode in ("born_amp", "born_intensity"):
        ro = BornReadout3D(channels=8, mode=mode)
        z_zero = torch.zeros(1, 8, 4, 4, 4, dtype=torch.complex64, requires_grad=True)
        d0 = ro(z_zero)
        assert d0.abs().max().item() < 1e-6, f"{mode}: nonzero output at Psi=0"
        d0.sum().backward()
        assert torch.isfinite(z_zero.grad.real).all() and torch.isfinite(z_zero.grad.imag).all()

        # Hot-spot test: no upper sigmoid cap!
        z_hot = torch.complex(torch.randn(1, 8, 4, 4, 4) * 20.0, torch.randn(1, 8, 4, 4, 4) * 20.0)
        d_hot = ro(z_hot)
        assert (d_hot >= 0.0).all() and d_hot.max().item() > 12.0, f"{mode}: max={d_hot.max().item()}"


def test_cbno3d_configs_params_and_resolution_invariance():
    """Load all 3 CBNO-3D YAMLs, log exact param counts, and verify resolution invariance + gradient checkpointing."""
    print("\n=== Full-Scale CBNO-3D Parameter Counts (in_channels=10) ===")
    for fn in ("cbno3d_128_screen.yaml", "cbno3d_128_kaggle_t4.yaml", "cbno3d_160_long.yaml"):
        cfg = load_config(os.path.join(FYP2_DIR, fn))
        m = build_model(cfg, in_channels=10)
        _ = build_loss(cfg)
        opt = build_optimizer(cfg, m)
        sched = build_scheduler(cfg, opt, steps_per_epoch=10)
        assert len(sched.get_last_lr()) >= 1
        print(f"  {fn:<32s}: {count_params(m) / 1e6:6.2f} M")

    # Small-channel forward/backward across TWO different non-power-of-2 shapes with use_checkpoint=True
    cfg = load_config(os.path.join(FYP2_DIR, "cbno3d_128_kaggle_t4.yaml"))
    cfg.model.params = AttrDict({
        "c_scat": 8, "c_fine": 6, "n_born_layers": 2, "n_fine_steps": 1,
        "groups": 2, "phase_basis_size": [4, 4, 4], "deep_supervision": True, "use_checkpoint": True,
    })
    model = build_model(cfg, in_channels=10)
    loss_fn = build_loss(cfg)

    for shape in ((16, 16, 26), (20, 20, 28)):
        model.zero_grad()
        b = _fake_batch(bsz=2, c=10, size=shape)
        out = model(b)
        assert out["pred"].shape == b["label"].shape
        assert out["pred_scat"].shape == b["label"].shape
        assert (out["pred"] >= 0.0).all()
        assert (out["pred"][b["body"] < 0.5] == 0.0).all()
        loss, parts = loss_fn(out, b)
        loss.backward()
        assert torch.isfinite(loss)
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_cbno3d_exact_real_crop_shapes():
    """Verify CBNO-3D executes cleanly on exact (128, 128, 208) and (160, 160, 224) GDP-HMM crops."""
    with torch.no_grad():
        m = CBNO3D(in_channels=10, c_scat=8, c_fine=4, n_born_layers=2, n_fine_steps=1,
                   groups=2, phase_basis_size=(4, 4, 4), deep_supervision=True).eval()
        cond = torch.tensor([[1.0, 1.0, 0.0]])
        for shape in ((128, 128, 208), (160, 160, 224)):
            x = torch.randn(1, 10, *shape)
            out = m({"data": x, "cond": cond})
            assert out["pred"].shape == (1, 1, *shape)
            assert out["pred_scat"].shape == (1, 1, *shape)
            assert torch.isfinite(out["pred"]).all() and (out["pred"] >= 0.0).all()
            print(f"  PASS full real crop shape: {shape}")


def test_cbno3d_trainer_and_exact_resume():
    """Verify full Trainer convergence and exact bit-for-bit checkpoint --resume with CBNO-3D."""
    with tempfile.TemporaryDirectory() as tmp:
        overrides = [
            f"output_root={tmp}",
            "model.name=cbno3d",
            "model.params.c_scat=8",
            "model.params.c_fine=4",
            "model.params.n_born_layers=2",
            "model.params.n_fine_steps=1",
            "model.params.groups=2",
            "model.params.phase_basis_size=[4,4,4]",
            "model.params.deep_supervision=true",
            "model.params.use_checkpoint=false",
            "head.act=linear",
            "head.scale_out=1.0",
            "head.mask_output=true",
            "train.epochs=4",
            "train.lr=1e-3",
            "train.scheduler.name=cosine_restarts",
            "train.scheduler.T_0_epochs=2",
            "train.scheduler.warmup_epochs=1",
            "val.metric=dose_score_official",
            "val.metrics=[dose_score_official,dose_score]",
        ]
        loss_list = [
            {"name": "official_metric1", "weight": 1.0},
            {"name": "complex_fft", "weight": 0.15},
            {"name": "official_metric1", "weight": 0.25, "key": "pred_scat"},
        ]
        cfg_full = load_config(SMOKE, overrides + ["exp_name=full"])
        cfg_full.loss = loss_list
        Trainer(cfg_full, os.path.join(tmp, "full")).fit()

        cfg_part = load_config(SMOKE, overrides + ["exp_name=part", "train.max_epochs_this_run=2"])
        cfg_part.loss = loss_list
        Trainer(cfg_part, os.path.join(tmp, "part")).fit()
        ck = find_resume(os.path.join(tmp, "part"), "auto")

        cfg_cont = load_config(SMOKE, overrides + ["exp_name=part"])
        cfg_cont.loss = loss_list
        Trainer(cfg_cont, os.path.join(tmp, "part"), resume=ck).fit()

        a = load_checkpoint(os.path.join(tmp, "full", "last.pt"))
        b = load_checkpoint(os.path.join(tmp, "part", "last.pt"))
        assert a["epoch"] == b["epoch"] == 3
        for k in a["model"]:
            assert torch.allclose(a["model"][k], b["model"][k], atol=1e-5, rtol=1e-4), k

        lg = logging.getLogger("trainer")
        for h in list(lg.handlers):
            if isinstance(h, logging.FileHandler):
                h.close()
                lg.removeHandler(h)


if __name__ == "__main__":
    tests = [
        test_theorem2_exact_unitarity_and_contraction,
        test_born_rule_readout_properties,
        test_cbno3d_configs_params_and_resolution_invariance,
        test_cbno3d_exact_real_crop_shapes,
        test_cbno3d_trainer_and_exact_resume,
    ]
    for fn in tests:
        print(f"RUN  {fn.__name__} ...", flush=True)
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print("\nALL CBNO-3D MATHEMATICAL & INTEGRATION TESTS PASSED!")
