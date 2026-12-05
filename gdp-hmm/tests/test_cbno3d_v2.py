"""Mathematical & integration test suite for CBNO-3D v2, Model EMA, and DDP-safe gradient flow."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import DATASETS
from src.engine.trainer import Trainer
from src.models import build_model
from src.models.cbno3d_v2 import (
    CBNO3Dv2,
    CoherentBornReadout3D,
    MultiScaleComplexPotentialEncoder3D,
    UnitaryCayleyChannelMix,
    UnitaryMultiGroupPropagator3D,
)
from src.utils.config import load_config
from src.utils.torch_utils import count_params


def test_unitary_channel_mix_and_parseval():
    torch.manual_seed(0)
    mix = UnitaryCayleyChannelMix(channels=32)
    # 1. Step-0 exact identity
    qr0, qi0 = mix.unitary_matrix()
    assert (qr0 - torch.eye(32)).abs().max().item() < 1e-6
    assert qi0.abs().max().item() < 1e-6

    # 2. Arbitrary random parameters -> Q^dagger Q == I strictly!
    with torch.no_grad():
        mix.m_r.normal_(0.0, 2.0)
        mix.m_i.normal_(0.0, 2.0)
    qr, qi = mix.unitary_matrix()
    # Q^dagger Q = (Qr^T Qr + Qi^T Qi) + i*(Qr^T Qi - Qi^T Qr)
    gram_r = qr.t() @ qr + qi.t() @ qi
    gram_i = qr.t() @ qi - qi.t() @ qr
    err_r = (gram_r - torch.eye(32)).abs().max().item()
    err_i = gram_i.abs().max().item()
    assert err_r < 1e-5 and err_i < 1e-5, f"Q not unitary: err_r={err_r}, err_i={err_i}"

    # 3. Full composed 3D FFT UnitaryMultiGroupPropagator3D Parseval L2 norm conservation
    prop = UnitaryMultiGroupPropagator3D(channels=16, cond_dims=3, use_channel_mix=True)
    with torch.no_grad():
        prop.base.log_alpha.normal_(0.0, 1.0)
        prop.base.drift_b.normal_(0.0, 0.5)
        prop.base.phase_basis.normal_(0.0, 1.5)
        prop.channel_mix.m_r.normal_(0.0, 1.5)
        prop.channel_mix.m_i.normal_(0.0, 1.5)
    z = torch.complex(torch.randn(1, 16, 8, 8, 12), torch.randn(1, 16, 8, 8, 12))
    cond = torch.tensor([[1.0, 1.0, 0.0]])
    y = prop(z, cond, ckpt_symbol=False)
    n_in = torch.linalg.vector_norm(z).item()
    n_out = torch.linalg.vector_norm(y).item()
    rel_parseval = abs(n_out - n_in) / n_in
    print(f"  [Theorem 2 v2 verified] ||Q^H Q - I||={max(err_r, err_i):.2e}, Parseval rel err={rel_parseval:.2e}")
    assert rel_parseval < 1e-5


def test_modality_potential_film_positivity():
    torch.manual_seed(1)
    enc = MultiScaleComplexPotentialEncoder3D(10, c_fine=4, c_mid=8, c_global=16, cond_dims=3, min_vi=0.05)
    for film in (enc.film_f, enc.film_m, enc.film_g):
        with torch.no_grad():
            film.mlp[-1].weight.normal_(0.0, 1.0)
            film.mlp[-1].bias.normal_(-5.0, 2.0)
    x = torch.randn(2, 10, 16, 16, 16)
    cond_han = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    cond_lung = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    outs_h = enc(x, cond_han)
    outs_l = enc(x, cond_lung)
    for vi in (outs_h[1], outs_h[3], outs_h[5], outs_l[1], outs_l[3], outs_l[5]):
        assert vi.min().item() >= 0.05 - 1e-6, f"V_I violated strict positivity: {vi.min().item()}"
    # Confirm HaN vs Lung produce distinct potentials
    diff = (outs_h[5] - outs_l[5]).abs().mean().item()
    assert diff > 1e-3, "Modality potential FiLM had no effect"


def test_coherent_primary_interference_and_nonnegativity():
    torch.manual_seed(2)
    ro = CoherentBornReadout3D(channels=4, mode="born_amp")
    # Zero out mixer biases & make channel 0 pass-through to test exact constructive vs destructive interference
    with torch.no_grad():
        ro.mixer.weight_r.zero_()
        ro.mixer.weight_i.zero_()
        ro.mixer.bias_r.zero_()
        ro.mixer.bias_i.zero_()
        ro.mixer.weight_r[0, 0, 0] = 1.0
        ro.scat_gain.fill_(1.0)
        ro.log_w.fill_(-10.0)
        ro.log_w[0] = 0.54132485  # softplus ~ 1.0

    psi0 = torch.full((1, 1, 4, 4, 4), 5.0)
    zero_z = torch.zeros((1, 4, 4, 4, 4))

    # Pure primary
    d_base = ro.forward_ri(zero_z, zero_z, psi0=psi0)
    # Destructive interference: Z_0 = -5.0 cancels Psi_0 = +5.0 -> dose ~ 0 while strictly >= 0!
    z_dest = torch.zeros((1, 4, 4, 4, 4)); z_dest[:, 0] = -5.0
    d_dest = ro.forward_ri(z_dest, zero_z, psi0=psi0)
    # Constructive interference: Z_0 = +2.0 boosts Psi_0 = +5.0 -> dose ~ 7.0!
    z_cons = torch.zeros((1, 4, 4, 4, 4)); z_cons[:, 0] = 2.0
    d_cons = ro.forward_ri(z_cons, zero_z, psi0=psi0)

    assert d_dest.min().item() >= 0.0
    assert d_dest.mean().item() < 1e-3, f"Destructive interference failed: {d_dest.mean().item()}"
    assert abs(d_base.mean().item() - 5.0) < 0.05
    assert abs(d_cons.mean().item() - 7.0) < 0.05
    print(f"  [Coherent Born verified] base={d_base.mean():.2f}, destructive={d_dest.mean():.4f}, constructive={d_cons.mean():.2f}")


def test_all_params_grad_and_checkpoint_modes():
    torch.manual_seed(3)
    x = torch.randn(1, 10, 32, 32, 32)
    x[:, 0:2] = x[:, 0:2].abs()
    x[:, 3:4] = (x[:, 3:4] > 0).float()
    x[:, 5:6] = x[:, 5:6].abs()
    cond = torch.tensor([[1.0, 1.0, 0.0]])

    m_ref = CBNO3Dv2(
        in_channels=10, c_global=16, c_mid=8, c_fine=4,
        n_global_layers=2, n_mid_layers=1, n_fine_steps=1,
        groups_global=2, groups_mid=1, groups_fine=1, checkpoint_mode="none",
    )
    sd = m_ref.state_dict()
    o_ref = m_ref({"data": x, "cond": cond})
    loss_ref = o_ref["pred"].mean() + 0.2 * o_ref["pred_mid"].mean() + 0.1 * o_ref["pred_global"].mean()
    loss_ref.backward()

    # Every single parameter MUST have a finite grad (required for DDP find_unused_parameters=False!)
    missing = [k for k, p in m_ref.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Unused parameters (would break DDP!): {missing}"
    g_ref = {k: p.grad.clone() for k, p in m_ref.named_parameters() if p.requires_grad}
    assert all(torch.isfinite(g).all() for g in g_ref.values()), "Non-finite gradients found!"

    for mode in ("fine", "mid", "all"):
        m = CBNO3Dv2(
            in_channels=10, c_global=16, c_mid=8, c_fine=4,
            n_global_layers=2, n_mid_layers=1, n_fine_steps=1,
            groups_global=2, groups_mid=1, groups_fine=1, checkpoint_mode=mode,
        )
        m.load_state_dict(sd, strict=True)
        om = m({"data": x, "cond": cond})
        (om["pred"].mean() + 0.2 * om["pred_mid"].mean() + 0.1 * om["pred_global"].mean()).backward()
        fd = (om["pred"] - o_ref["pred"]).abs().max().item()
        gd = max((p.grad - g_ref[k]).abs().max().item() for k, p in m.named_parameters() if p.requires_grad)
        assert fd < 1e-6 and gd < 1e-5, f"mode={mode} mismatch: fd={fd}, gd={gd}"
    print(f"  [DDP & checkpoint parity verified] {len(g_ref)}/{len(g_ref)} params have finite grads across all 4 modes")


def test_configs_params_and_real_crop_shapes():
    print("\n=== Full-Scale CBNO-3D v2 Parameter Counts (in_channels=10) ===")
    for name in ("cbno3d_v2_128_kaggle_t4.yaml", "cbno3d_v2_160_long.yaml"):
        cfg = load_config(str(ROOT / "configs" / "experiments" / "fyp2" / name))
        m = build_model(cfg, 10)
        print(f"  {name:32s}: {count_params(m) / 1e6:6.2f} M")

    # Full real crop shapes (128x128x208 and 160x160x224) with lightweight width on CPU
    m = CBNO3Dv2(
        in_channels=10, c_global=8, c_mid=4, c_fine=4,
        n_global_layers=1, n_mid_layers=1, n_fine_steps=1,
        groups_global=1, groups_mid=1, groups_fine=1, checkpoint_mode="none",
    ).eval()
    cond = torch.tensor([[1.0, 1.0, 0.0]])
    for shape in ((128, 128, 208), (160, 160, 224)):
        x = torch.zeros((1, 10, *shape))
        with torch.no_grad():
            o = m({"data": x, "cond": cond})
        assert o["pred"].shape == (1, 1, *shape)
        assert o["pred_mid"].shape == (1, 1, *(s // 2 for s in shape))
        assert o["pred_global"].shape == (1, 1, *(s // 4 for s in shape))
        assert torch.isfinite(o["pred"]).all() and o["pred"].min().item() >= 0.0
        print(f"  PASS full real crop shape: {shape}")


@DATASETS.register("_synth_cbno_v2")
class _SynthV2Dataset(torch.utils.data.Dataset):
    def __init__(self, dcfg, phase):
        self.n = 4 if phase == "train" else 2
        self.phase = phase

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        g = torch.Generator().manual_seed(idx + (0 if self.phase == "train" else 100))
        x = torch.randn((10, 32, 32, 32), generator=g)
        body = torch.zeros((1, 32, 32, 32))
        body[:, 4:28, 4:28, 4:28] = 1.0
        ptv = torch.zeros((1, 32, 32, 32))
        ptv[:, 10:22, 10:22, 10:22] = 6.0
        x[0:1] = ptv
        x[1:2] = ptv
        x[3:4] = body
        x[5:6] = body * 0.8
        label = (ptv * 0.9 + body * 0.5) * body
        return {
            "data": x,
            "label": label,
            "body": body,
            "cond": torch.tensor([1.0, 1.0, 0.0]),
            "id": f"{self.phase}_{idx}",
        }


def test_trainer_ema_and_exact_resume():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        overrides = [
            "device=cpu",
            "data.name=_synth_cbno_v2",
            "data.num_workers=0",
            "model.params.c_global=8",
            "model.params.c_mid=4",
            "model.params.c_fine=4",
            "model.params.n_global_layers=1",
            "model.params.n_mid_layers=1",
            "model.params.n_fine_steps=1",
            "model.params.groups_global=1",
            "model.params.checkpoint_mode=none",
            "train.epochs=4",
            "train.batch_size=1",
            "train.accum_steps=1",
            "train.amp=none",
            "train.lr=1e-3",
            "train.ema_decay=0.9",
            "train.scheduler.warmup_epochs=1",
            "train.log_every=2",
        ]
        cfg_path = str(ROOT / "configs" / "experiments" / "fyp2" / "cbno3d_v2_128_kaggle_t4.yaml")

        # Continuous 4-epoch run
        c_full = load_config(cfg_path, overrides)
        b_full = Trainer(c_full, os.path.join(tmp, "full")).fit()

        # Split 2 + 2 resume run
        c_p1 = load_config(cfg_path, overrides + ["train.max_epochs_this_run=2"])
        part_dir = os.path.join(tmp, "part")
        Trainer(c_p1, part_dir).fit()
        ck = torch.load(os.path.join(part_dir, "last.pt"), map_location="cpu", weights_only=False)
        assert ck.get("ema") is not None and ck["ema"]["updates"] > 0, "EMA state missing from checkpoint!"

        c_p2 = load_config(cfg_path, overrides + ["train.max_epochs_this_run=2"])
        b_res = Trainer(c_p2, part_dir, resume=os.path.join(part_dir, "last.pt")).fit()

        assert abs(b_full - b_res) < 1e-4, f"EMA split-resume mismatch: full={b_full} vs resumed={b_res}"
        print(f"  [EMA + exact resume verified] full={b_full:.4f} vs resumed={b_res:.4f}")


def main():
    tests = [
        test_unitary_channel_mix_and_parseval,
        test_modality_potential_film_positivity,
        test_coherent_primary_interference_and_nonnegativity,
        test_all_params_grad_and_checkpoint_modes,
        test_configs_params_and_real_crop_shapes,
        test_trainer_ema_and_exact_resume,
    ]
    for fn in tests:
        print(f"RUN  {fn.__name__} ...")
        fn()
        print(f"PASS {fn.__name__}")
    print("\nALL CBNO-3D v2 MATHEMATICAL, EMA & INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
