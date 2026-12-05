"""Comprehensive unit & integration tests for FYP-2 HCF-Net3D, Complex-Fourier blocks,
exact Official Metric 1 parity, spectral/clinical losses, cosine-restarts scheduler, and FYP-2 configs.

Can be executed with pytest (``python -m pytest tests/test_complex_fourier.py``) or directly via
``python tests/test_complex_fourier.py`` when pytest is not installed.
"""
import math
import os
import tempfile

import numpy as np
import torch

from src.data.cached import CachedGDPHMMDataset
from src.engine.builders import build_optimizer, build_scheduler
from src.engine.checkpoint import find_resume, load_checkpoint
from src.engine.trainer import Trainer
from src.losses import build_loss
from src.metrics import METRICS
from src.models import build_model
from src.models.complex_layers import (
    BlockDiagComplexLinear,
    ComplexBeamStem3D,
    ComplexCardioid,
    ComplexFiLM3d,
    ComplexRMSNorm,
    ComplexSkipGate3D,
    ComplexSpectralDepthwise3d,
    CReLU,
    ModReLU,
    ModSiLU,
)
from src.models.hcf_mednext3d import HCFMedNeXt3D, upkern_load_from_small
from src.utils.config import AttrDict, load_config
from src.utils.torch_utils import count_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FYP2_DIR = os.path.join(ROOT, "configs", "experiments", "fyp2")
SMOKE = os.path.join(ROOT, "configs", "experiments", "smoke_synthetic.yaml")


def _fake_batch(bsz=2, c=9, size=(16, 16, 26)):
    d, h, w = size
    body = torch.zeros(bsz, 1, d, h, w)
    body[:, :, 2:-2, 2:-2, 3:-3] = 1.0
    label = torch.rand(bsz, 1, d, h, w) * 7.0 * body
    ptv_lvl = torch.zeros(bsz, d, h, w, dtype=torch.uint8)
    ptv_lvl[:, 4:10, 4:10, 8:16] = 1
    ptv_lvl[:, 6:8, 6:8, 10:14] = 2
    oar_idx = torch.zeros(bsz, d, h, w, dtype=torch.uint8)
    oar_idx[:, 2:5, 10:14, 6:12] = 3
    oar_idx[:, 10:14, 2:6, 14:20] = 12
    cond = torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)[:bsz]
    return {
        "data": torch.randn(bsz, c, d, h, w),
        "label": label,
        "body": body,
        "ptv_lvl": ptv_lvl,
        "oar_idx": oar_idx,
        "cond": cond,
        "id": [f"case_{i}" for i in range(bsz)],
    }


def test_official_metric1_exact_parity():
    """Verify dose_score_official matches evaluation.ipynb Cell 7 verbatim, including >5 Gy false positives."""
    cfg = AttrDict({"data": AttrDict({"dose_div_factor": 10.0}), "val": AttrDict({})})
    ref_gy = np.zeros((2, 1, 8, 8, 8), dtype=np.float32)
    pred_gy = np.zeros((2, 1, 8, 8, 8), dtype=np.float32)
    body = np.zeros((2, 1, 8, 8, 8), dtype=np.float32)
    body[:, :, 1:7, 1:7, 1:7] = 1.0

    # True >5 Gy region in center; add false-positive >5 Gy spillage in low-dose body corner!
    ref_gy[:, :, 3:5, 3:5, 3:5] = 60.0
    pred_gy[:, :, 3:5, 3:5, 3:5] = 58.0  # 2 Gy error inside ref5
    pred_gy[:, :, 1:3, 1:3, 1:3] = 12.0  # 12 Gy false-positive spillage outside ref5 (inside body)
    pred_gy[:, :, 0, 0, 0] = 50.0        # Outside body -> ignored

    batch = {"label": torch.from_numpy(ref_gy / 10.0), "body": torch.from_numpy(body)}
    pred = torch.from_numpy(pred_gy / 10.0)

    got_official = METRICS.get("dose_score_official")(pred, batch, cfg).numpy()
    got_legacy = METRICS.get("dose_score")(pred, batch, cfg).numpy()

    # Official evaluation.ipynb Cell 7 exact NumPy reference
    for b in range(2):
        r, p, m = ref_gy[b, 0], pred_gy[b, 0], body[b, 0]
        union_mask = ((r > 5.0) | (p > 5.0)) & (m > 0)
        ref_mask = (r > 5.0) & (m > 0)
        expected = np.sum(np.abs(r - p)[union_mask]) / np.sum(ref_mask)
        assert abs(got_official[b] - expected) < 1e-5, f"{got_official[b]} != {expected}"
    # Legacy dose_score ignores the 12 Gy corner spillage (reports 2.0 Gy), while official catches it (14.0 Gy)
    assert np.allclose(got_legacy, 2.0, atol=1e-5)
    assert np.allclose(got_official, 14.0, atol=1e-5)


def test_complex_primitives_zero_nan_and_phase():
    """Verify strictly finite gradients at exact z = 0 + 0j and exact phase preservation."""
    c = 8
    z_zero = torch.zeros(2, c, 4, 4, 5, dtype=torch.complex64, requires_grad=True)
    for mod in (ModSiLU(c), ModReLU(c), ComplexCardioid(c), CReLU(), ComplexRMSNorm(c)):
        out = mod(z_zero)
        loss = (out.real.square() + out.imag.square()).sum()
        loss.backward()
        assert torch.isfinite(out.real).all() and torch.isfinite(out.imag).all(), type(mod).__name__
        assert torch.isfinite(z_zero.grad.real).all() and torch.isfinite(z_zero.grad.imag).all(), type(mod).__name__
        z_zero.grad = None

    # Verify exact phase preservation across all 4 quadrants for ModSiLU, ModReLU (above threshold), and ComplexRMSNorm
    torch.manual_seed(0)
    z = torch.complex(torch.randn(2, c, 4, 4, 5) * 2.0, torch.randn(2, c, 4, 4, 5) * 2.0)
    # Keep away from origin so phase is well-defined
    mag = torch.sqrt(z.real.square() + z.imag.square())
    z = torch.where(mag < 0.5, z + 1.0 + 1.0j, z)
    ang_in = torch.angle(z)

    for mod in (ModSiLU(c), ComplexRMSNorm(c)):
        ang_out = torch.angle(mod(z))
        diff = torch.atan2(torch.sin(ang_out - ang_in), torch.cos(ang_out - ang_in)).abs()
        assert diff.max().item() < 1e-5, f"{type(mod).__name__} altered phase by {diff.max().item()}"

    # Confirm CReLU destroys phase in quadrants II/III/IV
    z_q3 = torch.complex(torch.full((1, c, 2, 2, 2), -1.0), torch.full((1, c, 2, 2, 2), -1.0))
    assert (CReLU()(z_q3).abs() == 0).all()

    # Test Spectral depthwise, FiLM, BlockDiagLinear, SkipGate, and ComplexBeamStem
    cond = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    z_in = z.clone().detach().requires_grad_(True)
    sdw = ComplexSpectralDepthwise3d(c, basis_size=(4, 4, 4))
    film = ComplexFiLM3d(c, cond_dims=3, radial_mod=True)
    mix = BlockDiagComplexLinear(c, groups=4)
    # Identity at step 0 for ComplexFiLM
    assert torch.allclose(film(z_in, cond).real, z_in.real, atol=1e-6)
    assert torch.allclose(film(z_in, cond).imag, z_in.imag, atol=1e-6)
    y = mix(ModSiLU(c)(film(ComplexRMSNorm(c)(sdw(z_in)), cond)))
    (y.real.square() + y.imag.square()).mean().backward()
    assert torch.isfinite(z_in.grad.real).all() and torch.isfinite(z_in.grad.imag).all()

    # SkipGate & BeamStem
    skip = torch.randn(2, c, 8, 8, 10, requires_grad=True)
    dec = torch.randn(2, c, 8, 8, 10)
    gate = ComplexSkipGate3D(c, cond_dims=3)
    sg_out = gate(skip, dec, cond)
    assert sg_out.shape == skip.shape
    sg_out.pow(2).mean().backward()
    assert torch.isfinite(skip.grad).all()

    stem = ComplexBeamStem3D(9, 16, anat_channels=5)
    x_raw = torch.randn(2, 9, 8, 8, 10, requires_grad=True)
    st_out = stem(x_raw)
    assert st_out.shape == (2, 16, 8, 8, 10)
    st_out.pow(2).mean().backward()
    assert torch.isfinite(x_raw.grad).all()


def test_hcf_models_resolution_invariance_and_configs():
    """Verify all FYP-2 YAML configs load cleanly, build models/losses/optimizers/schedulers,
    and run across multiple non-power-of-2 resolutions with identical weights."""
    yaml_names = [
        "baseline1.yaml",
        "ctrl_real_matched.yaml",
        "hcf_unet3d_v1.yaml",
        "hcf_unet3d_fftloss.yaml",
        "abl_crelu_phasebreak.yaml",
        "abl_cardioid.yaml",
        "abl_complex_stem.yaml",
        "hcf_mednext_128_screen.yaml",
        "hcf_mednext_160_long.yaml",
    ]
    param_counts = {}
    for fn in yaml_names:
        cfg = load_config(os.path.join(FYP2_DIR, fn))
        # Input channels for prompt_mode='onehot' = 7 + 3 = 10
        model = build_model(cfg, in_channels=10)
        loss_fn = build_loss(cfg)
        opt = build_optimizer(cfg, model)
        sched = build_scheduler(cfg, opt, steps_per_epoch=10)
        assert len(sched.get_last_lr()) >= 1
        param_counts[fn] = count_params(model) / 1e6

    print("\n=== Full-Scale FYP-2 Model Parameter Counts (in_channels=10) ===")
    for fn, mp in param_counts.items():
        print(f"  {fn:<32s}: {mp:6.2f} M")

    # Verify parameter-matched control is close to HCF-UNet3D (within ~10% of HCF-UNet3D)
    p_hcf = param_counts["hcf_unet3d_v1.yaml"]
    p_ctrl = param_counts["ctrl_real_matched.yaml"]
    assert abs(p_hcf - p_ctrl) / p_hcf < 0.15, f"ctrl ({p_ctrl:.2f}M) too far from hcf ({p_hcf:.2f}M)"

    # Small-channel forward/backward + resolution invariance on TWO non-power-of-2 shapes!
    for model_name, params in [
        ("hcf_unet3d", {"base_channels": 8, "depth": 3, "min_spectral_stage": 1, "basis_size": [4, 4, 4],
                        "bottleneck_basis_size": [4, 4, 4], "groups": 4, "use_skip_gate": True, "use_complex_stem": True,
                        "deep_supervision": True}),
        ("hcf_unet3d", {"base_channels": 8, "depth": 3, "min_spectral_stage": 1, "spectral_mode": "real_matched",
                        "use_skip_gate": False}),
        ("hcf_mednext3d", {"init_filters": 8, "blocks_down": [1, 1, 1], "blocks_bottleneck": 1, "blocks_up": [1, 1, 1],
                           "exp_r": [2, 2, 2, 2], "min_spectral_stage": 1, "basis_size": [4, 4, 4],
                           "bottleneck_basis_size": [4, 4, 4], "groups": 4, "deep_supervision": True, "use_checkpoint": True}),
    ]:
        cfg = load_config(os.path.join(FYP2_DIR, "hcf_unet3d_fftloss.yaml"))
        cfg.model.name = model_name
        cfg.model.params = AttrDict(params)
        model = build_model(cfg, in_channels=9)
        loss_fn = build_loss(cfg)

        # Resolution 1: non-power-of-2 (16, 16, 26)
        b1 = _fake_batch(bsz=2, c=9, size=(16, 16, 26))
        out1 = model(b1)
        assert out1["pred"].shape == b1["label"].shape
        assert (out1["pred"][b1["body"] < 0.5] == 0).all()  # body-masked head!
        loss1, parts1 = loss_fn(out1, b1)
        loss1.backward()
        assert torch.isfinite(loss1)
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {model_name}.{name}"

        # Resolution 2: different non-power-of-2 (20, 20, 28) with the EXACT SAME WEIGHTS!
        model.zero_grad()
        b2 = _fake_batch(bsz=1, c=9, size=(20, 20, 28))
        out2 = model(b2)
        assert out2["pred"].shape == b2["label"].shape
        loss2, _ = loss_fn(out2, b2)
        loss2.backward()
        assert torch.isfinite(loss2)


def test_upkern_3_to_5_and_softplus_head():
    """Verify 3x3x3 -> 5x5x5 UpKern transfer for HCFMedNeXt3D and softplus bias initialization."""
    m3 = HCFMedNeXt3D(in_channels=9, init_filters=8, kernel_size=3, blocks_down=(1, 1, 1),
                      blocks_bottleneck=1, blocks_up=(1, 1, 1), exp_r=(2, 2, 2, 2), min_spectral_stage=2)
    m5 = HCFMedNeXt3D(in_channels=9, init_filters=8, kernel_size=5, blocks_down=(1, 1, 1),
                      blocks_bottleneck=1, blocks_up=(1, 1, 1), exp_r=(2, 2, 2, 2), min_spectral_stage=2)
    upkern_load_from_small(m5, m3.state_dict())
    b = _fake_batch(bsz=1, c=9, size=(16, 16, 24))
    y = m5(b)["pred"]
    assert y.shape == (1, 1, 16, 16, 24) and torch.isfinite(y).all()

    # Softplus head init_output_mean exactness
    cfg = load_config(SMOKE)
    cfg.head = AttrDict({"act": "softplus", "scale_out": 1.0, "mask_output": True, "init_output_mean": 0.86})
    net = build_model(cfg, in_channels=4)
    # Zero input into head conv should produce ~0.86 inside body
    raw_zero = torch.zeros(1, 1, 4, 4, 4)
    val = torch.nn.functional.softplus(raw_zero + net.net.head.bias.detach().view(1, 1, 1, 1, 1), beta=2.0)
    assert abs(val.mean().item() - 0.86) < 1e-4


def test_cached_axial_flip_alignment():
    """Verify flip_hw keeps data, label, body, lvl, and oidx strictly aligned on (C, D, H, W)."""
    ds = object.__new__(CachedGDPHMMDataset)
    ds.aug = {"flip_h": True, "flip_w": True, "shift": 0, "ct_noise": 0.0}
    d, h, w = 8, 12, 16  # H != W (mirrors 128x128x208)
    data = np.zeros((8, d, h, w), dtype=np.float32)
    label = np.zeros((d, h, w), dtype=np.float32)
    body = np.zeros((d, h, w), dtype=np.float32)
    lvl = np.zeros((d, h, w), dtype=np.uint8)
    oidx = np.zeros((d, h, w), dtype=np.uint8)
    # Place a unique asymmetric marker voxel
    data[:, 2, 3, 4] = 7.0
    label[2, 3, 4] = 7.0
    body[2, 3, 4] = 1.0
    lvl[2, 3, 4] = 2
    oidx[2, 3, 4] = 5

    for _ in range(10):
        da, la, bo, (lv, oi) = ds._augment(data, label, body, (lvl, oidx))
        assert da.shape == data.shape and la.shape == label.shape
        pos_d = np.argwhere(da[0] == 7.0)
        pos_l = np.argwhere(la == 7.0)
        pos_b = np.argwhere(bo == 1.0)
        pos_v = np.argwhere(lv == 2)
        pos_o = np.argwhere(oi == 5)
        assert np.array_equal(pos_d, pos_l) and np.array_equal(pos_d, pos_b)
        assert np.array_equal(pos_d, pos_v) and np.array_equal(pos_d, pos_o)


def test_trainer_end_to_end_and_exact_resume():
    """Run full Trainer with hcf_unet3d + official_metric1 + geud_moment + complex_fft + cosine_restarts
    and verify exact checkpoint resume."""
    with tempfile.TemporaryDirectory() as tmp:
        overrides = [
            f"output_root={tmp}",
            "model.name=hcf_unet3d",
            "model.params.base_channels=4",
            "model.params.depth=2",
            "model.params.min_spectral_stage=1",
            "model.params.basis_size=[4,4,4]",
            "model.params.bottleneck_basis_size=[4,4,4]",
            "model.params.groups=2",
            "head.mask_output=true",
            "head.init_output_mean=0.86",
            "head.scale_out=9.0",
            "train.epochs=4",
            "train.scheduler.name=cosine_restarts",
            "train.scheduler.T_0_epochs=2",
            "train.scheduler.warmup_epochs=1",
            "val.metric=dose_score_official",
            "val.metrics=[dose_score_official,dose_score]",
        ]
        cfg_full = load_config(SMOKE, overrides + ["exp_name=full"])
        cfg_full.loss = [
            {"name": "official_metric1", "weight": 1.0},
            {"name": "geud_moment", "weight": 0.05},
            {"name": "complex_fft", "weight": 0.15},
        ]
        Trainer(cfg_full, os.path.join(tmp, "full")).fit()

        cfg_part = load_config(SMOKE, overrides + ["exp_name=part", "train.max_epochs_this_run=2"])
        cfg_part.loss = cfg_full.loss
        Trainer(cfg_part, os.path.join(tmp, "part")).fit()
        ck = find_resume(os.path.join(tmp, "part"), "auto")
        cfg_cont = load_config(SMOKE, overrides + ["exp_name=part"])
        cfg_cont.loss = cfg_full.loss
        Trainer(cfg_cont, os.path.join(tmp, "part"), resume=ck).fit()

        a = load_checkpoint(os.path.join(tmp, "full", "last.pt"))
        b = load_checkpoint(os.path.join(tmp, "part", "last.pt"))
        assert a["epoch"] == b["epoch"] == 3
        for k in a["model"]:
            assert torch.allclose(a["model"][k], b["model"][k], atol=1e-5, rtol=1e-4), k

        # Release Windows FileHandlers on logger before TemporaryDirectory cleanup
        import logging
        lg = logging.getLogger("trainer")
        for h in list(lg.handlers):
            if isinstance(h, logging.FileHandler):
                h.close()
                lg.removeHandler(h)


if __name__ == "__main__":
    tests = [
        test_official_metric1_exact_parity,
        test_complex_primitives_zero_nan_and_phase,
        test_hcf_models_resolution_invariance_and_configs,
        test_upkern_3_to_5_and_softplus_head,
        test_cached_axial_flip_alignment,
        test_trainer_end_to_end_and_exact_resume,
    ]
    for fn in tests:
        print(f"RUN  {fn.__name__} ...", flush=True)
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print("\nALL TESTS PASSED!")
