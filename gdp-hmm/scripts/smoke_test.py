#!/usr/bin/env python
"""Smoke test for the GDP-HMM project on a new machine. Run it from the project root:

    python scripts/smoke_test.py                 # everything (about 3-8 minutes)
    python scripts/smoke_test.py --quick         # no end-to-end training / evaluation runs (about 1-2 minutes)
    python scripts/smoke_test.py --keep          # keep runs/smoke_real and the other test runs afterwards

Every check prints PASS / WARN / FAIL / SKIP and a one-line reason. A check is SKIPPED when something it needs has failed, so fix the FIRST
failure first. The exit code is 1 if anything failed. Nothing here trains a useful model: the runs use 4 plans and 2 batches and are deleted afterwards.

Sections
    A environment     python packages, GPU, bf16, disk space
    B project         imports, baseline0 settings, all ablation YAMLs
    C data            cache, one real batch, the new data switches, the data loader
    D model           every model / head / norm arm builds and runs a forward pass; every loss arm computes a loss and a gradient
    E GPU step        3 real training steps on the GPU: speed, memory, epoch-time estimate
    F end to end      train.py -> resume -> test.py -> ablations.py run/skip/compare on 4 plans (skipped with --quick)
"""
import argparse
import copy
import importlib
import importlib.util
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

BASELINE = "configs/experiments/baseline0.yaml"
RESULTS = []          # (key, status, title, message)
STATE = {}            # objects shared between checks
STEPS = []            # (key, title, needs, fn)


class Skip(Exception):
    pass


class Warn(Exception):
    pass


def step(key, title, needs=()):
    def deco(fn):
        STEPS.append((key, title, tuple(needs), fn))
        return fn
    return deco


def flat(d, prefix=""):
    """{'a': {'b': 1}} -> {'a.b': 1}; lists and scalars are leaves; the '_base_' key is ignored."""
    out = {}
    for k, v in d.items():
        if k == "_base_":
            continue
        if isinstance(v, dict) and v:
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def tail(text, n=12):
    lines = [l for l in str(text).strip().splitlines() if l.strip()]
    return "\n            ".join(lines[-n:])


def sh(args, timeout=1800):
    """Run a command in the project root; returns (returncode, combined output)."""
    t0 = time.time()
    p = subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True, text=True, timeout=timeout, errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or ""), time.time() - t0


def load_cfg(path, opts=None):
    from src.utils.config import load_config
    return load_config(str(path), opts or [])


def set_in(cfg, dotted, value):
    node = cfg
    parts = dotted.split(".")
    for p in parts[:-1]:
        node = node[p]
    node[parts[-1]] = value


# =========================================================================================================== A. environment
@step("pkgs", "A1 python packages")
def _():
    missing, optional_missing, versions = [], [], []
    for m in ("numpy", "pandas", "scipy", "yaml", "torch"):
        try:
            mod = importlib.import_module(m)
            versions.append(f"{m} {getattr(mod, '__version__', '')}".strip())
        except Exception as e:
            missing.append(f"{m} ({type(e).__name__})")
    for m in ("monai", "tensorboard", "huggingface_hub", "pytest"):
        try:
            importlib.import_module(m)
        except Exception:
            optional_missing.append(m)
    if missing:
        raise RuntimeError("cannot import: " + ", ".join(missing) + "  -> install torch from pytorch.org first, then `pip install -r requirements.txt`")
    if optional_missing:
        raise Warn(f"python {sys.version.split()[0]}; {', '.join(versions)}; optional packages missing: {', '.join(optional_missing)} (monai is needed for the Swin arm and the original loader)")
    return f"python {sys.version.split()[0]}; " + ", ".join(versions)


@step("gpu", "A2 GPU", needs=["pkgs"])
def _():
    import torch
    if not torch.cuda.is_available():
        if STATE["args"].cpu:
            raise Warn("no GPU (running with --cpu): the GPU step is skipped")
        raise RuntimeError(f"torch {torch.__version__} cannot see a GPU. A CPU-only build is the usual cause: reinstall torch with the CUDA command from pytorch.org "
                           f"(torch.version.cuda = {torch.version.cuda})")
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info()
    STATE["capability"] = major
    msg = f"{name}, compute capability {major}.{minor}, {total / 2**30:.1f} GB total / {free / 2**30:.1f} GB free, torch {torch.__version__} (CUDA {torch.version.cuda})"
    if total / 2**30 < 20:
        raise Warn(msg + " -> less than 20 GB: use batch_size=1 with accumulation")
    return msg


@step("amp", "A3 mixed precision matches the GPU", needs=["gpu"])
def _():
    if "capability" not in STATE:
        raise Skip("no GPU")
    cfg = load_cfg(BASELINE)
    amp = str(cfg.train.get("amp", "none")).lower()
    major = STATE["capability"]
    if amp == "bf16" and major < 8:
        raise RuntimeError("train.amp is bf16 but this GPU is older than Ampere (compute capability < 8): add `train.amp=fp16` to every run "
                           "(ablations.py run ... --extra-opts train.amp=fp16)")
    return f"train.amp={amp}, compute capability {major}"


@step("disk", "A4 free disk space")
def _():
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < 10:
        raise RuntimeError(f"only {free:.0f} GB free: checkpoints and logs of 30+ runs need room")
    if free < 60:
        raise Warn(f"{free:.0f} GB free (60 GB or more is comfortable for the whole study)")
    return f"{free:.0f} GB free"


# =========================================================================================================== B. project
@step("imports", "B1 project imports", needs=["pkgs"])
def _():
    for m in ("src.utils.config", "src.data", "src.models", "src.losses", "src.metrics", "src.engine.trainer", "src.engine.builders"):
        importlib.import_module(m)
    return "src.data, src.models, src.losses, src.metrics, src.engine imported"


@step("base", "B2 baseline0 settings", needs=["imports"])
def _():
    cfg = load_cfg(BASELINE)
    STATE["cfg"] = cfg
    d, bad = cfg.data, []
    expect = {"beam_norm": "none", "ct_pad": "zero", "prompt_mode": "tiled", "prompt_n_ptv": "const3", "clip_max_rel_rx": None, "name": "gdp_hmm_cached"}
    for k, v in expect.items():
        if d.get(k) != v:
            bad.append(f"data.{k} = {d.get(k)!r} (expected {v!r})")
    if not (cfg.get("head", {}) or {}).get("act_sigmoid", True) or float(cfg.head.get("scale_out", 1.0)) != 10.0:
        bad.append(f"head = {dict(cfg.head)} (baseline is act_sigmoid true, scale_out 10)")
    if list(d.in_size) != list(d.out_size):
        bad.append(f"in_size {list(d.in_size)} != out_size {list(d.out_size)}")
    if bad:
        raise RuntimeError("baseline0 differs from the plain baseline:\n            " + "\n            ".join(bad))
    return f"beam_norm none, ct_pad zero, tiled prompt, no clip; in_size {list(d.in_size)}; lr {cfg.train.lr}, batch {cfg.train.batch_size}, epochs {cfg.train.epochs}"


@step("abl", "B3 all ablation configs load and differ from baseline0 only as declared", needs=["base"])
def _():
    spec = importlib.util.spec_from_file_location("ablations_registry", ROOT / "scripts" / "ablations.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    STATE["abl"] = mod
    base = flat(STATE["cfg"])
    missing, undeclared, n = [], [], 0
    for a in mod.A:
        p = mod.cfg_path(a["name"])
        if not p.exists():
            missing.append(a["name"])
            continue
        arm = flat(load_cfg(p))
        diff = {k for k in set(base) | set(arm) if base.get(k, "<absent>") != arm.get(k, "<absent>")}
        declared = set(flat(a["override"]))
        extra = sorted(diff - declared)
        if extra:
            undeclared.append(f"{a['name']}: {extra}")
        n += 1
    if missing:
        raise RuntimeError(f"{len(missing)} YAML files are missing (e.g. {missing[:3]}): run `python scripts/ablations.py configs`")
    if undeclared:
        raise RuntimeError("these arms change more than they declare:\n            " + "\n            ".join(undeclared[:6]))
    return f"{n} arms loaded; each differs from baseline0 only in its declared setting(s)"


# =========================================================================================================== C. data
@step("cache", "C1 cache", needs=["base"])
def _():
    import json
    import pandas as pd
    cfg = STATE["cfg"]
    root = ROOT / cfg.data.cache_dir
    if not (root / "manifest.csv").exists():
        raise RuntimeError(f"{root} has no manifest.csv: copy the cache folder here (README step 0)")
    meta = json.load(open(root / "cache_meta.json"))
    if list(meta["crop"]) != list(cfg.data.in_size):
        raise RuntimeError(f"cache crop {meta['crop']} != cfg.data.in_size {list(cfg.data.in_size)}")
    man = pd.read_csv(root / "manifest.csv")
    counts = man.groupby("split").size().to_dict()
    STATE["counts"], STATE["root"] = counts, root
    notes = []
    if counts.get("valid", 0) != 148:
        notes.append(f"valid has {counts.get('valid', 0)} plans (expected 148)")
    if (root / "failures.csv").exists():
        notes.append("failures.csv exists: some plans failed to build")
    # open a few files and check their arrays
    need = {"ct", "label_cgy", "body", "oar_idx", "lvl_opt", "lvl_struct", "beam", "angle", "rx_table", "ori_shape", "iso"}
    import numpy as np
    for rel in man.sample(min(3, len(man)), random_state=0).relpath:
        with np.load(root / rel) as z:
            miss = need - set(z.files)
            if miss:
                raise RuntimeError(f"{rel} lacks arrays {sorted(miss)}")
            if list(z["ct"].shape) != list(meta["crop"]):
                raise RuntimeError(f"{rel}: ct shape {list(z['ct'].shape)} != crop {meta['crop']}")
    msg = f"{counts}; 3 random files open and have all arrays"
    if notes:
        raise Warn(msg + "; " + "; ".join(notes))
    return msg


@step("item", "C2 one real sample per split (baseline0)", needs=["cache", "imports"])
def _():
    import torch
    from src.data import build_dataset
    cfg = STATE["cfg"]
    out = []
    for phase in ("train", "valid"):
        t0 = time.time()
        ds = build_dataset(cfg, phase)
        x = ds[0]
        dt = time.time() - t0
        data = x["data"]
        if phase == "train":
            STATE["n_train"] = len(ds)
        crop = list(cfg.data.in_size)
        if list(data.shape[1:]) != crop:
            raise RuntimeError(f"{phase}: data spatial shape {list(data.shape[1:])} != {crop}")
        if data.shape[0] != 8:
            raise RuntimeError(f"{phase}: {data.shape[0]} channels (baseline0 should have 8: optptv, ptv, oar, body, ct, beam, angle, prompt)")
        if getattr(ds, "n_channels", None) != 8:
            raise RuntimeError(f"{phase}: dataset.n_channels = {getattr(ds, 'n_channels', 'missing')} (src/data/cached.py is not the new version)")
        if not torch.isfinite(data).all() or not torch.isfinite(x["label"]).all():
            raise RuntimeError(f"{phase}: NaN or inf in the sample")
        lab = x["label"]
        if float(lab.max()) > 12 or float(lab.min()) < 0:
            raise RuntimeError(f"{phase}: label range {float(lab.min()):.2f}..{float(lab.max()):.2f} (network units = Gy / 10, expected 0..~10)")
        if not set(torch.unique(x["body"]).tolist()) <= {0.0, 1.0}:
            raise RuntimeError(f"{phase}: body mask is not binary")
        for k in ("ptv_lvl", "oar_idx"):
            if k not in x or list(x[k].shape) != crop:
                raise RuntimeError(f"{phase}: sample lacks '{k}' with the crop shape (src/data/cached.py is not the newest version; the structure-wise losses need it)")
        out.append(f"{phase}: {len(ds)} plans, sample {tuple(data.shape)}, label max {float(lab.max()) * 10:.1f} Gy, {dt:.2f}s incl. dataset setup")
    return "; ".join(out)


@step("variants", "C3 new data switches (oar_mode, ct_density, prompt_mode)", needs=["item"])
def _():
    import torch
    from src.data import build_dataset
    cfg = STATE["cfg"]
    base = build_dataset(cfg, "valid")[0]["data"]
    cases = [("oar_mode", "binary", 8), ("ct_density", True, 9), ("prompt_mode", "onehot", 10), ("prompt_mode", "none", 7)]
    out = []
    for key, val, n_expected in cases:
        c = copy.deepcopy(cfg)
        c["data"][key] = val
        ds = build_dataset(c, "valid")
        x = ds[0]["data"]
        if getattr(ds, "n_channels", None) != n_expected or x.shape[0] != n_expected:
            raise RuntimeError(f"data.{key}={val!r}: got {x.shape[0]} channels (n_channels {getattr(ds, 'n_channels', None)}), expected {n_expected}. "
                               "src/data/cached.py is still the old version.")
        if key == "oar_mode":
            if not set(torch.unique(x[2]).tolist()) <= {0.0, 1.0}:
                raise RuntimeError("oar_mode=binary: the OAR channel is not 0/1")
            if not torch.equal(x[[0, 1, 3, 4, 5, 6, 7]], base[[0, 1, 3, 4, 5, 6, 7]]):
                raise RuntimeError("oar_mode=binary changed channels other than the OAR channel")
        if key == "ct_density" and not torch.equal(x[:8], base):
            raise RuntimeError("ct_density moved or changed the baseline channels (the density channel must be appended last)")
        out.append(f"{key}={val} -> {n_expected} ch")
    # exclude_train_ids affects train only
    c = copy.deepcopy(cfg)
    train0 = build_dataset(c, "train")
    pid = str(train0.man.id.iloc[0])
    c["data"]["exclude_train_ids"] = [pid]
    if pid in set(build_dataset(c, "train").man.id) or len(build_dataset(c, "train")) != len(train0) - 1:
        raise RuntimeError("exclude_train_ids did not remove the plan from the train split")
    if len(build_dataset(c, "valid")) != len(build_dataset(cfg, "valid")):
        raise RuntimeError("exclude_train_ids changed the validation split")
    out.append("exclude_train_ids train-only")
    # training-set size, sites, augmentation, distance channel
    n_full = len(build_dataset(cfg, "train"))
    c = copy.deepcopy(cfg)
    c["data"]["train_frac"] = 0.5
    n_half = len(build_dataset(c, "train"))
    if not (0.3 * n_full < n_half < 0.7 * n_full):
        raise RuntimeError(f"train_frac=0.5 gives {n_half} of {n_full} training plans (expected about half; cached.py is the old version?)")
    out.append(f"train_frac 0.5 -> {n_half}/{n_full} plans")
    c = copy.deepcopy(cfg)
    c["data"]["sites"] = ["han"]
    for ph in ("train", "valid"):
        got = set(build_dataset(c, ph).man.site.astype(float).round().astype(int))
        if got != {1}:
            raise RuntimeError(f"sites=['han'] left sites {sorted(got)} in the {ph} split")
    out.append("sites=['han'] filters train and valid")
    c = copy.deepcopy(cfg)
    c["data"]["augment"] = {"shift": 8, "ct_noise": 0.02}
    xa = build_dataset(c, "train")[0]
    x0 = build_dataset(cfg, "train")[0]
    if xa["data"].shape != x0["data"].shape or not torch.isfinite(xa["data"]).all() or torch.equal(xa["data"], x0["data"]):
        raise RuntimeError("augment: the augmented training sample has the wrong shape, is not finite, or equals the plain sample")
    if not torch.equal(build_dataset(c, "valid")[0]["data"], build_dataset(cfg, "valid")[0]["data"]):
        raise RuntimeError("augment changed a VALIDATION sample (it must only touch the train split)")
    out.append("augment changes train only")
    dist_dir = STATE["root"] / "dist"
    if dist_dir.exists():
        c = copy.deepcopy(cfg)
        c["data"]["extra_channels"] = ["dist_ptv"]
        dsd = build_dataset(c, "valid")
        xd = dsd[0]["data"]
        if dsd.n_channels != 9 or xd.shape[0] != 9 or float(xd[8].abs().max()) > 1.0 + 1e-3:
            raise RuntimeError("extra_channels=['dist_ptv']: expected 9 channels with the distance channel inside [-1, 1]")
        out.append("dist_ptv channel OK")
    else:
        STATE["no_dist"] = True
        out.append("dist_ptv NOT tested (no dist/ folder: run scripts/add_dist_channel.py)")
    msg = "; ".join(out)
    if STATE.get("no_dist"):
        raise Warn(msg)
    return msg


@step("loader", "C4 data loader (workers, batching, speed)", needs=["item"])
def _():
    from src.data import build_loader
    cfg = STATE["cfg"]
    t0 = time.time()
    loader = build_loader(cfg, "train")
    it = iter(loader)
    b = next(it)
    first = time.time() - t0
    t1 = time.time()
    n = 3
    for _ in range(n - 1):
        next(it)
    per = (time.time() - t1) / (n - 1)
    bs = int(cfg.train.batch_size)
    if b["data"].shape[0] != bs:
        raise RuntimeError(f"batch has {b['data'].shape[0]} samples, cfg.train.batch_size is {bs}")
    STATE["batch"], STATE["loader_s_per_batch"] = b, per
    msg = f"batch {tuple(b['data'].shape)}, first batch {first:.1f}s (worker start-up), then {per:.2f}s per batch with {cfg.data.get('num_workers')} workers"
    if per > 1.0:
        raise Warn(msg + " -> the loader may be the bottleneck: raise data.num_workers")
    return msg


# =========================================================================================================== D. model, head, loss
MODEL_ARMS = ["baseline0", "a08_head_init", "a09_head_mask", "a10_head_init_mask", "a11_head_scale9", "a20_head_relu", "a17_oar_binary", "a18_ct_density", "a19_prompt_onehot",
              "a21_ptv_dist", "a26_oar_onehot", "b10_film", "b11_site_decoders", "b01_unet_w32", "b02_unet_d5", "b05_cascade3d", "b06_norm_group", "b07_norm_layer", "b08_norm_batch", "b09_norm_none", "b03_mednext_s", "b04_swin_unetr"]
NO_FORWARD = {"b03_mednext_s", "b04_swin_unetr"}      # heavy / fixed-size models: only build them


@step("models", "D1 every model / head / norm arm builds and runs a forward pass", needs=["abl", "item"])
def _():
    import torch
    import torch.nn as nn
    from src.data import build_dataset
    from src.models import build_model
    mod = STATE["abl"]
    n_ch = {"a17_oar_binary": 8, "a18_ct_density": 9, "a19_prompt_onehot": 10, "a21_ptv_dist": 9}
    skipped, report, means, outs = [], [], {}, {}
    gen = torch.Generator().manual_seed(123)
    xs = {}
    oar_idx_all = torch.randint(0, 31, (2, 64, 64, 64), generator=gen, dtype=torch.uint8)
    cond_all = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]])   # sample 0: HaN IMRT, sample 1: lung VMAT
    for name in MODEL_ARMS:
        path = mod.cfg_path(name)
        cfg = load_cfg(path)
        c_in = n_ch.get(name, 8)
        try:
            torch.manual_seed(0)
            model = build_model(cfg, c_in)
        except ImportError as e:
            skipped.append(f"{name} ({e.name or 'import'} not installed)")
            continue
        model.eval()
        head = cfg.get("head", {}) or {}
        # settings really reach the head (catches a missing build_model edit or an old head.py)
        if name == "a20_head_relu" and getattr(model, "act", None) != "relu":
            raise RuntimeError("a20: the model's head is not ReLU. Edit build_model in src/models/__init__.py to pass act=head.get('act', None) and use the new head.py")
        if head.get("mask_output") and not getattr(model, "mask_output", False):
            raise RuntimeError(f"{name}: head.mask_output is set in the config but the model ignores it (build_model edit missing)")
        if name == "a26_oar_onehot":
            first = next(m for m in model.modules() if isinstance(m, nn.Conv3d))
            if first.in_channels != 37:
                raise RuntimeError(f"a26: the first convolution has {first.in_channels} input channels, expected 37 (7 + 30 one-hot): src/models/__init__.py is not the new build_model")
        # normalisation layer type
        kind = str((cfg.model.get("params", {}) or {}).get("norm", "instance"))
        mods = list(model.modules())
        if cfg.model.name == "unet3d":
            has = {"instance": any(isinstance(m, nn.InstanceNorm3d) for m in mods), "batch": any(isinstance(m, nn.BatchNorm3d) for m in mods),
                   "group": any(isinstance(m, nn.GroupNorm) and m.num_groups == 8 for m in mods), "layer": any(isinstance(m, nn.GroupNorm) and m.num_groups == 1 for m in mods),
                   "none": not any(isinstance(m, (nn.InstanceNorm3d, nn.BatchNorm3d, nn.GroupNorm)) for m in mods)}
            if not has.get(kind, False):
                raise RuntimeError(f"{name}: norm '{kind}' requested but the model has different norm layers (run patch_norm.py on src/models/base_u_net.py)")
        n_par = sum(p.numel() for p in model.parameters()) / 1e6
        if name in NO_FORWARD:
            report.append(f"{name} built ({n_par:.1f}M)")
            continue
        bsz = 2 if name in ("b10_film", "b11_site_decoders") else 1          # these two route by site: give them one HaN and one lung sample
        if c_in not in xs:
            xs[c_in] = torch.rand(2, c_in, 64, 64, 64, generator=gen)       # 64 so that even the depth-5 U-Net keeps more than one voxel at the bottom (InstanceNorm needs that)
        x = xs[c_in][:bsz].clone()
        body = torch.ones(bsz, 1, 64, 64, 64)
        body[..., :32] = 0
        with torch.no_grad():
            out = model({"data": x, "body": body, "cond": cond_all[:bsz], "oar_idx": oar_idx_all[:bsz]})
        pred = out["pred"]
        outs[name] = pred[:1].clone() if c_in == 8 else None
        if tuple(pred.shape) != (bsz, 1, 64, 64, 64) or not torch.isfinite(pred).all():
            raise RuntimeError(f"{name}: bad output {tuple(pred.shape)} or non-finite values")
        scale = float(head.get("scale_out", 1.0))
        act = head.get("act", "sigmoid" if head.get("act_sigmoid", True) else "linear")
        if act == "sigmoid" and not (float(pred.min()) >= 0 and float(pred.max()) <= scale + 1e-4):
            raise RuntimeError(f"{name}: sigmoid output outside [0, {scale}]")
        if act == "relu" and float(pred.min()) < 0:
            raise RuntimeError(f"{name}: ReLU output is negative")
        if head.get("mask_output") and float(pred[body == 0].abs().max()) != 0.0:
            raise RuntimeError(f"{name}: the output is not zero outside the body mask")
        means[name] = float(pred[body > 0].mean())
        report.append(f"{name} ok ({n_par:.1f}M)")
    msg = f"{len(report)} arms OK"
    if outs.get("baseline0") is not None and outs.get("b10_film") is not None:
        if not torch.allclose(outs["baseline0"], outs["b10_film"], atol=1e-4):
            raise RuntimeError("b10_film does not reproduce the plain U-Net at initialisation (its FiLM layers must start at zero)")
        msg += "; FiLM equals the plain U-Net at initialisation"
    if "baseline0" in means and "a10_head_init_mask" in means:
        msg += f"; initial mean prediction in the body: baseline0 {means['baseline0'] * 10:.0f} Gy, a10 {means['a10_head_init_mask'] * 10:.0f} Gy (target mean is about 8.6 Gy)"
        if means["a10_head_init_mask"] > 0.5 * means["baseline0"]:
            raise RuntimeError("a10's output bias init did not lower the starting prediction: init_output_mean is not reaching the head (build_model edit missing)")
    if skipped:
        raise Warn(msg + "; not built: " + ", ".join(skipped))
    return msg


@step("losses", "D2 every loss arm computes a finite loss and a gradient", needs=["abl", "imports"])
def _():
    import torch
    from src.losses import build_loss
    mod = STATE["abl"]
    names = ["baseline0"] + [a["name"] for a in mod.A if "loss" in a["override"]]
    torch.manual_seed(0)
    done = []
    for name in names:
        cfg = load_cfg(mod.cfg_path(name))
        fn = build_loss(cfg)
        body = (torch.rand(2, 1, 8, 12, 16) > 0.4).float()
        label = torch.rand(2, 1, 8, 12, 16) * 5 * body
        pred = (torch.rand(2, 1, 8, 12, 16) * 5).requires_grad_(True)
        pred2 = (torch.rand(2, 1, 8, 12, 16) * 5).requires_grad_(True)
        loss, parts = fn({"pred": pred, "pred_coarse": pred2}, {"label": label, "body": body, "oar": (torch.rand(2, 3, 8, 12, 16) > 0.5).float(),
                                                              "ptv": (torch.rand(2, 2, 8, 12, 16) > 0.5).float(),
                                                              "ptv_lvl": torch.randint(0, 4, (2, 8, 12, 16), dtype=torch.uint8),
                                                              "oar_idx": torch.randint(0, 6, (2, 8, 12, 16), dtype=torch.uint8)})
        loss.backward()
        if not math.isfinite(float(loss)) or float(pred.grad.abs().sum()) == 0.0:
            raise RuntimeError(f"{name}: loss {float(loss)} or zero gradient")
        done.append(name)
    return f"{len(done)} loss configurations OK: " + ", ".join(done)


@step("sched", "D3 plateau scheduler, early stopping and the training recipe", needs=["abl", "imports"])
def _():
    import torch
    from src.engine.builders import build_optimizer, build_scheduler
    mod = STATE["abl"]
    src = (ROOT / "src" / "engine" / "trainer.py").read_text()
    if "self.plateau" not in src or "early_stopping" not in src:
        raise RuntimeError("src/engine/trainer.py is not patched: run `python patch_trainer.py src/engine/trainer.py`")
    done = []
    for name in ("h05_sched_plateau", "h07_top1_recipe"):
        cfg = load_cfg(mod.cfg_path(name))
        opt = build_optimizer(cfg, torch.nn.Linear(3, 1))
        sch = build_scheduler(cfg, opt, 10)
        if not isinstance(sch, torch.optim.lr_scheduler.ReduceLROnPlateau):
            raise RuntimeError(f"{name}: the scheduler is {type(sch).__name__}, expected ReduceLROnPlateau (src/engine/builders.py is not the new version)")
        lr0 = opt.param_groups[0]["lr"]
        for v in (1.0, 0.9, 0.8):                              # improving metric: the learning rate must not change
            sch.step(v)
        if opt.param_groups[0]["lr"] != lr0:
            raise RuntimeError(f"{name}: the learning rate changed while the metric was improving")
        for _ in range(5):                                      # no improvement: patience 3 -> one reduction by `factor` on the 4th bad epoch
            sch.step(0.8)
        want = lr0 * float(cfg.train.scheduler.factor)
        if abs(opt.param_groups[0]["lr"] - want) > 1e-12:
            raise RuntimeError(f"{name}: after 5 epochs without improvement the learning rate is {opt.param_groups[0]['lr']:.3e}, expected {want:.3e}")
        done.append(name)
    cfg = load_cfg(mod.cfg_path("h07_top1_recipe"))
    opt = build_optimizer(cfg, torch.nn.Linear(3, 1))
    if type(opt).__name__ != "Adam" or any(g["weight_decay"] != 0.0 for g in opt.param_groups):
        raise RuntimeError("h07: expected plain Adam without weight decay")
    if int(cfg.train.accum_steps) != 4 or str(cfg.train.amp) != "fp16" or int(cfg.train.early_stopping.patience) != 10:
        raise RuntimeError("h07: accum_steps / amp / early_stopping settings are not as declared")
    return f"{', '.join(done)}: plateau scheduler halts and reduces as expected; h07 recipe settings OK; trainer.py is patched"


# =========================================================================================================== E. GPU training step
@step("gpustep", "E1 three real training steps on the GPU (baseline0)", needs=["gpu", "loader", "models"])
def _():
    import torch
    from src.engine.builders import build_optimizer
    from src.losses import build_loss
    from src.models import build_model
    if not torch.cuda.is_available():
        raise Skip("no GPU")
    cfg = STATE["cfg"]
    dev = torch.device("cuda")
    model = build_model(cfg, 8).to(dev)
    opt = build_optimizer(cfg, model)
    loss_fn = build_loss(cfg).to(dev)
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in STATE["batch"].items()}
    amp = str(cfg.train.get("amp", "none")).lower()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=(amp == "fp16"))
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    try:
        model.train()
        for _ in range(4):
            torch.cuda.synchronize()
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
                loss, _parts = loss_fn(model(batch), batch)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            losses.append(float(loss))
    except torch.cuda.OutOfMemoryError:
        raise RuntimeError(f"out of GPU memory at batch_size {cfg.train.batch_size}: use `--extra-opts train.batch_size=1 train.accum_steps=2` in ablations.py run")
    if not all(math.isfinite(l) for l in losses):
        raise RuntimeError(f"non-finite loss: {losses}")
    s = sorted(times[1:])[len(times[1:]) // 2]          # median of the steps after the first (warm-up)
    peak = torch.cuda.max_memory_allocated() / 2**30
    n_train = STATE.get("n_train", 0)
    bs = int(cfg.train.batch_size)
    epoch_min = n_train / bs * max(s, STATE.get("loader_s_per_batch", 0) / max(1, int(cfg.data.get("num_workers", 1) or 1))) / 60
    msg = (f"{s:.2f} s per batch of {bs}, peak GPU memory {peak:.1f} GB, loss {losses[0]:.3f} -> {losses[-1]:.3f}; "
           f"estimated epoch ({n_train} train plans, training only): {epoch_min:.0f} min, 30 epochs: {epoch_min * 30 / 60:.1f} h")
    STATE["epoch_min"] = epoch_min
    if peak > 0.92 * torch.cuda.mem_get_info()[1] / 2**30:
        raise Warn(msg + " -> close to the memory limit: validation or larger arms may run out of memory")
    return msg


# =========================================================================================================== F. end to end
SMOKE_OPTS = ["data.debug_n=4", "train.limit_batches=2", "val.limit_batches=2", "data.num_workers=0", "val.every=1"]
CREATED = []


@step("train", "F1 train.py for 1 of 2 epochs (4 plans)", needs=["gpustep"])
def _():
    if STATE["args"].quick:
        raise Skip("--quick")
    run = ROOT / "runs" / "smoke_real"
    if run.exists():
        shutil.rmtree(run)
    CREATED.append(run)
    rc, out, dt = sh([sys.executable, "train.py", BASELINE, "--exp-name", "smoke_real", "--force", "--opts", *SMOKE_OPTS, "train.epochs=2", "train.max_epochs_this_run=1"])
    if rc != 0:
        raise RuntimeError("train.py failed:\n            " + tail(out))
    missing = [f for f in ("config.yaml", "last.pt", "history.jsonl") if not (run / f).exists()]
    if missing:
        raise RuntimeError(f"train.py finished but runs/smoke_real lacks {missing}")
    import pandas as pd
    h = pd.read_json(run / "history.jsonl", lines=True)
    if len(h) != 1:
        raise RuntimeError(f"expected 1 finished epoch in history.jsonl, found {len(h)}")
    return f"1 epoch in {dt:.0f}s; wrote config.yaml, last.pt, history.jsonl"


@step("resume", "F2 --resume continues to epoch 2", needs=["train"])
def _():
    rc, out, dt = sh([sys.executable, "train.py", BASELINE, "--exp-name", "smoke_real", "--resume", "--opts", *SMOKE_OPTS, "train.epochs=2", "train.max_epochs_this_run=1"])
    if rc != 0:
        raise RuntimeError("train.py --resume failed:\n            " + tail(out))
    import pandas as pd
    h = pd.read_json(ROOT / "runs" / "smoke_real" / "history.jsonl", lines=True)
    if int(h.epoch.max()) != 2:
        raise RuntimeError(f"after --resume the last epoch in history.jsonl is {int(h.epoch.max())}, expected 2")
    return "resumed from last.pt and finished epoch 2"


@step("test", "F3 test.py scores the run", needs=["resume"])
def _():
    import pandas as pd
    rc, out, dt = sh([sys.executable, "test.py", "--run", "runs/smoke_real", "--ckpt", "last", "--split", "valid", "--limit", "2"])
    if rc != 0:
        raise RuntimeError("test.py failed:\n            " + tail(out))
    files = list((ROOT / "runs" / "smoke_real").glob("eval_valid_*/metrics.csv"))
    if not files:
        raise RuntimeError("test.py finished but wrote no eval_valid_*/metrics.csv")
    m = pd.read_csv(files[0])
    if "dose_score" not in m or len(m) == 0 or not m["dose_score"].map(math.isfinite).all():
        raise RuntimeError(f"{files[0].name}: no finite dose_score column")
    return f"{len(m)} plans scored, mean dose score {m.dose_score.mean():.1f} Gy (meaningless after 2 batches; it only has to be finite)"


@step("earlystop", "F3b early stopping ends a run and is remembered", needs=["test"])
def _():
    import pandas as pd
    run = ROOT / "runs" / "smoke_es"
    if run.exists():
        shutil.rmtree(run)
    CREATED.append(run)
    rc, out, dt = sh([sys.executable, "train.py", BASELINE, "--exp-name", "smoke_es", "--force", "--opts", *SMOKE_OPTS, "train.epochs=6",
                      "train.early_stopping.patience=1", "train.early_stopping.min_delta=1000"])
    if rc != 0:
        raise RuntimeError("train.py failed:\n            " + tail(out))
    h = pd.read_json(run / "history.jsonl", lines=True)
    if len(h) != 2 or not (run / "early_stopped.txt").exists():
        raise RuntimeError(f"expected the run to stop after 2 of 6 epochs with early_stopped.txt, found {len(h)} epochs, marker {(run / 'early_stopped.txt').exists()}")
    rc, out, _ = sh([sys.executable, "train.py", BASELINE, "--exp-name", "smoke_es", "--resume", "--opts", *SMOKE_OPTS, "train.epochs=6",
                     "train.early_stopping.patience=1", "train.early_stopping.min_delta=1000"])
    h2 = pd.read_json(run / "history.jsonl", lines=True)
    if rc != 0 or len(h2) != 2:
        raise RuntimeError("resuming an early-stopped run should do nothing:\n            " + tail(out))
    return "stopped after epoch 2 of 6, and a resume does not train further"


@step("runner", "F4 ablations.py run / skip / compare", needs=["test", "abl"])
def _():
    runs = ROOT / "runs"
    existed_summary = (runs / "ablation_summary.csv").exists()
    run = runs / "a10_head_init_mask_s9999"
    if run.exists():
        shutil.rmtree(run)
    CREATED.append(run)
    if not existed_summary:
        CREATED.append(runs / "ablation_summary.csv")
    cmd = [sys.executable, "scripts/ablations.py", "run", "--names", "a10_head_init_mask", "--epochs", "1", "--seeds", "9999", "--extra-opts", *SMOKE_OPTS]
    rc, out, dt = sh(cmd)
    if rc != 0 or "failed: none" not in out:
        raise RuntimeError("ablations.py run failed:\n            " + tail(out))
    if not (run / "eval_valid_best" / "summary.json").exists():
        raise RuntimeError("the runner finished but runs/a10_head_init_mask_s9999/eval_valid_best/summary.json is missing")
    rc, out2, _ = sh(cmd)
    if rc != 0 or "skip" not in out2:
        raise RuntimeError("running the same command again did not skip the finished run:\n            " + tail(out2))
    rc, out3, _ = sh([sys.executable, "scripts/ablations.py", "compare", "--baseline", "a10_head_init_mask", "--arms", "a10_head_init_mask", "--n-boot", "200"])
    if rc != 0:
        raise RuntimeError("ablations.py compare failed:\n            " + tail(out3))
    return f"run ({dt:.0f}s), skip on rerun, compare all work"


@step("cleanup", "F5 clean up test runs")
def _():
    if STATE["args"].keep:
        raise Skip("--keep")
    removed = []
    for p in CREATED:
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p.name)
        elif p.exists():
            p.unlink()
            removed.append(p.name)
    if not removed:
        raise Skip("nothing to remove")
    return "removed " + ", ".join(removed)


# =========================================================================================================== driver
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the end-to-end runs (section F)")
    ap.add_argument("--keep", action="store_true", help="keep runs/smoke_real and the other test runs")
    ap.add_argument("--cpu", action="store_true", help="no GPU on this machine: skip GPU-only checks without failing")
    args = ap.parse_args()
    STATE["args"] = args
    print(f"GDP-HMM smoke test, project root {ROOT}\n")
    status_of = {}
    for key, title, needs, fn in STEPS:
        bad = [n for n in needs if status_of.get(n) not in ("PASS", "WARN")]
        if bad:
            status, msg = "SKIP", "needs " + ", ".join(bad)
        else:
            try:
                msg, status = fn() or "", "PASS"
            except Skip as e:
                status, msg = "SKIP", str(e)
            except Warn as e:
                status, msg = "WARN", str(e)
            except Exception as e:                                            # noqa: BLE001
                status = "FAIL"
                msg = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}\n            " + tail(traceback.format_exc(), 6)
        status_of[key] = status
        RESULTS.append((key, status, title, msg))
        print(f"[{status}] {title}" + (f"\n         {msg}" if msg else ""), flush=True)
    counts = {s: sum(1 for r in RESULTS if r[1] == s) for s in ("PASS", "WARN", "FAIL", "SKIP")}
    print("\n" + "=" * 70)
    print("  ".join(f"{k} {v}" for k, v in counts.items()))
    first = next((r for r in RESULTS if r[1] == "FAIL"), None)
    if first:
        print(f"\nFix the first failure first: {first[2]}")
        sys.exit(1)
    if counts["WARN"]:
        print("\nNo failures. Read the WARN lines above before starting the long runs.")
    else:
        print("\nEverything works. Next: the timing numbers above give your epoch time; start with baseline0 (README step 13).")


if __name__ == "__main__":
    main()
