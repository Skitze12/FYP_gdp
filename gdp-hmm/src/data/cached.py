"""Dataset that reads the compact cache written by scripts/build_cache.py (registered as ``gdp_hmm_cached``).

Returns the same keys as src/data/dataset.py (data, label, body, prompt, prescrbed_dose, id, ori_img_size, ori_isocenter), so the Trainer, the metrics and
test.py work unchanged. Channel order is the baseline's: [optptv, ptv, oar, body, ct, beam, angle, prompt].

Choices that used to be hard-wired are config switches (cfg.data.*) so they can be ablated:
    beam_norm          none | p99 | n_eff     beam_plate divided by its own p99 / by the number of summed beams (n_angles, halved for VMAT)
    ptv_channel_scale  float                  the two PTV channels (Rx/10, up to ~7.2) are divided by this
    prompt_mode        tiled | none           baseline z-periodic prompt channel, or no prompt channel (use the returned `cond` vector for FiLM later)
    prompt_n_ptv       const3 | true          baseline feeds a constant 3; 'true' feeds the real number of PTV levels
    ct_pad             stored | zero | air    value of the CT border added by padding: as built / 0 (= baseline) / air (-1000 HU); works on any cache
    clip_max_rel_rx    null | float           train-only clip of the label at that multiple of the prescription (applied to training labels only)
  Added later (all default to the old behaviour, so existing configs and caches are unaffected):
    oar_mode           ordinal | binary | onehot   ordinal = baseline OAR channel (organ index as intensity); binary = 1 inside any optimised OAR, else 0;
                                              onehot = the dataset still returns the ordinal channel (as a placeholder) plus oar_idx, and build_model (src/models/__init__.py)
                                              expands it to data.n_oar_classes (30) one-hot channels on the GPU, so the network sees 7 + 30 channels instead of 8
    ct_density         false | true           append ONE extra channel (after the prompt channel) with relative mass density computed from the CT HU
    prompt_mode        also: onehot           replaces the tiled prompt channel by 3 constant channels [isVMAT, is_HaN, is_Lung]
    exclude_train_ids  list                   plan ids removed from the TRAIN split only (exclude_ids removes them from every split, validation included)
    extra_channels     list                   ['dist_ptv']: append the signed distance to the PTV (voxels, clipped at +-30, scaled to [-1, 1]; negative inside the PTV),
                                              read from <cache>/dist/<id>.npy, which scripts/add_dist_channel.py writes
    sites              null | list            keep only these sites in EVERY split: ['han'] or ['lung'] (or the codes 1 / 2)
    train_frac         float (0, 1]           train split only: keep this fraction of the training PATIENTS, drawn per site with data.subset_seed (default 0)
    augment            {shift: int, ct_noise: float}   train only: random translation of the whole stack by up to +-shift voxels along z, y and x
                                              (vacated voxels repeat the edge), and Gaussian noise on the CT channel (std in the CT channel's scaled units, 0.02 = 10 HU)
  Besides the network input the sample carries ``ptv_lvl`` (PTV level per voxel, uint8) and ``oar_idx`` (OAR index per voxel, uint8) for the structure-wise losses
  (src/losses/top1_losses.py); they are shifted together with everything else when the augmentation is on.
  The number of input channels is available as ``dataset.n_channels`` (baseline: 8) and must equal the model's input channels.
Augmentation is intentionally absent (cached crops are fixed); add it on the GPU later as an ablation.
"""
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..utils.registry import DATASETS


# Relative mass density as a function of HU: a generic piecewise-linear curve (air, lung, fat, water, soft tissue, bone). APPROXIMATE: replace the knots with
# the table of the solution you want to imitate (e.g. the one in third_party/participants_solutions/Top2*) if you need an exact match.
HU_KNOTS = np.array([-1000.0, -800.0, -100.0, 0.0, 100.0, 1000.0], np.float32)
DENSITY_KNOTS = np.array([0.001, 0.20, 0.95, 1.00, 1.08, 1.70], np.float32)


def shift3(a, dz, dy, dx):
    """Translate the last three axes of ``a`` by (dz, dy, dx) voxels; the voxels that are vacated repeat the edge value."""
    lead = a.ndim - 3
    amounts = (dz, dy, dx)
    pad = [(0, 0)] * lead + [(max(v, 0), max(-v, 0)) for v in amounts]
    p = np.pad(a, pad, mode="edge")
    sl = tuple([slice(None)] * lead + [slice(max(-v, 0), max(-v, 0) + n) for v, n in zip(amounts, a.shape[-3:])])
    return p[sl]


SITE_CODES = {"han": 1, "hn": 1, "headneck": 1, "lung": 2}


def padded_region(ori_shape, iso, size):
    """Boolean mask (crop-shaped) of the voxels that lie OUTSIDE the original volume, i.e. were added by padding when the crop was taken.
    Same geometry as the builder's crop_pad / the project loader / cropped2ori."""
    inside = []
    for n, c, s in zip(ori_shape, iso, size):
        lo = max(int(round(float(c))) - s // 2, 0)
        length = min(lo + s, int(n)) - lo
        before = (s - length) // 2
        ax = np.zeros(s, bool); ax[before:before + length] = True
        inside.append(ax)
    return ~(inside[0][:, None, None] & inside[1][None, :, None] & inside[2][None, None, :])


def full_grid_dose_score(score_crop_gy, n5_crop, n5_full, sum5_outside_gy):
    """Exact full-volume dose score (>5 Gy & body mask) from the crop score: everything outside the crop is predicted as 0."""
    return (score_crop_gy * n5_crop + sum5_outside_gy) / max(n5_full, 1)


@DATASETS.register("gdp_hmm_cached")
class CachedGDPHMMDataset(Dataset):
    def __init__(self, cfg, phase):
        self.cfg, self.phase = cfg, phase
        self.root = Path(cfg["cache_dir"])
        with open(self.root / "cache_meta.json") as f:
            self.cm = json.load(f)
        if self.cm.get("version") != 1:
            raise ValueError(f"unsupported cache version {self.cm.get('version')}")
        if tuple(cfg["in_size"]) != tuple(self.cm["crop"]) or tuple(cfg["out_size"]) != tuple(self.cm["crop"]):
            raise ValueError(f"cfg.data.in_size/out_size {cfg['in_size']}/{cfg['out_size']} must equal the cache crop {self.cm['crop']} "
                             "(predictions are mapped back to the original grid with these numbers)")
        man = pd.read_csv(self.root / "manifest.csv")
        split_value = cfg.get("splits", {}).get(phase, phase)
        man = man[man.split == split_value]
        bad = set(cfg.get("exclude_ids", []) or [])
        if phase == "train":
            bad |= set(cfg.get("exclude_train_ids", []) or [])
        man = man[~man.id.isin(bad)]
        sites = cfg.get("sites", None)
        if sites:                                                            # per-site study: the same filter in every split (so best.pt is chosen on that site only)
            want = {SITE_CODES.get(str(s).lower(), None) or int(s) for s in sites}
            man = man[man.site.astype(float).round().astype(int).isin(want)]
        frac = float(cfg.get("train_frac", 1.0))
        if not 0.0 < frac <= 1.0:
            raise ValueError(f"cfg.data.train_frac must be in (0, 1], got {frac}")
        if phase == "train" and frac < 1.0:                                  # training-set size study: a random subset of PATIENTS, per site, fixed by subset_seed
            pid = man["pid"] if "pid" in man.columns else man["id"].astype(str).str.split("+").str[0]
            rng = np.random.default_rng(int(cfg.get("subset_seed", 0)))
            keep = []
            for _, g in man.assign(_pid=pid).groupby(man.site.astype(float).round().astype(int)):
                pids = sorted(g["_pid"].unique())
                keep += list(rng.choice(pids, size=max(1, int(round(frac * len(pids)))), replace=False))
            man = man[pid.isin(keep)]
        if cfg.get("debug_n"):
            man = man.head(int(cfg["debug_n"]))
        if len(man) == 0:
            raise ValueError(f"no cached plans for split '{split_value}' (phase '{phase}') in {self.root}; build more of the cache")
        self.man = man.reset_index(drop=True)
        self.data_list = [str(self.root / r) for r in self.man.relpath]       # basename = plan id (what the notebooks / evaluator use)
        self.site_list, self.cohort_list = self.man.site.tolist(), self.man.cohort.tolist()

        self.beam_norm = str(cfg.get("beam_norm", "none")).lower()
        self.ptv_scale = float(cfg.get("ptv_channel_scale", 1.0))
        self.prompt_mode = str(cfg.get("prompt_mode", "tiled")).lower()
        self.prompt_n_ptv = str(cfg.get("prompt_n_ptv", "const3")).lower()
        self.clip_rel = cfg.get("clip_max_rel_rx", None)
        self.norm_oar = bool(cfg.get("norm_oar", True))
        self.ct_pad = str(cfg.get("ct_pad", "stored")).lower()
        self.oar_mode = str(cfg.get("oar_mode", "ordinal")).lower()
        self.use_oar_bits = bool(cfg.get("use_oar_bits", False))
        self.oar_bits_dir = Path(cfg["oar_bits_dir"]) if cfg.get("oar_bits_dir") else (self.root / "oar_bits")
        if self.use_oar_bits:
            n_found = sum(1 for cid in self.man["id"].tolist() if (self.oar_bits_dir / f"{cid}.npz").exists()) if self.oar_bits_dir.is_dir() else 0
            self.oar_bits_coverage = (n_found, len(self.man))
            if n_found < len(self.man):
                warnings.warn(
                    f"[CachedGDPHMMDataset:{phase}] data.use_oar_bits=True but found {n_found}/{len(self.man)} "
                    f"sidecars in {self.oar_bits_dir}; missing plans fall back to single-label oar_idx."
                )
        self.ct_density = bool(cfg.get("ct_density", False))
        self.extra = list(cfg.get("extra_channels", []) or [])
        self.default_spacing = tuple(float(v) for v in cfg.get("default_spacing", [2.5, 2.5, 2.5]))
        self.spacing_map = {}
        sp_path = cfg.get("spacing_json")
        if sp_path:
            p_sp = Path(sp_path)
            if not p_sp.is_absolute() and not p_sp.exists():
                alt = self.root / sp_path
                if alt.exists():
                    p_sp = alt
            if p_sp.exists():
                with open(p_sp) as f:
                    raw_sp = json.load(f)
                for k, v in raw_sp.items():
                    if isinstance(v, (list, tuple)) and len(v) == 3:
                        self.spacing_map[str(k)] = (float(v[0]), float(v[1]), float(v[2]))
            else:
                raise FileNotFoundError(f"cfg.data.spacing_json not found: {sp_path}")
        self.aug = dict(cfg.get("augment", None) or {})
        for k in self.aug:
            if k not in ("shift", "ct_noise", "flip_hw", "flip_h", "flip_w", "rot90_hw"):
                raise ValueError(f"cfg.data.augment: unknown key '{k}' (allowed: shift, ct_noise, flip_hw, flip_h, flip_w, rot90_hw)")
        for e in self.extra:
            if e != "dist_ptv":
                raise ValueError(f"cfg.data.extra_channels: unknown channel '{e}' (allowed: dist_ptv)")
        for name, val, ok in (("beam_norm", self.beam_norm, ("none", "p99", "n_eff")), ("prompt_mode", self.prompt_mode, ("tiled", "none", "onehot")),
                              ("prompt_n_ptv", self.prompt_n_ptv, ("const3", "true")), ("ct_pad", self.ct_pad, ("stored", "zero", "air")),
                              ("oar_mode", self.oar_mode, ("ordinal", "binary", "onehot"))):
            if val not in ok:
                raise ValueError(f"cfg.data.{name} must be one of {ok}, got '{val}'")
        # input channels: optptv, ptv, oar, body, ct, beam, angle (7) + prompt (tiled: 1, onehot: 3, none: 0) + density (0 or 1)
        self.n_channels = 7 + {"tiled": 1, "onehot": 3, "none": 0}[self.prompt_mode] + int(self.ct_density) + len(self.extra)

    def __len__(self):
        return len(self.man)

    def _augment(self, data, label, body, extras=()):
        """Train-time augmentation on the whole stack, so every channel, the label and the body mask move together.

        Note on axis geometry: cached arrays are ordered (Z, Y, X) = (D, H, W). Axial flips along Y (-2) and X (-1)
        preserve both voxel grid dimensions and beam/angle physics (since beam_plate and angle_plate flip identically).
        90-degree axial rotations in (Y, X) are applied only when H == W.
        """
        rng = np.random.default_rng()                                        # fresh OS entropy: every DataLoader worker draws different numbers
        if self.aug.get("flip_hw") or self.aug.get("flip_h"):
            if rng.random() < 0.5:
                data, label, body = np.flip(data, axis=-2), np.flip(label, axis=-2), np.flip(body, axis=-2)
                extras = tuple(np.flip(e, axis=-2) for e in extras)
        if self.aug.get("flip_hw") or self.aug.get("flip_w"):
            if rng.random() < 0.5:
                data, label, body = np.flip(data, axis=-1), np.flip(label, axis=-1), np.flip(body, axis=-1)
                extras = tuple(np.flip(e, axis=-1) for e in extras)
        if self.aug.get("rot90_hw") and data.shape[-2] == data.shape[-1]:
            k = int(rng.integers(0, 4))
            if k:
                data = np.rot90(data, k=k, axes=(-2, -1))
                label = np.rot90(label, k=k, axes=(-2, -1))
                body = np.rot90(body, k=k, axes=(-2, -1))
                extras = tuple(np.rot90(e, k=k, axes=(-2, -1)) for e in extras)
            self._last_rot90_k = k
        else:
            self._last_rot90_k = 0
        s = int(self.aug.get("shift", 0))
        if s > 0:
            dz, dy, dx = (int(rng.integers(-s, s + 1)) for _ in range(3))
            if dz or dy or dx:
                data, label, body = shift3(data, dz, dy, dx), shift3(label, dz, dy, dx), shift3(body, dz, dy, dx)
                extras = tuple(shift3(e, dz, dy, dx) for e in extras)
        sigma = float(self.aug.get("ct_noise", 0.0))
        if sigma > 0:
            data = np.array(data, copy=True)
            data[4] += rng.normal(0.0, sigma, size=data[4].shape).astype(np.float32)   # channel 4 = CT
        return data, label, body, tuple(extras)

    def __getitem__(self, index):
        row = self.man.iloc[index]
        with np.load(self.root / row.relpath) as z:                          # context manager: no open file handles (Windows)
            a = {k: z[k] for k in z.files}
        div = float(self.cm["dose_div"]); D, H, W = a["ct"].shape
        rx_table = a["rx_table"].astype(np.float32)

        body = a["body"].astype(np.float32)
        ct = a["ct"].astype(np.float32) / float(self.cm["denom_hu"])
        if self.ct_pad != "stored":                                         # rewrite the padded border: 'zero' = baseline behaviour, 'air' = physically correct
            ct[padded_region(a["ori_shape"], a["iso"], (D, H, W))] = 0.0 if self.ct_pad == "zero" else float(self.cm["down_hu"]) / float(self.cm["denom_hu"])
        label = a["label_cgy"].astype(np.float32) * (0.01 / div)             # network units (dose / dose_div), already x body
        if self.clip_rel is not None and self.phase == "train":              # train labels only: validation keeps the unclipped reference
            label = np.minimum(label, float(row.rx_high) * float(self.clip_rel) / div)
        ch_opt = rx_table[a["lvl_opt"]] / div / self.ptv_scale
        ch_ptv = rx_table[a["lvl_struct"]] / div / self.ptv_scale
        idx = a["oar_idx"].astype(np.float32)
        if self.oar_mode == "binary":                                        # any optimised OAR -> 1 (the ordinal code reuses indices 10-19 for different organs in HaN and lung)
            oar = (idx > 0).astype(np.float32)
        else:
            oar = np.where(idx > 0, 1.0 + 4.0 * idx / 30.0, 0.0).astype(np.float32) if self.norm_oar else idx

        beam = a["beam"].astype(np.float32)
        if self.beam_norm == "p99":
            beam = beam / max(float(row.beam_p99), 1e-6)
        elif self.beam_norm == "n_eff":
            n_eff = row.n_angles / 2.0 if int(row.isVMAT) else float(row.n_angles)   # VMAT sums every other angle
            beam = beam / max(float(n_eff), 1.0) if n_eff > 0 else beam / max(float(row.beam_p99), 1e-6)
        angle = a["angle"].astype(np.float32)

        n_ptv = float(row.n_levels) if self.prompt_n_ptv == "true" else 3.0
        prompt = np.array([float(row.isVMAT), n_ptv, float(row.site), float(row.cohort)], np.float32)
        parts = [ch_opt, ch_ptv, oar, body, ct, beam, angle]
        if self.prompt_mode == "tiled":                                      # baseline: prompt tiled along z (slice k carries prompt[k % 4])
            pvec = np.tile(prompt, D // 4 + 1)[:D]
            parts.append(np.broadcast_to(pvec[:, None, None], (D, H, W)).astype(np.float32))
        elif self.prompt_mode == "onehot":                                   # constant channels: technique and site only (no cohort id, no n_ptv)
            for v in (float(row.isVMAT), float(float(row.site) < 1.5), float(float(row.site) >= 1.5)):
                parts.append(np.full((D, H, W), v, np.float32))
        if self.ct_density:                                                  # appended LAST so the indices of the baseline channels do not move
            hu = ct * float(self.cm["denom_hu"])
            parts.append(np.interp(hu, HU_KNOTS, DENSITY_KNOTS).astype(np.float32))
        for e in self.extra:
            p = self.root / "dist" / f"{row.id}.npy"
            if not p.exists():
                raise FileNotFoundError(f"{p} is missing: run `python scripts/add_dist_channel.py --cache {self.root}` first")
            dist = np.load(p).astype(np.float32)
            if dist.shape != (D, H, W):
                raise ValueError(f"{p}: shape {dist.shape} != crop {(D, H, W)}")
            parts.append(dist)
        data = np.stack(parts).astype(np.float32, copy=False)
        lvl, oidx = a["lvl_struct"], a["oar_idx"]                            # PTV level map and OAR index map (used by the structure-wise losses)
        obits = None
        if self.use_oar_bits:
            bp = self.oar_bits_dir / f"{row.id}.npz"
            if bp.exists():
                with np.load(bp) as zb:
                    obits = zb["oar_bits"].astype(np.int32, copy=False)
            else:
                # Graceful bit-exact single-label fallback if sidecar missing for a case
                obits = np.where(oidx > 0, (np.int32(1) << np.maximum(oidx.astype(np.int32) - 1, 0)), np.int32(0)).astype(np.int32)
        self._last_rot90_k = 0
        if self.phase == "train" and self.aug:
            if obits is not None:
                data, label, body, (lvl, oidx, obits) = self._augment(data, label, body, (lvl, oidx, obits))
            else:
                data, label, body, (lvl, oidx) = self._augment(data, label, body, (lvl, oidx))

        # Physical voxel spacing (dz, dy, dx) in mm from optional spacing_json sidecar (zero cache rebuild!)
        raw_pid = str(row.pid) if "pid" in self.man.columns else str(row.id).split("+")[0]
        sp = self.spacing_map.get(str(row.id), self.spacing_map.get(raw_pid, self.default_spacing))
        if self._last_rot90_k % 2 == 1:
            sp = (sp[0], sp[2], sp[1])  # 90/270-deg rotation in (Y, X) swaps dy <-> dx

        site_oh = [float(row.site) < 1.5, float(row.site) >= 1.5]
        cond = np.array([float(row.isVMAT)] + [float(s) for s in site_oh] + [float(int(row.cohort) == c) for c in range(1, 6)], np.float32)
        T = torch.from_numpy
        data_t = T(np.ascontiguousarray(data))
        sample = {
            "data": data_t, "label": T(np.ascontiguousarray(label[None])), "body": T(np.ascontiguousarray(body[None])),
            "beam_plate": data_t[5:6], "angle_plate": data_t[6:7],
            "prompt": T(prompt), "cond": T(cond), "spacing": T(np.array(sp, np.float32)),
            "ptv_lvl": T(np.ascontiguousarray(lvl)), "oar_idx": T(np.ascontiguousarray(oidx)),
            "prescrbed_dose": T(np.array([row.rx_high, row.rx_mid, row.rx_low], np.float32)),
            "id": str(row.id), "ori_img_size": T(a["ori_shape"].astype(np.int64)), "ori_isocenter": T(a["iso"].astype(np.float64)),
            "n5_crop": torch.tensor(float(row.n5_crop), dtype=torch.float32),
            "n5_full": torch.tensor(float(row.n5_full), dtype=torch.float32),
            "sum5_outside_gy": torch.tensor(
                float(row.sum5_outside_gy), dtype=torch.float32
                    ),
        }
        if obits is not None:
            sample["oar_bits"] = T(np.ascontiguousarray(obits))
        return sample


def verify_against_baseline(cfg_cached, cfg_baseline, phase="valid", n=3):
    """Compare the cached pipeline with the ORIGINAL pipeline (MONAI loader, same plans, no augmentation).
    Expected differences: CT padding (cache: air, baseline: 0) and tiny quantisation errors (int16 CT, 0.01 Gy labels, float16 beam).
    Anything else (an OAR / PTV / body / angle channel or the label differing by more than ~1e-2) means the cache disagrees with the baseline loader."""
    from . import build_dataset                                              # lazy: avoids a circular import at package import time
    dc, db = build_dataset(cfg_cached, phase), build_dataset(cfg_baseline, phase)
    name = lambda p: os.path.basename(str(p).replace("\\", "/")).replace(".npz", "")
    idx_b = {name(p): i for i, p in enumerate(db.data_list)}
    names = ["optptv", "ptv", "oar", "body", "ct", "beam", "angle", "prompt"]
    rows = []
    for i, p in enumerate(dc.data_list):
        cid = name(p)
        if cid not in idx_b:
            continue
        a, b = dc[i], db[idx_b[cid]]
        da, dbb = a["data"].numpy(), b["data"].numpy()
        for k in range(min(da.shape[0], dbb.shape[0])):
            diff = np.abs(da[k] - dbb[k])
            rows.append(dict(id=cid, channel=names[k] if k < len(names) else f"ch{k}", max_abs_diff=float(diff.max()), frac_voxels_differ=float((diff > 1e-2).mean())))
        diff = np.abs(a["label"].numpy() - b["label"].numpy())
        rows.append(dict(id=cid, channel="label", max_abs_diff=float(diff.max()), frac_voxels_differ=float((diff > 1e-2).mean())))
        if len({r["id"] for r in rows}) >= n:
            break
    return pd.DataFrame(rows)
