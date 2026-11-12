#!/usr/bin/env python
"""Build a compact, space-bounded cache of preprocessed GDP-HMM plans (numpy / pandas / scipy only: no torch, no MONAI).

Why: the raw pipeline (zlib-compressed .npz with ~45 masks + MONAI transforms) costs ~2 s per plan without and ~15 s with augmentation.
The cache stores, per plan, only what the network needs, cropped around the isocenter exactly like the project loader (crop at the isocenter,
symmetric zero/air padding), in compact dtypes:

    ct          int16   HU clipped to [down_HU, up_HU], padded with --ct-pad-hu (default -1000 = air; the baseline pads with 0 = tissue)
    label_cgy   uint16  dose (D97-normalised Gy) x body x 100        (0.01 Gy resolution)
    body        uint8
    oar_idx     uint8   index of the highest-index optimised OAR on each voxel (the baseline's single OAR channel is a function of this)
    lvl_opt     uint8   PTV level rank on each voxel (1 = lowest Rx ... K = highest) for the 'opt' masks      } channel value = rx_table[level] / dose_div
    lvl_struct  uint8   same for the 'struct' masks (PTV_High uses its opt mask, like the baseline)            }
    beam        float16 raw beam_plate (normalisation is chosen at load time)
    angle       float16 angle plate
    + scalars: iso, ori_shape, rx_table, n_angles, isVMAT, site, cohort, beam_p99, norm_scale, n5_crop, n5_full, sum5_outside_gy ...

Space control: plans are written patient by patient in a cohort-balanced random order (all valid patients first, then train), so ANY prefix of the
cache is a representative subset. `--budget-gb` stops the build; re-running resumes (existing plans are skipped).

Examples (run from the project root):
    python scripts/build_cache.py --out cache/c128x128x208 --crop 128 128 208 --measure 20      # size / speed measurement, writes 20 plans
    python scripts/build_cache.py --out cache/c128x128x208 --crop 128 128 208 --budget-gb 14 --workers 2
"""
import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config import load_config  # noqa: E402  (torch-free)

VERSION = 1
# copied from src/data/dataset.py (kept here so the builder does not import torch / MONAI)
HAN_OAR_LIST = ['Cochlea_L', 'Cochlea_R', 'Eyes', 'Lens_L', 'Lens_R', 'OpticNerve_L', 'OpticNerve_R', 'Chiasm', 'LacrimalGlands', 'BrachialPlexus', 'Brain', 'BrainStem_03', 'Esophagus', 'Lips', 'Lungs', 'Trachea', 'Posterior_Neck', 'Shoulders', 'Larynx-PTV', 'Mandible-PTV', 'OCavity-PTV', 'ParotidCon-PTV', 'ParotidIps-PTV', 'Parotids-PTV', 'PharConst-PTV', 'Submand-PTV', 'SubmandL-PTV', 'SubmandR-PTV', 'Thyroid-PTV', 'SpinalCord_05']
HAN_OAR_DICT = {n: i + 1 for i, n in enumerate(HAN_OAR_LIST)}
LUNG_OAR_LIST = ["PTV_Ring.3-2", "Total Lung-GTV", "SpinalCord", "Heart", "LAD", "Esophagus", "BrachialPlexus", "GreatVessels", "Trachea", "Body_Ring0-3"]
LUNG_OAR_DICT = {n: i + 10 for i, n in enumerate(LUNG_OAR_LIST)}


# ----------------------------------------------------------------------------- helpers
def cid_of(path):
    return Path(str(path).replace("\\", "/")).name.replace(".npz", "")


def pids(cid):
    raw = cid.split("+")[0]
    return raw, (f"{raw:0>3}" if len(str(raw)) < 3 else raw)


def site_name(site):
    return "HaN" if float(site) < 1.5 else "Lung"


def load_npz_case(path):
    with np.load(path, allow_pickle=True) as z:
        return z["arr_0"].item()


def crop_bounds(shape, center, size):
    lo = [max(int(round(float(c))) - s // 2, 0) for c, s in zip(center, size)]
    hi = [min(l + s, n) for l, s, n in zip(lo, size, shape)]
    return lo, hi


def crop_pad(arr, center, size, fill=0):
    """Same geometry as the project loader (MONAI SpatialCropd(roi_center) + SpatialPadd symmetric) and as src.utils.postprocess.cropped2ori."""
    arr = np.asarray(arr)
    lo, hi = crop_bounds(arr.shape, center, size)
    out = arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    pad = [((s - out.shape[i]) // 2, (s - out.shape[i]) - (s - out.shape[i]) // 2) for i, s in enumerate(size)]
    return np.pad(out, pad, mode="constant", constant_values=fill) if any(p != (0, 0) for p in pad) else out


def make_angle_plate_3d(d, shape, iso):
    plate3d = np.zeros(shape, np.float32)
    z0, z1 = max(0, int(iso[0]) - 5), min(shape[0], int(iso[0]) + 5)
    ap = d.get("angle_plate")
    ap = np.ones(shape[1:], np.float32) if ap is None else np.asarray(ap, np.float32)
    if ap.shape != tuple(shape[1:]):
        from scipy import ndimage
        ap = ndimage.zoom(ap, (shape[1] / ap.shape[0], shape[2] / ap.shape[1]), order=0)
        fixed = np.zeros(shape[1:], np.float32); h, w = min(ap.shape[0], shape[1]), min(ap.shape[1], shape[2]); fixed[:h, :w] = ap[:h, :w]; ap = fixed
    if z1 > z0:
        plate3d[z0:z1] = ap[None]
    return plate3d


def ptv_entries(PTV, pid_pad):
    out = []
    for l in ("PTV_High", "PTV_Mid", "PTV_Low"):
        e = PTV.get(pid_pad, {}).get(l)
        if e:
            out.append((l, e["OPTName"], e.get("StructName", e["OPTName"]), float(e["PDose"])))
    return out


def dose_in_gy(d, high_opt, pdose):
    raw = d["dose"].astype(np.float32) * float(d.get("dose_scale", 1.0))
    scale = pdose / (float(np.percentile(raw[d[high_opt].astype(bool)], 3)) + 1e-5)   # D97 of PTV_High == prescription (baseline rule)
    return raw * scale, scale


# ----------------------------------------------------------------------------- one plan
def build_plan(path, row, ctx):
    d = load_npz_case(path)
    cid = cid_of(path); raw_pid, pid = pids(cid)
    ents = ptv_entries(ctx["PTV"], pid)
    high = next((e for e in ents if e[0] == "PTV_High"), None)
    if high is None:
        raise KeyError("no PTV_High entry in PTV_DICT")
    if high[1] not in d:
        raise KeyError(f"PTV_High mask '{high[1]}' missing in the npz")
    size = tuple(ctx["crop"]); shape = d["img"].shape; iso = np.asarray(d["isocenter"], float)
    dose_gy, nscale = dose_in_gy(d, high[1], high[3])
    body_full = d["Body"] > 0.5
    crop = lambda a, fill=0: crop_pad(a, iso, size, fill)

    body = crop(body_full.astype(np.uint8))
    ct = np.rint(np.clip(crop(d["img"], ctx["ct_pad_hu"]), ctx["down_hu"], ctx["up_hu"])).astype(np.int16)
    label_cgy = np.clip(np.rint(crop(dose_gy) * body * 100.0), 0, 65535).astype(np.uint16)

    site = float(row.site); oar_dict = HAN_OAR_DICT if site_name(site) == "HaN" else LUNG_OAR_DICT
    need = ctx["OBJ"].get(raw_pid, list(oar_dict))
    oar_idx = np.zeros(size, np.uint8)
    for name, idx in oar_dict.items():
        if name in need and name in d:
            m = crop(d[name]) > 0.5
            oar_idx = np.where(m, np.maximum(oar_idx, idx), oar_idx).astype(np.uint8)

    ents_sorted = sorted(ents, key=lambda e: e[3])                     # ascending Rx -> level code 1..K
    code_of = {e[0]: k + 1 for k, e in enumerate(ents_sorted)}
    rx_table = np.zeros(4, np.float32)
    for e in ents_sorted:
        rx_table[code_of[e[0]]] = e[3]
    lvl_opt = np.zeros(size, np.uint8); lvl_struct = np.zeros(size, np.uint8)
    for lvl, opt, struct, rx in ents:
        c = code_of[lvl]
        if opt in d:
            lvl_opt = np.maximum(lvl_opt, ((crop(d[opt]) > 0.5) * c).astype(np.uint8))
        nm2 = opt if lvl == "PTV_High" else struct
        if nm2 in d:
            lvl_struct = np.maximum(lvl_struct, ((crop(d[nm2]) > 0.5) * c).astype(np.uint8))

    beam = crop(d["beam_plate"]).astype(np.float16)
    nz = beam[beam > 0].astype(np.float32)
    angle = crop(make_angle_plate_3d(d, shape, iso)).astype(np.float16)

    lo, hi = crop_bounds(shape, iso, size)
    m5 = (dose_gy > 5) & body_full
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    m5_in = m5[sl]
    sum_in = float(dose_gy[sl][m5_in].sum()); sum_all = float(dose_gy[m5].sum())
    rx = {e[0]: e[3] for e in ents}
    scalars = dict(
        id=cid, pid=raw_pid, split=str(row.dev_split), site=site, cohort=int(row.cohort),
        isVMAT=int(bool(d.get("isVMAT", 0))), n_angles=int(len(d["angle_list"])) if "angle_list" in d else 0, n_levels=len(ents),
        rx_high=rx.get("PTV_High", 0.0), rx_mid=rx.get("PTV_Mid", 0.0), rx_low=rx.get("PTV_Low", 0.0), norm_scale=float(nscale),
        beam_p99=float(np.percentile(nz, 99)) if nz.size else 1.0, n5_crop=int(m5_in.sum()), n5_full=int(m5.sum()), sum5_outside_gy=sum_all - sum_in)
    arrays = dict(ct=ct, label_cgy=label_cgy, body=body, oar_idx=oar_idx, lvl_opt=lvl_opt, lvl_struct=lvl_struct, beam=beam, angle=angle,
                  rx_table=rx_table, iso=iso.astype(np.float64), ori_shape=np.asarray(shape, np.int64))
    return arrays, scalars


def write_plan(out_dir, arrays, scalars):
    rel = f"plans/{scalars['id']}.npz"; path = out_dir / rel; tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return rel, path.stat().st_size


# ----------------------------------------------------------------------------- ordering / bookkeeping
def interleave(groups):
    out = []
    while any(groups):
        for g in groups:
            if g:
                out.append(g.pop())
    return out


def order_patients(g, rng):
    groups = [[str(p) for p in rng.permutation(sorted(gg.pid.unique()))] for _, gg in g.groupby(["site", "cohort"])]
    return interleave(groups)                                         # round-robin over (site, cohort): every prefix is balanced


def plan_order(meta, splits, valid_frac, seed):
    rng = np.random.default_rng(seed); parts = []
    for split in splits:
        g = meta[meta.dev_split == split]
        if g.empty:
            continue
        pats = order_patients(g, rng)
        if split == "valid":
            pats = pats[: int(np.ceil(valid_frac * len(pats)))]
        for p in pats:
            parts.append(g[g.pid == p])
    return pd.concat(parts).reset_index(drop=True) if parts else meta.iloc[0:0]


def human(n):
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments/unet3d_l1.yaml", help="project config (csv path, dose_div_factor, HU window, exclude_ids)")
    ap.add_argument("--out", required=True, help="cache directory (created)")
    ap.add_argument("--crop", type=int, nargs=3, default=None, help="crop size z x y; default = cfg.data.in_size")
    ap.add_argument("--budget-gb", type=float, default=14.0, help="stop when the cache reaches this size")
    ap.add_argument("--reserve-gb", type=float, default=3.0, help="never leave less than this much free disk")
    ap.add_argument("--workers", type=int, default=2, help="threads (each holds one raw plan in RAM: ~0.3-0.6 GB)")
    ap.add_argument("--chunk", type=int, default=4, help="patients per chunk (budget is checked between chunks)")
    ap.add_argument("--splits", nargs="+", default=["valid", "train"], help="order matters: valid first so a small budget still gives a validation set")
    ap.add_argument("--valid-frac", type=float, default=1.0, help="fraction of validation PATIENTS to cache")
    ap.add_argument("--ct-pad-hu", type=float, default=-1000.0, help="CT value outside the scanned volume (-1000 = air; baseline: 0 = tissue)")
    ap.add_argument("--measure", type=int, default=0, help="write K plans, report MB/plan and projected totals, then exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default=None); ap.add_argument("--ptv-dict", default=None); ap.add_argument("--obj-dict", default=None)
    ap.add_argument("--force", action="store_true", help="allow a cache whose settings differ from the existing cache_meta.json")
    args = ap.parse_args()

    cfg = load_config(str(ROOT / args.config) if not Path(args.config).exists() else args.config)
    d = cfg.data
    res = lambda p: str(p if Path(p).exists() else ROOT / p)
    csv_path = res(args.csv or d.csv_root); ptv_path = res(args.ptv_dict or d.scale_dose_dict); obj_path = res(args.obj_dict or d.pat_obj_dict)
    crop = tuple(args.crop or d.in_size)
    with open(ptv_path) as f: PTV = json.load(f)
    with open(obj_path) as f: OBJ = json.load(f)
    ctx = dict(PTV=PTV, OBJ=OBJ, crop=crop, ct_pad_hu=args.ct_pad_hu, down_hu=float(d.down_HU), up_hu=float(d.up_HU))

    out = Path(args.out); (out / "plans").mkdir(parents=True, exist_ok=True)
    cm = dict(version=VERSION, crop=list(crop), dose_div=float(d.dose_div_factor), down_hu=float(d.down_HU), up_hu=float(d.up_HU), denom_hu=float(d.denom_norm_HU),
              ct_pad_hu=args.ct_pad_hu, source_csv=csv_path)
    meta_path = out / "cache_meta.json"
    if meta_path.exists():
        old = json.load(open(meta_path))
        diff = {k: (old.get(k), cm[k]) for k in ("version", "crop", "dose_div", "down_hu", "up_hu", "denom_hu", "ct_pad_hu") if old.get(k) != cm[k]}
        if diff and not args.force:
            sys.exit(f"cache settings differ from {meta_path}: {diff}. Use another --out or --force.")
    json.dump(cm, open(meta_path, "w"), indent=1)

    meta = pd.read_csv(csv_path)
    meta["cid"] = meta.npz_path.map(cid_of)
    meta["pid"] = meta.cid.map(lambda c: pids(c)[0])
    bad = set(d.get("exclude_ids", []) or [])
    meta = meta[~meta.cid.isin(bad)]
    order = plan_order(meta, args.splits, args.valid_frac, args.seed)
    print(f"{len(order)} plans in the build order ({order.pid.nunique()} patients); crop {crop}; excluded ids: {sorted(bad)}")

    man_path = out / "manifest.csv"; fail_path = out / "failures.csv"
    man = pd.read_csv(man_path) if man_path.exists() else pd.DataFrame()
    done = set(man.id) if len(man) else set()
    done = {i for i in done if (out / "plans" / f"{i}.npz").exists()}
    used = int(sum((out / "plans" / f"{i}.npz").stat().st_size for i in done))
    free = shutil.disk_usage(out).free
    budget = min(args.budget_gb * 1e9, max(free + used - args.reserve_gb * 1e9, 0))
    print(f"already cached: {len(done)} plans ({human(used)}); disk free {human(free)}; effective budget {human(budget)} (budget-gb {args.budget_gb}, reserve {args.reserve_gb} GB)")

    todo = order[~order.cid.isin(done)]
    if args.measure:
        todo = todo.head(max(args.measure - len(done), 0))
    patients = list(dict.fromkeys(todo.pid)); t_start = time.time(); n_new = 0
    for c0 in range(0, len(patients), args.chunk):
        if used >= budget and not args.measure:
            print(f"budget reached ({human(used)}); stopping. Re-run with a larger --budget-gb to continue."); break
        chunk = todo[todo.pid.isin(patients[c0:c0 + args.chunk])]
        rows = [r for _, r in chunk.iterrows()]

        def job(r):
            t0 = time.time()
            try:
                arrays, sc = build_plan(r.npz_path, r, ctx)
                rel, nbytes = write_plan(out, arrays, sc)
                sc.update(relpath=rel, bytes=nbytes, build_s=round(time.time() - t0, 2))
                return sc, None
            except Exception as e:                                                  # recorded, not fatal
                return None, dict(id=r.cid, error=repr(e)[:300])

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r, (sc, err) in zip(rows, ex.map(job, rows)):
                if err:
                    pd.DataFrame([err]).to_csv(fail_path, mode="a", header=not fail_path.exists(), index=False); print(f"  FAILED {err['id']}: {err['error'][:120]}"); continue
                pd.DataFrame([sc]).to_csv(man_path, mode="a", header=not man_path.exists(), index=False)
                used += sc["bytes"]; n_new += 1
                print(f"  [{n_new}] {sc['id']:>34s} {site_name(sc['site']):4s} {sc['split']:5s} {human(sc['bytes']):>9s} {sc['build_s']:5.1f}s | total {human(used)}")

    man = pd.read_csv(man_path) if man_path.exists() else pd.DataFrame()
    if len(man):
        man["site_name"] = man.site.map(site_name)
        print("\n=== cache summary ===")
        print(man.groupby(["split", "site_name"]).agg(plans=("id", "size"), patients=("pid", "nunique"), mb_per_plan=("bytes", lambda b: b.mean() / 1e6), build_s=("build_s", "mean")).round(2))
        n_all = len(order); mean_b = man.bytes.mean()
        print(f"total {human(man.bytes.sum())} for {len(man)} plans; mean {mean_b / 1e6:.2f} MB/plan; {man.build_s.mean():.1f} s/plan per thread")
        print(f"projection: all {n_all} plans in the build order ~ {human(mean_b * n_all)}; remaining not cached: {n_all - len(man)}")
        print(f"elapsed this run: {time.time() - t_start:.0f}s for {n_new} new plans")
    if fail_path.exists():
        print(f"failures recorded in {fail_path}")


if __name__ == "__main__":
    main()
