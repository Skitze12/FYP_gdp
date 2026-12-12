#!/usr/bin/env python
"""Ablation registry, runner and paired comparison for the GDP-HMM experiments (numpy / pandas / yaml only; it calls train.py and test.py).

Every ablation is baseline0 + ONE change, written as a small YAML in configs/experiments/ablations/ (`_base_: [../baseline0.yaml]`).

    python scripts/ablations.py configs                      # write the YAML files (never overwrites unless --force)
    python scripts/ablations.py list                         # registry + what has been run
    python scripts/ablations.py run --names baseline0 a10_head_init_mask --epochs 30 --seeds 0
    python scripts/ablations.py compare --baseline baseline0 --arms a10_head_init_mask a01_beam_p99

`run` is resumable (continues interrupted trainings, skips finished runs) and calls `test.py --run ... --ckpt best --split valid`, which writes
runs/<name>_s<seed>/eval_valid_best/metrics.csv (one dose score per validation plan). `compare` uses those per-plan scores: each arm is compared
with the baseline PLAN BY PLAN (paired), and the confidence interval resamples PATIENTS (plans of one patient are not independent).
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "configs" / "experiments"
ABL_DIR = EXP_DIR / "ablations"
RUNS = ROOT / "runs"
EVAL_DIR = "eval_valid_best"

# (name, group, override, what changes, why we test it (evidence from the EDA))
A = []
def add(name, group, override, what, why, compare="baseline0", base="baseline0"):
    A.append(dict(name=name, group=group, override=override, what=what, why=why, compare=compare, base=base))

# ---- A. inputs: configuration switches of the cached dataset -------------------------------------------------------------------------------
add("a01_beam_p99", "A inputs", {"data": {"beam_norm": "p99"}}, "beam_plate divided by its own 99th percentile",
    "beam scale is ~10x larger for VMAT than IMRT; beam+technique is the strongest feature group (~10 Gy in the importance test)")
add("a02_beam_neff", "A inputs", {"data": {"beam_norm": "n_eff"}}, "beam_plate divided by the number of summed beams (n_angles, halved for VMAT)",
    "same idea as a01 using metadata instead of the data; expect a result close to a01")
add("a03_ptv_scale", "A inputs", {"data": {"ptv_channel_scale": 7.2}}, "PTV channels divided by 7.2 (max prescription / 10)",
    "PTV channels reach 7 while CT lives in [-2, 2] and masks in [0, 1]")
add("a04_prompt_none", "A inputs", {"data": {"prompt_mode": "none"}}, "remove the z-periodic prompt channel (7 input channels)",
    "the prompt is 4 raw numbers tiled along z (period 4) with raw cohort ids; site / technique may be inferable from the other channels")
add("a05_prompt_nptv_true", "A inputs", {"data": {"prompt_n_ptv": "true"}}, "prompt carries the real number of PTV levels instead of a constant 3",
    "the baseline's n_ptv entry is constant, so it carries no information")
add("a06_ct_air", "A inputs", {"data": {"ct_pad": "air"}}, "CT border added by padding = air (-1000 HU) instead of 0",
    "~20% of the head-and-neck crop is padding; the baseline fills it with 0 (tissue-like), which also leaks the field of view")
add("a07_clip_1p2", "A inputs", {"data": {"clip_max_rel_rx": 1.2}}, "training labels clipped at 1.2 x prescription (validation untouched)",
    "19 of 2875 plans have maxima up to 1.7 x Rx (cohort 2); a few hot spots may distort L1 training")

# ---- B. output head: needs the updated src/models/head.py ----------------------------------------------------------------------------------
add("a08_head_init", "B head", {"head": {"init_output_mean": 0.34}}, "bias init so the initial output equals the mean target over the crop (0.34)",
    "sigmoid x 10 starts at ~5 (50 Gy) everywhere; the overfit run still predicted ~20 Gy outside the scored region after 300 steps")
add("a09_head_mask", "B head", {"head": {"mask_output": True}}, "output multiplied by the body mask",
    "61% of the crop is outside the body where the target is exactly 0")
add("a10_head_init_mask", "B head", {"head": {"mask_output": True, "init_output_mean": 0.86}}, "body mask + bias init to the in-body mean target (0.86)",
    "removes the start-up offset and the outside-body errors together; run this first, split into a08 / a09 only if it helps")
add("a11_head_scale9", "B head", {"head": {"scale_out": 9.0}}, "sigmoid scale 9 instead of 10",
    "low priority: the EDA shows the cap hardly changes saturation")

# ---- C. loss ---------------------------------------------------------------------------------------------------------------------------------
add("a12_loss_weighted", "C loss", {"loss": [{"name": "weighted_l1", "weight": 1.0, "params": {"alpha": 2.0}}]}, "L1 with 3x weight where the target is above 5 Gy",
    "the scored region is 23% of the crop; expect a small effect because ~85% of the error already lies inside it")
add("a13_loss_l1_grad", "C loss", {"loss": [{"name": "l1", "weight": 1.0}, {"name": "gradient", "weight": 1.0}]}, "L1 + 1.0 x gradient loss",
    "the gradient term is ~10x smaller than L1 for reference predictors; 1.0 is about 0.1 x the magnitude-equalising weight")

# ---- D. model (after the inputs and head are frozen) -----------------------------------------------------------------------------------------
add("b01_unet_w32", "D model", {"model": {"params": {"base_channels": 32}}}, "U-Net with 32 base channels (about 4x parameters)", "capacity")
add("b02_unet_d5", "D model", {"model": {"params": {"depth": 5}}}, "U-Net with depth 5", "larger receptive field")
add("b03_mednext_s", "D model", {"model": {"name": "mednext", "params": {"model_id": "S", "kernel_size": 3, "deep_supervision": False}},
                                  "train": {"batch_size": 1, "accum_steps": 2}},
    "MedNeXt-S (the organizers' backbone), batch 1 x accumulation 2; needs nnunet_mednext installed",
    "the official baseline architecture. Batch 2 does not fit in 20 GB, so batch 1 with accumulation keeps the effective batch at 2. Still out of memory? add --extra-opts model.params.checkpoint=true (block-wise activation checkpointing, needs the new mednext.py)")
add("b04_swin_unetr", "D model", {"model": {"name": "swin_unetr", "params": {"feature_size": 24, "img_size": [128, 128, 208], "depths": [2, 2, 2, 2],
    "num_heads": [3, 6, 12, 24], "use_checkpoint": True}}, "train": {"batch_size": 1, "accum_steps": 2}}, "Swin UNETR (needs monai), batch 1 x accumulation 2", "transformer encoder")
add("b05_cascade3d", "D model", {"model": {"name": "cascade3d", "params": {"coarse_factor": 2, "coarse_channels": 16, "coarse_depth": 3, "fine_channels": 16, "fine_depth": 4}},
    "loss": [{"name": "l1", "weight": 1.0}, {"name": "l1", "weight": 0.5, "key": "pred_coarse"}]}, "coarse-to-fine cascade with a supervised coarse stage", "global context first")

# ---- E. optimisation (after the model is chosen) -----------------------------------------------------------------------------------------------
add("h01_lr3e-4", "E optimisation", {"train": {"lr": 3.0e-4}}, "learning rate 3e-4 (baseline 1e-4)", "learning rate")
add("h02_lr3e-5", "E optimisation", {"train": {"lr": 3.0e-5}}, "learning rate 3e-5", "learning rate")
add("h03_wd1e-4", "E optimisation", {"train": {"weight_decay": 1.0e-4}}, "weight decay 1e-4 (baseline 1e-5)", "regularisation")

# ---- C. loss (config only; the losses already exist in src/losses/) ---------------------------------------------------------------------------
add("a14_loss_mse", "C loss", {"loss": [{"name": "mse", "weight": 1.0}]}, "plain L2 (MSE) instead of L1",
    "reference arm: the metric is MAE, so L1 should win; MSE chases hot spots and the mean. Magnitudes differ (errors are in dose/10 units), so the learning rate may not suit it")
add("a15_loss_smooth_l1", "C loss", {"loss": [{"name": "smooth_l1", "weight": 1.0, "params": {"beta": 0.1}}]}, "smooth L1 (beta 0.1 = 1 Gy)",
    "L1 with a quadratic zone around zero error; only matters if L1's constant gradient makes the late epochs noisy")
add("a16_loss_l1_masked", "C loss", {"loss": [{"name": "l1", "weight": 1.0, "params": {"masked": True}}]}, "L1 with the prediction multiplied by the body mask (Top1)",
    "outside the body the target is 0, so this removes the ~61% 'free' error; expect almost the same training signal as a09 (mask in the head), run it only if cheap")

# ---- A. inputs (cached.py switches) ---------------------------------------------------------------------------------------------------------
add("a17_oar_binary", "A inputs", {"data": {"oar_mode": "binary"}}, "OAR channel = 1 inside any optimised OAR, else 0",
    "the baseline writes the organ index as an intensity (HaN 1-30, lung 10-19, so the same value means different organs); Top3 merged the masks; asks whether organ identity helps")
add("a18_ct_density", "A inputs", {"data": {"ct_density": True}}, "extra channel: relative mass density computed from the CT (9 input channels)",
    "Top2 used mass density; it is a monotonic remap of the CT, so expect a small effect. The HU->density knots in cached.py are generic, not Top2's table")
add("a19_prompt_onehot", "A inputs", {"data": {"prompt_mode": "onehot"}}, "prompt = 3 constant channels [isVMAT, HaN, Lung] (no cohort id, no n_ptv)",
    "the baseline prompt is 4 raw numbers tiled along z with raw cohort ids; this keeps only technique and site and does not leak the cohort number")

# ---- B. output head (needs the new head.py + build_model passing `act`) ----------------------------------------------------------------------
add("a20_head_relu", "B head", {"head": {"act": "relu", "scale_out": 1.0, "mask_output": True, "init_output_mean": 0.86}},
    "ReLU output instead of sigmoid x10 (Top2), with the a10 init and body mask; COMPARE WITH a10_head_init_mask",
    "removes the 10x cap and the sigmoid saturation; the output starts at 0.86 so ReLU does not start dead", compare="a10_head_init_mask")

# D. normalisation layers of the plain U-Net (config only for group and batch; layer / none need patch_norm.py). Baseline0 uses instance norm.
# Compare each with baseline0 (or with the arm you adopted by then). One seed to screen, then confirm.
add("b06_norm_group", "D model", {"model": {"params": {"norm": "group"}}}, "GroupNorm (8 groups) instead of InstanceNorm",
    "what MedNeXt uses; statistics over several channels of one sample, so less per-channel noise than instance norm")
add("b07_norm_layer", "D model", {"model": {"params": {"norm": "layer"}}}, "GroupNorm with 1 group (layer norm over channels and voxels)",
    "the extreme of group norm; keeps the relative strength of the channels within a sample")
add("b08_norm_batch", "D model", {"model": {"params": {"norm": "batch"}}}, "BatchNorm (batch 2 x accumulation)",
    "expect worse: 2 volumes per batch, 60% of voxels are background, and running statistics differ between training and evaluation; kept as the reference the literature argues against")
add("b09_norm_none", "D model", {"model": {"params": {"norm": "none"}}}, "no normalisation layers (convolutions get a bias)",
    "diagnostic: tests whether per-sample normalisation removes absolute dose-level information (prescription is carried by the PTV channel values); may train slowly or unstably")


# ---- E. inputs / data options added later (need the new cached.py) ----------------------------------------------------------------------------
add("a21_ptv_dist", "A inputs", {"data": {"extra_channels": ["dist_ptv"]}}, "extra input channel: signed distance to the PTV (9 channels)",
    "the EDA found the distance to the PTV to be the strongest simple predictor of dose; the U-Net can learn it, but handing it over may speed up and sharpen the fit. "
    "Needs `python scripts/add_dist_channel.py` first")
add("a22_aug_shift", "A inputs", {"data": {"augment": {"shift": 8}}}, "training augmentation: random translation of up to 8 voxels along z, y and x",
    "the cache has no augmentation (the original loader had rotation, zoom and shifts); a translation is geometrically safe for the beam channels")
add("a23_aug_shift_noise", "A inputs", {"data": {"augment": {"shift": 8, "ct_noise": 0.02}}}, "translation plus Gaussian noise on the CT (std 0.02 = about 10 HU)",
    "tests whether the noise adds anything on top of a22; compare with a22_aug_shift", compare="a22_aug_shift")

# ---- C. loss (needs src/losses/top1_losses.py and the new cached.py, which returns the structure maps) ------------------------------------------
add("a24_loss_struct_moment", "C loss", {"loss": [{"name": "l1", "weight": 1.0}, {"name": "structure_moment", "weight": 0.1}]},
    "L1 + structure-wise dose-moment loss (weight 0.1)",
    "from the top solution's training script: for every PTV level, OAR and the body, match the mean and the mean square of the dose inside it (a DVH-like surrogate)")
add("a25_loss_top1_like", "C loss", {"loss": [{"name": "dose_weighted_l1", "weight": 1.0}, {"name": "body_l1", "weight": 1.0},
                                              {"name": "structure_moment", "weight": 0.1}, {"name": "dual_gradient", "weight": 1.0}]},
    "the top solution's full HybridDoseLoss: dose-weighted L1 + body L1 + structure moments + dual gradient",
    "ported from its train script; the gradient terms depend on the dose units, so read the printed loss parts of the first epoch. Compare with baseline0 (it changes four things at once; "
    "a24 isolates the moment term)")

# ---- D. model (needs src/models/unet3d_film.py and unet3d_sitedec.py) ---------------------------------------------------------------------------
add("b10_film", "D model", {"model": {"name": "unet3d_film"}}, "FiLM conditioning on technique and site (starts as the plain U-Net)",
    "Top6 conditioned on the site / technique with embeddings; scale and shift per channel in the bottleneck and every decoder level")
add("b11_site_decoders", "D model", {"model": {"name": "unet3d_sitedec"}}, "shared encoder, one decoder + head per site (HaN / lung)",
    "Top3 used site-specific decoders; about 1.5x the parameters of the baseline")

# ---- F. training-set size and sites ---------------------------------------------------------------------------------------------------------------
add("d01_train_frac_25", "F data", {"data": {"train_frac": 0.25}}, "25% of the training patients (per site, fixed subset)",
    "learning-curve point: is the model data-limited? the 100% point is baseline0; run the same number of epochs (fewer steps per epoch, so fewer updates in total)")
add("d02_train_frac_50", "F data", {"data": {"train_frac": 0.5}}, "50% of the training patients (per site, fixed subset)",
    "second learning-curve point")
add("d03_sites_han", "F data", {"data": {"sites": ["han"]}}, "train and validate on head-and-neck plans only",
    "joint vs per-site: compare with baseline0 on the same head-and-neck plans (compare does that automatically)")
add("d04_sites_lung", "F data", {"data": {"sites": ["lung"]}}, "train and validate on lung plans only",
    "same for lung; only the validation plans of this site are scored")

# ---- G. wider crop (needs a second cache: build_cache.py --crop 160 160 224 --out cache/c160x160x224) ---------------------------------------------
add("w01_crop160", "G crop", {"data": {"cache_dir": "cache/c160x160x224", "in_size": [160, 160, 224], "out_size": [160, 160, 224]},
                              "train": {"batch_size": 1, "accum_steps": 2}}, "crop 160x160x224 (1.7x the voxels), batch 1 x accumulation 2",
    "the 128x128x208 crop loses little dose (0.014 / 0.046 Gy floor), so this tests context, not truncation; the batch change keeps the effective batch at 2 and is part of the arm")


# ---- A. input: one OAR channel per organ (needs the new head.py, src/models/__init__.py and cached.py) -------------------------------------------
add("a26_oar_onehot", "A inputs", {"data": {"oar_mode": "onehot"}}, "one 0/1 channel per OAR index 1-30 instead of one ordinal channel (7 + 30 = 37 input channels)",
    "the top solution's input has a few dozen structure channels (its body mask is channel 38); the ordinal code treats organs as ordered intensities. Built on the GPU from oar_idx; "
    "overlapping OARs are lost in the cache (one index per voxel)")

# ---- E. optimisation / training recipe (needs the new builders.py and the patched trainer.py for the plateau and early-stopping arms) ----------------
add("h04_accum4", "E optimisation", {"train": {"accum_steps": 4}}, "gradient accumulation 4 (effective batch 8, a quarter of the optimizer steps)",
    "the top solution accumulates 4 batches; at a fixed 30 epochs this also means 4x fewer updates, so read it together with the learning rate")
add("h05_sched_plateau", "E optimisation", {"train": {"scheduler": {"name": "plateau", "factor": 0.75, "patience": 3, "threshold": 1.0e-4}}},
    "ReduceLROnPlateau (x0.75 after 3 validation epochs without improvement) instead of warm-up + cosine",
    "the top solution's schedule. At 30 epochs the plateau schedule mostly stays at the initial learning rate while cosine decays to 1e-6, so a loss here may only mean 'too few epochs'; "
    "repeat it with 100+ epochs")
add("h06_adam_no_wd", "E optimisation", {"train": {"optimizer": "adam", "weight_decay": 0.0}}, "Adam without weight decay instead of AdamW (1e-5)",
    "the top solution's optimiser")
add("h07_top1_recipe", "E optimisation", {"train": {"optimizer": "adam", "weight_decay": 0.0, "accum_steps": 4, "amp": "fp16",
                                             "scheduler": {"name": "plateau", "factor": 0.75, "patience": 3, "threshold": 1.0e-4},
                                             "early_stopping": {"patience": 10, "min_delta": 0.0}}},
    "the top solution's whole training recipe: Adam, no weight decay, accumulation 4, fp16, plateau schedule, early stopping (patience 10)",
    "changes six things at once, on purpose: it asks whether the recipe as a package beats baseline0; h04-h06 isolate the parts. Needs a GPU that supports fp16 (all do)")

# ---- H. orthogonal (Milestone 2): Leave-One-Out pruning from configs/experiments/orthogonal.yaml -----------------------------------------------
add("ortho_no_beam_p99", "H orthogonal LOO", {"data": {"beam_norm": "none"}}, "LOO from orthogonal: revert beam_norm to none",
    "verify a01_beam_p99 still contributes on top of the other 3 orthogonal winners", compare="orthogonal", base="orthogonal")
add("ortho_no_head_init_mask", "H orthogonal LOO", {"head": {"mask_output": False, "init_output_mean": None}}, "LOO from orthogonal: disable body masking and output bias init",
    "verify a10_head_init_mask still contributes on top of the other 3 orthogonal winners", compare="orthogonal", base="orthogonal")
add("ortho_no_loss_weighted", "H orthogonal LOO", {"loss": [{"name": "l1", "weight": 1.0}]}, "LOO from orthogonal: revert weighted_l1 back to plain l1",
    "verify a12_loss_weighted still contributes on top of the other 3 orthogonal winners", compare="orthogonal", base="orthogonal")
add("ortho_no_unet_d5", "H orthogonal LOO", {"model": {"params": {"depth": 4}}}, "LOO from orthogonal: revert U-Net depth from 5 back to 4",
    "verify b02_unet_d5 still contributes on top of the other 3 orthogonal winners", compare="orthogonal", base="orthogonal")

BY_NAME = {a["name"]: a for a in A}
BASELINES = ("baseline0", "orthogonal")


def cfg_path(name):
    return EXP_DIR / f"{name}.yaml" if name in BASELINES else ABL_DIR / f"{name}.yaml"


def cmd_configs(args):
    for b in BASELINES:
        if not (EXP_DIR / f"{b}.yaml").exists():
            print(f"WARNING: {EXP_DIR / f'{b}.yaml'} does not exist; ablation files inherit from it.")
    ABL_DIR.mkdir(parents=True, exist_ok=True)
    for a in A:
        p = cfg_path(a["name"])
        if p.exists() and not args.force:
            print(f"exists  {p.relative_to(ROOT)}"); continue
        body = yaml.safe_dump({"_base_": [f"../{a['base']}.yaml"], **a["override"]}, sort_keys=False, default_flow_style=None)
        p.write_text(f"# {a['name']}: {a['what']}\n# why: {a['why']}\n# compare with: {a['compare']} (identical except for this change)\n{body}")
        print(f"wrote   {p.relative_to(ROOT)}")
    print("\nGroup B (head) needs src/models/head.py + the 1-line change in build_model.")


def history(run_dir):
    p = run_dir / "history.jsonl"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_json(p, lines=True)


def is_trained(run_dir, epochs):
    if (Path(run_dir) / "early_stopped.txt").exists():            # the trainer stopped on its own (train.early_stopping)
        return True
    h = history(run_dir)
    return len(h) > 0 and int(h.epoch.max()) >= epochs


def cmd_list(args):
    rows = []
    for a in [dict(name="baseline0", group="0 baseline", what="plain baseline"),
              dict(name="orthogonal", group="0 baseline", what="stacked 4 orthogonal FYP-1 winners (beam_p99 + head_init_mask + weighted_l1 + unet_d5)")] + A:
        runs = sorted(RUNS.glob(f"{a['name']}_s*"))
        info = []
        for r in runs:
            h = history(r); best = h["val/dose_score"].min() if "val/dose_score" in h and h["val/dose_score"].notna().any() else np.nan
            info.append(f"{r.name.split('_s')[-1]}: ep{int(h.epoch.max()) if len(h) else 0}, best {best:.2f}" + (" [eval]" if (r / EVAL_DIR / "summary.json").exists() else ""))
        rows.append(dict(name=a["name"], group=a["group"], seeds_found=len(runs), status="; ".join(info) or "-", what=a["what"][:60]))
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(pd.DataFrame(rows).to_string(index=False))


def run_cmd(cmd, dry):
    print("  $", " ".join(map(str, cmd)))
    return 0 if dry else subprocess.call([str(c) for c in cmd], cwd=ROOT)


def cmd_run(args):
    failed = []
    for name in args.names:
        cfg = cfg_path(name)
        if not cfg.exists():
            print(f"!! no config for '{name}' ({cfg}); run `configs` first"); failed.append(name); continue
        for seed in args.seeds:
            exp = f"{name}_s{seed}"; rd = RUNS / exp; t0 = time.time()
            print(f"\n=== {exp} ===")
            if (rd / EVAL_DIR / "summary.json").exists() and not args.force:
                if is_trained(rd, args.epochs):
                    print("  already trained and evaluated -> skip"); continue
                h = history(rd)
                done = int(h.epoch.max()) if len(h) else 0
                print(f"  evaluated after {done} epochs, {args.epochs} requested -> continuing training from epoch {done + 1}, then evaluating again "
                      f"(the old evaluation is kept as {EVAL_DIR}_ep{done})")
                if not args.dry_run:
                    archive = rd / f"{EVAL_DIR}_ep{done}"
                    if archive.exists():
                        shutil.rmtree(archive)
                    (rd / EVAL_DIR).rename(archive)
            if not is_trained(rd, args.epochs) or args.force:
                cmd = [sys.executable, "train.py", cfg, "--exp-name", exp]
                cmd += ["--force"] if args.force else (["--resume"] if (rd / "last.pt").exists() else [])
                cmd += ["--opts", f"seed={seed}", f"train.epochs={args.epochs}", f"val.every={args.val_every}", *args.extra_opts]
                if run_cmd(cmd, args.dry_run) != 0:
                    print(f"!! training failed for {exp}"); failed.append(exp); continue
            else:
                print("  training already finished -> evaluating")
            if run_cmd([sys.executable, "test.py", "--run", rd, "--ckpt", "best", "--split", "valid"], args.dry_run) != 0:
                print(f"!! evaluation failed for {exp}"); failed.append(exp)
            print(f"  done in {(time.time() - t0) / 60:.1f} min")
    print("\nfailed:", failed or "none")


def per_plan_scores(name, runs_dir, metric):
    """-> (DataFrame id x seed of scores, list of run dirs) for runs/<name>_s*"""
    cols, dirs = {}, []
    for r in sorted(Path(runs_dir).glob(f"{name}_s*")):
        p = r / EVAL_DIR / "metrics.csv"
        if p.exists():
            cols[r.name] = pd.read_csv(p).set_index("id")[metric]; dirs.append(r)
    return (pd.DataFrame(cols) if cols else pd.DataFrame()), dirs


def patient_of(plan_id):
    return str(plan_id).split("+")[0]


def boot_ci(values_by_patient, n_boot, rng):
    v = np.asarray(values_by_patient, float)
    bs = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def load_groups(cache_dir):
    """id -> site / cohort / technique labels from the cache manifest."""
    man = pd.read_csv(Path(cache_dir) / "manifest.csv")
    g = pd.DataFrame({"id": man.id.astype(str),
                      "site": man.site.astype(float).round().astype(int).map({1: "HaN", 2: "Lung"}).fillna("?"),
                      "cohort": "cohort " + man.cohort.astype(float).round().astype(int).astype(str),
                      "technique": np.where(man.isVMAT.astype(float) > 0.5, "VMAT", "IMRT")})
    return g.set_index("id")


def excluded_ids(args):
    ex = set(args.exclude_ids or [])
    if args.hot_csv:
        hot = pd.read_csv(args.hot_csv)
        ex |= set(hot.loc[hot.ratio > args.hot_ratio, "id"].astype(str))
    return ex


def cmd_compare(args):
    rng = np.random.default_rng(0)
    ex = excluded_ids(args)
    drop = lambda df: df.drop(index=[i for i in df.index if str(i) in ex]) if len(df) else df
    base, bdirs = per_plan_scores(args.baseline, args.runs_dir, args.metric)
    if base.empty:
        sys.exit(f"no evaluated runs for baseline '{args.baseline}' under {args.runs_dir}/ (run test.py first)")
    n_before = len(base)
    base = drop(base)
    if ex:
        print(f"excluded {n_before - len(base)} plan(s) from every comparison (--exclude-ids / --hot-csv)")
    b_plan = base.mean(axis=1)
    seed_noise = float(base.mean(axis=0).std(ddof=1)) if base.shape[1] > 1 else np.nan
    b_pat = b_plan.groupby(patient_of).mean(); m, lo, hi = boot_ci(b_pat.values, args.n_boot, rng)
    print(f"baseline '{args.baseline}': {base.shape[1]} seed(s), {len(b_plan)} plans, {len(b_pat)} patients, {args.metric} = {m:.3f} [{lo:.3f}, {hi:.3f}] Gy (patient bootstrap)")
    print("seed-to-seed std of the mean score:", (f"{seed_noise:.3f} Gy from {base.shape[1]} seeds (differences smaller than this are noise" + ("; with fewer than 3 seeds this estimate is weak)" if base.shape[1] < 3 else ")"))
          if np.isfinite(seed_noise) else "unknown (run >= 2 baseline seeds, ideally 3)")
    rows, store = [], {}
    for arm in args.arms:
        sc, _ = per_plan_scores(arm, args.runs_dir, args.metric)
        sc = drop(sc)
        if sc.empty:
            rows.append(dict(arm=arm, seeds=0, verdict="no evaluated run")); continue
        a_plan = sc.mean(axis=1); common = a_plan.index.intersection(b_plan.index)
        store[arm] = (a_plan, common)
        d_pat = (a_plan[common] - b_plan[common]).groupby(patient_of).mean()
        dm, dlo, dhi = boot_ci(d_pat.values, args.n_boot, rng); am, alo, ahi = boot_ci(a_plan[common].groupby(patient_of).mean().values, args.n_boot, rng)
        noise_ok = (not np.isfinite(seed_noise)) or abs(dm) > seed_noise
        verdict = ("BETTER" if dhi < 0 else "WORSE" if dlo > 0 else "unclear") if noise_ok else "unclear (within seed noise)"
        if verdict.startswith(("BETTER", "WORSE")) and sc.shape[1] == 1 and base.shape[1] == 1:
            verdict += " (1 seed each: confirm)"
        rows.append(dict(arm=arm, seeds=sc.shape[1], plans=len(common), patients=len(d_pat), score=round(am, 3), delta_vs_baseline=round(dm, 3), ci_low=round(dlo, 3), ci_high=round(dhi, 3),
                         patients_improved=f"{100 * float((d_pat < 0).mean()):.0f}%", verdict=verdict))
    out = pd.DataFrame(rows)
    for c in ("plans", "patients"):
        if c in out: out[c] = out[c].astype("Int64")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print("\n(delta < 0 = better than the baseline; paired per plan, 95% CI over patients)\n"); print(out.to_string(index=False))
    Path(args.runs_dir).mkdir(parents=True, exist_ok=True); out.to_csv(Path(args.runs_dir) / "ablation_summary.csv", index=False)

    if args.by and store:                                   # the same paired comparison inside each site / cohort / technique
        groups = load_groups(args.cache)
        brk = []
        for arm, (a_plan, common) in store.items():
            for key in args.by:
                lab = groups[key].reindex(common)
                for val in sorted(lab.dropna().unique()):
                    ids = list(lab.index[lab == val])
                    d = (a_plan[ids] - b_plan[ids]).groupby(patient_of).mean()
                    dm, dlo, dhi = boot_ci(d.values, args.n_boot, rng)
                    sign = "better" if dhi < 0 else "worse" if dlo > 0 else "unclear"
                    brk.append(dict(arm=arm, by=key, group=val, plans=len(ids), patients=len(d), baseline=round(float(b_plan[ids].mean()), 3), score=round(float(a_plan[ids].mean()), 3),
                                    delta=round(dm, 3), ci_low=round(dlo, 3), ci_high=round(dhi, 3), sign=sign + (" (fewer than 5 patients)" if len(d) < 5 else "")))
        brk = pd.DataFrame(brk)
        print("\nBreakdown (same paired comparison inside each group; delta < 0 = better):\n"); print(brk.to_string(index=False))
        brk.to_csv(Path(args.runs_dir) / "ablation_breakdown.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("configs"); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_configs)
    p = sub.add_parser("list"); p.set_defaults(fn=cmd_list)
    p = sub.add_parser("run"); p.add_argument("--names", nargs="+", required=True); p.add_argument("--epochs", type=int, default=30); p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--val-every", type=int, default=1); p.add_argument("--extra-opts", nargs="*", default=[]); p.add_argument("--force", action="store_true"); p.add_argument("--dry-run", action="store_true"); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("compare"); p.add_argument("--baseline", default="baseline0"); p.add_argument("--arms", nargs="+", required=True); p.add_argument("--runs-dir", default=str(RUNS))
    p.add_argument("--metric", default="dose_score"); p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--by", nargs="*", default=[], choices=["site", "cohort", "technique"], help="also compare inside each group of these (needs the cache manifest)")
    p.add_argument("--cache", default="cache/c128x128x208", help="cache folder whose manifest.csv gives site / cohort / technique per plan")
    p.add_argument("--exclude-ids", nargs="*", default=[], help="plan ids left out of every comparison (e.g. the hot-spot plans)")
    p.add_argument("--hot-csv", default=None, help="reports/hot_plans.csv written by find_hot_plans.py: leave out plans with ratio above --hot-ratio")
    p.add_argument("--hot-ratio", type=float, default=1.2); p.set_defaults(fn=cmd_compare)
    args = ap.parse_args(); args.fn(args)


if __name__ == "__main__":
    main()
