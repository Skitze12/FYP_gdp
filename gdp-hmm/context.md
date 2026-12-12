# Project Context — GDP-HMM 3D Radiotherapy Dose Prediction (`gdp-hmm`)

> **Lineage:** Continuation of **`FYP_AI_Assissted_RadioTherapy_Planning`** (Phase 1: OpenKBP Head-and-Neck 3D Dose Prediction).
> **Dataset / Challenge:** AAPM 2025 **GDP-HMM Challenge** (`zy2024/GDP-HMM_Challenge`) — Multi-site (Head & Neck + Lung), Multi-technique (IMRT / VMAT), Multi-cohort 3D Radiotherapy Dose Prediction.
> **Current Phase:** Controlled Multi-Axis Ablation Study (`baseline0` + 49 registered arms across Inputs, Output Head, Losses, Models, Optimisation, Data/Sites, and Crop Size).

---

## 1. Continuity & Transition from `FYP_AI_Assissted_RadioTherapy_Planning`

In Phase 1 (`FYP_AI_Assissted_RadioTherapy_Planning`), we built a modular deep-learning framework on **OpenKBP** (Head-and-Neck only, 128³ volumes / 64³ patches, 11 input channels = CT + 10 fixed binary structure masks, `dose_norm = dose_Gy / 75.0`, `ReLU` output, `MODEL_REGISTRY` / `build_model` / `build_loss` factories, compositional YAML configs, and isolated per-run output directories).

**Why we switched to `gdp-hmm`:** We initially planned to continue with the OpenKBP dataset from `FYP_AI_Assissted_RadioTherapy_Planning`, but after discovering the **AAPM 2025 GDP-HMM Challenge** dataset (which covers multiple anatomical sites — Head & Neck + Lung — and multiple delivery techniques — IMRT + VMAT — with beam-geometry inputs and a much larger plan cohort), we shifted our study to training and ablating models on GDP-HMM instead, carrying forward the same modular experimentation methodology.

| Concept | Phase 1 (`FYP_AI_Assissted_RadioTherapy_Planning`) | Continuation (`gdp-hmm`) |
| :--- | :--- | :--- |
| **Dataset & Scope** | OpenKBP (Head & Neck only, fixed 10 structures) | GDP-HMM (Head & Neck + Lung; IMRT & VMAT; variable PTVs & OARs; 263 dev plans / 112 patients in cache: 115 train, 148 valid; 356 official valid/test untouched) |
| **Core Methodology** | Controlled ablation study: `Models × Loss Functions` with fixed base config | Controlled ablation study: `baseline0` + 49 single-change arms across 7 axes (`A inputs`, `B head`, `C loss`, `D model`, `E optimisation`, `F data`, `G crop`) |
| **Input / Output Contract** | `[B, 11, D, H, W]` → `[B, 1, D, H, W]` | `[B, 8, D, H, W]` (baseline) → `dict` with `{"pred": [B, 1, D, H, W], ...}` |
| **Dose Normalization** | `dose_norm = dose_Gy / 75.0` | `dose_norm = dose_Gy / dose_div_factor` (`dose_div_factor = 10` in `configs/data/gdp_hmm*.yaml`) |
| **Output Head** | `ReLU` (guaranteed ≥ 0) | `ModelWithHead` wrapper: `sigmoid(raw) * scale_out` (`scale_out = 10.0`, default) or `relu` / `linear`, optional `mask_output` (body mask) & `init_output_mean` |
| **Component Selection** | `MODEL_REGISTRY` + `build_model(cfg)` / `build_loss(cfg)` | Generic `Registry` (`src/utils/registry.py`): `MODELS`, `LOSSES`, `DATASETS`, `METRICS` via `@*.register("name")` |
| **Config System** | Compositional YAML (`base.yaml` + model + loss) | `_base_` inheritance (`configs/base.yaml` + `data/*.yaml` + `models/*.yaml` + `experiments/*.yaml`) + CLI `--opts key.sub=val` |
| **Training & Resume** | `outputs/<exp>/` with `weights/`, `logs/`, `evaluations/` | `runs/<exp>/` with `config.yaml`, `last.pt` (exact RNG/optimizer/scaler resume), `best.pt`, `history.jsonl`, `train.log`, `tb/`, `eval_<split>_<ckpt>/` |
| **Primary Metric** | Dose Score = MAE (Gy) within possible-dose mask | `dose_score` = MAE (Gy) inside `body > 0.5` AND `> 5 Gy` isodose (`val/dose_score` on network crop; official metric maps back to original grid) |
| **Secondary Metric** | DVH Score (PTV D99/D95/D1; OAR D0.1cc/Dmean) | `plan_quality` (stub in `src/metrics/plan_quality.py` — organizer Eclipse re-planning / `evaluation.ipynb` scorecard) |

---

## 2. Input / Output Contract & Data Pipeline

### Datasets (`src/data/`)
Registered in `DATASETS`:
- `gdp_hmm` (`src/data/dataset.py`): Raw loader adapted from the organizers' `toolkit.py` (default crop `96 × 128 × 144`, on-the-fly augmentation ~15s/plan).
- `gdp_hmm_cached` (`src/data/cached.py`): Compact preprocessed crop cache (`cache/c128x128x208/`, optional `cache/c160x160x224/`) built by `scripts/build_cache.py`. **Used by `baseline0` and all ablation arms.**
- `synthetic` (`src/data/synthetic.py`): CPU smoke-test fake data (`configs/experiments/smoke_synthetic.yaml`).

### Baseline 8-Channel Input Tensor (`batch["data"]`: `[B, 8, D, H, W]`)
Channel order (from `src/data/cached.py`):
1. `optptv` — Optimized PTV channel (`Rx / 10`, up to ~7.2)
2. `ptv` — Combined PTV prescription channel (`Rx / 10`)
3. `oar` — OAR channel (default `ordinal`: organ index intensity, HaN 1–30, Lung 10–19; ablatable to `binary` or `onehot` via `OneHotOAR` → `7 + 30 = 37` channels)
4. `body` — Binary body mask (`0` or `1`; ~61% of crop is outside body where target dose is `0`)
5. `ct` — Normalized CT HU (`down_HU=-1000`, `up_HU=1000`, `denom_norm_HU=500`, padded with `zero` in `baseline0` or `air`)
6. `beam` — Beam plate (`beam_norm`: `none` in `baseline0`, or `p99` / `n_eff`; VMAT/IMRT scale differs ~10×)
7. `angle` — Beam angle geometry
8. `prompt` — Z-periodic metadata prompt (period 4) encoding cohort/site/technique/`n_ptv` (ablatable to `none` → 7 ch, `onehot` → `[isVMAT, is_HaN, is_Lung]`, or `prompt_n_ptv: true`)

Additional optional channels/keys returned by `CachedGDPHMMDataset`:
- Extra input channels: `ct_density: true` (relative mass density from HU), `extra_channels: ["dist_ptv"]` (signed distance to PTV, clipped ±30 voxels, scaled `[-1, 1]`).
- Batch metadata & masks: `label` (`[B, 1, D, H, W]`, Gy / 10), `body`, `ptv_lvl` (uint8 PTV level per voxel), `oar_idx` (uint8 highest OAR index per voxel), `prompt`, `prescrbed_dose`, `id`, `ori_img_size`, `ori_isocenter`.

### Output Contract (`src/models/__init__.py` & `src/models/head.py`)
Every model's `forward(batch: dict) -> dict` returns at least `{"pred": Tensor[B, 1, D, H, W]}` (plus optional auxiliary outputs `pred_*`, e.g. `pred_coarse`).
`build_model(cfg, in_channels)` wraps the backbone with:
1. `OneHotOAR` (if `data.oar_mode == "onehot"`): expands `batch["oar_idx"]` on GPU.
2. `ModelWithHead`: applies output activation (`sigmoid` × `scale_out`, `relu`, or `linear`), optional `mask_output` (multiplies by `batch["body"]`), and optional `init_output_mean` (initializes output conv bias so initial prediction matches mean dose, e.g. `0.86` in-body or `0.34` crop-wide).

---

## 3. Registered Components (`src/`)

### Models (`MODELS` in `src/models/`)
| Registry Name | File | Description |
| :--- | :--- | :--- |
| `unet3d` | `base_u_net.py` | Baseline 3D U-Net (`base_channels=16`, `depth=4`, `InstanceNorm` by default; configurable `norm`: `instance`/`group`/`layer`/`batch`/`none`). |
| `mednext` | `mednext.py` | Organizers' MedNeXt backbone (`nnunet_mednext`, GroupNorm, `model_id: S`, `kernel_size: 3`). |
| `swin_unetr` | `swin_unetr.py` | MONAI Swin-UNETR 3D Transformer encoder + CNN decoder (`feature_size=24`, `use_checkpoint=True`). |
| `cascade3d` | `cascading3d.py` | Two-stage coarse-to-fine 3D U-Net cascade returning `{"pred", "pred_coarse"}` for dual supervision. |
| `unet3d_film` | `unet3d_film.py` | `unet3d` with FiLM (Feature-wise Linear Modulation) conditioning on site & technique at bottleneck and decoder levels. |
| `unet3d_sitedec` | `unet3d_sitedec.py` | Shared encoder with site-specific decoders + heads (Head & Neck vs Lung). |
| `top1_template` | `adapters/_template.py` | Adapter template for evaluating `third_party/top_solutions/` under our unified pipeline. |

### Losses (`LOSSES` in `src/losses/`)
Configured as a weighted list in `cfg.loss` (composed via `CompositeLoss` in `composite.py`), with optional `key: pred_coarse` to supervise auxiliary outputs:
- Standard voxelwise: `l1` (`l1.py`, supports `masked: true`), `mse` (`mse.py`), `smooth_l1` (`smooth_l1.py`), `weighted_l1` (`weighted.py`, upweights voxels > 5 Gy).
- Spatial / Structure: `gradient` (`gradient.py`), `structure_mean` (`structure.py`).
- Top-1 HybridDoseLoss terms (`top1_losses.py`): `dose_weighted_l1`, `body_l1`, `structure_moment` (1st & 2nd dose moments per PTV/OAR/body), `dual_gradient` (edge-weighted + flat L2 gradient matching).

### Metrics (`METRICS` in `src/metrics/`)
- `dose_score` (`dose_score.py`): Masked MAE in Gy inside `(label * div > 5.0) & (body > 0.5)`.
- `plan_quality` (`plan_quality.py`): Stub (`NotImplementedError`) pending port of `evaluation.ipynb` DVH scorecard.

### Engine & CLI (`src/engine/`, `train.py`, `test.py`)
- `Trainer` (`trainer.py`) + `builders.py` + `checkpoint.py`: AMP (`bf16`/`fp16`/`none`), gradient accumulation (`accum_steps`), grad clipping, `AdamW`/`Adam`/`SGD`, `cosine`/`poly`/`constant`/`plateau` schedulers, early stopping, exact deterministic `--resume`.
- `evaluate` (`evaluator.py`) + `test.py`: Evaluates `best.pt`/`last.pt`/`none` on `valid`/`test`, writes `metrics.csv` (per-plan scores) and `summary.json`.

---

## 4. Exploratory Data Analysis & Ablation Study Status

### Key EDA Findings (`notebooks/eda_export_v4/findings.txt`)
- **Dataset split:** 263 plans / 112 patients in cache (`valid` 148, `train` 115; `test` untouched).
- **Noise floor:** Another plan of the same patient scores **3.22 Gy** (technique-dependent dose difference).
- **Feature signal (GBM importance):** `beam_plate + technique` (10.1 Gy) > `distance to PTV` (5.0 Gy) > `position vs isocenter` (1.0 Gy) > `prescription + site` (0.8 Gy) > `body depth + CT` (0.4 Gy) > `OAR code` (0.4 Gy).
- **Crop truncation:** `96×128×144` loses 0.68 Gy (HaN) / 0.20 Gy (Lung); `128×128×208` reduces truncation floor to 0.014 / 0.046 Gy.
- **Hot-spot plans:** 19 plans exceed `1.2 × Rx` (`reports/hot_plans.csv`).

### Ablation Study (`scripts/ablations.py`, `reports/ablation/summary.md`, `leaderboard.csv`)
- **Reference (`baseline0`):** `unet3d` + `l1` + `gdp_hmm_cached` (`128×128×208`), `beam_norm: none`, `ct_pad: zero`, `sigmoid × 10`. **3-seed score: 2.630 Gy** (seed noise: 0.019 Gy).
- **Progress:** 41 runs found, 39 trained & evaluated, 37 usable arms out of 49 registered (11 not started, 2 unfinished: `b03_mednext_s`, `b04_swin_unetr`).
- **7 arms statistically BETTER than `baseline0` (95% patient-bootstrap CI excludes 0, Δ < 0):**
  1. `a01_beam_p99`: **2.368 Gy** (Δ `-0.229 Gy`, 92.1% patients improved) — per-plan p99 normalization of `beam_plate`
  2. `b02_unet_d5`: **2.422 Gy** (Δ `-0.198 Gy`, 96.8% patients improved) — U-Net depth 5
  3. `a16_loss_l1_masked`: **2.436 Gy** (Δ `-0.177 Gy`, 92.1% patients improved) — body-masked L1 loss
  4. `b01_unet_w32`: **2.446 Gy** (Δ `-0.174 Gy`, 95.2% patients improved) — U-Net base channels 32
  5. `a10_head_init_mask`: **2.512 Gy** (Δ `-0.098 Gy`, 74.6% patients improved) — body mask + bias init to 0.86
  6. `b05_cascade3d`: **2.554 Gy** (Δ `-0.065 Gy`, 73.0% patients improved) — 2-stage coarse-to-fine cascade
  7. `a12_loss_weighted`: **2.576 Gy** (Δ `-0.047 Gy`, 68.3% patients improved) — 3× weight on > 5 Gy voxels
- **Not yet started (11 arms):** `a07_clip_1p2`, `a08_head_init`, `a09_head_mask`, `a11_head_scale9`, `a17_oar_binary`, `a18_ct_density`, `a19_prompt_onehot`, `a20_head_relu`, `a21_ptv_dist`, `a22_aug_shift`, `a23_aug_shift_noise`.

---

## 5. Key Scripts & Commands

```bash
# Smoke tests
python -m pytest tests
python train.py configs/experiments/smoke_synthetic.yaml

# Train / Resume / Evaluate
python train.py configs/experiments/baseline0.yaml
python train.py configs/experiments/baseline0.yaml --resume
python test.py --run runs/baseline0 --ckpt best --split valid

# Ablation workflow
python scripts/ablations.py list
python scripts/ablations.py run --names a01_beam_p99 --epochs 30 --seeds 0
python scripts/ablations.py compare --baseline baseline0 --arms a01_beam_p99 b02_unet_d5
python scripts/collect_results.py
```
