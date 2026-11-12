# Running the GDP-HMM ablation study on a new machine

Commands are for Windows PowerShell, run from the project root (the folder that contains `train.py`, `src/`, `configs/`, `scripts/`).
Do the steps in order and stop at the first one that fails.

---

## 0. What must be on the new machine

| Item | Where | Notes |
|---|---|---|
| Project code | project root | `src/`, `configs/`, `scripts/`, `train.py`, `test.py` |
| The cache | `cache/c128x128x208/` | copy it (option A) or build it (option B) |
| Metadata | `meta_files/` | `meta_data_local.csv`, `PTV_DICT.json`, `Pat_Obj_DICT.json` |
| Raw data | optional | only needed for the loader check (step 9) and for rebuilding the cache |

**Option A: copy the cache from the old machine** (adjust the source path):

```powershell
robocopy "D:\old_machine\gdp-hmm\cache" ".\cache" /E /MT:8
robocopy "D:\old_machine\gdp-hmm\meta_files" ".\meta_files" /E
```
`robocopy` exit codes below 8 mean success.

**Option B: build a new cache on this machine** (needs the raw data):

```powershell
# 1. raw data (about 47 GB): download, unzip, apply the fixes in update_for_broken_item/, then write meta_files\meta_data_local.csv
huggingface-cli download zy2024/GDP-HMM_Challenge --repo-type dataset --local-dir D:\gdp_hmm_raw
python scripts\prepare_data.py --data-root D:\gdp_hmm_raw

# 2. measure first: writes 20 plans, prints MB per plan, seconds per plan and the projected total
python scripts\build_cache.py --config configs\experiments\unet3d_l1.yaml --out cache\c128x128x208 --crop 128 128 208 --measure 20

# 3. the full build (validation plans first, then train). The 20 measured plans are kept.
python scripts\build_cache.py --config configs\experiments\unet3d_l1.yaml --out cache\c128x128x208 --crop 128 128 208 --budget-gb 200 --reserve-gb 20 --workers 6
```
- If the build stops for any reason, run the same command again: plans already in the cache are skipped.
- `--budget-gb` only caps the size; with 1 TB free the whole dataset fits. Each worker thread holds one raw plan in RAM (about 0.3-0.6 GB), so 6 workers are fine with 64 GB.
- A plan that cannot be built is written to `cache\c128x128x208\failures.csv` and the build goes on.
- Keep the default `--ct-pad-hu` (air): baseline0 rewrites the padding to 0 when it loads, so one cache serves both.
- Optional, for scoring the top solutions later: add the 356 official validation plans with `--splits test` (same command otherwise).
- If the build says "cache settings differ from cache_meta.json", the folder holds a cache built with other settings: use another `--out`, or delete it.

---

## 1. Python environment

```powershell
python --version                      # 3.10, 3.11 or 3.12 is fine
python -m venv venv
.\venv\Scripts\Activate.ps1           # if blocked:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
```

## 2. PyTorch with CUDA (before anything else)

```powershell
nvidia-smi                            # shows the driver and the highest CUDA version it supports
```
Go to https://pytorch.org/get-started/locally, choose Windows / Pip / Python / a CUDA version that your driver supports, and run the command it prints.
It looks like `pip install torch --index-url https://download.pytorch.org/whl/cuXXX`.

Check that the GPU is used:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```
- `True` is required. If it prints `False` you have a CPU build or a driver problem: reinstall torch with the CUDA command.
- A capability of 8 or more (Ampere and newer) supports `bf16`, the default in `configs/base.yaml`. Below 8, add `train.amp=fp16` to every run (see step 11).

## 3. The other packages

```powershell
pip install -r requirements.txt
python -c "import src.data, src.models, src.losses, src.engine.trainer; print('imports OK')"
```
If an import fails with `ModuleNotFoundError: No module named 'X'`, run `pip install X` and add `X` to `requirements.txt`.
Optional, only for the MedNeXt arm (`b03_mednext_s`):

```powershell
pip install -e third_party\gdp_hmm_baseline\mednext
```

## 4. Put the updated files in place

| File | Destination |
|---|---|
| `ablations.py` | `scripts\ablations.py` |
| `cached.py` | `src\data\cached.py` |
| `head.py` | `src\models\head.py` |
| `baseline0.yaml` | `configs\experiments\baseline0.yaml` |
| `find_hot_plans.py` | `scripts\find_hot_plans.py` |
| `add_dist_channel.py` | `scripts\add_dist_channel.py` |
| `unet3d_film.py` | `src\models\unet3d_film.py` (new; registers itself) |
| `unet3d_sitedec.py` | `src\models\unet3d_sitedec.py` (new; registers itself) |
| `top1_losses.py` | `src\losses\top1_losses.py` (new; registers itself). If you already copied the earlier `moment.py` into `src\losses\`, delete it: it is no longer used |
| `models_init.py` | `src\models\__init__.py` (replaces it: the new `build_model` passes the head options and builds the one-hot OAR input) |
| `builders.py` | `src\engine\builders.py` (replaces it: adds the plateau scheduler) |
| `patch_norm.py` | project root, run once (below) |
| `patch_trainer.py` | project root, run once (below) |

```powershell
python patch_norm.py src\models\base_u_net.py
python patch_trainer.py src\engine\trainer.py
```
Both patch scripts stop without writing if your copy differs from the version they expect. `patch_trainer.py` adds the plateau scheduler step (once per validation epoch) and
early stopping (`train.early_stopping: {patience: N}`); a run that stops early writes `early_stopped.txt`, and `ablations.py` treats it as finished.
Without the new `__init__.py` the head arms (`a08` to `a10`, `a20`) silently run as the plain baseline, and `a26_oar_onehot` fails with a channel-count error.

## 5. Smoke test

Put `smoke_test.py` into `scripts\`, then:

```powershell
python scripts\smoke_test.py --quick     # about 1-2 minutes: environment, configs, cache, data, every model / head / norm / loss arm, 3 GPU steps
python scripts\smoke_test.py             # adds an end-to-end run on 4 plans: train.py, --resume, test.py, ablations.py run / skip / compare
```
Each line is PASS, WARN, FAIL or SKIP. A check is skipped when an earlier one it needs failed, so fix the **first** FAIL first and run it again.
The test runs are deleted afterwards (use `--keep` to look at them). The GPU line prints your seconds per step and an epoch-time estimate.
Run the smoke test again after steps 6 to 8 below are done, and any time you change `cached.py`, `head.py` or the model code.

The older no-data tests are still available: `python -m pytest tests` and `python train.py configs\experiments\smoke_synthetic.yaml`.

## 6. Check the baseline settings

```powershell
python -c "from src.utils.config import load_config as L; c=L('configs/experiments/baseline0.yaml'); print(dict(c.data)); print(c.train.amp, c.train.epochs, c.train.batch_size, dict(c.head))"
```
You should see `beam_norm: none`, `ct_pad: zero`, `prompt_mode: tiled`, `clip_max_rel_rx: None`, `in_size: [128, 128, 208]`, and a `head` with `act_sigmoid: True`, `scale_out: 10.0`.

## 7. Check the cache

```powershell
python -c "import pandas as pd, os; m=pd.read_csv('cache/c128x128x208/manifest.csv'); print(m.groupby('split').size()); print('failures.csv exists:', os.path.exists('cache/c128x128x208/failures.csv'))"
```
You want 148 `valid` plans and the full `train` set. If `failures.csv` exists, open it.

## 8. Check the datasets produce the right channels

```powershell
python -c "from src.utils.config import load_config as L; from src.data import build_dataset; c=L('configs/experiments/baseline0.yaml'); d=build_dataset(c,'valid'); x=d[0]; print(x['data'].shape, x['label'].shape, x['id'])"
```
Expected shape for the baseline: `(8, 128, 128, 208)`.

## 9. (Optional) Compare the cache with the original loader

Only if the raw data is on this machine. Use the `verify_against_baseline` cell from the earlier notebook with `cfg_c.data.ct_pad = "zero"`. Every channel except `beam` and `label` should be 0.0000.

## 10. Timing test (2 minutes)

```powershell
python train.py configs\experiments\baseline0.yaml --exp-name timing --opts data.debug_n=40 train.epochs=1 train.limit_batches=10
```
Read two things from the log: seconds per step, and whether the GPU ran out of memory.
Estimated epoch time = (number of train plans / 2) x seconds per step. Out of memory: add `train.batch_size=1 train.accum_steps=2` to the run commands.

## 10b. Where does the time go? (2-3 minutes, do this before the long runs)

If an epoch takes much longer than you expected, find out whether the data loader or the GPU is the limit:

```powershell
python scripts\profile_speed.py
```
It times the loader alone, then the GPU alone on one batch kept in GPU memory (as configured, with cuDNN autotuning, with `channels_last_3d`, and in fp32), shows which operators take the time, then runs the real loader and real training steps together for 40 batches (how long the GPU waits for data), and prints a verdict with the expected cost of an epoch and of a 12 / 30 epoch run. Compare that with the epoch time in a real run's log.

Optional speed switches, off by default (they change nothing until you set them). Apply the patch once, then pass the options if the profile shows a gain:

```powershell
python patch_speed.py src\engine\trainer.py
# in run_study.ps1 / run_study_priority.ps1:   $Extra = @("--extra-opts", "train.cudnn_benchmark=true", "train.channels_last_3d=true")
```
Notes: Task Manager's default "3D" graph does not show CUDA work; switch a graph to "Cuda" (or run `nvidia-smi -l 1` in a second window and read GPU-Util) to see the real load. Keep the cache on the SSD, and exclude the project and cache folders from Windows Defender real-time scanning if the profile says DATA-BOUND.
If one run is too slow for the full queue, use `run_study_priority.ps1` (12 epochs, 19 runs) and confirm the winners afterwards.

## 11. Generate and inspect the ablation configs

```powershell
python scripts\ablations.py configs
python scripts\ablations.py list
python scripts\find_hot_plans.py --cache cache\c128x128x208 --ratio 1.2
```
`configs` writes 49 YAML files into `configs\experiments\ablations\`. `find_hot_plans.py` takes a few minutes and prints plans with a hot spot above 1.2 x prescription.

Two of the added arms need something prepared first (the queue in `run_study.ps1` skips them with a message until it exists):

```powershell
# a21_ptv_dist: the signed distance to the PTV, one small file per plan (the script prints its speed)
python scripts\add_dist_channel.py --cache cache\c128x128x208 --workers 4

# w01_crop160: a second, wider cache (about 1.7x the size of the first; same build command, other crop and folder)
python scripts\build_cache.py --config configs\experiments\unet3d_l1.yaml --out cache\c160x160x224 --crop 160 160 224 --budget-gb 300 --reserve-gb 20 --workers 6
```

Dry run first. It prints the commands and trains nothing:

```powershell
python scripts\ablations.py run --names baseline0 a10_head_init_mask --epochs 30 --seeds 0 --dry-run
```

Useful extras, passed to every training run:
- Older GPU without bf16: `--extra-opts train.amp=fp16`
- More loader processes (you have 64 GB RAM): `--extra-opts data.num_workers=8`
- Out of GPU memory: `--extra-opts train.batch_size=1 train.accum_steps=2`

## 12. Keep the machine awake

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0
```
Run the study in one PowerShell window and do not close it. If it stops, run the same command again: finished runs are skipped and interrupted ones resume.

## 13. Run, in this order

**All stages in one go:** put `run_study.ps1` in the project root and run `.\run_study.ps1`. It queues the stages below. If it stops for any reason, run it again: finished runs are skipped and an interrupted run continues from its last finished epoch. Keep `$E` and `$Extra` at the top of the file unchanged between starts.

Or run the stages by hand:

```powershell
# 1. the baseline with 3 seeds (you need the seed noise before you can judge any difference)
python scripts\ablations.py run --names baseline0 --epochs 30 --seeds 0 1 2

# 2. the first test: output bias init + body mask
python scripts\ablations.py run --names a10_head_init_mask --epochs 30 --seeds 0

# 3. inputs
python scripts\ablations.py run --names a01_beam_p99 a04_prompt_none a06_ct_air a07_clip_1p2 --epochs 30 --seeds 0

# 4. the rest, after looking at the results (steps below)
python scripts\ablations.py run --names a17_oar_binary a19_prompt_onehot a14_loss_mse a12_loss_weighted --epochs 30 --seeds 0
```
Keep `--epochs` the same for the whole study and when resuming: the learning-rate schedule depends on it.
Run the norm arms (`b06` to `b09`) and the model and optimisation arms only after the inputs and the head are settled.

## 14. Read the results

```powershell
python scripts\ablations.py list
python scripts\ablations.py compare --baseline baseline0 --arms a10_head_init_mask a01_beam_p99 a04_prompt_none a06_ct_air a07_clip_1p2
python scripts\ablations.py compare --baseline a10_head_init_mask --arms a20_head_relu
python scripts\ablations.py compare --baseline a22_aug_shift --arms a23_aug_shift_noise
```
Add `--by site technique cohort` to see the same paired comparison inside each group (saved as `runs\ablation_breakdown.csv`). An arm that helps head-and-neck and hurts lung looks "unclear" overall, and this is where you see it.
Add `--hot-csv reports\hot_plans.csv` (from `find_hot_plans.py`) to leave the hot-spot plans out of every comparison, or `--exclude-ids id1 id2`.
For the per-site arms (`d03_sites_han`, `d04_sites_lung`) compare with `baseline0` as usual: only the plans both have scored are compared, which are that site's validation plans.
For the learning-curve arms (`d01`, `d02`) list `baseline0 d02_train_frac_50 d01_train_frac_25` and read the score against the training-set size: a steep curve means more data would help.
- A delta below 0 means better than the baseline.
- The verdict is BETTER or WORSE only if the 95 % interval (resampling patients) excludes 0 and the difference is larger than the seed-to-seed noise.
- A result from one seed is marked "confirm": rerun the arm with `--seeds 1 2`.
- The table is also saved as `runs\ablation_summary.csv`.
- Compare on the dose score, never on the training loss: the body mask changes the loss scale.

## 14b. After the screening: combine, confirm, test

The 30-epoch single-seed runs only screen. Then:

1. **Confirm the candidates:** re-run every arm that came out BETTER with two more seeds, e.g. `python scripts\ablations.py run --names a10_head_init_mask a22_aug_shift --epochs 30 --seeds 1 2`, and compare again. About one false "BETTER" in twenty is expected by chance.
2. **Stack the winners** into one config. Create `configs\experiments\ablations\baseline1.yaml`, for example:
   ```yaml
   _base_: [../baseline0.yaml]
   head: {init_output_mean: 0.86, mask_output: true}      # whatever won
   data: {beam_norm: p99}
   ```
   `python scripts\ablations.py run --names baseline1 --epochs 30 --seeds 0 1 2`, then `compare --baseline baseline0 --arms baseline1 --by site technique`.
3. **Remove one at a time:** copy `baseline1.yaml` to `baseline1_minus_X.yaml` with one winner taken out, run it, and `compare --baseline baseline1 --arms baseline1_minus_X`. This shows which winners still matter together.
4. **Long run:** a finished run is skipped, so give the long run its own file: `baseline1_long.yaml` with `_base_: [baseline1.yaml]`, then `python scripts\ablations.py run --names baseline1_long --epochs 100 --seeds 0 1` (the plateau and early-stopping arms are meant for this length). Do the same for `baseline0` as `baseline0_long`.
5. **Final test, once:** the validation plans chose the checkpoints and the winners, so report the final numbers on the held-out `test` split. Cache it first:
   ```powershell
   python scripts\build_cache.py --config configs\experiments\unet3d_l1.yaml --out cache\c128x128x208 --crop 128 128 208 --splits test --budget-gb 200 --reserve-gb 20 --workers 6
   python test.py --run runs\baseline1_long_s0 --ckpt best --split test
   ```
   Do not tune anything on it.

## 14c. Results notebook

`ablation_analysis.ipynb` (put it in `notebooks\`) shows everything `list` and `compare` print, as tables and plots: model inventory and progress, training curves, a forest plot of every arm against the baseline with the seed-noise band, breakdowns by site / technique / cohort, per-plan distributions, the learning curve, cost against accuracy, and (with saved predictions) dose maps, DVHs and error against distance to the PTV. It only reads files, so re-run it whenever new runs finish.

```powershell
jupyter notebook notebooks\ablation_analysis.ipynb
```
Settings are in the second cell (`BASELINE`, `CACHE`, hot-plan exclusion). Figures and tables are saved to `reports\ablation\`. For the dose-map sections export predictions first, into their own folder so the study metrics are not overwritten (the commands are in the notebook).

## 15. Freeze the setup

```powershell
pip freeze > requirements.lock.txt
git init                              # if the project is not a repository yet
git add -A
git commit -m "ablation study setup"
```
Keep `configs\experiments\baseline0.yaml` unchanged from now on; any change gets a new file.

---

## If something goes wrong

| Message or symptom | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` | CPU-only torch: reinstall with the CUDA command from pytorch.org |
| `ModuleNotFoundError: No module named 'X'` | `pip install X`, then add it to `requirements.txt` |
| CUDA out of memory | `--extra-opts train.batch_size=1 train.accum_steps=2` |
| `cfg.data.in_size/out_size ... must equal the cache crop` | `in_size` and `out_size` in the data config must equal the cache crop `[128, 128, 208]` |
| `no cached plans for split ...` | the cache is missing that split: check step 7 |
| The head arms give the same score as the baseline | `src\models\__init__.py` was not replaced (step 4) |
| Training is slow but the GPU is idle | the loader is the bottleneck: raise `data.num_workers` |
| The run stopped | run the same `ablations.py run` command again |
