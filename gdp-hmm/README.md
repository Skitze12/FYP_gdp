# GDP-HMM (AAPM 2025) - experiment framework

One codebase for the baseline 3D U-Net, the organizers' MedNeXt, Swin-UNETR, cascades, our own architecture,
ablations and evaluation of the top solutions. Adding a model / loss / metric = one new file + one YAML.

```
configs/   base.yaml (epochs, lr, wd, amp, ...) | data/ | models/ | experiments/ (= base + data + model + deltas)
src/
  data/      dataset.py (baseline loader, adapted) | toolkit.py (YOU copy it) | synthetic.py (fake data)
  models/    base_u_net.py  mednext.py  swin_unetr.py  cascading3d.py  head.py  _template.py  adapters/
  losses/    l1 mse smooth_l1 weighted gradient structure composite
  metrics/   dose_score.py  plan_quality.py (stub)
  engine/    trainer.py  evaluator.py  checkpoint.py  builders.py
  utils/     registry.py  config.py  torch_utils.py
train.py  test.py  scripts/{prepare_data,collect_results}.py  scripts/run_ablation.sh  tests/
third_party/  gdp_hmm_baseline/  top_solutions/     (see third_party/README.md)
```

## 1. What you need to clone / copy / download (in this order)

```bash
# a) environment
pip install -r requirements.txt

# b) organizers' repo, pinned (it is archived upstream)
git submodule add https://github.com/RiqiangGao/GDP-HMM_AAPMChallenge third_party/gdp_hmm_baseline

# c) COPY these from it
cp third_party/gdp_hmm_baseline/toolkit.py                         src/data/toolkit.py
cp third_party/gdp_hmm_baseline/meta_files/*                       meta_files/     # meta_data.csv, PTV_DICT.json, Pat_Obj_DICT.json
#    also open config_files/*.yaml: copy num_epochs / lr / act_sig / scale_out / in_size ... into configs/

# d) MedNeXt (only for models/mednext.py) - folder `mednext/` of the baseline repo (or MIC-DKFZ/MedNeXt)
pip install -e third_party/gdp_hmm_baseline/mednext     # if it has no setup.py: pip install git+https://github.com/MIC-DKFZ/MedNeXt

# e) data (47 GB; ~100 GB free recommended): train_HaN/Lung.zip, valid_*_withdose.zip, valid_*_nodose.zip,
#    GDP-HMM_train_valid_splits.json, update_for_broken_item/ (apply those fixes after unzipping!)
huggingface-cli download zy2024/GDP-HMM_Challenge --repo-type dataset --local-dir /big/disk/gdp_hmm_raw
#    unzip every *.zip, then point the csv at your files:
python scripts/prepare_data.py --data-root /big/disk/gdp_hmm_raw

# f) later, for evaluation (3.8 GB) - see third_party/README.md
```

## 2. Smoke test (no data, CPU, seconds) - do this first

```bash
python -m pytest tests                                   # config + engine + resume-exactness tests
python train.py configs/experiments/smoke_synthetic.yaml
python test.py --run runs/smoke_synthetic --ckpt best
```

## 3. Daily use

```bash
python train.py configs/experiments/unet3d_l1.yaml                  # baseline 3D U-Net, L1
python train.py configs/experiments/unet3d_l1.yaml --resume         # continue from runs/unet3d_l1/last.pt
python train.py configs/experiments/unet3d_l1.yaml --resume path/to/last.pt
python train.py configs/experiments/unet3d_l1.yaml --opts train.lr=3e-4 model.params.base_channels=24
python train.py configs/experiments/unet3d_l1.yaml --debug          # 4 patients, 2 epochs
python test.py  --run runs/unet3d_l1 --ckpt best --split valid [--save-preds]
scripts/run_ablation.sh configs/experiments/unet3d_l1.yaml configs/experiments/abl_*.yaml
python scripts/collect_results.py                                   # one table for all runs
```

`runs/<exp>/` holds `config.yaml` (resolved), `last.pt` (model + optimizer + scheduler + scaler + epoch + RNG:
exact resume), `best.pt`, `history.jsonl`, `train.log`, `tb/`, `eval_*/{metrics.csv,summary.json}`.
`train.epochs` must stay the same across a resume (the LR schedule depends on it); use
`train.max_epochs_this_run=N` for time-limited jobs.

## 4. Adding things

* **Model**: copy `src/models/_template.py`, `@MODELS.register("name")`, `forward(batch) -> {"pred": ..., "pred_aux": ...}`,
  add `configs/models/name.yaml` and an experiment file. Constructor gets `in_channels` automatically.
* **Loss**: new file in `src/losses/`, `forward(pred, target, batch)`; use it from the YAML `loss:` list with a weight and
  optionally `key: pred_aux` to supervise any extra model output.
* **Ablation**: a 3-line experiment file with `_base_: [unet3d_l1.yaml]` plus only what changes.
* **Third-party solution**: `src/models/adapters/_template.py` (see third_party/README.md).

## 5. Things to know (honest caveats)

* The training/eval engine was written without access to a GPU or the data in my sandbox and **not executed** there
  (no torch available); the config system and registry are unit-tested. Run `pytest tests` on your machine first -
  `test_resume_matches_uninterrupted_run` checks that stop + `--resume` reproduces an uninterrupted run.
* `val/dose_score` is the challenge's masked MAE (>5 Gy, in body) computed on the network grid (96x128x144 crop),
  i.e. a close proxy. The official number maps predictions back to the original grid (see baseline `inference.py`,
  `evaluation.ipynb`). `plan_quality` is a stub until the scorecard from `evaluation.ipynb` is ported.
* `head.scale_out` / `act_sigmoid` defaults (10.0 / true) mirror the baseline mechanism; take the real values from the baseline yaml.
* Baseline data code is MIT-licensed upstream; please cite Gao et al. (data paper arXiv:2501.11803, Flexible-cm GAN CVPR 2023, MedNeXt MICCAI 2023).
