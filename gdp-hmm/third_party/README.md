# third_party/

Read-only reference code. Nothing in `src/` imports from here at module level; we copy what we adapt and
wrap everything else behind adapters (`src/models/adapters/`), so evaluation always goes through our
own data pipeline and metrics.

```
third_party/
├── gdp_hmm_baseline/     # organizers' repo (archived, read-only upstream) - pinned submodule
└── top_solutions/        # participants_solutions/ from HF Jungle15/GDP-HMM_baseline (Top1..Top6 + tech reports)
```

Get them:

```bash
git submodule add https://github.com/RiqiangGao/GDP-HMM_AAPMChallenge third_party/gdp_hmm_baseline
huggingface-cli download Jungle15/GDP-HMM_baseline --include "participants_solutions/*" --local-dir third_party/_dl
mv third_party/_dl/participants_solutions third_party/top_solutions && rmdir third_party/_dl   # ~3.8 GB
```

Adding a solution to the comparison: copy `src/models/adapters/_template.py`, fill in the 3 TODOs, make a
config like `configs/experiments/eval_top1_template.yaml`, run `python test.py --config ... --ckpt none`,
then `python scripts/collect_results.py`.
