# Ablation study summary

- **Models:** 51 runs found, 50 trained and evaluated, 48 arms with usable scores out of 49 registered (1 not started, 1 unfinished).
- **Reference:** main reference `baseline0`; 3 reference(s) in use: `baseline0` (45 arms), `a22_aug_shift` (1 arm), `a10_head_init_mask` (1 arm).
- **Seed noise of the main reference:** 0.019 Gy; its score is 2.630 Gy.
- **Verdicts:** 9 better, 37 worse, 1 unclear.
- **Better than their reference:** **a10_head_init_mask** (-0.238 Gy [-0.282, -0.199], 1 seed); **a01_beam_p99** (-0.229 Gy [-0.298, -0.171], 1 seed); **a12_loss_weighted** (-0.222 Gy [-0.252, -0.193], 1 seed); **b02_unet_d5** (-0.198 Gy [-0.238, -0.163], 1 seed); **a16_loss_l1_masked** (-0.177 Gy [-0.213, -0.143], 1 seed); **a09_head_mask** (-0.177 Gy [-0.214, -0.141], 1 seed).
- **Worse:** **b09_norm_none** (+22.686 Gy [+21.236, +24.101], 1 seed); **d01_train_frac_25** (+7.448 Gy [+6.963, +7.955], 1 seed); **h04_accum4** (+7.239 Gy [+6.733, +7.754], 1 seed); **h02_lr3e-5** (+6.030 Gy [+5.603, +6.482], 1 seed); **h07_top1_recipe** (+3.818 Gy [+3.492, +4.158], 1 seed).
- **Need confirmation (one seed each):** `a20_head_relu`. Re-run them with `--seeds 1 2` before trusting them.
- **Lowest absolute score:** `a01_beam_p99` with 2.368 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a19_prompt_onehot`.
- **Unfinished:** `b04_swin_unetr`.