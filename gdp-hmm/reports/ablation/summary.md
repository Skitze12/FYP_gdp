# Ablation study summary

- **Models:** 47 runs found, 44 trained and evaluated, 42 arms with usable scores out of 49 registered (5 not started, 2 unfinished).
- **Reference:** main reference `baseline0`; 3 reference(s) in use: `baseline0` (39 arms), `a22_aug_shift` (1 arm), `a10_head_init_mask` (1 arm).
- **Seed noise of the main reference:** 0.019 Gy; its score is 2.630 Gy.
- **Verdicts:** 7 better, 32 worse, 2 unclear.
- **Better than their reference:** **a01_beam_p99** (-0.229 Gy [-0.298, -0.171], 1 seed); **b02_unet_d5** (-0.198 Gy [-0.238, -0.165], 1 seed); **a16_loss_l1_masked** (-0.177 Gy [-0.214, -0.143], 1 seed); **b01_unet_w32** (-0.174 Gy [-0.208, -0.134], 1 seed); **a10_head_init_mask** (-0.098 Gy [-0.140, -0.059], 1 seed); **b05_cascade3d** (-0.065 Gy [-0.101, -0.033], 1 seed).
- **Worse:** **b09_norm_none** (+22.686 Gy [+21.215, +24.215], 1 seed); **d01_train_frac_25** (+7.448 Gy [+6.931, +7.966], 1 seed); **h04_accum4** (+7.239 Gy [+6.760, +7.750], 1 seed); **h02_lr3e-5** (+6.030 Gy [+5.585, +6.474], 1 seed); **h07_top1_recipe** (+3.818 Gy [+3.493, +4.151], 1 seed).
- **Need confirmation (one seed each):** `a20_head_relu`. Re-run them with `--seeds 1 2` before trusting them.
- **Lowest absolute score:** `a01_beam_p99` with 2.368 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a11_head_scale9`, `a17_oar_binary`, `a18_ct_density`, `a19_prompt_onehot`, `a21_ptv_dist`.
- **Unfinished:** `b03_mednext_s`, `b04_swin_unetr`.