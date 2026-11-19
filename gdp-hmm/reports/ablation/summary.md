# Ablation study summary

- **Models:** 34 runs found, 30 trained and evaluated, 29 arms with usable scores out of 49 registered (18 not started, 3 unfinished).
- **Reference:** main reference `baseline0`; 1 reference(s) in use: `baseline0` (28 arms).
- **Seed noise of the main reference:** 0.022 Gy; its score is 2.636 Gy.
- **Verdicts:** 6 better, 21 worse, 1 unclear.
- **Better than their reference:** **b02_unet_d5** (-0.201 Gy [-0.247, -0.162], 1 seed); **a16_loss_l1_masked** (-0.181 Gy [-0.222, -0.143], 1 seed); **b01_unet_w32** (-0.178 Gy [-0.213, -0.139], 1 seed); **a10_head_init_mask** (-0.102 Gy [-0.144, -0.059], 1 seed); **b05_cascade3d** (-0.069 Gy [-0.112, -0.035], 1 seed); **a12_loss_weighted** (-0.051 Gy [-0.093, -0.011], 1 seed).
- **Worse:** **b09_norm_none** (+22.682 Gy [+21.190, +24.214], 1 seed); **d01_train_frac_25** (+7.444 Gy [+6.951, +7.981], 1 seed); **d02_train_frac_50** (+2.544 Gy [+2.343, +2.769], 1 seed); **b11_site_decoders** (+2.444 Gy [+1.933, +2.974], 1 seed); **d04_sites_lung** (+2.406 Gy [+2.171, +2.667], 1 seed).
- **Lowest absolute score:** `b02_unet_d5` with 2.422 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a07_clip_1p2`, `a08_head_init`, `a09_head_mask`, `a11_head_scale9`, `h01_lr3e-4`, `h02_lr3e-5`, `h03_wd1e-4`, `a17_oar_binary`, `a18_ct_density`, `a19_prompt_onehot`, `a20_head_relu`, `a21_ptv_dist`, `a22_aug_shift`, `a23_aug_shift_noise`, `h04_accum4`, `h05_sched_plateau`, `h06_adam_no_wd`, `h07_top1_recipe`.
- **Unfinished:** `a01_beam_p99`, `b03_mednext_s`, `b04_swin_unetr`.