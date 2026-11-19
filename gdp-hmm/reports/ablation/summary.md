# Ablation study summary

- **Models:** 29 runs found, 21 trained and evaluated, 20 arms with usable scores out of 49 registered (23 not started, 7 unfinished).
- **Reference:** main reference `baseline0`; 1 reference(s) in use: `baseline0` (19 arms).
- **Seed noise of the main reference:** 0.022 Gy; its score is 2.636 Gy.
- **Verdicts:** 5 better, 14 worse, 0 unclear.
- **Better than their reference:** **b02_unet_d5** (-0.201 Gy [-0.250, -0.163], 1 seed); **a16_loss_l1_masked** (-0.181 Gy [-0.225, -0.144], 1 seed); **b01_unet_w32** (-0.178 Gy [-0.213, -0.139], 1 seed); **b05_cascade3d** (-0.069 Gy [-0.110, -0.034], 1 seed); **a12_loss_weighted** (-0.051 Gy [-0.091, -0.009], 1 seed).
- **Worse:** **b09_norm_none** (+22.682 Gy [+21.258, +24.137], 1 seed); **d01_train_frac_25** (+7.444 Gy [+6.939, +7.963], 1 seed); **d02_train_frac_50** (+2.544 Gy [+2.337, +2.762], 1 seed); **d04_sites_lung** (+2.406 Gy [+2.156, +2.653], 1 seed); **d03_sites_han** (+2.224 Gy [+1.983, +2.523], 1 seed).
- **Lowest absolute score:** `b02_unet_d5` with 2.422 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a04_prompt_none`, `a05_prompt_nptv_true`, `a06_ct_air`, `a07_clip_1p2`, `a08_head_init`, `a09_head_mask`, `a11_head_scale9`, `h01_lr3e-4`, `h02_lr3e-5`, `h03_wd1e-4`, `a17_oar_binary`, `a18_ct_density`, `a19_prompt_onehot`, `a20_head_relu`, `a21_ptv_dist`, `a22_aug_shift`, `a23_aug_shift_noise`, `a25_loss_top1_like`, `a26_oar_onehot`, `h04_accum4` ....
- **Unfinished:** `a01_beam_p99`, `a03_ptv_scale`, `a10_head_init_mask`, `a15_loss_smooth_l1`, `b03_mednext_s`, `b04_swin_unetr`, `b11_site_decoders`.