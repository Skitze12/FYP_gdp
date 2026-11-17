# Ablation study summary

- **Models:** 21 runs found, 15 trained and evaluated, 14 arms with usable scores out of 49 registered (31 not started, 5 unfinished).
- **Reference:** main reference `baseline0`; 1 reference(s) in use: `baseline0` (13 arms).
- **Seed noise of the main reference:** 0.022 Gy; its score is 2.636 Gy.
- **Verdicts:** 5 better, 8 worse, 0 unclear.
- **Better than their reference:** **b02_unet_d5** (-0.201 Gy [-0.245, -0.162], 1 seed); **a16_loss_l1_masked** (-0.181 Gy [-0.221, -0.143], 1 seed); **b01_unet_w32** (-0.178 Gy [-0.212, -0.140], 1 seed); **b05_cascade3d** (-0.069 Gy [-0.112, -0.035], 1 seed); **a12_loss_weighted** (-0.051 Gy [-0.093, -0.008], 1 seed).
- **Worse:** **d01_train_frac_25** (+7.444 Gy [+6.911, +7.957], 1 seed); **d02_train_frac_50** (+2.544 Gy [+2.339, +2.759], 1 seed); **d04_sites_lung** (+2.406 Gy [+2.163, +2.663], 1 seed); **d03_sites_han** (+2.224 Gy [+1.985, +2.543], 1 seed); **a24_loss_struct_moment** (+0.476 Gy [+0.406, +0.542], 1 seed).
- **Lowest absolute score:** `b02_unet_d5` with 2.422 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a02_beam_neff`, `a03_ptv_scale`, `a04_prompt_none`, `a05_prompt_nptv_true`, `a06_ct_air`, `a07_clip_1p2`, `a08_head_init`, `a09_head_mask`, `a11_head_scale9`, `b04_swin_unetr`, `h01_lr3e-4`, `h02_lr3e-5`, `h03_wd1e-4`, `a17_oar_binary`, `a18_ct_density`, `a19_prompt_onehot`, `a20_head_relu`, `b07_norm_layer`, `b08_norm_batch`, `b09_norm_none` ....
- **Unfinished:** `a01_beam_p99`, `a10_head_init_mask`, `a15_loss_smooth_l1`, `b03_mednext_s`, `b06_norm_group`.