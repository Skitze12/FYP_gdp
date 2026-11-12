# Ablation study summary

- **Models:** 16 runs found, 9 trained and evaluated, 8 arms with usable scores out of 49 registered (36 not started, 6 unfinished).
- **Reference:** main reference `baseline0`; 1 reference(s) in use: `baseline0` (7 arms).
- **Seed noise of the main reference:** 0.022 Gy; its score is 2.636 Gy.
- **Verdicts:** 5 better, 2 worse, 0 unclear.
- **Better than their reference:** **b02_unet_d5** (-0.201 Gy [-0.247, -0.161], 1 seed); **a16_loss_l1_masked** (-0.181 Gy [-0.223, -0.143], 1 seed); **b01_unet_w32** (-0.178 Gy [-0.212, -0.138], 1 seed); **b05_cascade3d** (-0.069 Gy [-0.112, -0.034], 1 seed); **a12_loss_weighted** (-0.051 Gy [-0.092, -0.009], 1 seed).
- **Worse:** **a14_loss_mse** (+0.274 Gy [+0.228, +0.319], 1 seed); **a13_loss_l1_grad** (+0.258 Gy [+0.204, +0.311], 1 seed).
- **Lowest absolute score:** `b02_unet_d5` with 2.422 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a02_beam_neff`, `a03_ptv_scale`, `a04_prompt_none`, `a05_prompt_nptv_true`, `a06_ct_air`, `a07_clip_1p2`, `a08_head_init`, `a09_head_mask`, `a11_head_scale9`, `b04_swin_unetr`, `h01_lr3e-4`, `h02_lr3e-5`, `h03_wd1e-4`, `a17_oar_binary`, `a18_ct_density`, `a19_prompt_onehot`, `a20_head_relu`, `b07_norm_layer`, `b08_norm_batch`, `b09_norm_none` ....
- **Unfinished:** `a01_beam_p99`, `a10_head_init_mask`, `a15_loss_smooth_l1`, `a24_loss_struct_moment`, `b03_mednext_s`, `b06_norm_group`.