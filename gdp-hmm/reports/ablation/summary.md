# Ablation study summary

- **Models:** 41 runs found, 39 trained and evaluated, 37 arms with usable scores out of 49 registered (11 not started, 2 unfinished).
- **Reference:** main reference `baseline0`; 1 reference(s) in use: `baseline0` (36 arms).
- **Seed noise of the main reference:** 0.019 Gy; its score is 2.630 Gy.
- **Verdicts:** 7 better, 28 worse, 1 unclear.
- **Better than their reference:** **a01_beam_p99** (-0.229 Gy [-0.298, -0.171], 1 seed); **b02_unet_d5** (-0.198 Gy [-0.237, -0.163], 1 seed); **a16_loss_l1_masked** (-0.177 Gy [-0.211, -0.144], 1 seed); **b01_unet_w32** (-0.174 Gy [-0.209, -0.137], 1 seed); **a10_head_init_mask** (-0.098 Gy [-0.140, -0.059], 1 seed); **b05_cascade3d** (-0.065 Gy [-0.103, -0.033], 1 seed).
- **Worse:** **b09_norm_none** (+22.686 Gy [+21.233, +24.212], 1 seed); **d01_train_frac_25** (+7.448 Gy [+6.946, +8.002], 1 seed); **h04_accum4** (+7.239 Gy [+6.732, +7.754], 1 seed); **h02_lr3e-5** (+6.030 Gy [+5.597, +6.503], 1 seed); **h07_top1_recipe** (+3.818 Gy [+3.490, +4.154], 1 seed).
- **Lowest absolute score:** `a01_beam_p99` with 2.368 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a07_clip_1p2`, `a08_head_init`, `a09_head_mask`, `a11_head_scale9`, `a17_oar_binary`, `a18_ct_density`, `a19_prompt_onehot`, `a20_head_relu`, `a21_ptv_dist`, `a22_aug_shift`, `a23_aug_shift_noise`.
- **Unfinished:** `b03_mednext_s`, `b04_swin_unetr`.