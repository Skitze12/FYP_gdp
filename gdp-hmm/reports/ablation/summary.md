# Ablation study summary

- **Models:** 40 runs found, 37 trained and evaluated, 35 arms with usable scores out of 49 registered (12 not started, 3 unfinished).
- **Reference:** main reference `baseline0`; 1 reference(s) in use: `baseline0` (34 arms).
- **Seed noise of the main reference:** 0.019 Gy; its score is 2.630 Gy.
- **Verdicts:** 6 better, 27 worse, 1 unclear.
- **Better than their reference:** **b02_unet_d5** (-0.198 Gy [-0.236, -0.163], 1 seed); **a16_loss_l1_masked** (-0.177 Gy [-0.213, -0.143], 1 seed); **b01_unet_w32** (-0.174 Gy [-0.208, -0.135], 1 seed); **a10_head_init_mask** (-0.098 Gy [-0.137, -0.058], 1 seed); **b05_cascade3d** (-0.065 Gy [-0.102, -0.033], 1 seed); **a12_loss_weighted** (-0.047 Gy [-0.087, -0.009], 1 seed).
- **Worse:** **b09_norm_none** (+22.686 Gy [+21.196, +24.219], 1 seed); **d01_train_frac_25** (+7.448 Gy [+6.956, +7.981], 1 seed); **h04_accum4** (+7.239 Gy [+6.723, +7.754], 1 seed); **h02_lr3e-5** (+6.030 Gy [+5.600, +6.476], 1 seed); **h07_top1_recipe** (+3.818 Gy [+3.492, +4.173], 1 seed).
- **Lowest absolute score:** `b02_unet_d5` with 2.422 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a07_clip_1p2`, `a08_head_init`, `a09_head_mask`, `a11_head_scale9`, `a17_oar_binary`, `a18_ct_density`, `a19_prompt_onehot`, `a20_head_relu`, `a21_ptv_dist`, `a22_aug_shift`, `a23_aug_shift_noise`, `h05_sched_plateau`.
- **Unfinished:** `a01_beam_p99`, `b03_mednext_s`, `b04_swin_unetr`.