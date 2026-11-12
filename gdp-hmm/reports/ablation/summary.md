# Ablation study summary

- **Models:** 11 runs found, 5 trained and evaluated, 4 arms with usable scores out of 49 registered (41 not started, 5 unfinished).
- **Reference:** main reference `baseline0`; 1 reference(s) in use: `baseline0` (3 arms).
- **Seed noise of the main reference:** 0.022 Gy; its score is 2.636 Gy.
- **Verdicts:** 3 better, 0 worse, 0 unclear.
- **Better than their reference:** **b02_unet_d5** (-0.201 Gy [-0.247, -0.163], 1 seed); **b01_unet_w32** (-0.178 Gy [-0.213, -0.140], 1 seed); **b05_cascade3d** (-0.069 Gy [-0.111, -0.034], 1 seed).
- **Lowest absolute score:** `b02_unet_d5` with 2.422 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a02_beam_neff`, `a03_ptv_scale`, `a04_prompt_none`, `a05_prompt_nptv_true`, `a06_ct_air`, `a07_clip_1p2`, `a08_head_init`, `a09_head_mask`, `a11_head_scale9`, `a13_loss_l1_grad`, `b04_swin_unetr`, `h01_lr3e-4`, `h02_lr3e-5`, `h03_wd1e-4`, `a14_loss_mse`, `a15_loss_smooth_l1`, `a16_loss_l1_masked`, `a17_oar_binary`, `a18_ct_density`, `a19_prompt_onehot` ....
- **Unfinished:** `a01_beam_p99`, `a10_head_init_mask`, `a12_loss_weighted`, `b03_mednext_s`, `b06_norm_group`.