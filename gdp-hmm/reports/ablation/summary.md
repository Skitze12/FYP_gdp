# Ablation study summary

- **Models:** 48 runs found, 47 trained and evaluated, 45 arms with usable scores out of 49 registered (4 not started, 1 unfinished).
- **Reference:** main reference `baseline0`; 3 reference(s) in use: `baseline0` (42 arms), `a22_aug_shift` (1 arm), `a10_head_init_mask` (1 arm).
- **Seed noise of the main reference:** 0.019 Gy; its score is 2.630 Gy.
- **Verdicts:** 8 better, 33 worse, 3 unclear.
- **Better than their reference:** **a01_beam_p99** (-0.229 Gy [-0.298, -0.171], 1 seed); **b02_unet_d5** (-0.198 Gy [-0.237, -0.162], 1 seed); **a16_loss_l1_masked** (-0.177 Gy [-0.214, -0.142], 1 seed); **a09_head_mask** (-0.177 Gy [-0.214, -0.141], 1 seed); **b01_unet_w32** (-0.174 Gy [-0.208, -0.134], 1 seed); **a10_head_init_mask** (-0.098 Gy [-0.142, -0.057], 1 seed).
- **Worse:** **b09_norm_none** (+22.686 Gy [+21.226, +24.161], 1 seed); **d01_train_frac_25** (+7.448 Gy [+6.942, +7.969], 1 seed); **h04_accum4** (+7.239 Gy [+6.745, +7.744], 1 seed); **h02_lr3e-5** (+6.030 Gy [+5.589, +6.461], 1 seed); **h07_top1_recipe** (+3.818 Gy [+3.484, +4.171], 1 seed).
- **Need confirmation (one seed each):** `a20_head_relu`. Re-run them with `--seeds 1 2` before trusting them.
- **Lowest absolute score:** `a01_beam_p99` with 2.368 Gy (plans differ between arms that use only one site, so compare scores only within a table row).
- **Not started:** `a11_head_scale9`, `a18_ct_density`, `a19_prompt_onehot`, `a21_ptv_dist`.
- **Unfinished:** `a17_oar_binary`.