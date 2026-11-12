# Runs the ablation study in stages, one after the other.
#
#   .\run_study.ps1
#
# You can stop it at any time (Ctrl+C, closed window, crash, power cut) and start it again with the same command:
#   - runs that are finished AND evaluated are skipped,
#   - a run that stopped in the middle continues from its last finished epoch (last.pt is written after every epoch),
#   - a run whose training finished but whose evaluation did not is only evaluated.
# At most the epoch that was running when it stopped is lost.
#
# Keep $E and $Extra identical between starts (the learning-rate schedule depends on the epoch count).
# To skip a stage, put a # in front of its line. Look at the results between stages:
#   python scripts\ablations.py list
#   python scripts\ablations.py compare --baseline baseline0 --arms a10_head_init_mask a01_beam_p99 --by site technique

$E = 30                                   # epochs per run
$Extra = @()                              # e.g. @("--extra-opts", "data.num_workers=8")  or  @("--extra-opts", "train.amp=fp16")

function Run-Stage {
    param([string[]]$Names, [int[]]$Seeds = @(0))
    Write-Host "`n##### $($Names -join ' ')  (seeds $($Seeds -join ','))" -ForegroundColor Cyan
    python scripts\ablations.py run --names $Names --epochs $E --seeds $Seeds @Extra
}

function Have-Path {
    param([string]$Path, [string]$Hint)
    if (Test-Path $Path) { return $true }
    Write-Host "`nSKIPPED: $Path does not exist yet. $Hint" -ForegroundColor Yellow
    return $false
}

python scripts\ablations.py configs        # writes the YAML files that do not exist yet

# Stage 1: the baseline with 3 seeds (the seed noise is needed to judge every later difference) and the output-head fix
Run-Stage -Names @("baseline0") -Seeds @(0, 1, 2)
Run-Stage -Names @("a10_head_init_mask")

# Stage 2: inputs
Run-Stage -Names @("a01_beam_p99", "a02_beam_neff", "a03_ptv_scale", "a04_prompt_none", "a05_prompt_nptv_true",
                   "a06_ct_air", "a07_clip_1p2", "a17_oar_binary", "a26_oar_onehot", "a18_ct_density", "a19_prompt_onehot")

# Stage 3: output head and loss
Run-Stage -Names @("a08_head_init", "a09_head_mask", "a11_head_scale9", "a20_head_relu",
                   "a12_loss_weighted", "a13_loss_l1_grad", "a14_loss_mse", "a15_loss_smooth_l1", "a16_loss_l1_masked",
                   "a24_loss_struct_moment", "a25_loss_top1_like")

# Stage 4: normalisation layers and a wider / deeper U-Net (best run after stages 2 and 3 have been looked at)
Run-Stage -Names @("b06_norm_group", "b07_norm_layer", "b08_norm_batch", "b09_norm_none", "b01_unet_w32", "b02_unet_d5")

# Stage 5: augmentation, PTV distance channel, technique / site conditioning
Run-Stage -Names @("a22_aug_shift", "a23_aug_shift_noise", "b10_film", "b11_site_decoders")
if (Have-Path "cache\c128x128x208\dist" "Run: python scripts\add_dist_channel.py --cache cache\c128x128x208") {
    Run-Stage -Names @("a21_ptv_dist")
}

# Stage 6: how much does the amount of training data matter, and joint vs per-site training (100% / joint = baseline0)
Run-Stage -Names @("d01_train_frac_25", "d02_train_frac_50", "d03_sites_han", "d04_sites_lung")

# Stage 7: optimiser settings
Run-Stage -Names @("h01_lr3e-4", "h02_lr3e-5", "h03_wd1e-4", "h04_accum4", "h06_adam_no_wd")
# h05 (plateau schedule) and h07 (the whole top-solution recipe) are meant for long runs: at 30 epochs the plateau schedule barely reduces the learning rate.
# They are queued here at $E epochs for completeness; repeat them with e.g. --epochs 100 (see the README) before drawing conclusions.
Run-Stage -Names @("h05_sched_plateau", "h07_top1_recipe")

# Stage 8: wider crop (needs the second cache)
if (Have-Path "cache\c160x160x224\manifest.csv" "Build it: python scripts\build_cache.py --config configs\experiments\unet3d_l1.yaml --out cache\c160x160x224 --crop 160 160 224 --budget-gb 300 --reserve-gb 20 --workers 6") {
    Run-Stage -Names @("w01_crop160")
}

# Not queued on purpose: b03_mednext_s, b04_swin_unetr, b05_cascade3d (need extra packages / are much slower).
# After the screening: re-run the winners with seeds 1 and 2 and with more epochs, e.g. --epochs 100 (see the README).

Write-Host "`nAll queued stages are done or skipped. Compare with:  python scripts\ablations.py compare --baseline baseline0 --arms <names> --by site technique" -ForegroundColor Green
