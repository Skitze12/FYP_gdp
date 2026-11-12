# A shorter queue for a slower GPU: 12 epochs per run and the arms most likely to matter (19 runs instead of 49).
#
#   .\run_study_priority.ps1
#
# Same rules as run_study.ps1: stop it whenever you like and start it again with the same command; finished runs are skipped and
# an interrupted run continues from its last finished epoch. Keep $E and $Extra unchanged between starts.
#
# 12 epochs only SCREENS. Re-run the winners with seeds 1 and 2 and with more epochs afterwards (README step 14b).
# Rough cost: one run is 12 x (epoch time). At 2.2 s per batch an epoch is about 50 minutes, so one run is about 10 hours.

$E = 12
$Extra = @()              # after README step 10b, e.g.  @("--extra-opts", "train.cudnn_benchmark=true", "train.channels_last_3d=true")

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

python scripts\ablations.py configs

# Stage 1: the baseline with 3 seeds (the seed noise decides what counts as a real difference)
Run-Stage -Names @("baseline0") -Seeds @(0, 1, 2)

# Stage 2: the changes with the best evidence behind them (output head, inputs)
Run-Stage -Names @("a10_head_init_mask", "a20_head_relu", "a01_beam_p99", "a04_prompt_none", "a06_ct_air", "a07_clip_1p2",
                   "a17_oar_binary", "a26_oar_onehot", "a22_aug_shift")
if (Have-Path "cache\c128x128x208\dist" "Run: python scripts\add_dist_channel.py --cache cache\c128x128x208") {
    Run-Stage -Names @("a21_ptv_dist")
}

# Stage 3: loss, norm and conditioning
Run-Stage -Names @("a12_loss_weighted", "a14_loss_mse", "a24_loss_struct_moment", "a25_loss_top1_like", "b06_norm_group", "b10_film")

Write-Host "`nDone or skipped. Next: python scripts\ablations.py compare --baseline baseline0 --arms <names> --by site technique" -ForegroundColor Green
