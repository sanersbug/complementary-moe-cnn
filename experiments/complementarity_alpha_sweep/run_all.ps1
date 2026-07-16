#Requires -Version 5.1
<#
.SYNOPSIS
  Train (if needed) + run V9 Main+αΔ complementarity sweep — eval-only branch.

  Does NOT modify train.py or moe_block training paths.
  Uses conda base by default.

.EXAMPLE
  powershell -File experiments/complementarity_alpha_sweep/run_all.ps1
  powershell -File experiments/complementarity_alpha_sweep/run_all.ps1 -SkipTrain
#>
param(
    [string]$CondaEnv = "base",
    [switch]$SkipTrain,
    [switch]$SkipPlot
)

$ErrorActionPreference = "Stop"
$Root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $Root

function Invoke-CondaPython {
    param([string[]]$PythonArgs)
    & conda run -n $CondaEnv python @PythonArgs
    if ($LASTEXITCODE -ne 0) { throw "python failed: $PythonArgs" }
}

function Ensure-Checkpoint {
    param(
        [string]$Config,
        [string]$Checkpoint
    )
    if (Test-Path $Checkpoint) {
        Write-Host "[ok] checkpoint exists: $Checkpoint"
        return
    }
    if ($SkipTrain) {
        throw "Missing checkpoint (SkipTrain): $Checkpoint"
    }
    Write-Host "[train] $Config -> $Checkpoint"
    Invoke-CondaPython @("train.py", "--config", $Config)
}

$jobs = @(
    @{
        Name = "v9a_cifar100"
        Config = "configs/classify/roadmap/cifar100/p5_v9a_main_delta_spatial.yaml"
        Checkpoint = "checkpoints/classify/roadmap/cifar100/p5_v9a_main_delta_spatial.pt"
        DenseConfig = "configs/classify/roadmap/cifar100/p0_dense_convnext.yaml"
        DenseCheckpoint = "checkpoints/classify/roadmap/cifar100/p0_dense_convnext.pt"
    },
    @{
        Name = "v9a_imagenet100"
        Config = "configs/classify/roadmap/imagenet100/p5_v9a_main_delta_spatial.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p5_v9a_main_delta_spatial.pt"
        DenseConfig = "configs/classify/roadmap/imagenet100/p0_dense_convnext.yaml"
        DenseCheckpoint = "checkpoints/classify/roadmap/imagenet100/p0_dense_convnext.pt"
    },
    @{
        Name = "v9a_shallow_imagenet100"
        Config = "configs/classify/roadmap/imagenet100/p5_v9a_shallow_dense.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p5_v9a_shallow_dense.pt"
        DenseConfig = "configs/classify/roadmap/imagenet100/p0_dense_convnext.yaml"
        DenseCheckpoint = "checkpoints/classify/roadmap/imagenet100/p0_dense_convnext.pt"
    }
)

Write-Host "=== Phase 1: ensure checkpoints (train if missing) ==="
foreach ($j in $jobs) {
    Ensure-Checkpoint -Config $j.Config -Checkpoint $j.Checkpoint
    Ensure-Checkpoint -Config $j.DenseConfig -Checkpoint $j.DenseCheckpoint
}

Write-Host "`n=== Phase 2: α sweep (fixed: Main + α·Δ) ==="
foreach ($j in $jobs) {
    Write-Host "`n--- $($j.Name) ---"
    Invoke-CondaPython @(
        "experiments/complementarity_alpha_sweep/run_alpha_sweep.py",
        "--config", $j.Config,
        "--checkpoint", $j.Checkpoint,
        "--dense-config", $j.DenseConfig,
        "--dense-checkpoint", $j.DenseCheckpoint,
        "--run-name", $j.Name,
        "--alphas=0,0.25,0.5,0.75,1,learned"
    )
}

Write-Host "`n=== Phase 3: optional gated mode (Main + α·(g·Δ)) on main runs ==="
foreach ($j in @($jobs[0], $jobs[1])) {
    Invoke-CondaPython @(
        "experiments/complementarity_alpha_sweep/run_alpha_sweep.py",
        "--config", $j.Config,
        "--checkpoint", $j.Checkpoint,
        "--dense-config", $j.DenseConfig,
        "--dense-checkpoint", $j.DenseCheckpoint,
        "--run-name", "$($j.Name)_gated",
        "--mode", "gated",
        "--alphas=0,0.25,0.5,0.75,1,learned"
    )
}

Write-Host "`n=== Phase 4: summarize ==="
$sumArgs = @("experiments/complementarity_alpha_sweep/summarize_all.py")
if (-not $SkipPlot) { $sumArgs += "--plot" }
Invoke-CondaPython @sumArgs

Write-Host "`nDone. See results/analysis/v9_alpha_sweep/"
