# ImageNet-1K 正式 eval（conda base + thop，WebDataset val）
# 用法:
#   powershell -File scripts/run_in1k_eval.ps1 -Target core      # NC-P0 五条 s42
#   powershell -File scripts/run_in1k_eval.ps1 -Target multiseed # V9a full + V9a+P1 s43/s44
#   powershell -File scripts/run_in1k_eval.ps1 -Target all
#   powershell -File scripts/run_in1k_eval.ps1 -Target core -DryRun
param(
    [ValidateSet("core", "multiseed", "all")]
    [string]$Target = "all",
    [string]$CondaEnv = "base",
    [switch]$DryRun,
    [switch]$NoSummarize
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Dataset = "imagenet1k"
$CfgDir = "configs/classify/roadmap/$Dataset"

function Get-CheckpointFromYaml {
    param([string]$YamlPath)
    foreach ($line in Get-Content $YamlPath) {
        if ($line -match '^\s*checkpoint_path:\s*(.+)\s*$') {
            return $Matches[1].Trim()
        }
    }
    return $null
}

function Get-ExperimentIdFromConfigName {
    param([string]$CfgName)
    $stem = $CfgName -replace '\.yaml$', ''
    if ($stem -match '_s\d+$') {
        return $stem
    }
    return "${stem}_s42"
}

function Read-ConfigList {
    param([string]$ListPath)
    if (-not (Test-Path $ListPath)) {
        throw "Missing list file: $ListPath"
    }
    return Get-Content $ListPath | ForEach-Object { $_.Trim() } |
        Where-Object { $_ -and -not $_.StartsWith("#") }
}

function Invoke-In1kEval {
    param(
        [string[]]$ConfigNames,
        [string]$Label
    )
    Write-Host "=== $Label ($($ConfigNames.Count) configs) ===" -ForegroundColor Magenta
    $ran = 0
    $skipped = 0
    foreach ($cfgName in $ConfigNames) {
        $cfg = "$CfgDir/$cfgName"
        if (-not (Test-Path $cfg)) {
            Write-Warning "Skip missing config: $cfg"
            $skipped++
            continue
        }
        $ckpt = Get-CheckpointFromYaml $cfg
        if (-not $ckpt) {
            Write-Warning "No checkpoint_path in $cfg"
            $skipped++
            continue
        }
        if (-not (Test-Path $ckpt)) {
            Write-Host "Skip (no ckpt): $ckpt" -ForegroundColor DarkGray
            $skipped++
            continue
        }
        $expId = Get-ExperimentIdFromConfigName $cfgName
        Write-Host "--- Eval $expId ---" -ForegroundColor Cyan
        if ($DryRun) {
            Write-Host "  conda run -n $CondaEnv python scripts/eval_classify_checkpoint.py --config $cfg --checkpoint $ckpt --experiment-id $expId --max-train-batches 0"
            $ran++
            continue
        }
        conda run -n $CondaEnv python scripts/eval_classify_checkpoint.py `
            --config $cfg `
            --checkpoint $ckpt `
            --experiment-id $expId `
            --max-train-batches 0
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Eval failed: $expId"
        } else {
            $ran++
        }
    }
    Write-Host "Done $Label : ran=$ran skipped=$skipped" -ForegroundColor Green
}

$coreList = Read-ConfigList "configs/classify/roadmap/experiments_essential_imagenet1k.txt"
$multiList = Read-ConfigList "configs/classify/roadmap/experiments_multiseed_imagenet1k.txt"

if ($Target -eq "core" -or $Target -eq "all") {
    Invoke-In1kEval -ConfigNames $coreList -Label "IN-1K core (NC-P0)"
}

if ($Target -eq "multiseed" -or $Target -eq "all") {
    Invoke-In1kEval -ConfigNames $multiList -Label "IN-1K multi-seed"
}

if (-not $DryRun -and -not $NoSummarize) {
    Write-Host "=== Summarize imagenet1k ===" -ForegroundColor Green
    conda run -n $CondaEnv python scripts/summarize_classify_experiments.py `
        --dataset imagenet1k `
        --out results/classify/paper_tables_roadmap_imagenet1k.md
}

Write-Host "ALL_DONE (Target=$Target)" -ForegroundColor Green
