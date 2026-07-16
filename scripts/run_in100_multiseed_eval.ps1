# IN-100 multi-seed 正式 eval（conda base + thop）
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$evals = @(
    # Dense s43–45（s42 已有）
    @{
        Config = "configs/classify/roadmap/imagenet100/p0_dense_convnext_s43.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p0_dense_convnext_s43.pt"
        ExpId = "p0_dense_convnext_s43"
    },
    @{
        Config = "configs/classify/roadmap/imagenet100/p0_dense_convnext_s44.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p0_dense_convnext_s44.pt"
        ExpId = "p0_dense_convnext_s44"
    },
    @{
        Config = "configs/classify/roadmap/imagenet100/p0_dense_convnext_s45.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p0_dense_convnext_s45.pt"
        ExpId = "p0_dense_convnext_s45"
    },
    # V9a+P1 s43–45
    @{
        Config = "configs/classify/roadmap/imagenet100/p5_v9a_shallow_dense_s43.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p5_v9a_shallow_dense_s43.pt"
        ExpId = "p5_v9a_shallow_dense_s43"
    },
    @{
        Config = "configs/classify/roadmap/imagenet100/p5_v9a_shallow_dense_s44.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p5_v9a_shallow_dense_s44.pt"
        ExpId = "p5_v9a_shallow_dense_s44"
    },
    @{
        Config = "configs/classify/roadmap/imagenet100/p5_v9a_shallow_dense_s45.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p5_v9a_shallow_dense_s45.pt"
        ExpId = "p5_v9a_shallow_dense_s45"
    },
    # V9b full s43–45
    @{
        Config = "configs/classify/roadmap/imagenet100/p5_v9b_main_delta_narrow_s43.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p5_v9b_main_delta_narrow_s43.pt"
        ExpId = "p5_v9b_main_delta_narrow_s43"
    },
    @{
        Config = "configs/classify/roadmap/imagenet100/p5_v9b_main_delta_narrow_s44.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p5_v9b_main_delta_narrow_s44.pt"
        ExpId = "p5_v9b_main_delta_narrow_s44"
    },
    @{
        Config = "configs/classify/roadmap/imagenet100/p5_v9b_main_delta_narrow_s45.yaml"
        Checkpoint = "checkpoints/classify/roadmap/imagenet100/p5_v9b_main_delta_narrow_s45.pt"
        ExpId = "p5_v9b_main_delta_narrow_s45"
    }
)

foreach ($item in $evals) {
    Write-Host "=== Eval $($item.ExpId) ===" -ForegroundColor Cyan
    conda run -n base python scripts/eval_classify_checkpoint.py `
        --config $item.Config `
        --checkpoint $item.Checkpoint `
        --experiment-id $item.ExpId `
        --max-train-batches 0
}

Write-Host "=== Summarize ===" -ForegroundColor Green
conda run -n base python scripts/summarize_classify_experiments.py `
    --dataset imagenet100 `
    --out results/classify/paper_tables_roadmap_imagenet100.md

Write-Host "ALL_DONE" -ForegroundColor Green
