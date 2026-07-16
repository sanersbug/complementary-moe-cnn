# Reproduction guide

Maps paper experiments to configs and scripts in this repository.

## CIFAR-100 (roadmap + shared-base ablation)

```bash
# Train (example: V9a full)
python train.py --config configs/classify/roadmap/cifar100/p5_v9a_main_delta_spatial.yaml

# Eval checkpoint
python scripts/eval_classify_checkpoint.py \
  --config configs/classify/roadmap/cifar100/p5_v9a_main_delta_spatial.yaml \
  --checkpoint checkpoints/classify/roadmap/cifar100/p5_v9a_main_delta_spatial.pt
```

Shared-base ablation configs: `configs/classify/ablations/cifar100/`.  
Shipped metrics: `results/classify/cifar100/ablation_*_s42.json`, roadmap `p0_*.json`, `p5_*.json`.

## ImageNet-100 (4-seed multiseed)

```powershell
powershell -File scripts/run_in100_multiseed_eval.ps1
```

Configs: `configs/classify/roadmap/imagenet100/`, list `experiments_multiseed_imagenet100.txt`.  
Summary: `results/classify/imagenet100_multiseed_v9_eval.md`.

## ImageNet-1K (4-GPU matched protocol)

1. Prepare WebDataset: see [`imagenet1k_webdataset.md`](imagenet1k_webdataset.md).
2. Train from `configs/classify/roadmap/imagenet1k/`.
3. Eval:

```powershell
powershell -File scripts/run_in1k_eval.ps1 -Target core      # seed-42 core five
powershell -File scripts/run_in1k_eval.ps1 -Target multiseed # V9a+P1 s43/s44
```

Details: [`in1k_eval.md`](in1k_eval.md). Summary: `results/classify/imagenet1k_multiseed_v9_eval.md`.

## Latency appendix

```bash
python scripts/benchmark_classify_latency.py \
  --config configs/classify/roadmap/imagenet100/p0_dense_convnext.yaml \
  --checkpoint checkpoints/classify/roadmap/imagenet100/p0_dense_convnext_new.pt \
  --batch-sizes 1,32 \
  --out results/classify/latency/p0_dense_convnext.json
python scripts/summarize_latency_benchmarks.py --latency-dir results/classify/latency --out results/classify/latency/latency_summary.md
```

Reference numbers: `results/classify/latency/*.json`.

## α-sweep figure

```powershell
cd experiments/complementarity_alpha_sweep
powershell -File run_all.ps1
```

## Routing specialization figure

```bash
python scripts/analyze_v9_class_conditional_routing.py  # see script --help
python scripts/plot_routing_specialization_figure.py
```

## CondConv-PW reviewer baseline

Config: `configs/classify/reviewer/imagenet100/dense_condconv_pw.yaml` (and CIFAR counterpart).

Checkpoints are **not** bundled; train locally or compare against shipped JSON summaries under `results/classify/`.
