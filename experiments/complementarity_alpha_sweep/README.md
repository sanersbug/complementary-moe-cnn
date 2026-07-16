# V9 Main+αΔ Complementarity Sweep

**Branch**: `experiment/alpha-sweep-complementarity`  
**Purpose**: Prove Δ **supplements** Dense (α=0 ≈ Dense; gain in (0,1)), not **replaces** it.

Does **not** modify `train.py`, `moe_block.py` training paths, or existing eval scripts.

## Formula (eval-only override)

| Mode | Forward |
|------|---------|
| `fixed` (default) | `Output = Main + α·Δ` |
| `gated` | `Output = Main + α·(g·Δ)` |
| `learned` | trained hard gate `Main + g·Δ` |

## Quick run (checkpoints must exist)

```powershell
conda run -n base python experiments/complementarity_alpha_sweep/run_alpha_sweep.py `
  --config configs/classify/roadmap/cifar100/p5_v9a_main_delta_spatial.yaml `
  --checkpoint checkpoints/classify/roadmap/cifar100/p5_v9a_main_delta_spatial.pt `
  --dense-config configs/classify/roadmap/cifar100/p0_dense_convnext.yaml `
  --dense-checkpoint checkpoints/classify/roadmap/cifar100/p0_dense_convnext.pt `
  --run-name v9a_cifar100
```

## Full pipeline (train if missing + sweep + summary)

```powershell
powershell -File experiments/complementarity_alpha_sweep/run_all.ps1
```

Outputs: `results/analysis/v9_alpha_sweep/<run>/alpha_sweep.json|md` and `SUMMARY.md`.
