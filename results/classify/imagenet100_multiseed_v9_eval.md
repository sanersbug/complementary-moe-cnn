# ImageNet-100 multi-seed 正式 eval 汇总

**评测**：`conda base` + `scripts/eval_classify_checkpoint.py`（thop，224×224，`max-train-batches 0`）  
**日期**：2026-06-25（Dense s43–45 正式 eval 补齐）  
**数据路径**：`data/imagenet100` → junction 至 `data/imagenet-100`

## 表：4-seed Val Top-1（%）

| Model | Params (M) | FLOPs (M) | s42 | s43 | s44 | s45 | Mean ± std† | vs Dense mean |
|-------|------------|-----------|-----|-----|-----|-----|-------------|---------------|
| **Dense** | 1.59 | 684 | **88.15** | **88.64** | **88.64** | **88.75** | **88.54 ± 0.27** | — |
| **V9a+P1** | 1.73 | **711** | 88.21 | 88.06 | 88.12 | 88.09 | **88.12 ± 0.06** | **−0.43** |
| **V9b full** | 2.28 | 995 | 88.31 | 88.12 | 88.02 | 88.19 | **88.16 ± 0.12** | **−0.39** |

† std 为 4-seed 样本标准差（与论文表一致）。

## 逐 seed 胜负（Val Top-1）

| vs Dense | V9a+P1 | V9b full |
|----------|--------|----------|
| Wins / 4 seeds | **1/4** (s42) | **1/4** (s42) |

## JSON 路径

```
results/classify/imagenet100/p0_dense_convnext_s{42,43,44,45}.json
results/classify/imagenet100/p5_v9a_shallow_dense_s{42,43,44,45}.json
results/classify/imagenet100/p5_v9b_main_delta_narrow_s{42,43,44,45}.json
```

## 解读（写稿 / rebuttal）

1. **Dense 4-seed 补齐后**：均值 **88.54%**，高于此前单 seed 锚点 88.15%；Dense 本身 seed 敏感（跨度 ~0.6 pt）。
2. **V9 未稳定超越 Dense**：V9a+P1 mean **−0.43 pt**；V9b mean **−0.39 pt**（均低于 Dense 4-seed mean）。
3. **V9a+P1 效率叙事仍成立**：711M FLOPs（~1.04× Dense）+ **更低方差**（0.06 vs 0.27），适合写 FLOPs–精度 trade-off，而非 Top-1 优势。
4. **跨尺度**：CIFAR V9a **79.76±0.17 > Dense 79.66**；IN-100 V9 **< Dense mean** → cross-scale inversion 更清晰。
5. **禁止 claim**：IN-100「显著优于 Dense」；V9b 作为 IN 精度主方法。

## 复现

```powershell
# Dense s43–45（数据 junction: data/imagenet100 -> imagenet-100）
foreach ($s in 43,44,45) {
  conda run -n base python scripts/eval_classify_checkpoint.py `
    --config configs/classify/roadmap/imagenet100/p0_dense_convnext_s$s.yaml `
    --checkpoint checkpoints/classify/roadmap/imagenet100/p0_dense_convnext_s$s.pt `
    --experiment-id p0_dense_convnext_s$s `
    --max-train-batches 0
}

# V9 四条（若需重跑）
powershell -File scripts/run_in100_multiseed_eval.ps1
```
