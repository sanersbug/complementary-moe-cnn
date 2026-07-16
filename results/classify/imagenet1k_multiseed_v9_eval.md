# ImageNet-1K multi-seed 正式 eval 汇总

**协议**：4 卡 DDP，B/gpu=432，200 epoch，warmup=20  
**Dense 基线（s42）**：**58.23%**（4 卡 `_new`，见 `imagenet1k_core_eval.md`）  
**日期**：2026-07-10（V9a+P1 3-seed 完成）

## 表：V9a+P1 Val Top-1（%）

| Model | Params (M) | FLOPs (M) | s42 | s43 | s44 | Mean ± std† | vs Dense s42 |
|-------|------------|-----------|-----|-----|-----|-------------|--------------|
| **Dense** | 1.82 | 684 | **58.23** | — | — | **58.23** (s42 only) | — |
| **V9a+P1** | 1.96 | 711 | **58.68** | **58.18** | **58.27** | **58.38 ± 0.27** (3 seed) | **+0.45 / +0.15** |

† std 为 3-seed 样本标准差（正式 eval，`thop` 711M FLOPs）。

## 表：V9a full（不跑 multiseed — 仅 s42 诊断）

| Model | s42 | s43/s44 | 说明 |
|-------|-----|---------|------|
| **V9a full** | **58.86** ✅ | 不训 | Pareto 被 V9a+P1 / V9b 支配；见 `tab:in1k` seed~42 |

## JSON 路径

```
results/classify/imagenet1k/p0_dense_convnext_s42.json
results/classify/imagenet1k/p5_v9a_shallow_dense_s{42,43,44}.json
results/classify/imagenet1k/p5_v9a_main_delta_spatial_s42.json  # V9a full s42 only
```

## 解读

1. **V9a+P1 3-seed**：s42 **58.68%** / s43 **58.18%** / s44 **58.27%** → mean **58.38 ± 0.27%**，相对 Dense s42（58.23%）**+0.15 pt on mean**；单 seed 最高仍 s42（+0.45 pt），**不宜写显著优于**。
2. **Dense multiseed 可选**：V9a+P1 mean 领先 +0.15 pt（unpaired）；若 rebuttal 需要 paired mean±std，再跑 Dense s43/s44（yaml 已备）。
3. **JSON**：`p5_v9a_shallow_dense_s44.json`（2026-07-10 formal eval，Val **58.27%**）
